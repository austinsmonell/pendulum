"""Functionality test for a Flipsky FSESC 6.7 Pro (VESC firmware) over USB.

Self-contained VESC serial driver on top of pyserial -- no external VESC lib.
Implements just enough of the VESC packet protocol to read firmware/telemetry
and command the motor.

Usage:
    python vesc_test.py                 # connect + live telemetry (no motion)
    python vesc_test.py --spin          # telemetry, then a guarded spin test
    python vesc_test.py --port COM4 --spin --mode duty --mag 0.05 --duration 2

The spin test requires typing "spin" to confirm, ramps up/down gently, and the
motor is always released (current = 0) on exit, Ctrl+C, or error.

Note: the motor must already be configured/detected in VESC Tool for the spin
test to drive it. Telemetry works regardless.
"""
import argparse
import struct
import sys
import time

import serial


# --- VESC COMM command ids (datatypes.h) ---
COMM_FW_VERSION = 0
COMM_GET_VALUES = 4
COMM_SET_DUTY = 5
COMM_SET_CURRENT = 6
COMM_SET_CURRENT_BRAKE = 7
COMM_SET_RPM = 8
COMM_REBOOT = 29
COMM_ALIVE = 30

FAULT_CODES = {
    0: "NONE", 1: "OVER_VOLTAGE", 2: "UNDER_VOLTAGE", 3: "DRV",
    4: "ABS_OVER_CURRENT", 5: "OVER_TEMP_FET", 6: "OVER_TEMP_MOTOR",
    7: "GATE_DRIVER_OVER_VOLTAGE", 8: "GATE_DRIVER_UNDER_VOLTAGE",
    9: "MCU_UNDER_VOLTAGE", 10: "BOOTING_FROM_WATCHDOG_RESET",
    11: "ENCODER_SPI", 12: "ENCODER_SINCOS_BELOW_MIN_AMPLITUDE",
    13: "ENCODER_SINCOS_ABOVE_MAX_AMPLITUDE", 14: "FLASH_CORRUPTION",
}


def crc16(data: bytes) -> int:
    """CRC-16/XMODEM (CCITT, poly 0x1021, init 0) -- the CRC VESC uses."""
    crc = 0
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc & 0xFFFF


class VESC:
    def __init__(self, port, timeout=0.5):
        # VESC enumerates as USB CDC; the baud value is ignored by the device.
        self.ser = serial.Serial(port, baudrate=115200, timeout=timeout)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    # --- framing ---
    def _send(self, payload: bytes):
        n = len(payload)
        if n <= 255:
            frame = bytes([0x02, n]) + payload
        else:
            frame = bytes([0x03, (n >> 8) & 0xFF, n & 0xFF]) + payload
        crc = crc16(payload)
        frame += bytes([(crc >> 8) & 0xFF, crc & 0xFF, 0x03])
        self.ser.write(frame)

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        deadline = time.time() + 1.0
        while len(buf) < n and time.time() < deadline:
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf)

    def _read_packet(self):
        """Read one response packet, returning its payload (or None on failure)."""
        start = self._read_exact(1)
        if not start:
            return None
        if start[0] == 0x02:
            length = self._read_exact(1)[0]
        elif start[0] == 0x03:
            hi, lo = self._read_exact(2)
            length = (hi << 8) | lo
        else:
            return None
        payload = self._read_exact(length)
        tail = self._read_exact(3)  # crc hi, crc lo, terminator
        if len(tail) != 3 or tail[2] != 0x03:
            return None
        rx_crc = (tail[0] << 8) | tail[1]
        if rx_crc != crc16(payload):
            return None
        return payload

    def _command(self, payload: bytes):
        self._send(payload)
        return self._read_packet()

    # --- reads ---
    def get_firmware(self):
        p = self._command(bytes([COMM_FW_VERSION]))
        if not p or p[0] != COMM_FW_VERSION:
            return None
        major, minor = p[1], p[2]
        rest = p[3:]
        end = rest.find(b"\x00")
        hw = (rest[:end] if end >= 0 else rest).decode(errors="replace")
        return {"major": major, "minor": minor, "hw": hw}

    def get_values(self):
        p = self._command(bytes([COMM_GET_VALUES]))
        if not p or p[0] != COMM_GET_VALUES:
            return None

        def i16(o):
            return struct.unpack_from(">h", p, o)[0]

        def i32(o):
            return struct.unpack_from(">i", p, o)[0]

        v, o = {}, 1
        v["temp_fet"] = i16(o) / 10.0; o += 2
        v["temp_motor"] = i16(o) / 10.0; o += 2
        v["current_motor"] = i32(o) / 100.0; o += 4
        v["current_in"] = i32(o) / 100.0; o += 4
        v["id"] = i32(o) / 100.0; o += 4
        v["iq"] = i32(o) / 100.0; o += 4
        v["duty"] = i16(o) / 1000.0; o += 2
        v["erpm"] = i32(o); o += 4
        v["v_in"] = i16(o) / 10.0; o += 2
        v["amp_hours"] = i32(o) / 10000.0; o += 4
        v["amp_hours_charged"] = i32(o) / 10000.0; o += 4
        v["watt_hours"] = i32(o) / 10000.0; o += 4
        v["watt_hours_charged"] = i32(o) / 10000.0; o += 4
        v["tachometer"] = i32(o); o += 4
        v["tachometer_abs"] = i32(o); o += 4
        v["fault_code"] = p[o]; o += 1
        if o + 4 <= len(p):
            v["pid_pos"] = i32(o) / 1000000.0; o += 4
        if o + 1 <= len(p):
            v["controller_id"] = p[o]; o += 1
        return v

    # --- setpoints (re-send faster than the VESC command timeout, ~1 s) ---
    def set_duty(self, duty):
        self._send(bytes([COMM_SET_DUTY]) + struct.pack(">i", int(duty * 100000)))

    def set_current(self, amps):
        self._send(bytes([COMM_SET_CURRENT]) + struct.pack(">i", int(amps * 1000)))

    def set_current_brake(self, amps):
        self._send(bytes([COMM_SET_CURRENT_BRAKE]) + struct.pack(">i", int(amps * 1000)))

    def set_rpm(self, erpm):
        self._send(bytes([COMM_SET_RPM]) + struct.pack(">i", int(erpm)))


def print_telemetry(v, pole_pairs=15, kt=None):
    if v is None:
        print("  (no telemetry response)")
        return
    fault = FAULT_CODES.get(v["fault_code"], f"#{v['fault_code']}")
    rpm = v["erpm"] / pole_pairs       # mechanical shaft RPM (eRPM / pole pairs)
    # Tachometer counts 6 commutation steps per electrical rev, so one
    # mechanical rev = 6*pole_pairs steps. Multi-turn, relative to power-on.
    pos_rev = v["tachometer"] / (6 * pole_pairs)
    # Estimated shaft torque from measured motor current (tau = Kt * I).
    torque = f" tau={v['current_motor'] * kt:+.3f}Nm" if kt else ""
    print(f"  Vin={v['v_in']:5.1f} V  fet={v['temp_fet']:4.1f}C  "
          f"motor={v['temp_motor']:4.1f}C  erpm={v['erpm']:+7d}  "
          f"rpm={rpm:+7.1f} ({rpm / 60.0:+5.2f} rev/s)  "
          f"pos={pos_rev:+8.3f} rev  "
          f"duty={v['duty']:+5.2f}  Imot={v['current_motor']:+5.2f}A{torque}  "
          f"Iin={v['current_in']:+5.2f}A  fault={fault}")


def spin_test(vesc, mode, mag, duration, ramp=1.0, hz=50, pole_pairs=15, kt=0.3588):
    period = 1.0 / hz
    n_ramp = max(1, int(ramp / period))
    n_hold = max(1, int(duration / period))

    def apply(level):
        if mode == "duty":
            vesc.set_duty(level)
        elif mode == "current":
            vesc.set_current(level)
        elif mode == "torque":
            vesc.set_current(level / kt)   # torque (Nm) -> current (A)
        elif mode == "rpm":
            vesc.set_rpm(level)

    print(f"\nSpin test: mode={mode}, magnitude={mag}, ramp={ramp}s, hold={duration}s")
    last_print = 0.0
    try:
        for phase, count, scale in (("ramp-up", n_ramp, lambda i: (i + 1) / n_ramp),
                                    ("hold", n_hold, lambda i: 1.0),
                                    ("ramp-down", n_ramp, lambda i: 1.0 - (i + 1) / n_ramp)):
            for i in range(count):
                apply(mag * scale(i))
                now = time.time()
                if now - last_print >= 0.25:
                    print(f"[{phase}]", end="")
                    print_telemetry(vesc.get_values(), pole_pairs, kt)
                    last_print = now
                time.sleep(period)
    finally:
        vesc.set_current(0.0)  # release torque
        print("motor released (current = 0)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--spin", action="store_true", help="run the guarded spin test")
    ap.add_argument("--mode", choices=["duty", "current", "torque", "rpm"],
                    default="rpm")
    ap.add_argument("--mag", type=float, default=0.05,
                    help="spin magnitude: duty (0-1), current (A), torque (Nm), or eRPM")
    ap.add_argument("--kt", type=float, default=0.3588,
                    help="torque constant Nm/A for torque mode. "
                         "Kt = 8.27/Kv(RPM/V), or 1.5*pole_pairs*flux_linkage from VESC Tool")
    ap.add_argument("--duration", type=float, default=2.0, help="hold time (s)")
    ap.add_argument("--ramp", type=float, default=1.0, help="ramp up/down time (s)")
    ap.add_argument("--telemetry-time", type=float, default=3.0,
                    help="seconds of telemetry to stream before any spin")
    ap.add_argument("--pole-pairs", type=int, default=15,
                    help="motor pole pairs for eRPM->RPM (hoverboard hubs = 15)")
    args = ap.parse_args()

    try:
        vesc = VESC(args.port)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}")
        sys.exit(1)

    try:
        fw = vesc.get_firmware()
        if fw is None:
            print("No firmware response -- check the port and cable.")
            sys.exit(1)
        print(f"Connected: VESC FW {fw['major']}.{fw['minor']} hw='{fw['hw']}' on {args.port}")

        print(f"\nStreaming telemetry for {args.telemetry_time:.0f} s...")
        t_end = time.time() + args.telemetry_time
        while time.time() < t_end:
            print_telemetry(vesc.get_values(), args.pole_pairs, args.kt)
            time.sleep(0.25)

        if args.spin:
            print("\n" + "=" * 60)
            print("SPIN TEST -- the motor WILL move. Ensure the shaft is clear.")
            print(f"  mode={args.mode}  magnitude={args.mag}  hold={args.duration}s")
            print("=" * 60)
            if input('Type "spin" to proceed (anything else aborts): ').strip() != "spin":
                print("aborted.")
                return
            spin_test(vesc, args.mode, args.mag, args.duration, args.ramp,
                      pole_pairs=args.pole_pairs, kt=args.kt)
            print("\nPost-spin telemetry:")
            print_telemetry(vesc.get_values(), args.pole_pairs, args.kt)
    except KeyboardInterrupt:
        print("\ninterrupted.")
    finally:
        try:
            vesc.set_current(0.0)
        except Exception:
            pass
        vesc.close()
        print("port closed.")


if __name__ == "__main__":
    main()
