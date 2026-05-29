"""Synchronous VESC-over-UDP driver (WiFi bridge).

Mirrors the vesc_test.VESC interface (get_values / set_current / ...), so it is
a drop-in transport for VescMotor. Talks to the wifi_udp_bridge sketch on the
Nano 33 IoT. Reuses crc16 + command ids from vesc_test (no edits there).

Note: UDP/WiFi round-trips on the Nano 33 IoT are tens of ms -- fine for
telemetry and slower control, marginal for a 100 Hz balance loop.
"""
import socket
import struct

from vesc_test import (
    crc16, COMM_FW_VERSION, COMM_GET_VALUES,
    COMM_SET_DUTY, COMM_SET_CURRENT, COMM_SET_CURRENT_BRAKE, COMM_SET_RPM,
)


class VescUdp:
    def __init__(self, host, port=5005, timeout=0.5):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self._rx = bytearray()

    def close(self):
        self.sock.close()

    # --- framing ---
    def _send(self, payload: bytes):
        n = len(payload)
        if n <= 255:
            frame = bytes([0x02, n]) + payload
        else:
            frame = bytes([0x03, (n >> 8) & 0xFF, n & 0xFF]) + payload
        crc = crc16(payload)
        frame += bytes([(crc >> 8) & 0xFF, crc & 0xFF, 0x03])
        self.sock.sendto(frame, self.addr)

    def _extract(self):
        """Pull one complete framed packet from the rx buffer, or None."""
        buf = self._rx
        while len(buf) >= 2:
            start = buf[0]
            if start == 0x02:
                length = buf[1]
                hdr = 2
            elif start == 0x03:
                if len(buf) < 3:
                    return None
                length = (buf[1] << 8) | buf[2]
                hdr = 3
            else:
                del buf[0]   # resync on garbage
                continue
            total = hdr + length + 3
            if len(buf) < total:
                return None
            payload = bytes(buf[hdr:hdr + length])
            crc_rx = (buf[hdr + length] << 8) | buf[hdr + length + 1]
            term = buf[hdr + length + 2]
            del buf[:total]
            if term == 0x03 and crc_rx == crc16(payload):
                return payload
        return None

    def _read_packet(self):
        pkt = self._extract()
        if pkt is not None:
            return pkt
        try:
            while True:
                data, _ = self.sock.recvfrom(2048)
                self._rx.extend(data)
                pkt = self._extract()
                if pkt is not None:
                    return pkt
        except socket.timeout:
            return None

    def _command(self, payload: bytes):
        self._rx.clear()
        self._send(payload)
        return self._read_packet()

    # --- reads ---
    def get_firmware(self):
        p = self._command(bytes([COMM_FW_VERSION]))
        if not p or p[0] != COMM_FW_VERSION:
            return None
        rest = p[3:]
        end = rest.find(b"\x00")
        hw = (rest[:end] if end >= 0 else rest).decode(errors="replace")
        return {"major": p[1], "minor": p[2], "hw": hw}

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

    # --- setpoints ---
    def set_duty(self, duty):
        self._send(bytes([COMM_SET_DUTY]) + struct.pack(">i", int(duty * 100000)))

    def set_current(self, amps):
        self._send(bytes([COMM_SET_CURRENT]) + struct.pack(">i", int(amps * 1000)))

    def set_current_brake(self, amps):
        self._send(bytes([COMM_SET_CURRENT_BRAKE]) + struct.pack(">i", int(amps * 1000)))

    def set_rpm(self, erpm):
        self._send(bytes([COMM_SET_RPM]) + struct.pack(">i", int(erpm)))
