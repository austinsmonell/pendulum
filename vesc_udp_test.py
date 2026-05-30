"""WiFi/UDP connectivity + latency test for the VESC bridge (Nano 33 IoT).

Self-contained: talks UDP to the bridge sketch, verifies the chain with a
firmware-version request, then measures round-trip latency over GET_VALUES so
you can compare against the ~10 ms (100 Hz) control budget. Only borrows
crc16/command-ids from vesc_test -- it does not modify it.

Requires the wifi_udp_bridge sketch flashed and on your network.
connecting to YFI
connected. IP = 192.168.0.111
UDP port = 5005
Usage:
    python vesc_udp_test.py --host 192.168.1.50
    python vesc_udp_test.py --host 192.168.1.50 --count 500
"""
import argparse
import socket
import time

from vesc_test import crc16, COMM_FW_VERSION, COMM_GET_VALUES


def encode(payload: bytes) -> bytes:
    """Wrap a VESC payload in a packet (start, len, payload, crc, end)."""
    n = len(payload)
    if n <= 255:
        frame = bytes([0x02, n]) + payload
    else:
        frame = bytes([0x03, (n >> 8) & 0xFF, n & 0xFF]) + payload
    crc = crc16(payload)
    return frame + bytes([(crc >> 8) & 0xFF, crc & 0xFF, 0x03])


class UdpVesc:
    """Minimal synchronous VESC-over-UDP client with packet reassembly."""

    def __init__(self, host, port=5005, timeout=0.5):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self._rx = bytearray()

    def close(self):
        self.sock.close()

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
            # bad packet -- keep scanning what's left
        return None

    def command(self, payload):
        """Send a command, return (response_payload, rtt_seconds) or (None, None)."""
        self._rx.clear()
        t0 = time.perf_counter()
        self.sock.sendto(encode(payload), self.addr)
        while True:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                return None, None
            self._rx.extend(data)
            pkt = self._extract()
            if pkt is not None:
                return pkt, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="bridge IP (printed on its USB Serial)")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--count", type=int, default=200, help="latency samples")
    args = ap.parse_args()

    vesc = UdpVesc(args.host, args.port)
    try:
        # 1) firmware request proves the whole PC -> WiFi -> Arduino -> VESC chain.
        p, rtt = vesc.command(bytes([COMM_FW_VERSION]))
        if p is None:
            print(f"No reply from {args.host}:{args.port}. Check the bridge IP, "
                  "that Wi-Fi is connected, and that the router isn't isolating clients.")
            return
        if p[0] == COMM_FW_VERSION:
            hw = bytes(p[3:]).split(b"\x00")[0].decode(errors="replace")
            print(f"Connected: VESC FW {p[1]}.{p[2]} hw='{hw}'  (first RTT {rtt * 1000:.1f} ms)")

        # 2) latency over GET_VALUES (realistic ~75-byte response).
        rtts = []
        misses = 0
        for _ in range(args.count):
            _p, rtt = vesc.command(bytes([COMM_GET_VALUES]))
            if rtt is None:
                misses += 1
            else:
                rtts.append(rtt * 1000.0)
            time.sleep(0.01)   # ~100 Hz request cadence

        if rtts:
            rtts.sort()
            n = len(rtts)

            def pct(q):
                return rtts[min(n - 1, int(q * n))]

            print(f"\nGET_VALUES round-trip over {n} samples ({misses} misses):")
            print(f"  min    {rtts[0]:6.1f} ms")
            print(f"  median {pct(0.50):6.1f} ms")
            print(f"  mean   {sum(rtts) / n:6.1f} ms")
            print(f"  p95    {pct(0.95):6.1f} ms")
            print(f"  p99    {pct(0.99):6.1f} ms")
            print(f"  max    {rtts[-1]:6.1f} ms")
            print("\nFor a stable 100 Hz (10 ms) balance loop, p99/max is what matters "
                  "-- a single spike over ~10 ms can topple the pendulum.")
    finally:
        vesc.close()


if __name__ == "__main__":
    main()
