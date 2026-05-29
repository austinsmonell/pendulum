"""Standalone BLE connection test for the VESC bridge (Arduino Nano 33).

Finds the bridge by its Nordic UART *service UUID* (robust against the name
being dropped from the advertisement), connects, lists its GATT
characteristics, and subscribes to notifications. With --probe it also sends a
real VESC firmware-version request to verify the full PC -> BLE -> Arduino ->
VESC chain.

Requires: pip install bleak    (the bridge sketch must be flashed/advertising)

Usage:
    python vesc_ble_test.py            # find by service UUID, connect, list
    python vesc_ble_test.py --probe    # also request VESC firmware version
    python vesc_ble_test.py --list     # just dump every nearby BLE device
"""
import argparse
import asyncio

from bleak import BleakScanner, BleakClient

from vesc_test import crc16, COMM_FW_VERSION

# Nordic UART Service UUIDs (must match the Arduino sketch).
NUS_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"   # PC -> device (write)
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"   # device -> PC (notify)


def encode(payload: bytes) -> bytes:
    """Wrap a VESC payload in a short packet (start, len, payload, crc, end)."""
    crc = crc16(payload)
    return bytes([0x02, len(payload)]) + payload + bytes([(crc >> 8) & 0xFF, crc & 0xFF, 0x03])


async def list_devices(timeout=5.0):
    """Print every nearby BLE device with its advertised service UUIDs."""
    print(f"Scanning ({timeout:.0f} s) ...")
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    if not found:
        print("  (no BLE devices seen -- is the PC's Bluetooth on?)")
    for address, (dev, adv) in found.items():
        print(f"  {address}  name={dev.name!r}  rssi={adv.rssi}  "
              f"services={adv.service_uuids}")


def _has_nus(_device, adv):
    return NUS_SERVICE in [u.lower() for u in adv.service_uuids]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="send a VESC firmware-version request after connecting")
    ap.add_argument("--list", action="store_true",
                    help="just list nearby BLE devices and their service UUIDs")
    args = ap.parse_args()

    if args.list:
        await list_devices()
        return

    print(f"Scanning for the NUS service ({NUS_SERVICE}) ...")
    device = await BleakScanner.find_device_by_filter(_has_nus, timeout=10.0)
    if device is None:
        print("Bridge not found by service UUID. Devices seen:")
        await list_devices()
        return

    print(f"Found {device.name!r} [{device.address}], connecting ...")

    rx_buffer = bytearray()

    def on_notify(_char, data: bytearray):
        rx_buffer.extend(data)
        print(f"  notify {len(data)} bytes: {data.hex()}")

    async with BleakClient(device) as client:
        print(f"Connected: {client.is_connected}\n")
        print("Services / characteristics:")
        for service in client.services:
            print(f"  service {service.uuid}")
            for ch in service.characteristics:
                print(f"    char {ch.uuid}  {ch.properties}")
        print()

        await client.start_notify(NUS_TX, on_notify)

        if args.probe:
            print("Sending COMM_FW_VERSION ...")
            await client.write_gatt_char(
                NUS_RX, encode(bytes([COMM_FW_VERSION])), response=False)
            await asyncio.sleep(2.0)
            if rx_buffer:
                print(f"Total received: {rx_buffer.hex()}")
                if len(rx_buffer) >= 5 and rx_buffer[0] == 0x02:
                    payload = rx_buffer[2:2 + rx_buffer[1]]
                    if payload and payload[0] == COMM_FW_VERSION:
                        major, minor = payload[1], payload[2]
                        hw = bytes(payload[3:]).split(b"\x00")[0].decode(errors="replace")
                        print(f"VESC FW {major}.{minor}  hw='{hw}'")
            else:
                print("No data received -- check the UART wiring / VESC UART app.")

        await client.stop_notify(NUS_TX)
        print("done.")


if __name__ == "__main__":
    asyncio.run(main())
