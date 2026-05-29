/*
 * VESC BLE bridge for Arduino Nano 33 (BLE / BLE Sense / IoT).
 *
 * Transparently forwards bytes between a BLE Nordic UART Service (NUS) and the
 * hardware UART (Serial1, pins D0/D1) wired to the VESC. The PC runs the
 * controller and speaks the normal VESC packet protocol over BLE; this sketch
 * only shuttles raw bytes in both directions.
 *
 * Wiring (3.3 V, no level shifter needed):
 *   Nano TX (D1) -> VESC RX
 *   Nano RX (D0) -> VESC TX
 *   Nano GND     -> VESC GND   (shared ground required)
 *
 * VESC Tool: App Settings -> app = UART (or PPM+UART), baud 115200.
 *
 * Requires the "ArduinoBLE" library (Library Manager).
 */
#include <ArduinoBLE.h>

// Nordic UART Service (NUS) UUIDs -- must match vesc_ble_test.py / the PC side.
BLEService uartService("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
// PC -> Arduino (write), forwarded to the VESC.
BLECharacteristic rxChar("6E400002-B5A3-F393-E0A9-E50E24DCCA9E",
                         BLEWrite | BLEWriteWithoutResponse, 244);
// VESC -> Arduino -> PC (notifications).
BLECharacteristic txChar("6E400003-B5A3-F393-E0A9-E50E24DCCA9E",
                         BLENotify, 244);

const long VESC_BAUD = 115200;
const int CHUNK = 20;   // conservative BLE notification payload (default MTU)

void setup() {
  // USB serial for debug. Wait briefly for a monitor, but don't hang headless.
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 2000) {}
  Serial.println("boot: starting VESC BLE bridge");

  Serial1.begin(VESC_BAUD);   // UART to the VESC on D0/D1

  if (!BLE.begin()) {
    Serial.println("ERROR: BLE.begin() failed -- halting");
    while (1) {}               // BLE init failed -- halt
  }
  BLE.setLocalName("VESC-Bridge");
  BLE.setDeviceName("VESC-Bridge");
  BLE.setAdvertisedService(uartService);
  uartService.addCharacteristic(rxChar);
  uartService.addCharacteristic(txChar);
  BLE.addService(uartService);
  BLE.advertise();
  Serial.println("BLE advertising as 'VESC-Bridge' (NUS service)");
}

void loop() {
  BLEDevice central = BLE.central();
  if (!central) return;

  Serial.print("connected to central: ");
  Serial.println(central.address());

  while (central.connected()) {
    // PC -> VESC: forward freshly written bytes straight to the UART.
    if (rxChar.written()) {
      Serial1.write(rxChar.value(), rxChar.valueLength());
    }

    // VESC -> PC: drain the UART in BLE-sized chunks and notify.
    uint8_t buf[CHUNK];
    int n = 0;
    while (Serial1.available() && n < CHUNK) {
      buf[n++] = (uint8_t)Serial1.read();
    }
    if (n > 0) {
      txChar.writeValue(buf, n);
    }
  }

  Serial.println("central disconnected");
}
