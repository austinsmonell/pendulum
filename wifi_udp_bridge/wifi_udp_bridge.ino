/*
 * VESC WiFi/UDP bridge for Arduino Nano 33 IoT (NINA-W102).
 *
 * Joins your home Wi-Fi (station mode) and transparently forwards bytes between
 * a UDP socket and the hardware UART (Serial1, D0/D1) wired to the VESC. The PC
 * runs the controller and speaks the normal VESC packet protocol over UDP; this
 * sketch only shuttles raw bytes both directions.
 *
 * Wiring (3.3 V, no level shifter):
 *   Nano TX (D1) -> VESC RX
 *   Nano RX (D0) -> VESC TX
 *   Nano GND     -> VESC GND   (shared ground required)
 *
 * VESC Tool: App Settings -> app = UART (or PPM+UART), baud 115200.
 * Needs the "WiFiNINA" library (and updated NINA firmware for BLE/WiFi).
 *
 * On boot it prints its IP over USB Serial -- point the PC test at that IP.
 * The bridge learns the PC's address from the first datagram it receives, so
 * the PC must send first (the test does).
 */
#include <WiFiNINA.h>
#include <WiFiUdp.h>

// ---- EDIT THESE ----
const char WIFI_SSID[] = "YFI";
const char WIFI_PASS[] = "luludoges";
// Optional fixed IP (recommended for a stable control setup). Uncomment + set:
// IPAddress STATIC_IP(192, 168, 1, 50);

const unsigned int LOCAL_PORT = 5005;   // UDP port to listen on
const long VESC_BAUD = 115200;

WiFiUDP udp;
IPAddress pcIp;
unsigned int pcPort = 0;
uint8_t buf[1024];

void connectWifi() {
  Serial.print("connecting to ");
  Serial.println(WIFI_SSID);
  while (WiFi.status() != WL_CONNECTED) {
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 8000) {
      delay(200);
    }
  }
  Serial.print("connected. IP = ");
  Serial.println(WiFi.localIP());
  Serial.print("UDP port = ");
  Serial.println(LOCAL_PORT);
}

void setup() {
  Serial.begin(115200);
  WiFi.noLowPowerMode();
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 2000) {}

  Serial1.begin(VESC_BAUD);   // UART to the VESC on D0/D1

  if (WiFi.status() == WL_NO_MODULE) {
    Serial.println("ERROR: WiFi (NINA) module not found -- halting");
    while (1) {}
  }
  // WiFi.config(STATIC_IP);   // uncomment for a fixed IP
  connectWifi();
  udp.begin(LOCAL_PORT);
}

void loop() {
  // Re-establish Wi-Fi if it drops.
  if (WiFi.status() != WL_CONNECTED) {
    connectWifi();
    udp.begin(LOCAL_PORT);
  }

  // PC -> VESC: forward the datagram's bytes straight to the UART.
  int sz = udp.parsePacket();
  if (sz > 0) {
    pcIp = udp.remoteIP();
    pcPort = udp.remotePort();
    int len = udp.read(buf, sizeof(buf));
    if (len > 0) {
      Serial1.write(buf, len);
    }
  }

  // VESC -> PC: drain whatever UART bytes are available and send one datagram.
  // (The PC reassembles full VESC packets via the framing/CRC.)
  if (pcPort != 0 && Serial1.available()) {
    int n = 0;
    while (Serial1.available() && n < (int)sizeof(buf)) {
      buf[n++] = (uint8_t)Serial1.read();
    }
    udp.beginPacket(pcIp, pcPort);
    udp.write(buf, n);
    udp.endPacket();
  }
}
