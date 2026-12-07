#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <Servo.h>

const char* SSID = "turtle-vision";
const char* PASS = "turtle123";

const int PAN_PIN = 4;    // D2
const int TILT_PIN = 5;   // D1
const int PUMP_PIN = 14;  // D5

const int PUMP_ON_US = 255;   // Example. Set for the desired speed.
const int PUMP_OFF_US = 1500;  // Example. Set to the verified stop pulse.
const unsigned long PUMP_FAILSAFE_MS = 1000;

ESP8266WebServer server(80);
Servo pan, tilt, pump;

unsigned long lastCmd = 0;
bool pumpOn = false;

void setPump(bool on) {
  pump.writeMicroseconds(on ? PUMP_ON_US : PUMP_OFF_US);
  pumpOn = on;
}

void handleAim() {
  if (!server.hasArg("x") || !server.hasArg("y")) {
    setPump(false);
    server.send(400, "text/plain", "missing x or y");
    return;
  }

  const int x = constrain(server.arg("x").toInt(), 0, 639);
  const int y = constrain(server.arg("y").toInt(), 0, 479);
  const bool phoneDetected =
      server.hasArg("alarm") && server.arg("alarm") == "1";

  pan.write(map(x, 0, 639, 120, 60));
  tilt.write(map(y, 0, 479, 110, 70));

  lastCmd = millis();
  setPump(phoneDetected);

  server.send(200, "text/plain",
              String("ok x=") + x + " y=" + y + " pump=" +
                  (pumpOn ? "1" : "0"));
}

void setup() {
  Serial.begin(115200);

  pump.attach(PUMP_PIN);
  setPump(false);

  pan.attach(PAN_PIN, 500, 2400);
  tilt.attach(TILT_PIN, 500, 2400);

  WiFi.softAP(SSID, PASS);
  server.on("/aim", handleAim);
  server.begin();

  Serial.println(WiFi.softAPIP());
}

void loop() {
  if (pumpOn && millis() - lastCmd >= PUMP_FAILSAFE_MS) {
    setPump(false);
  }

  server.handleClient();
}