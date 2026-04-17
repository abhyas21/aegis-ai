#include <SoftwareSerial.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Wiring assumptions for Arduino Uno:
// - NEO-6M GPS TX -> D4, GPS RX -> D3
// - SIM800L TXD -> D7, SIM800L RXD <- D8 (through a level shifter/divider)
static const uint8_t GPS_RX_PIN = 4;
static const uint8_t GPS_TX_PIN = 3;
static const uint8_t SIM_RX_PIN = 7;
static const uint8_t SIM_TX_PIN = 8;

static const long USB_BAUD = 9600;
static const long GPS_BAUD = 9600;
static const long SIM_BAUD = 9600;
static const char DEFAULT_ALERT_NUMBER[] = "+918885445067";

SoftwareSerial gpsSerial(GPS_RX_PIN, GPS_TX_PIN);
SoftwareSerial simSerial(SIM_RX_PIN, SIM_TX_PIN);

char usbBuffer[160];
size_t usbIndex = 0;

char nmeaBuffer[96];
size_t nmeaIndex = 0;

bool gpsFixValid = false;
char gpsLat[16] = "NA";
char gpsLon[16] = "NA";
char gpsSat[8] = "0";
char gpsUtc[12] = "";
unsigned long lastGpsDataAt = 0;


void clearBuffer(char *buffer, size_t size) {
  if (size == 0) {
    return;
  }
  buffer[0] = '\0';
}


void drainSoftSerial(SoftwareSerial &port, unsigned long drainMs = 100) {
  unsigned long endTime = millis() + drainMs;
  while (millis() < endTime) {
    while (port.available()) {
      port.read();
    }
    delay(5);
  }
}


void readUntilQuiet(SoftwareSerial &port, char *buffer, size_t size, unsigned long quietMs, unsigned long maxWaitMs) {
  size_t index = 0;
  unsigned long start = millis();
  unsigned long lastData = start;
  clearBuffer(buffer, size);

  while ((millis() - start) < maxWaitMs) {
    while (port.available()) {
      char c = static_cast<char>(port.read());
      if (index + 1 < size) {
        buffer[index++] = c;
        buffer[index] = '\0';
      }
      lastData = millis();
    }

    if (index > 0 && (millis() - lastData) >= quietMs) {
      break;
    }
    delay(10);
  }
}


bool sendSimCommand(const char *command, char *response, size_t size, unsigned long maxWaitMs = 3000, unsigned long quietMs = 250) {
  simSerial.listen();
  drainSoftSerial(simSerial);
  simSerial.print(command);
  simSerial.print("\r");
  readUntilQuiet(simSerial, response, size, quietMs, maxWaitMs);
  return true;
}


bool responseHasOk(const char *response) {
  return strstr(response, "OK") != NULL;
}


void trimLeadingSpaces(char *text) {
  while (*text == ' ') {
    memmove(text, text + 1, strlen(text));
  }
}


double nmeaToDecimal(const char *raw, char direction) {
  if (raw == NULL || raw[0] == '\0') {
    return 0.0;
  }

  double value = atof(raw);
  int degrees = 0;
  double minutes = 0.0;

  if (direction == 'N' || direction == 'S') {
    degrees = static_cast<int>(value / 100.0);
    minutes = value - (degrees * 100.0);
  } else {
    degrees = static_cast<int>(value / 100.0);
    minutes = value - (degrees * 100.0);
  }

  double decimal = degrees + (minutes / 60.0);
  if (direction == 'S' || direction == 'W') {
    decimal = -decimal;
  }
  return decimal;
}


void formatCoordinate(double value, char *out, size_t outSize) {
  dtostrf(value, 0, 6, out);
  trimLeadingSpaces(out);
}


void parseRmc(char *sentence) {
  char buffer[96];
  strncpy(buffer, sentence, sizeof(buffer) - 1);
  buffer[sizeof(buffer) - 1] = '\0';

  char *saveptr = NULL;
  char *field = strtok_r(buffer, ",", &saveptr);
  int index = 0;
  char *utc = NULL;
  char *status = NULL;
  char *latRaw = NULL;
  char *latDir = NULL;
  char *lonRaw = NULL;
  char *lonDir = NULL;

  while (field != NULL) {
    if (index == 1) utc = field;
    if (index == 2) status = field;
    if (index == 3) latRaw = field;
    if (index == 4) latDir = field;
    if (index == 5) lonRaw = field;
    if (index == 6) lonDir = field;
    field = strtok_r(NULL, ",", &saveptr);
    index++;
  }

  if (utc != NULL) {
    strncpy(gpsUtc, utc, sizeof(gpsUtc) - 1);
    gpsUtc[sizeof(gpsUtc) - 1] = '\0';
  }

  if (status != NULL && status[0] == 'A' && latRaw != NULL && latDir != NULL && lonRaw != NULL && lonDir != NULL) {
    double lat = nmeaToDecimal(latRaw, latDir[0]);
    double lon = nmeaToDecimal(lonRaw, lonDir[0]);
    formatCoordinate(lat, gpsLat, sizeof(gpsLat));
    formatCoordinate(lon, gpsLon, sizeof(gpsLon));
    gpsFixValid = true;
    lastGpsDataAt = millis();
  }
}


void parseGga(char *sentence) {
  char buffer[96];
  strncpy(buffer, sentence, sizeof(buffer) - 1);
  buffer[sizeof(buffer) - 1] = '\0';

  char *saveptr = NULL;
  char *field = strtok_r(buffer, ",", &saveptr);
  int index = 0;
  char *fix = NULL;
  char *sats = NULL;

  while (field != NULL) {
    if (index == 6) fix = field;
    if (index == 7) sats = field;
    field = strtok_r(NULL, ",", &saveptr);
    index++;
  }

  if (sats != NULL) {
    strncpy(gpsSat, sats, sizeof(gpsSat) - 1);
    gpsSat[sizeof(gpsSat) - 1] = '\0';
  }

  if (fix != NULL && fix[0] != '0') {
    lastGpsDataAt = millis();
  }
}


void processNmeaSentence(char *sentence) {
  if (strstr(sentence, "$GPRMC") == sentence || strstr(sentence, "$GNRMC") == sentence) {
    parseRmc(sentence);
  } else if (strstr(sentence, "$GPGGA") == sentence || strstr(sentence, "$GNGGA") == sentence) {
    parseGga(sentence);
  }
}


void pollGps() {
  gpsSerial.listen();
  while (gpsSerial.available()) {
    char c = static_cast<char>(gpsSerial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      if (nmeaIndex > 0) {
        nmeaBuffer[nmeaIndex] = '\0';
        processNmeaSentence(nmeaBuffer);
      }
      nmeaIndex = 0;
      continue;
    }

    if (nmeaIndex + 1 < sizeof(nmeaBuffer)) {
      nmeaBuffer[nmeaIndex++] = c;
    } else {
      nmeaIndex = 0;
    }
  }

  if (gpsFixValid && (millis() - lastGpsDataAt) > 15000UL) {
    gpsFixValid = false;
    strncpy(gpsLat, "NA", sizeof(gpsLat) - 1);
    strncpy(gpsLon, "NA", sizeof(gpsLon) - 1);
  }
}


int querySignalQuality() {
  char response[96];
  sendSimCommand("AT+CSQ", response, sizeof(response), 2500, 250);
  char *start = strstr(response, "+CSQ:");
  if (start == NULL) {
    return -1;
  }
  start += 5;
  while (*start == ' ') {
    start++;
  }
  return atoi(start);
}


bool queryRegistration(char *response, size_t size) {
  sendSimCommand("AT+CREG?", response, size, 2500, 250);
  return strstr(response, ",1") != NULL || strstr(response, ",5") != NULL;
}


int querySimReady(char *response, size_t size) {
  sendSimCommand("AT+CPIN?", response, size, 2500, 250);
  if (strstr(response, "READY") != NULL) {
    return 1;
  }
  if (strstr(response, "SIM PIN") != NULL || strstr(response, "SIM PUK") != NULL) {
    return 0;
  }
  return -1;
}


bool simReady() {
  char response[64];
  for (int attempt = 0; attempt < 3; attempt++) {
    sendSimCommand("AT", response, sizeof(response), 1500, 150);
    if (responseHasOk(response)) {
      return true;
    }
    delay(200);
  }
  return false;
}


void printStatus() {
  bool gsm = simReady();
  int csq = gsm ? querySignalQuality() : -1;
  char regResponse[64];
  char pinResponse[64];
  bool reg = gsm ? queryRegistration(regResponse, sizeof(regResponse)) : false;
  int pinState = gsm ? querySimReady(pinResponse, sizeof(pinResponse)) : -1;

  Serial.print("STATUS GPS=");
  Serial.print(gpsFixValid ? "FIX" : "NOFIX");
  Serial.print(" SAT=");
  Serial.print(gpsSat);
  Serial.print(" LAT=");
  Serial.print(gpsLat);
  Serial.print(" LON=");
  Serial.print(gpsLon);
  Serial.print(" GSM=");
  Serial.print(gsm ? "READY" : "NORESP");
  Serial.print(" REG=");
  Serial.print(reg ? "YES" : "NO");
  Serial.print(" PIN=");
  if (pinState > 0) {
    Serial.print("READY");
  } else if (pinState == 0) {
    Serial.print("LOCKED");
  } else {
    Serial.print("UNKNOWN");
  }
  Serial.print(" CSQ=");
  if (csq >= 0) {
    Serial.println(csq);
  } else {
    Serial.println("NA");
  }
}


bool sendSms(const char *phone, const char *text) {
  char response[192];

  sendSimCommand("AT", response, sizeof(response), 1500, 150);
  if (!responseHasOk(response)) {
    return false;
  }

  sendSimCommand("ATE0", response, sizeof(response), 1500, 150);
  sendSimCommand("AT+CMGF=1", response, sizeof(response), 3000, 250);
  if (!responseHasOk(response)) {
    return false;
  }

  simSerial.listen();
  drainSoftSerial(simSerial);
  simSerial.print("AT+CMGS=\"");
  simSerial.print(phone);
  simSerial.print("\"\r");
  readUntilQuiet(simSerial, response, sizeof(response), 250, 5000);
  if (strchr(response, '>') == NULL) {
    return false;
  }

  simSerial.print(text);
  simSerial.write(static_cast<char>(26));
  readUntilQuiet(simSerial, response, sizeof(response), 1200, 20000);
  return responseHasOk(response);
}


bool callListHasActiveCall(char *response, size_t size) {
  sendSimCommand("AT+CLCC", response, size, 2500, 250);
  return strstr(response, "+CLCC:") != NULL;
}


bool placeCall(const char *phone, unsigned long durationMs, char *outResponse, size_t outSize) {
  char response[192];
  char dialCommand[48];
  bool callSeen = false;

  if (outResponse != NULL && outSize > 0) {
    outResponse[0] = '\0';
  }

  sendSimCommand("AT", response, sizeof(response), 1500, 150);
  if (!responseHasOk(response)) {
    if (outResponse != NULL && outSize > 0) {
      strncpy(outResponse, response, outSize - 1);
      outResponse[outSize - 1] = '\0';
    }
    return false;
  }

  sendSimCommand("ATE0", response, sizeof(response), 1500, 150);
  sendSimCommand("AT+CREG?", response, sizeof(response), 2500, 250);
  if (strstr(response, ",1") == NULL && strstr(response, ",5") == NULL) {
    if (outResponse != NULL && outSize > 0) {
      strncpy(outResponse, response, outSize - 1);
      outResponse[outSize - 1] = '\0';
    }
    return false;
  }

  snprintf(dialCommand, sizeof(dialCommand), "ATD%s;", phone);
  sendSimCommand(dialCommand, response, sizeof(response), 6000, 400);
  if (!responseHasOk(response) && strstr(response, "CALL READY") == NULL) {
    if (outResponse != NULL && outSize > 0) {
      strncpy(outResponse, response, outSize - 1);
      outResponse[outSize - 1] = '\0';
    }
    return false;
  }

  unsigned long start = millis();
  while ((millis() - start) < durationMs) {
    if (callListHasActiveCall(response, sizeof(response))) {
      callSeen = true;
    }
    pollGps();
    delay(600);
  }

  sendSimCommand("ATH", response, sizeof(response), 4000, 250);
  if (outResponse != NULL && outSize > 0) {
    strncpy(outResponse, response, outSize - 1);
    outResponse[outSize - 1] = '\0';
  }
  if (!callSeen) {
    if (outResponse != NULL && outSize > 0) {
      strncpy(outResponse, "NO ACTIVE CALL", outSize - 1);
      outResponse[outSize - 1] = '\0';
    }
    return false;
  }
  return responseHasOk(response) || strstr(response, "NO CARRIER") != NULL;
}


void buildAlertText(const char *message, char *out, size_t size) {
  if (gpsFixValid) {
    snprintf(
      out,
      size,
      "%s LAT:%s LON:%s MAP:https://maps.google.com/?q=%s,%s",
      message,
      gpsLat,
      gpsLon,
      gpsLat,
      gpsLon
    );
  } else {
    snprintf(out, size, "%s GPS:NOFIX", message);
  }
}


void handleAlert(char *line) {
  char *phone = NULL;
  char *message = NULL;
  char *first = strchr(line, '|');

  if (first != NULL) {
    *first = '\0';
    phone = first + 1;
    char *second = strchr(phone, '|');
    if (second != NULL) {
      *second = '\0';
      message = second + 1;
    }
  }

  if (phone == NULL || phone[0] == '\0') {
    phone = const_cast<char *>(DEFAULT_ALERT_NUMBER);
  }
  if (message == NULL || message[0] == '\0') {
    message = const_cast<char *>("Emergency alert");
  }

  if (strcmp(phone, "+0000000000") == 0) {
    Serial.println("ALERT ERROR NO_PHONE");
    return;
  }

  char smsText[192];
  buildAlertText(message, smsText, sizeof(smsText));
  bool ok = sendSms(phone, smsText);
  if (ok) {
    Serial.println("ALERT OK");
  } else {
    Serial.println("ALERT ERROR MODEM");
  }
}


void handleCall(char *line) {
  char *phone = NULL;
  char *durationText = NULL;
  unsigned long durationMs = 15000UL;
  char *first = strchr(line, '|');

  if (first != NULL) {
    *first = '\0';
    phone = first + 1;
    char *second = strchr(phone, '|');
    if (second != NULL) {
      *second = '\0';
      durationText = second + 1;
    }
  }

  if (phone == NULL || phone[0] == '\0') {
    phone = const_cast<char *>(DEFAULT_ALERT_NUMBER);
  }
  if (durationText != NULL && durationText[0] != '\0') {
    unsigned long seconds = strtoul(durationText, NULL, 10);
    if (seconds > 0 && seconds <= 120) {
      durationMs = seconds * 1000UL;
    }
  }

  if (strcmp(phone, "+0000000000") == 0) {
    Serial.println("CALL ERROR NO_PHONE");
    return;
  }

  char response[192];
  bool ok = placeCall(phone, durationMs, response, sizeof(response));
  if (ok) {
    Serial.println("CALL OK");
  } else {
    Serial.print("CALL ERROR MODEM ");
    Serial.println(response);
  }
}


void printGpsStatus() {
  Serial.print("GPS ");
  Serial.print(gpsFixValid ? "FIX" : "NOFIX");
  Serial.print(" SAT=");
  Serial.print(gpsSat);
  Serial.print(" LAT=");
  Serial.print(gpsLat);
  Serial.print(" LON=");
  Serial.println(gpsLon);
}


void printSimStatus() {
  bool gsm = simReady();
  int csq = gsm ? querySignalQuality() : -1;
  char regResponse[64];
  char pinResponse[64];
  bool reg = gsm ? queryRegistration(regResponse, sizeof(regResponse)) : false;
  int pinState = gsm ? querySimReady(pinResponse, sizeof(pinResponse)) : -1;
  Serial.print("SIM ");
  Serial.print(gsm ? "READY" : "NORESP");
  Serial.print(" REG=");
  Serial.print(reg ? "YES" : "NO");
  Serial.print(" PIN=");
  if (pinState > 0) {
    Serial.print("READY");
  } else if (pinState == 0) {
    Serial.print("LOCKED");
  } else {
    Serial.print("UNKNOWN");
  }
  Serial.print(" CSQ=");
  if (csq >= 0) {
    Serial.println(csq);
  } else {
    Serial.println("NA");
  }
}


void handleModemCommand(char *line) {
  char *command = strchr(line, '|');
  if (command == NULL || command[1] == '\0') {
    Serial.println("MODEM ERROR NO_CMD");
    return;
  }

  command++;
  char response[192];
  sendSimCommand(command, response, sizeof(response), 6000, 300);
  Serial.print("MODEM ");
  Serial.println(response);
}


void handleUsbLine(char *line) {
  while (*line == ' ') {
    line++;
  }

  if (strcmp(line, "PING") == 0) {
    Serial.println("PONG");
    return;
  }

  if (strcmp(line, "STATUS") == 0) {
    printStatus();
    return;
  }

  if (strcmp(line, "GPS?") == 0) {
    printGpsStatus();
    return;
  }

  if (strcmp(line, "SIM?") == 0) {
    printSimStatus();
    return;
  }

  if (strncmp(line, "ALERT", 5) == 0) {
    handleAlert(line);
    return;
  }

  if (strncmp(line, "CALL", 4) == 0) {
    handleCall(line);
    return;
  }

  if (strncmp(line, "MODEM|", 6) == 0) {
    handleModemCommand(line);
    return;
  }

  Serial.print("ERR UNKNOWN ");
  Serial.println(line);
}


void setup() {
  Serial.begin(USB_BAUD);
  gpsSerial.begin(GPS_BAUD);
  simSerial.begin(SIM_BAUD);
  clearBuffer(usbBuffer, sizeof(usbBuffer));
  clearBuffer(nmeaBuffer, sizeof(nmeaBuffer));
  delay(800);
  Serial.println("READY");
}


void loop() {
  pollGps();

  while (Serial.available()) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      usbBuffer[usbIndex] = '\0';
      if (usbIndex > 0) {
        handleUsbLine(usbBuffer);
      }
      usbIndex = 0;
      usbBuffer[0] = '\0';
      continue;
    }

    if (usbIndex + 1 < sizeof(usbBuffer)) {
      usbBuffer[usbIndex++] = c;
    } else {
      usbIndex = 0;
    }
  }
}
