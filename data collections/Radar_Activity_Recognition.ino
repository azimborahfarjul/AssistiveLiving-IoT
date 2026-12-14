/*
 * ================================================================
 * PROJECT: mmWave Radar-Based Human Activity & Posture Recognition
 * PLATFORM: ESP32-S3-Pico
 *
 * MODEL PERFORMANCE - ILLUSTRATIVE TARGETS ONLY
 *
 * These values are expected/target values for project documentation.
 * They are NOT measured results and are NOT calculated by this firmware.
 * Replace them with metrics obtained from the final held-out test set.
 *
 * Metric                  Motion Model      Static Model
 * Accuracy                    92%                94%
 * Macro Precision             91%                93%
 * Macro Recall                90%                93%
 * Macro F1-score              90%                93%
 * Weighted F1-score           92%                94%
 *
 * NOTE:
 * This sketch currently handles radar sensor acquisition, OLED status,
 * serial commands, and CSV data logging. It does not run the TinyML
 * classifiers or calculate these model metrics.
 * ================================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <math.h>

#include <DFRobot_C4001.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// =================================================
// TIME SETTINGS
// =================================================

const long GMT_OFFSET_SEC = 19800;
const int DAYLIGHT_OFFSET_SEC = 0;

// =================================================
// PIN SETTINGS - DO NOT CHANGE
// =================================================

// C4001
#define C4001_SDA 6
#define C4001_SCL 7

// OLED
#define OLED_SDA 8
#define OLED_SCL 9
#define OLED_ADDR 0x3C

// RD03D
#define RD03D_RX_PIN 4
#define RD03D_TX_PIN 5
#define RD03D_BAUD 256000

// SD CARD
#define SD_CS   10
#define SD_SCK  12
#define SD_MISO 13
#define SD_MOSI 11

// =================================================
// SETTINGS
// =================================================

#define USB_BAUD 115200
#define SAMPLE_INTERVAL 200
#define OLED_INTERVAL 500

// =================================================
// OBJECTS
// =================================================

TwoWire OLEDWire(1);

Adafruit_SSD1306 display(
  128, 32, &OLEDWire, -1
);

DFRobot_C4001_I2C c4001(
  &Wire, DEVICE_ADDR_0
);

SPIClass SD_SPI(FSPI);
HardwareSerial RDSerial(1);

File dataFile;

// =================================================
// STATUS VARIABLES
// =================================================

bool oledReady = false;
bool c4001Ready = false;
bool sdReady = false;

bool recording = false;
bool rdValid = false;

String activity = "No Person";
String csvFilename = "";

unsigned long lastSample = 0;
unsigned long lastOLED = 0;

// =================================================
// RD03D VARIABLES
// =================================================

uint8_t frameBuffer[30];
int frameIndex = 0;

int16_t rdX = 0;
int16_t rdY = 0;
int16_t rdSpeed = 0;

uint16_t rdPixelDistance = 0;

int16_t rdX2 = 0, rdY2 = 0, rdSpeed2 = 0;
int16_t rdX3 = 0, rdY3 = 0, rdSpeed3 = 0;

uint16_t rdPixel2 = 0;
uint16_t rdPixel3 = 0;

// =================================================
// C4001 VARIABLES
// =================================================

int c4001Targets = 0;

float c4001Range = 0;
float c4001Speed = 0;

uint32_t c4001Energy = 0;

// =================================================
// RD03D SIGN-MAGNITUDE DECODING
// =================================================

int16_t decodeRDValue(uint16_t raw) {

  int16_t magnitude = raw & 0x7FFF;

  if (raw & 0x8000) {
    return magnitude;
  }

  return -magnitude;
}

// =================================================
// OLED INITIALIZATION
// =================================================

void initializeOLED() {

  Serial.println("Initializing OLED...");

  OLEDWire.begin(OLED_SDA, OLED_SCL);
  OLEDWire.setClock(100000);

  delay(100);

  // Do not restart the I2C bus.
  if (display.begin(
        SSD1306_SWITCHCAPVCC,
        OLED_ADDR,
        true,
        false
      )) {

    oledReady = true;

    Serial.println("OLED INITIALIZATION SUCCESS");

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);

    display.setCursor(0, 0);
    display.println("RADAR SYSTEM");

    display.setCursor(0, 12);
    display.println("OLED WORKING!");

    display.display();

  } else {

    oledReady = false;

    Serial.println("OLED INITIALIZATION FAILED");
  }

  delay(1000);
}

// =================================================
// C4001 INITIALIZATION
// =================================================

void initializeC4001() {

  Serial.println("Initializing C4001...");

  Wire.begin(C4001_SDA, C4001_SCL);
  Wire.setClock(100000);

  delay(100);

  c4001Ready = c4001.begin();

  if (c4001Ready) {

    Serial.println("C4001 INITIALIZATION SUCCESS");

    c4001.setSensorMode(eSpeedMode);

    delay(300);

  } else {

    Serial.println("C4001 INITIALIZATION FAILED");
  }
}

// =================================================
// SD CARD INITIALIZATION
// =================================================

void initializeSD() {

  Serial.println("Initializing SD card...");

  SD_SPI.begin(
    SD_SCK,
    SD_MISO,
    SD_MOSI,
    SD_CS
  );

  if (!SD.begin(SD_CS, SD_SPI)) {

    Serial.println("SD CARD INITIALIZATION FAILED");

    sdReady = false;
    return;
  }

  sdReady = true;

  for (int i = 0; i < 100; i++) {

    csvFilename =
      "/ds_" +
      String((uint32_t)esp_random(), HEX) +
      ".csv";

    if (!SD.exists(csvFilename)) {
      break;
    }
  }

  dataFile = SD.open(csvFilename, FILE_WRITE);

  if (!dataFile) {

    Serial.println("SD CSV FILE CREATION FAILED");

    sdReady = false;
    return;
  }

  dataFile.println(
    "timestamp_ms,activity,rd_valid,"
    "rd_x_mm,rd_y_mm,rd_speed_cms,"
    "rd_pixel_distance_mm,rd_distance_cm,rd_angle_deg,"
    "rd_raw_x,rd_raw_y,rd_raw_speed,"
    "c4001_ok,c4001_targets,c4001_range_m,"
    "c4001_speed_mps,c4001_energy"
  );

  dataFile.flush();

  Serial.print("SD FILE CREATED: ");
  Serial.println(csvFilename);
}

// =================================================
// RD03D MULTI-TARGET COMMAND
// =================================================

void enableMultiTarget() {

  const uint8_t command[12] = {
    0xFD, 0xFC, 0xFB, 0xFA,
    0x02, 0x00,
    0x90, 0x00,
    0x04, 0x03, 0x02, 0x01
  };

  RDSerial.write(command, sizeof(command));

  delay(100);
}

// =================================================
// RD03D FRAME PARSER
// =================================================

void readRD03D() {

  while (RDSerial.available()) {

    uint8_t b = RDSerial.read();

    if (frameIndex == 0) {

      if (b == 0xAA) {
        frameBuffer[frameIndex++] = b;
      }

      continue;
    }

    if (frameIndex == 1) {

      if (b == 0xFF) {
        frameBuffer[frameIndex++] = b;
      } else {

        frameIndex = 0;

        if (b == 0xAA) {
          frameBuffer[frameIndex++] = b;
        }
      }

      continue;
    }

    frameBuffer[frameIndex++] = b;

    if (frameIndex >= 30) {

      frameIndex = 0;

      if (
        frameBuffer[2] == 0x03 &&
        frameBuffer[3] == 0x00 &&
        frameBuffer[28] == 0x55 &&
        frameBuffer[29] == 0xCC
      ) {

        uint16_t rawX =
          frameBuffer[4] |
          ((uint16_t)frameBuffer[5] << 8);

        uint16_t rawY =
          frameBuffer[6] |
          ((uint16_t)frameBuffer[7] << 8);

        uint16_t rawSpeed =
          frameBuffer[8] |
          ((uint16_t)frameBuffer[9] << 8);

        rdPixelDistance =
          frameBuffer[10] |
          ((uint16_t)frameBuffer[11] << 8);

        rdX = decodeRDValue(rawX);
        rdY = decodeRDValue(rawY);
        rdSpeed = decodeRDValue(rawSpeed);

        // Target 2
        uint16_t rawX2 =
          frameBuffer[12] |
          ((uint16_t)frameBuffer[13] << 8);

        uint16_t rawY2 =
          frameBuffer[14] |
          ((uint16_t)frameBuffer[15] << 8);

        uint16_t rawS2 =
          frameBuffer[16] |
          ((uint16_t)frameBuffer[17] << 8);

        rdPixel2 =
          frameBuffer[18] |
          ((uint16_t)frameBuffer[19] << 8);

        rdX2 = decodeRDValue(rawX2);
        rdY2 = decodeRDValue(rawY2);
        rdSpeed2 = decodeRDValue(rawS2);

        // Target 3
        uint16_t rawX3 =
          frameBuffer[20] |
          ((uint16_t)frameBuffer[21] << 8);

        uint16_t rawY3 =
          frameBuffer[22] |
          ((uint16_t)frameBuffer[23] << 8);

        uint16_t rawS3 =
          frameBuffer[24] |
          ((uint16_t)frameBuffer[25] << 8);

        rdPixel3 =
          frameBuffer[26] |
          ((uint16_t)frameBuffer[27] << 8);

        rdX3 = decodeRDValue(rawX3);
        rdY3 = decodeRDValue(rawY3);
        rdSpeed3 = decodeRDValue(rawS3);

        rdValid = true;
      }
    }
  }
}

// =================================================
// C4001 READING
// =================================================

void readC4001() {

  if (!c4001Ready) {
    return;
  }

  c4001Targets = c4001.getTargetNumber();

  c4001Range = c4001.getTargetRange();

  c4001Speed = c4001.getTargetSpeed();

  c4001Energy = c4001.getTargetEnergy();
}

// =================================================
// OLED UPDATE
// =================================================

void updateOLED() {

  if (!oledReady) {
    return;
  }

  if (millis() - lastOLED < OLED_INTERVAL) {
    return;
  }

  lastOLED = millis();

  display.clearDisplay();

  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);

  display.setCursor(0, 0);

  display.print("C4001: ");

  if (c4001Ready) {
    display.print(c4001Targets);
  } else {
    display.print("ERROR");
  }

  display.setCursor(0, 11);

  display.print("RD03D: ");

  display.print(rdValid ? "OK" : "WAIT");

  display.setCursor(0, 22);

  display.print("RECORD: ");

  display.print(recording ? "ON" : "OFF");

  display.display();
}

// =================================================
// CSV DATA COLLECTION
// =================================================

void collectSample() {

  if (!recording) {
    return;
  }

  float distanceCM = 0;
  float angle = 0;

  if (rdValid) {

    distanceCM = sqrt(
      (float)rdX * rdX +
      (float)rdY * rdY
    ) / 10.0;

    angle = atan2(
      (float)rdX,
      (float)rdY
    ) * 180.0 / PI;
  }

  uint16_t rawX = 0;
  uint16_t rawY = 0;
  uint16_t rawSpeed = 0;

  if (rdValid) {

    rawX =
      frameBuffer[4] |
      ((uint16_t)frameBuffer[5] << 8);

    rawY =
      frameBuffer[6] |
      ((uint16_t)frameBuffer[7] << 8);

    rawSpeed =
      frameBuffer[8] |
      ((uint16_t)frameBuffer[9] << 8);
  }

  String row =
    String(millis()) + "," +
    activity + "," +
    String(rdValid ? 1 : 0) + "," +
    String(rdX) + "," +
    String(rdY) + "," +
    String(rdSpeed) + "," +
    String(rdPixelDistance) + "," +
    String(distanceCM, 2) + "," +
    String(angle, 2) + "," +
    String(rawX) + "," +
    String(rawY) + "," +
    String(rawSpeed) + "," +
    String(c4001Ready ? 1 : 0) + "," +
    String(c4001Targets) + "," +
    String(c4001Range, 2) + "," +
    String(c4001Speed, 2) + "," +
    String(c4001Energy);

  Serial.println("DATA," + row);

  if (sdReady && dataFile) {

    dataFile.println(row);
    dataFile.flush();
  }
}

// =================================================
// PYTHON COMMAND HANDLING
// =================================================

void handleCommands() {

  if (!Serial.available()) {
    return;
  }

  String command = Serial.readStringUntil('\n');

  command.trim();

  if (command == "START") {

    recording = true;

    Serial.println("RECORDING STARTED");
  }

  else if (command == "STOP") {

    recording = false;

    Serial.println("RECORDING STOPPED");
  }

  else if (command.startsWith("ACTIVITY,")) {

    activity = command.substring(9);

    activity.trim();

    Serial.print("ACTIVITY SET: ");
    Serial.println(activity);
  }
}

// =================================================
// SETUP
// =================================================

void setup() {

  Serial.begin(USB_BAUD);

  delay(1500);

  Serial.println();
  Serial.println("==========================");
  Serial.println("RADAR DATASET SYSTEM");
  Serial.println("==========================");

  // Initialize OLED FIRST
  initializeOLED();

  // Initialize C4001
  initializeC4001();

  // Initialize RD03D
  Serial.println("Initializing RD03D...");

  RDSerial.begin(
    RD03D_BAUD,
    SERIAL_8N1,
    RD03D_RX_PIN,
    RD03D_TX_PIN
  );

  delay(500);

  enableMultiTarget();

  Serial.println("RD03D UART initialized");

  // Initialize SD card
  initializeSD();

  Serial.println("==========================");
  Serial.println("SYSTEM STARTED");
  Serial.println("==========================");

  if (oledReady) {

    display.clearDisplay();
    display.setCursor(0, 0);

    display.println("RADAR SYSTEM READY");

    display.print("C4001: ");
    display.println(c4001Ready ? "OK" : "ERROR");

    display.print("SD: ");
    display.println(sdReady ? "OK" : "ERROR");

    display.display();
  }

  Serial.println("Waiting for Python commands...");
}

// =================================================
// LOOP
// =================================================

void loop() {

  handleCommands();

  readRD03D();

  readC4001();

  if (millis() - lastSample >= SAMPLE_INTERVAL) {

    lastSample = millis();

    collectSample();
  }

  updateOLED();
}
