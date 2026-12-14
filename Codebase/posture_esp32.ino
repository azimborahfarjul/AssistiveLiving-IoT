/*
 * Radar posture recognition - two-stage TinyML (TensorFlow Lite Micro) on ESP32-S3
 *
 *  Stage 1  motion model (4 s window): No Person / Entry / Exit / Walking / Sit to Stand / Stand to Sit / Static
 *  Stage 2  static model (8 s window): Sitting vs Standing (speed is 0 for both -> uses echo energy vs distance)
 *  + rules: all-empty window -> No Person;  sit/stand belief updated by transitions (Sit->Stand => Standing ...)
 *
 * Sensors : RD-03D (x,y,speed)  on Serial1 @256000   |  DFRobot C4001 (range/speed/energy) on I2C Wire (SDA6/SCL7)
 * Display : SSD1306 128x64 I2C OLED on Wire1 (SDA8/SCL9) (swap drawScreen() for another display)
 *
 * Libraries: Chirale_TensorFlowLite, DFRobot_C4001, Adafruit SSD1306, Adafruit GFX
 * Files in this folder: posture_esp32.ino, posture_features.h, posture_model_data.h, posture_selftest.h
 * Board: ESP32S3 Dev Module, USB CDC On Boot = Enabled.  Serial Monitor 115200.
 */
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DFRobot_C4001.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "posture_features.h"
#include "posture_model_data.h"
#if __has_include("posture_selftest.h")
  #include "posture_selftest.h"
  #define HAVE_SELFTEST 1
#endif

// ---------------- PINS - CHANGE TO YOUR WIRING ----------------
#define RD03D_RX_PIN  4     // ESP32 RX pin (receives from RD-03D TX). If you get no data, swap 4 and 5.
#define RD03D_TX_PIN  5     // ESP32 TX pin (sends to RD-03D RX)
#define RD03D_BAUD    256000
#define C4001_SDA     6     // C4001 on I2C bus 0 (Wire)
#define C4001_SCL     7
#define OLED_SDA      8     // OLED on I2C bus 1 (Wire1)
#define OLED_SCL      9
#define OLED_ADDR     0x3C
#define C4001_ADDR    DEVICE_ADDR_0   // if "C4001 not found": try DEVICE_ADDR_1 (address switch on the board)
// (SD card pins 10-13 are not used by this sketch)

#define SAMPLE_MS     200   // same rate as the recordings
#define INFER_EVERY   2     // run the models every 2 samples (0.4 s)
#define SMOOTH_N      3
#define MIN_CONF      0.50f
#define DEBUG_RAW     1     // print each raw sample as CSV (same column order as the training CSVs)
#define DEBUG_PROBS   1

// ---------------- globals ----------------
Adafruit_SSD1306 display(128, 64, &Wire1, -1);          // OLED on Wire1 (pins 8/9)
DFRobot_C4001_I2C c4001(&Wire, C4001_ADDR);             // C4001 on Wire (pins 6/7)

struct Rd03 { float x = 0, y = 0, spd = 0; uint32_t lastMs = 0; } rd;

constexpr int kArena = 12 * 1024;
alignas(16) static uint8_t arenaMot[kArena];
alignas(16) static uint8_t arenaSta[kArena];
static tflite::MicroMutableOpResolver<3> resolver;
static tflite::MicroInterpreter* motI = nullptr;
static tflite::MicroInterpreter* staI = nullptr;

static float ring[PF_W_STATIC][PF_NS];        // newest sample = ring[PF_W_STATIC-1]
static int ringCount = 0, sinceInfer = 0;

static int history[SMOOTH_N]; static int histCount = 0;
static int motionShown = -1;                  // voted motion class
static float motionConf = 0;
static float pStand = 0.5f;                   // belief that the person is standing (when static)
static const char* finalLabel = nullptr;
static float lastSpeed = 0, lastDist = 0;

// ================= RD-03D parser (30-byte multi-target frame) =================
static inline float rdSigned(uint16_t v) { int m = v & 0x7FFF; return (v & 0x8000) ? (float)m : -(float)m; }

void pollRd03() {
  static uint8_t buf[30]; static int idx = 0;
  while (Serial1.available()) {
    uint8_t b = Serial1.read();
    if (idx == 0 && b != 0xAA) continue;
    if (idx == 1 && b != 0xFF) { idx = 0; continue; }
    buf[idx++] = b;
    if (idx == 30) {
      idx = 0;
      if (buf[2] == 0x03 && buf[3] == 0x00 && buf[28] == 0x55 && buf[29] == 0xCC) {
        uint16_t rx = buf[4] | (buf[5] << 8), ry = buf[6] | (buf[7] << 8), rs = buf[8] | (buf[9] << 8);
        if (rx == 0 && ry == 0 && rs == 0) { rd.x = rd.y = rd.spd = 0; }
        else { rd.x = rdSigned(rx); rd.y = rdSigned(ry); rd.spd = rdSigned(rs); }
        rd.lastMs = millis();
      }
    }
  }
}

// ================= model helpers =================
// z[] = standardised features -> int8 -> invoke -> probabilities. returns argmax
int runModel(tflite::MicroInterpreter* in, const float* z, int nfeat, float* probs, int ncls) {
  TfLiteTensor* it = in->input(0);
  TfLiteTensor* ot = in->output(0);
  for (int i = 0; i < nfeat; i++) {
    int q = (int)lroundf(z[i] / it->params.scale) + it->params.zero_point;
    it->data.int8[i] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
  }
  if (in->Invoke() != kTfLiteOk) { Serial.println("Invoke failed"); return -1; }
  int best = 0;
  for (int c = 0; c < ncls; c++) {
    probs[c] = ((int)ot->data.int8[c] - ot->params.zero_point) * ot->params.scale;
    if (probs[c] > probs[best]) best = c;
  }
  return best;
}

int classifyMotion(const float w[][PF_NS], float* probs) {
  float f[PF_N_MOTION], z[PF_N_MOTION];
  pf_motion(w, PF_W_MOTION, f);
  for (int i = 0; i < PF_N_MOTION; i++) z[i] = (f[i] - MOTION_MEAN[i]) / MOTION_STD[i];
  return runModel(motI, z, PF_N_MOTION, probs, N_MOTION_CLASSES);
}

// returns P(Standing), or -1 if the window has too few C4001 targets
float classifyStatic(const float w[][PF_NS]) {
  float f; if (!pf_static(w, PF_W_STATIC, &f)) return -1.f;
  float z = (f - STATIC_MEAN[0]) / STATIC_STD[0], p[N_STATIC_CLASSES];
  if (runModel(staI, &z, 1, p, N_STATIC_CLASSES) < 0) return -1.f;
  return p[1];                                   // index 1 = "Standing"
}

// ================= sampling =================
void takeSample() {
  float x = rd.x, y = rd.y, spd = rd.spd;
  if (millis() - rd.lastMs > 600) x = y = spd = 0;               // no RD-03D frame -> no target
  float dist = sqrtf(x * x + y * y) / 10.0f;
  float angle = (y != 0) ? atan2f(x, y) * 180.0f / PI : 0;

  uint8_t tgt = c4001.getTargetNumber();
  float rng = 0, cspd = 0; uint32_t en = 0;
  if (tgt > 0) { rng = c4001.getTargetRange(); cspd = c4001.getTargetSpeed(); en = c4001.getTargetEnergy(); }

#if DEBUG_RAW
  Serial.printf("RAW,%.0f,%.0f,%.0f,%.1f,%.2f,%u,%.2f,%.2f,%lu\n", x, y, spd, dist, angle,
                (unsigned)tgt, rng, cspd, (unsigned long)en);
#endif
  lastSpeed = spd; lastDist = dist;

  memmove(ring[0], ring[1], (PF_W_STATIC - 1) * PF_NS * sizeof(float));
  float* s = ring[PF_W_STATIC - 1];
  s[0] = x; s[1] = y; s[2] = spd; s[3] = dist; s[4] = angle;
  s[5] = tgt > 0 ? 1.f : 0.f; s[6] = rng; s[7] = cspd; s[8] = (float)en;
  if (ringCount < PF_W_STATIC) ringCount++;
  sinceInfer++;
}

// ================= decision logic =================
void infer() {
  const float (*mw)[PF_NS] = (const float (*)[PF_NS]) & ring[PF_W_STATIC - PF_W_MOTION];

  // rule: nothing in view at all -> No Person
  bool allEmpty = true;
  for (int i = 0; i < PF_W_MOTION; i++) if (mw[i][1] != 0 || mw[i][5] != 0) { allEmpty = false; break; }

  float probs[N_MOTION_CLASSES];
  int best = classifyMotion(mw, probs);
  if (best < 0) return;
  if (allEmpty) { best = 0; probs[0] = 1.0f; }                   // class 0 = "No Person"
  const char* lbl = MOTION_LABELS[best];

#if DEBUG_PROBS
  Serial.print("motion:");
  for (int c = 0; c < N_MOTION_CLASSES; c++) Serial.printf(" %s=%.2f", MOTION_LABELS[c], probs[c]);
  Serial.println();
#endif

  // smoothing (majority vote of recent confident predictions)
  if (probs[best] >= MIN_CONF) {
    if (histCount < SMOOTH_N) history[histCount++] = best;
    else { memmove(history, history + 1, (SMOOTH_N - 1) * sizeof(int)); history[SMOOTH_N - 1] = best; }
  }
  int votes[N_MOTION_CLASSES] = {0}, win = best, wv = -1;
  for (int i = 0; i < histCount; i++) votes[history[i]]++;
  for (int c = 0; c < N_MOTION_CLASSES; c++) if (votes[c] > wv) { wv = votes[c]; win = c; }
  if (histCount > 0) { motionShown = win; motionConf = probs[best]; }

  // posture belief: events set it, the static model refines it while the person is still
  if      (!strcmp(lbl, "Sit to Stand")) pStand = 0.85f;
  else if (!strcmp(lbl, "Stand to Sit")) pStand = 0.15f;
  else if (!strcmp(lbl, "Walking") || !strcmp(lbl, "Entry") || !strcmp(lbl, "Exit")) pStand = 0.85f;
  else if (!strcmp(lbl, "No Person")) pStand = 0.5f;
  else if (!strcmp(lbl, "Static") && ringCount >= PF_W_STATIC) {
    float p = classifyStatic(ring);
    if (p >= 0) pStand += 0.06f * (p - pStand);                  // ~7 s time constant
#if DEBUG_PROBS
    Serial.printf("static: P(standing)=%.2f  belief=%.2f\n", p, pStand);
#endif
  }

  if (motionShown >= 0) {
    const char* m = MOTION_LABELS[motionShown];
    if (!strcmp(m, "Static")) {
      static bool standing = false;                              // hysteresis 0.4 / 0.6
      if (pStand > 0.6f) standing = true; else if (pStand < 0.4f) standing = false;
      finalLabel = standing ? "Standing" : "Sitting";
    } else finalLabel = m;
  }
  Serial.printf("==> %s   (motion=%s %.0f%%)\n", finalLabel ? finalLabel : "-", lbl, probs[best] * 100);
}

// ================= self-test (dataset windows, no sensors) =================
void runSelfTest() {
#ifdef HAVE_SELFTEST
  Serial.println("\n=== SELF-TEST (dataset windows, no sensors) ===");
  int ok = 0, total = 0; float probs[N_MOTION_CLASSES];
  for (int k = 0; k < ST_MOTION_N; k++) {
    int b = classifyMotion(ST_MOTION_RAW[k], probs); total++;
    bool good = b >= 0 && !strcmp(MOTION_LABELS[b], ST_MOTION_LABEL[k]); ok += good;
    Serial.printf("  motion true=%-13s pred=%-13s %.2f %s\n", ST_MOTION_LABEL[k], b >= 0 ? MOTION_LABELS[b] : "?",
                  b >= 0 ? probs[b] : 0.f, good ? "OK" : "MISMATCH");
  }
  for (int k = 0; k < ST_STATIC_N; k++) {
    float p = classifyStatic(ST_STATIC_RAW[k]); total++;
    const char* pr = p < 0 ? "?" : (p >= 0.5f ? "Standing" : "Sitting");
    bool good = !strcmp(pr, ST_STATIC_LABEL[k]); ok += good;
    Serial.printf("  static true=%-9s pred=%-9s P(stand)=%.2f %s\n", ST_STATIC_LABEL[k], pr, p, good ? "OK" : "MISMATCH");
  }
  Serial.printf("SELF-TEST: %d/%d  -> %s\n\n", ok, total,
                ok >= total - 1 ? "models + features OK (if live is wrong, check sensor values)"
                                : "MODEL/HEADER PROBLEM - regenerate all .h files with the Colab script");
#endif
}

// ================= display =================
void drawFigure(const char* lbl, int ox, int oy) {
  int cx = ox + 14;
  bool sit = !strcmp(lbl, "Sitting"), sts = !strcmp(lbl, "Sit to Stand"), tsit = !strcmp(lbl, "Stand to Sit");
  bool walk = !strcmp(lbl, "Walking"), in_ = !strcmp(lbl, "Entry"), out_ = !strcmp(lbl, "Exit"), none = !strcmp(lbl, "No Person");
  if (none) {
    display.drawRect(ox + 2, oy + 6, 26, 36, SSD1306_WHITE);
    display.setCursor(ox + 11, oy + 18); display.setTextSize(2); display.print("?");
    return;
  }
  if (sit || sts || tsit) {
    display.drawCircle(cx, oy + 8, 4, SSD1306_WHITE);
    display.drawLine(cx, oy + 12, cx, oy + 28, SSD1306_WHITE);
    display.drawLine(cx, oy + 28, cx + 12, oy + 28, SSD1306_WHITE);
    display.drawLine(cx + 12, oy + 28, cx + 12, oy + 42, SSD1306_WHITE);
    display.drawLine(cx, oy + 18, cx + 8, oy + 24, SSD1306_WHITE);
    display.drawLine(cx - 6, oy + 28, cx - 6, oy + 42, SSD1306_WHITE);
    display.drawLine(cx - 6, oy + 28, cx + 2, oy + 28, SSD1306_WHITE);
    if (sts)  { display.drawLine(ox + 30, oy + 30, ox + 30, oy + 12, SSD1306_WHITE);
                display.drawLine(ox + 30, oy + 12, ox + 27, oy + 16, SSD1306_WHITE);
                display.drawLine(ox + 30, oy + 12, ox + 33, oy + 16, SSD1306_WHITE); }
    if (tsit) { display.drawLine(ox + 30, oy + 12, ox + 30, oy + 30, SSD1306_WHITE);
                display.drawLine(ox + 30, oy + 30, ox + 27, oy + 26, SSD1306_WHITE);
                display.drawLine(ox + 30, oy + 30, ox + 33, oy + 26, SSD1306_WHITE); }
    return;
  }
  display.drawCircle(cx, oy + 6, 4, SSD1306_WHITE);
  display.drawLine(cx, oy + 10, cx, oy + 28, SSD1306_WHITE);
  display.drawLine(cx - 7, oy + 16, cx + 7, oy + 16, SSD1306_WHITE);
  int lx = walk ? 8 : 4;
  display.drawLine(cx, oy + 28, cx - lx, oy + 44, SSD1306_WHITE);
  display.drawLine(cx, oy + 28, cx + lx, oy + 44, SSD1306_WHITE);
  if (in_ || out_) {
    int ay = oy + 24, x1 = in_ ? ox + 24 : ox + 38, x2 = in_ ? ox + 38 : ox + 24, d = in_ ? -3 : 3;
    display.drawLine(x1, ay, x2, ay, SSD1306_WHITE);
    display.drawLine(x2, ay, x2 + d, ay - 3, SSD1306_WHITE);
    display.drawLine(x2, ay, x2 + d, ay + 3, SSD1306_WHITE);
  }
}

void drawScreen() {
  display.clearDisplay(); display.setTextColor(SSD1306_WHITE);
  if (!finalLabel) {
    display.setTextSize(1); display.setCursor(0, 0);
    display.printf("Collecting data %d/%d", ringCount, PF_W_MOTION);
    display.display(); return;
  }
  drawFigure(finalLabel, 0, 8);
  display.setTextSize(1); display.setCursor(44, 0); display.print("POSTURE");
  int len = strlen(finalLabel);
  display.setTextSize(len * 12 <= 84 ? 2 : 1);
  display.setCursor(44, 12); display.print(finalLabel);
  display.setTextSize(1);
  display.setCursor(44, 32); display.printf("v%+.0f d%.0fcm", lastSpeed, lastDist);
  display.setCursor(44, 42); display.printf("conf %d%%", (int)(motionConf * 100));
  display.drawRect(44, 54, 80, 8, SSD1306_WHITE);
  display.fillRect(44, 54, (int)(80 * constrain(motionConf, 0.f, 1.f)), 8, SSD1306_WHITE);
  display.display();
}

// ================= setup / loop =================
static tflite::MicroInterpreter* makeInterp(const unsigned char* data, uint8_t* arena, const char* name) {
  const tflite::Model* m = tflite::GetModel(data);
  if (m->version() != TFLITE_SCHEMA_VERSION) { Serial.printf("%s: schema mismatch\n", name); while (1) delay(1000); }
  auto* i = new tflite::MicroInterpreter(m, resolver, arena, kArena);
  if (i->AllocateTensors() != kTfLiteOk) { Serial.printf("%s: AllocateTensors failed\n", name); while (1) delay(1000); }
  Serial.printf("%s ready: in=%d bytes (type %d), out=%d bytes, arena used %u\n", name,
                (int)i->input(0)->bytes, i->input(0)->type, (int)i->output(0)->bytes, (unsigned)i->arena_used_bytes());
  if (i->input(0)->type != kTfLiteInt8 || i->output(0)->type != kTfLiteInt8) {
    Serial.printf("!! %s is not an int8 model. Regenerate it with the Colab script.\n", name); while (1) delay(1000);
  }
  return i;
}

// prints every I2C device found on a bus (helps to check wiring / address)
void i2cScan(TwoWire& bus, const char* name) {
  Serial.printf("I2C scan %s:", name);
  int n = 0;
  for (uint8_t a = 1; a < 127; a++) {
    bus.beginTransmission(a);
    if (bus.endTransmission() == 0) { Serial.printf(" 0x%02X", a); n++; }
  }
  Serial.println(n ? "" : " nothing found (check SDA/SCL wiring, power, pull-ups)");
}

void setup() {
  Serial.begin(115200); delay(1000);

  // ---- OLED on its own I2C bus (Wire1, pins 8/9) ----
  Wire1.begin(OLED_SDA, OLED_SCL);
  Wire1.setClock(400000);
  i2cScan(Wire1, "OLED bus (SDA8/SCL9)");
  // 4th argument false = do NOT let the library call Wire1.begin() again (that resets the pins on ESP32)
  bool oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR, true, false);
  if (!oledOk) oledOk = display.begin(SSD1306_SWITCHCAPVCC, 0x3D, true, false);
  Serial.println(oledOk ? "OLED init OK" : "OLED init FAILED - check the scan line above for the real address");
  display.clearDisplay(); display.setTextColor(SSD1306_WHITE); display.setTextSize(1);
  display.setCursor(0, 0); display.println("Posture TinyML"); display.println("starting..."); display.display();

  Serial1.setRxBufferSize(2048);
  Serial1.begin(RD03D_BAUD, SERIAL_8N1, RD03D_RX_PIN, RD03D_TX_PIN);
  const uint8_t multiTarget[] = {0xFD,0xFC,0xFB,0xFA,0x02,0x00,0x90,0x00,0x04,0x03,0x02,0x01};
  Serial1.write(multiTarget, sizeof(multiTarget));

  Wire.setPins(C4001_SDA, C4001_SCL);        // the C4001 library calls Wire.begin() itself -> set the pins first
  Wire.begin(C4001_SDA, C4001_SCL);
  i2cScan(Wire, "C4001 bus (SDA6/SCL7)");
  display.clearDisplay(); display.setCursor(0, 0); display.println("Waiting for C4001..."); display.display();
  while (!c4001.begin()) { Serial.println("C4001 not found, retrying..."); delay(1000); }
  c4001.setSensorMode(eSpeedMode);

  resolver.AddFullyConnected(); resolver.AddSoftmax(); resolver.AddReshape();
  motI = makeInterp(motion_model_tflite, arenaMot, "motion model");
  staI = makeInterp(static_model_tflite, arenaSta, "static model");
  runSelfTest();
}

void loop() {
  pollRd03();
  static uint32_t next = 0;
  if (millis() >= next) {
    next += SAMPLE_MS; if (next < millis()) next = millis() + SAMPLE_MS;
    takeSample();
    if (ringCount >= PF_W_MOTION && sinceInfer >= INFER_EVERY) { sinceInfer = 0; infer(); }
    drawScreen();
  }
}