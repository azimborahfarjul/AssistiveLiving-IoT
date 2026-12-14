// posture_features.h  -  feature extraction shared by training (Python mirror) and the ESP32 sketch.
// Pure C++ (no Arduino dependencies) so it can be unit-tested on a PC.
// One radar sample = 9 floats:
//   [0]=rd_x_mm [1]=rd_y_mm [2]=rd_speed_cms [3]=rd_distance_cm [4]=rd_angle_deg
//   [5]=c4001_targets [6]=c4001_range_m [7]=c4001_speed_mps [8]=c4001_energy
#pragma once
#include <math.h>
#include <string.h>

#define PF_W_MOTION 20      // 20 samples = 4 s  -> motion model window
#define PF_W_STATIC 40      // 40 samples = 8 s  -> sitting/standing model window
#define PF_N_MOTION 17      // number of motion features
#define PF_NS 9

static inline float pf_clip(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// least-squares slope of v[i] against t[i], i<k
static inline float pf_slope(const float* v, const float* t, int k) {
  if (k < 3) return 0.f;
  double mt = 0, mv = 0;
  for (int i = 0; i < k; i++) { mt += t[i]; mv += v[i]; }
  mt /= k; mv /= k;
  double num = 0, den = 0;
  for (int i = 0; i < k; i++) { num += (t[i] - mt) * (v[i] - mv); den += (t[i] - mt) * (t[i] - mt); }
  return (float)(num / (den + 1e-9));
}

// ---- motion features (position independent): trends of distance / speed, empty fractions ----
static void pf_motion(const float s[][PF_NS], int n, float* o) {
  float yp[PF_W_MOTION], xp[PF_W_MOTION], sp[PF_W_MOTION], dp[PF_W_MOTION], tp[PF_W_MOTION];
  float rg[PF_W_MOTION], tr[PF_W_MOTION];
  int k = 0, kt = 0, h = n / 2;
  int empty = 0, empty1 = 0, empty2 = 0, tgt = 0, spzero = 0;
  float spmin = 1e9f, spmax = -1e9f, csum = 0, cabs = 0;
  for (int i = 0; i < n; i++) {
    bool pres = s[i][1] != 0.f;
    if (pres) { xp[k] = s[i][0]; yp[k] = s[i][1]; sp[k] = s[i][2]; dp[k] = s[i][3]; tp[k] = (float)i; k++; }
    else { empty++; if (i < h) empty1++; else empty2++; }
    if (s[i][5] > 0) { tgt++; rg[kt] = pf_clip(s[i][6], 0.f, 12.f); tr[kt] = (float)i; kt++; }
    if (s[i][2] == 0.f) spzero++;
    if (s[i][2] < spmin) spmin = s[i][2];
    if (s[i][2] > spmax) spmax = s[i][2];
    float c = pf_clip(s[i][7], -4.f, 4.f); csum += c; cabs += fabsf(c);
  }
  float msp = 0, masp = 0, ystd = 0, xstd = 0;
  if (k > 0) {
    for (int i = 0; i < k; i++) { msp += sp[i]; masp += fabsf(sp[i]); }
    msp /= k; masp /= k;
    double my = 0, mx = 0;
    for (int i = 0; i < k; i++) { my += yp[i]; mx += xp[i]; }
    my /= k; mx /= k;
    double vy = 0, vx = 0;
    for (int i = 0; i < k; i++) { vy += (yp[i] - my) * (yp[i] - my); vx += (xp[i] - mx) * (xp[i] - mx); }
    ystd = (float)sqrt(vy / k); xstd = (float)sqrt(vx / k);
  }
  o[0]  = (float)empty / n;
  o[1]  = (float)empty1 / h;
  o[2]  = (float)empty2 / (n - h);
  o[3]  = (float)tgt / n;
  o[4]  = (k >= 3) ? pf_slope(dp, tp, k) / 10.f : 0.f;            // distance trend (cm/sample): Entry<0, Exit>0
  o[5]  = (k >= 2) ? (dp[k - 1] - dp[0]) / 100.f : 0.f;           // net distance change
  o[6]  = msp / 10.f;                                              // mean speed: Entry<0, Exit>0
  o[7]  = masp / 10.f;                                             // mean |speed|: ~0 for Sitting/Standing
  o[8]  = (float)spzero / n;
  o[9]  = spmin / 10.f;
  o[10] = spmax / 10.f;
  o[11] = ystd / 100.f;
  o[12] = xstd / 100.f;
  o[13] = (k >= 2) ? (yp[k - 1] - yp[0]) / 1000.f : 0.f;
  o[14] = csum / n;
  o[15] = cabs / n;
  o[16] = (kt >= 3) ? pf_slope(rg, tr, kt) : 0.f;
}

// ---- static feature: radar echo energy corrected for distance (standing reflects more than sitting) ----
// returns false if fewer than 3 samples have a C4001 target
static bool pf_static(const float s[][PF_NS], int n, float* out) {
  float rg[PF_W_STATIC]; double le = 0; int m = 0;
  for (int i = 0; i < n; i++) {
    if (s[i][5] > 0) {
      rg[m++] = pf_clip(s[i][6], 0.f, 12.f);
      le += log1p((double)pf_clip(s[i][8], 0.f, 65535.f));
    }
  }
  if (m < 3) return false;
  le /= m;
  // median of range
  for (int i = 1; i < m; i++) { float v = rg[i]; int j = i - 1; while (j >= 0 && rg[j] > v) { rg[j + 1] = rg[j]; j--; } rg[j + 1] = v; }
  float med = (m & 1) ? rg[m / 2] : 0.5f * (rg[m / 2 - 1] + rg[m / 2]);
  if (med < 0.3f) med = 0.3f;
  *out = (float)(le + 2.0 * log((double)med));
  return true;
}
