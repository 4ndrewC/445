/*
 * Genre equalizer: the project's 10-band EQ (ml/aieq/eq.py): peaking biquads at 31 Hz .. 16 kHz, Q 1.41 (about one octave),
 * gains = the genre presets (eq_presets_db, ml/aieq/eq.py) blended by the classifier's probabilities, clipped to +-6 dB, and a
 * pre-gain of -(highest point of the response) so boosts cannot clip, all as in eq.py.
 * Works in place on 16-bit stereo. Gains move toward their targets by at most 0.25 dB per 512-sample block (about 21 dB/s),
 * so new results every 3 s and switching on/off change the sound smoothly; when it is off and back at 0 dB, it is bypassed.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

class GenreEq {
 public:
  static constexpr int NB = 10;
  static constexpr float FS = 44100.0f, Q = 1.41f, STEP_DB = 0.25f;
  static constexpr float BAND_HZ[NB] = {31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000};

  // Highest point of the response of these gains, in dB (>= 0 if any band boosts); evaluated on 96 log-spaced frequencies.
  static float maxResponseDb(const float g[NB]) {
    float best = -100;
    for (int i = 0; i < 96; ++i) {
      float f = 20.0f * powf(1000.0f, i / 95.0f), w = 2 * float(M_PI) * f / FS, db = 0;
      for (int b = 0; b < NB; ++b) {
        if (fabsf(g[b]) < 1e-3f) continue;
        Coef c = design(BAND_HZ[b], g[b]);
        db += magDb(c, w);
      }
      best = db > best ? db : best;
    }
    return best;
  }

  // target: band gains and pre-gain (dB) to move toward; on = false moves everything to 0 dB and then bypasses.
  void process(int16_t *lr, size_t frames, const float target[NB], float targetPre, bool on) {
    bool moving = false;
    for (int b = 0; b <= NB; ++b) {
      float want = on ? (b < NB ? target[b] : targetPre) : 0.0f, &cur = b < NB ? g_[b] : pre_;
      float d = want - cur;
      if (fabsf(d) > 1e-4f) { cur += d > STEP_DB ? STEP_DB : d < -STEP_DB ? -STEP_DB : d; moving = true; }
    }
    if (moving || !designed_) {
      for (int b = 0; b < NB; ++b) c_[b] = design(BAND_HZ[b], g_[b]);
      designed_ = true;
    }
    bool flat = !moving && fabsf(pre_) < 1e-4f;
    for (int b = 0; b < NB && flat; ++b) flat = fabsf(g_[b]) < 1e-4f;
    if (flat) { if (active_) { memset(z_, 0, sizeof z_); active_ = false; } return; }
    active_ = true;
    int idx[NB], n = 0;                                   // bands that are not 0 dB
    for (int b = 0; b < NB; ++b) if (fabsf(g_[b]) >= 1e-4f) idx[n++] = b;
    const float pre = powf(10.0f, pre_ / 20.0f) / 32768.0f;
    for (size_t i = 0; i < frames; ++i) {
      for (int ch = 0; ch < 2; ++ch) {
        float x = lr[2 * i + ch] * pre;
        for (int k = 0; k < n; ++k) {                      // transposed direct form II
          const Coef &c = c_[idx[k]];
          float *z = z_[idx[k]][ch];
          float y = c.b0 * x + z[0];
          z[0] = c.b1 * x - c.a1 * y + z[1];
          z[1] = c.b2 * x - c.a2 * y;
          x = y;
        }
        lr[2 * i + ch] = toPcm(x);
      }
    }
  }
  bool active() const { return active_; }
  float gain(int b) const { return g_[b]; }
  float preDb() const { return pre_; }
  uint32_t clipped() const { return clipped_; }

 private:
  struct Coef { float b0, b1, b2, a1, a2; };
  static Coef design(float f0, float gdb) {              // RBJ peaking filter, as eq.py peaking_sos
    float A = powf(10.0f, gdb / 40.0f), w0 = 2 * float(M_PI) * f0 / FS, alpha = sinf(w0) / (2 * Q), cw = cosf(w0);
    float a0 = 1 + alpha / A;
    return {(1 + alpha * A) / a0, -2 * cw / a0, (1 - alpha * A) / a0, -2 * cw / a0, (1 - alpha / A) / a0};
  }
  static float magDb(const Coef &c, float w) {
    float cr = cosf(w), ci = -sinf(w), c2r = cosf(2 * w), c2i = -sinf(2 * w);     // e^-jw, e^-2jw
    float nr = c.b0 + c.b1 * cr + c.b2 * c2r, ni = c.b1 * ci + c.b2 * c2i;
    float dr = 1 + c.a1 * cr + c.a2 * c2r, di = c.a1 * ci + c.a2 * c2i;
    return 10.0f * log10f((nr * nr + ni * ni) / (dr * dr + di * di));
  }
  int16_t toPcm(float y) {                               // soft limit above 0.9 of full scale (rare: the pre-gain prevents it)
    float a = fabsf(y);
    if (a > 0.9f) { ++clipped_; a = 0.9f + 0.1f * tanhf((a - 0.9f) * 10.0f); y = y < 0 ? -a : a; }
    return int16_t(lrintf(y * 32767.0f));
  }

  Coef c_[NB];
  float z_[NB][2][2] = {};
  float g_[NB] = {}, pre_ = 0;
  bool designed_ = false, active_ = false;
  uint32_t clipped_ = 0;
};
