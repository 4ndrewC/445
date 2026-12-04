/*
 * "Extreme" reverb for equalization tests, after Jezar's public-domain Freeverb (Schroeder-Moorer: 8 parallel low-pass comb
 * filters feeding all-pass diffusers, Freeverb's delay lengths at 44.1 kHz).
 * To fit beside the genre classifier, one comb bank is shared by both channels (Freeverb runs two); each channel has its own
 * 4 all-pass filters (right 23 samples longer), which keeps the two outputs different (stereo width).
 * Set for a huge, bright, long room: comb feedback 0.966, little damping, wet 0.7 + dry 0.5 (wet louder than dry).
 * PC test (tests/reverb_test.cpp, signal at the song's level): RT60 5.6 s, +2.0 dB RMS, left/right correlation 0.59.
 * Works in place on 16-bit stereo, before AI Punch, so AI Punch's limiter still guards the output.
 * Switching on or off fades the wet/dry mix (time constant 25 ms, fully off after about 0.25 s); the delay lines are cleared
 * when it is switched on. Memory: 14,236 float delay-line samples (56.9 KB), allocated once by begin(), one block per delay
 * line (the largest is 6.5 KB), so it does not need 57 KB of contiguous free memory.
 * (Tried first: 16-bit delay lines for both channels. Rounding to nearest kept the tail alive (RT60 23 s); stochastic
 * rounding fixed that, but took 8.4 ms of each 11.6 ms audio block on the board and caused underruns.)
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

class Reverb {
 public:
  static constexpr int NC = 8, NA = 4, SPREAD = 23;
  static constexpr float FEEDBACK = 0.966f;     // Freeverb room size 0.95: 0.95 * 0.28 + 0.7
  static constexpr float DAMP = 0.08f;          // Freeverb damping 0.2 * 0.4 (little high-frequency loss)
  static constexpr float IN_GAIN = 0.015f;      // Freeverb's fixed input gain (input = (L + R) * gain)
#ifndef REVERB_WET
#define REVERB_WET 0.7f
#endif
  static constexpr float WET = REVERB_WET, DRY = 0.5f;   // output = DRY * input + WET * reverb (set from tests/reverb_test.cpp)

  bool begin() {
    size_t n = 0;
    for (int i = 0; i < NC; ++i) {
      float *p = static_cast<float *>(calloc(size_t(kComb[i]), sizeof(float)));
      if (!p) return false;
      comb_[i] = {p, kComb[i], 0, 0}; n += size_t(kComb[i]);
    }
    for (int ch = 0; ch < 2; ++ch)
      for (int i = 0; i < NA; ++i) {
        int len = kAllpass[i] + ch * SPREAD;
        float *p = static_cast<float *>(calloc(size_t(len), sizeof(float)));
        if (!p) return false;
        ap_[ch][i] = {p, len, 0}; n += size_t(len);
      }
    floats_ = n;
    ready_ = true;
    return true;
  }
  size_t bytes() const { return floats_ * sizeof(float); }

  // In place on interleaved 16-bit stereo. on = wanted state; the mix fades toward it.
  void process(int16_t *lr, size_t frames, bool on) {
    if (!ready_) return;
    if (on && !active_) { clear(); active_ = true; }
    if (!on && active_ && mix_ < 1e-4f) { active_ = false; mix_ = 0; }
    if (!active_) return;
    const float target = on ? 1.0f : 0.0f;
    for (size_t i = 0; i < frames; ++i) {
      mix_ += (target - mix_) * 0.0009f;                  // time constant 25 ms
      float l = lr[2 * i] * (1.0f / 32768.0f), r = lr[2 * i + 1] * (1.0f / 32768.0f);
      float in = (l + r) * IN_GAIN, s = 0;
      for (int k = 0; k < NC; ++k) s += comb(comb_[k], in);
      float ol = s, orr = s;
      for (int k = 0; k < NA; ++k) { ol = allpass(ap_[0][k], ol); orr = allpass(ap_[1][k], orr); }
      float d = 1 - mix_ * (1 - DRY), w = mix_ * WET;
      lr[2 * i] = toPcm(l * d + w * ol);
      lr[2 * i + 1] = toPcm(r * d + w * orr);
    }
  }
  bool active() const { return active_; }
  uint32_t clipped() const { return clipped_; }

 private:
  struct Comb { float *buf; int len, idx; float store; };
  struct Allpass { float *buf; int len, idx; };
  static constexpr int kComb[NC] = {1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617};
  static constexpr int kAllpass[NA] = {556, 441, 341, 225};

  static inline float flush(float x) { return fabsf(x) < 1e-15f ? 0.0f : x; }   // no denormals in the long tail
  static inline float comb(Comb &c, float in) {
    float y = c.buf[c.idx];
    c.store = flush(y * (1 - DAMP) + c.store * DAMP);
    c.buf[c.idx] = in + c.store * FEEDBACK;
    if (++c.idx >= c.len) c.idx = 0;
    return y;
  }
  static inline float allpass(Allpass &a, float in) {
    float b = a.buf[a.idx];
    a.buf[a.idx] = flush(in + b * 0.5f);
    if (++a.idx >= a.len) a.idx = 0;
    return b - in;
  }
  int16_t toPcm(float y) {                               // soft limit above 0.9 of full scale instead of hard clipping
    float a = fabsf(y);
    if (a > 0.9f) { ++clipped_; a = 0.9f + 0.1f * tanhf((a - 0.9f) * 10.0f); y = y < 0 ? -a : a; }
    return int16_t(lrintf(y * 32767.0f));
  }
  void clear() {
    for (auto &c : comb_) { memset(c.buf, 0, size_t(c.len) * sizeof(float)); c.idx = 0; c.store = 0; }
    for (auto &ch : ap_) for (auto &a : ch) { memset(a.buf, 0, size_t(a.len) * sizeof(float)); a.idx = 0; }
  }

  bool ready_ = false;
  size_t floats_ = 0;
  Comb comb_[NC];
  Allpass ap_[2][NA];
  float mix_ = 0;
  bool active_ = false;
  uint32_t clipped_ = 0;
};
