/* AIPunch, copied unchanged from ../../../prevcode.cpp (between the AIPUNCH_CORE markers). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
// AIPUNCH_CORE_BEGIN
// Local online learning controls ordinary audio DSP; no neural network/cloud.
class AIPunch {
 public:
  static constexpr size_t N = 512;
  static int32_t decode(const uint8_t *p) {
    uint16_t u = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    return u < 32768 ? int32_t(u) : int32_t(u) - 65536;
  }
  void relearn() {
    quiet_ = -36; loud_ = -12; bassFraction_ = 0.20f;
    observed_ = quietCount_ = loudCount_ = 0;
  }
  void reset() {
    relearn();
    for (size_t i = 0; i < N * 2; ++i) pending_[i] = 0;
    low_[0] = low_[1] = highLP_[0] = highLP_[1] = 0;
    volume_ = mix_ = 0;
    levelGain_ = 1; bassGain_ = 1.995262f;
    pendingSafe_ = boundary_ = 1;
    bassDb_ = 6; levelDb_ = limitDb_ = 0;
  }
  // Always call with one 512-frame output block. bytes may be 0..2048.
  // A one-block lookahead permits continuous, bounded peak limiting.
  void process(const uint8_t *pcm, size_t bytes, int32_t *out,
               float volumeTarget, bool enabled) {
    size_t frames = bytes / 4;
    if (frames > N) frames = N;
    float sum[2] = {0, 0};
    for (size_t i = 0; i < frames; ++i) {
      for (size_t ch = 0; ch < 2; ++ch) {
        float x = decode(pcm + 4*i + 2*ch) / 32768.0f;
        sum[ch] += x*x;
      }
    }
    float p = frames ? fmaxf(sum[0], sum[1]) / frames : 0;
    float db = 10.0f * log10f(fmaxf(p, 1e-10f));
    if (frames && db > -60) {
      if (observed_ < 132300) observed_ += frames;
      float a = 1-expf(-float(frames)/(44100.0f*3.0f));
      if (fabsf(db-quiet_) < fabsf(db-loud_)) {
        quiet_ += a*(db-quiet_);
        if (quietCount_ < 1000000) ++quietCount_;
      } else {
        loud_ += a*(db-loud_);
        if (loudCount_ < 1000000) ++loudCount_;
      }
    }
    // Bass balance learner: less bass boost for already bass-heavy audio.
    bassDb_ = clamp(9.0f - 8.0f*bassFraction_, 4.0f, 9.0f);
    float bassTarget = powf(10.0f, bassDb_/20.0f);
    // Learned midpoint sets a 3:1 compressor with 4 dB makeup gain.
    // Quiet passages get up to 6 dB lift; loud passages up to 6 dB cut.
    float threshold = clamp((quiet_+loud_)*0.5f, -30.0f, -12.0f);
    float wantedDb = clamp(4.0f-fmaxf(0.0f,db-threshold)*(2.0f/3.0f),-6.0f,6.0f);
    // Extra lift below the learned midpoint, capped at 6 dB total.
    if (db < threshold) wantedDb = fminf(6.0f,4.0f+(threshold-db)*0.25f);
    // Do not apply makeup gain to silence or extremely quiet noise.
    if (db < -55) wantedDb = 0;
    float levelTarget = powf(10.0f,wantedDb/20.0f);
    float bassPower[2] = {0, 0};
    float peak = 0;
    volumeTarget = clamp(volumeTarget,0,1);
    for (size_t i = 0; i < N; ++i) {
      volume_ += (volumeTarget-volume_)*0.005f;
      if (volumeTarget == 0 && volume_ < 0.00001f) volume_ = 0;
      mix_ += ((enabled ? 1.0f:0.0f)-mix_)*0.0007556f;
      if (fabsf(mix_-(enabled?1.0f:0.0f)) < 0.00001f) mix_ = enabled?1.0f:0.0f;
      bassGain_ += (bassTarget-bassGain_)*0.0007556f;
      levelGain_ += (levelTarget-levelGain_)*(levelTarget<levelGain_?0.002265f:0.0002267f);
      for (size_t ch = 0; ch < 2; ++ch) {
        float x = i < frames ? decode(pcm+4*i+2*ch)/32768.0f : 0;
        // 180 Hz bass shelf and gentle +2 dB high-frequency shelf.
        low_[ch] += 0.02532f*(x-low_[ch]);
        highLP_[ch] += 0.3478f*(x-highLP_[ch]);
        if (i < frames) bassPower[ch] += low_[ch]*low_[ch];
        float wet = (x+(bassGain_-1)*low_[ch]+0.258925f*(x-highLP_[ch]))*levelGain_;
        float mixed = x + mix_*(wet-x);
        peak = fmaxf(peak,fabsf(mixed));
        current_[2*i+ch] = mixed*volume_;
      }
    }
    if (frames && db > -60) {
      size_t ch = sum[1] > sum[0] ? 1 : 0;
      float ratio = clamp(bassPower[ch]/fmaxf(sum[ch],1e-12f),0,1);
      bassFraction_ += (1-expf(-float(frames)/(44100.0f*1.5f)))*(ratio-bassFraction_);
    }
    // Both modes retain this limiter. Bypass otherwise uses original PCM.
    // Endpoints never exceed the pending block's safe gain. Linear ramps
    // meet at the same boundary, so there are no limiter gain steps.
    float safe = peak > 0.96f ? 0.96f/peak : 1;
    float end = fminf(pendingSafe_,safe);
    for (size_t i = 0; i < N; ++i) {
      float g = boundary_+(end-boundary_)*(float(i)/float(N-1));
      for (size_t ch = 0; ch < 2; ++ch) {
        float y = clamp(pending_[2*i+ch]*g,-0.96f,0.96f);
        out[2*i+ch] = int32_t(double(y)*2147483647.0);
        pending_[2*i+ch] = current_[2*i+ch];
      }
    }
    boundary_ = end;
    pendingSafe_ = safe;
    levelDb_ = 20*log10f(levelGain_);
    limitDb_ = -20*log10f(fmaxf(end,1e-9f));
  }
  bool ready() const { return observed_ >= 88200 && quietCount_ >= 16 && loudCount_ >= 16; }
  float bassDb() const { return bassDb_; }
  float levelDb() const { return levelDb_; }
  float limitDb() const { return limitDb_; }
  float quietDb() const { return quiet_; }
  float loudDb() const { return loud_; }
  bool fading() const { return volume_ > 0.00001f; }
 private:
  static float clamp(float x,float lo,float hi) { return fmaxf(lo,fminf(hi,x)); }
  float quiet_=-36,loud_=-12,bassFraction_=0.20f;
  uint32_t observed_=0,quietCount_=0,loudCount_=0;
  float low_[2]={0,0},highLP_[2]={0,0};
  float volume_=0,mix_=0,levelGain_=1,bassGain_=1.995262f;
  float pendingSafe_=1,boundary_=1,bassDb_=6,levelDb_=0,limitDb_=0;
  float pending_[N*2]={0},current_[N*2]={0};
};
// AIPUNCH_CORE_END
