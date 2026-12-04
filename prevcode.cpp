/*
  FeatherPlayer v3 - AI Punch -- single-track USB-powered breadboard player
  Board: Adafruit Feather ESP32-S3 No PSRAM (#5885), ESP32 core 3.3.12.
  Libraries: Adafruit SSD1306, Adafruit GFX, Adafruit seesaw (and dependencies).

  SD #254: 5V <- Feather USB, GND <- GND, CLK <- SCK (36),
           DI <- MOSI (35), DO <- MISO (37), CS <- 5.
  PCM5122: VIN <- 3V, GND <- GND, DIN <- 11, WSEL <- 10, BCK <- 9.
           Default hardware mode. MCK and configuration pins left open.
  OLED and encoder: Feather STEMMA QT -> OLED -> encoder.
  Encoder: A0 soldered closed, A1/A2 open; address 0x37.
  DAC L/GND/R -> amplifier IN L/GND/R. Amplifier + <- USB, - <- GND.
  Headphones connect to amplifier, NOT the DAC. Battery stays disconnected.

  File: /TRACK001.WAV, RIFF PCM, stereo, 16-bit, 44100 Hz.
  Starts PAUSED at 10% digital volume. Encoder press: play/pause;
  clockwise turn: increase digital volume. Press after END to replay.
  Serial Monitor 115200: p = play/pause; + / - = digital volume.
  Keep the physical amplifier knob at minimum before first playback.

  AI Punch: local online k-means learns quiet/loud levels to control dynamics.
  A running bass-energy model adjusts the bass shelf from +4 to +9 dB.
  Gentle +2 dB high shelf; up to +6 dB lift / -6 dB cut from compression.
  Effect starts immediately using initial settings and adapts during playback.
  This is ML-controlled DSP, not a neural network or source separation.
  Hold encoder 0.8 s (or serial a): AI / bypass. Tap: play/pause.
  Serial r: relearn; s: diagnostics. No new libraries or wiring.
  Both modes retain a stereo-linked peak limiter with 512-frame lookahead.
  Keep the amplifier volume LOW for first use: AI Punch changes loudness.

  Single-track player, not a file browser or MP3/FLAC decoder.
  A dedicated audio task keeps OLED updates out of the audio feed loop.
  Files are opened read-only; this sketch does not format or modify the card.
*/

#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include <Wire.h>
#include <ESP_I2S.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Adafruit_seesaw.h>
#include <atomic>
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



constexpr uint8_t SD_CS = 5;
constexpr uint8_t DAC_BCK = 9, DAC_WSEL = 10, DAC_DIN = 11;
constexpr uint8_t ENCODER_ADDRESS = 0x37, ENCODER_BUTTON = 24;
constexpr uint32_t SAMPLE_RATE = 44100;
constexpr size_t FRAMES = 512;
constexpr char TRACK[] = "/TRACK001.WAV";

Adafruit_SSD1306 display(128, 64, &Wire, -1, 400000, 400000);
Adafruit_seesaw encoder(&Wire);
I2SClass audio;
File track;
bool oledOK = false, encoderOK = false;
uint32_t dataStart = 0, dataBytes = 0;
std::atomic<bool> playing{false}, ended{false};
std::atomic<int> volumePercent{10}, audioError{0};
std::atomic<uint32_t> bytesPlayed{0};
int32_t encoderPosition = 0;
std::atomic<bool> aiEnabled{true}, aiResetRequested{false}, aiReady{false};
std::atomic<int> aiBassTenths{60}, aiLevelTenths{0}, aiLimitTenths{0};
std::atomic<uint32_t> dspMaxMicros{0};
AIPunch punchAI; // Owned exclusively by the audio task.


uint16_t le16(const uint8_t *p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
uint32_t le32(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
bool responds(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}
void message(const char *line1, const char *line2) {
  Serial.println(line1);
  Serial.println(line2);
  if (!oledOK) return;
  display.clearDisplay();
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("FEATHER PLAYER");
  display.println();
  display.println(line1);
  display.println(line2);
  display.display();
}
void fatal(const char *line1, const char *line2) {
  playing.store(false);
  message(line1, line2);
  while (true) delay(100);
}

// Walk RIFF chunks rather than assuming every WAV has a 44-byte header.
bool parseWav() {
  uint8_t header[12];
  if (track.read(header, 12) != 12 || memcmp(header, "RIFF", 4) ||
      memcmp(header + 8, "WAVE", 4)) return false;
  uint64_t riffEnd = uint64_t(le32(header + 4)) + 8;
  if (riffEnd < 12 || riffEnd > track.size()) return false;
  bool haveFormat = false, haveData = false;
  while (uint64_t(track.position()) + 8 <= riffEnd) {
    uint8_t chunk[8];
    if (track.read(chunk, 8) != 8) return false;
    uint32_t length = le32(chunk + 4);
    uint32_t start = track.position();
    uint64_t end = uint64_t(start) + length;
    uint64_t next = end + (length & 1U);
    if (end > riffEnd || next > riffEnd) return false;
    if (!memcmp(chunk, "fmt ", 4)) {
      uint8_t fmt[16];
      if (length < 16 || track.read(fmt, 16) != 16) return false;
      Serial.printf("WAV: format=%u, channels=%u, rate=%lu, bits=%u\n",
                    le16(fmt), le16(fmt + 2),
                    (unsigned long)le32(fmt + 4), le16(fmt + 14));
      if (le16(fmt) != 1 || le16(fmt + 2) != 2 ||
          le32(fmt + 4) != SAMPLE_RATE || le16(fmt + 14) != 16 ||
          le16(fmt + 12) != 4 || le32(fmt + 8) != SAMPLE_RATE * 4) return false;
      haveFormat = true;
    } else if (!memcmp(chunk, "data", 4) && !haveData) {
      dataStart = start;
      dataBytes = length;
      haveData = true;
    }
    if (haveFormat && haveData) break;
    if (next > UINT32_MAX || !track.seek(uint32_t(next))) return false;
  }
  return haveFormat && haveData && dataBytes > 0 && dataBytes % 4 == 0 &&
         track.seek(dataStart);
}

void audioTask(void *) {
  static uint8_t input[FRAMES * 4];
  static int32_t output[FRAMES * 2];
  uint32_t remaining = dataBytes;
  punchAI.reset();
  while (true) {
    if (aiResetRequested.exchange(false)) punchAI.relearn();
    bool play = playing.load();
    if (audioError.load()) play = false;
    if (play && remaining == 0) {
      if (!track.seek(dataStart)) {
        audioError.store(1);
        playing.store(false);
        play = false;
      } else {
        remaining = dataBytes;
        bytesPlayed.store(0);
        ended.store(false);
        punchAI.reset();
      }
    }

    // Brief gain ramps suppress abrupt start/pause/volume changes.
    bool feed = play || punchAI.fading();
    size_t count = 0;
    if (feed && remaining && !audioError.load()) {
      size_t wanted = remaining < sizeof(input) ? remaining : sizeof(input);
      count = track.read(input, wanted);
      if (count != wanted) {
        audioError.store(1);
        playing.store(false);
        count = 0;
        play = false;
      } else {
        remaining -= count;
        bytesPlayed.fetch_add(count);
      }
    }
    uint32_t dspStart = micros();
    // Processing has one-block lookahead; zero blocks also drain the tail.
    punchAI.process(input, count, output,
                    play ? volumePercent.load()/100.0f : 0.0f, aiEnabled.load());
    aiReady.store(punchAI.ready());
    aiBassTenths.store(int(lroundf(punchAI.bassDb()*10)));
    aiLevelTenths.store(int(lroundf(punchAI.levelDb()*10)));
    aiLimitTenths.store(int(lroundf(punchAI.limitDb()*10)));
    uint32_t dspTime = micros() - dspStart;
    if (dspTime > dspMaxMicros.load()) dspMaxMicros.store(dspTime);
    size_t sent = 0;
    while (sent < sizeof(output)) {
      size_t n = audio.write(reinterpret_cast<uint8_t *>(output) + sent,
                             sizeof(output) - sent);
      if (n == 0) {
        audioError.store(2);
        playing.store(false);
        audio.end();
        vTaskDelete(nullptr);
        return;
      }
      sent += n;
    }
    if (count && remaining == 0) {
      playing.store(false);
      ended.store(true);

    }
    // Blocking I2S writes pace this task; always allow other tasks to run.
    delay(1);
  }
}

void toggleAI() {
  bool enabled = !aiEnabled.load();
  aiEnabled.store(enabled);
  Serial.println(enabled ? "AI Punch ON" : "AI Punch BYPASS");
}
void printAIStatus() {
  Serial.printf("AI=%s model=%s bass=+%.1f dB level=%+.1f dB limiter=%.1f dB DSP-max=%lu us (block=11610 us)\n",
    aiEnabled.load() ? "PUNCH" : "BYPASS", aiReady.load() ? "ADAPTED" : "LEARNING",
    aiBassTenths.load()/10.0, aiLevelTenths.load()/10.0,
    aiLimitTenths.load()/10.0, (unsigned long)dspMaxMicros.load());
}
void togglePlayback() {
  if (audioError.load()) return;
  playing.store(!playing.load());
  Serial.println(playing.load() ? "PLAYING" : "PAUSED");
}
void changeVolume(int64_t delta) {
  int64_t next = int64_t(volumePercent.load()) + delta;
  if (next < 0) next = 0;
  if (next > 100) next = 100;
  volumePercent.store(int(next));
}
void drawStatus() {
  if (!oledOK) return;
  display.clearDisplay();
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("TRACK001.WAV");
  display.println("AI PUNCH v3  44.1kHz");
  if (audioError.load()) {
    display.println(audioError.load() == 1 ? "SD READ ERROR" : "I2S WRITE ERROR");
    display.println("See Serial Monitor");
  } else {
    display.println(playing.load() ? "PLAYING" : ended.load() ? "END - press replay" : "PAUSED");
    uint32_t sec = bytesPlayed.load() / (SAMPLE_RATE * 4);
    uint32_t total = dataBytes / (SAMPLE_RATE * 4);
    char timeLine[32];
    snprintf(timeLine, sizeof(timeLine), "%lu:%02lu / %lu:%02lu",
             (unsigned long)(sec / 60), (unsigned long)(sec % 60),
             (unsigned long)(total / 60), (unsigned long)(total % 60));
    display.println(timeLine);
    display.print("Digital volume: ");
    display.print(volumePercent.load());
    display.println('%');
    display.print(aiEnabled.load() ? "PUNCH " : "BYPASS ");
    display.println(aiReady.load() ? "adapted" : "learning");
    display.print("Bass +"); display.print(aiBassTenths.load()/10.0f,1);
    display.print(" Lim -"); display.print(aiLimitTenths.load()/10.0f,1);
    display.println("dB");
    display.println("Tap:play Hold:AI");
  }
  display.display();
}

void setup() {
  Serial.begin(115200);
  delay(1200); // Never wait indefinitely for Serial Monitor.
  Serial.println("\nFeatherPlayer v3 - AI Punch");
  pinMode(PIN_I2C_POWER, OUTPUT);
  digitalWrite(PIN_I2C_POWER, HIGH);
  delay(100);
  Wire.begin(SDA, SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(30);

  uint8_t oledAddress = responds(0x3D) ? 0x3D : responds(0x3C) ? 0x3C : 0;
  if (oledAddress) {
    oledOK = display.begin(SSD1306_SWITCHCAPVCC, oledAddress, false, false);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(true);
  }
  Serial.printf("OLED: %s (0x%02X)\n", oledOK ? "OK" : "NOT FOUND", oledAddress);
  encoderOK = responds(ENCODER_ADDRESS) && encoder.begin(ENCODER_ADDRESS);
  if (encoderOK) {
    encoder.pinMode(ENCODER_BUTTON, INPUT_PULLUP);
    delay(10);
    encoderPosition = encoder.getEncoderPosition();
  }
  Serial.println(encoderOK ? "Encoder 0x37: OK" : "Encoder 0x37 missing. Check A0; serial p still works.");
  message("Opening microSD...", "USB power required");
  SPI.begin(SCK, MISO, MOSI, SD_CS);
  if (!SD.begin(SD_CS, SPI, 4000000))
    fatal("SD mount failed", "Check power/wires/FAT");
  track = SD.open(TRACK, FILE_READ);
  if (!track) fatal("TRACK001.WAV missing", "Put file in SD root");
  if (!parseWav()) fatal("Unsupported/bad WAV", "PCM16 stereo 44.1kHz");

  audio.setPins(DAC_BCK, DAC_WSEL, DAC_DIN);
  if (!audio.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT,
                   I2S_SLOT_MODE_STEREO))
    fatal("I2S init failed", "See Serial Monitor");
  if (xTaskCreatePinnedToCore(audioTask, "audio", 8192, nullptr, 2, nullptr, 0) != pdPASS)
    fatal("Audio task failed", "Insufficient memory");
  Serial.println("READY (paused, 10%). Tap encoder: play/pause; turn: volume; hold 0.8s: AI toggle.");
  Serial.println("Serial: p play/pause, +/- volume, a AI toggle, r relearn, s AI status.");
  Serial.println("AI Punch: adaptive bass + dynamics + clarity. Start with the amplifier knob LOW.");
  drawStatus();
}

void loop() {
  static uint32_t lastPoll = 0, lastDraw = 0, buttonChanged = 0;
  static bool rawButton = false, stableButton = false, longPressDone = false;
  static uint32_t buttonDown = 0;
  static int reportedError = 0;
  uint32_t now = millis();
  if (encoderOK && now - lastPoll >= 20) {
    lastPoll = now;
    int32_t position = encoder.getEncoderPosition();
    // Preassembled #5880 counts negatively clockwise.
    int64_t delta = int64_t(encoderPosition) - position;
    encoderPosition = position;
    if (delta >= -20 && delta <= 20) changeVolume(delta);
    bool pressed = !encoder.digitalRead(ENCODER_BUTTON);
    if (pressed != rawButton) {
      rawButton = pressed;
      buttonChanged = now;
    }
    if (now - buttonChanged >= 40 && stableButton != rawButton) {
      stableButton = rawButton;
      if (stableButton) {
        buttonDown = now;
        longPressDone = false;
      } else if (!longPressDone) togglePlayback();
    }
  }
  if (encoderOK && stableButton && rawButton && !longPressDone && now - buttonDown >= 800) {
    longPressDone = true;
    toggleAI();
  }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'p' || c == 'P') togglePlayback();
    if (c == '+') changeVolume(1);
    if (c == '-') changeVolume(-1);
    if (c == 'a' || c == 'A') toggleAI();
    if (c == 'r' || c == 'R') {
      aiResetRequested.store(true);
      Serial.println("AI learning reset requested.");
    }
    if (c == 's' || c == 'S') printAIStatus();
  }
  int err = audioError.load();
  if (err && err != reportedError) {
    reportedError = err;
    Serial.println(err == 1 ? "ERROR: SD read/seek failed; reset after checking card and wiring." :
                             "ERROR: I2S write failed; reset and check configuration.");
  }
  if (now - lastDraw >= 250) {
    lastDraw = now;
    drawStatus();
  }
  delay(2);
}
