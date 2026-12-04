// PC check of main/reverb.h: decay time, level change on noise and on a drum-like test signal, clipping, switching.
// g++ -O2 -std=c++17 -I../main reverb_test.cpp -o reverb_test && ./reverb_test
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include "reverb.h"

static double rms(const std::vector<int16_t> &x, size_t a, size_t b) {
  double s = 0; for (size_t i = a; i < b; ++i) s += double(x[i]) * x[i]; return sqrt(s / double(b - a)) / 32768;
}
static double peak(const std::vector<int16_t> &x, size_t a, size_t b) {
  int m = 0; for (size_t i = a; i < b; ++i) m = abs(x[i]) > m ? abs(x[i]) : m; return m / 32768.0;
}
static void run(Reverb &r, std::vector<int16_t> &x, bool on) {
  for (size_t i = 0; i < x.size(); i += 1024) r.process(&x[i], std::min<size_t>(512, (x.size() - i) / 2), on);
}

int main() {
  const int FS = 44100;
  Reverb r;
  if (!r.begin()) return 1;
  printf("WET %.2f; delay lines: %zu bytes\n", double(Reverb::WET), r.bytes());
  // 1. impulse: decay time from the energy decay curve
  std::vector<int16_t> x(2 * FS * 12, 0);
  x[0] = x[1] = 30000;
  run(r, x, true);
  std::vector<double> e(FS * 12);
  for (size_t i = 0; i < e.size(); ++i) e[i] = double(x[2 * i + 2]) * x[2 * i + 2] + double(x[2 * i + 3]) * x[2 * i + 3];
  for (size_t i = e.size() - 1; i-- > 0;) e[i] += e[i + 1];           // Schroeder integration
  auto db = [&](size_t i) { return 10 * log10(e[i] / e[0]); };
  size_t i5 = 0, i35 = 0;
  for (size_t i = 0; i < e.size(); ++i) { if (!i5 && db(i) < -5) i5 = i; if (!i35 && db(i) < -35) { i35 = i; break; } }
  printf("decay: RT60 %.1f s (from -5 to -35 dB, x2)\n", 2.0 * double(i35 - i5) / FS);
  int tailmax = 0;                                                       // what is left 10-12 s after the impulse
  for (size_t i = 2 * FS * 10; i < x.size(); ++i) tailmax = abs(x[i]) > tailmax ? abs(x[i]) : tailmax;
  printf("largest output sample 10-12 s after the impulse: %d (of 32767)\n", tailmax);
  // 2. music-like level test: pink-ish noise, RMS about 0.12 like TRACK001, with drum hits, 10 s; compare input and output
  srand(1);
  std::vector<int16_t> in(2 * FS * 10);
  double b0 = 0, b1 = 0, b2 = 0;
  for (size_t i = 0; i < in.size() / 2; ++i) {
    double w = (rand() / double(RAND_MAX) - 0.5);
    b0 = 0.997 * b0 + 0.029591 * w; b1 = 0.985 * b1 + 0.032534 * w; b2 = 0.95 * b2 + 0.048056 * w;
    double v = (b0 + b1 + b2 + 0.1848 * w) * 0.55;
    double t = fmod(double(i) / FS, 0.5);                                 // a kick every 0.5 s
    v += 0.5 * exp(-t * 30) * sin(2 * M_PI * 55 * t);
    int s = int(lrint(v * 32767)); s = s > 32767 ? 32767 : s < -32768 ? -32768 : s;
    in[2 * i] = in[2 * i + 1] = int16_t(s);
  }
  Reverb r2; r2.begin();
  std::vector<int16_t> out = in;
  run(r2, out, true);
  size_t a = 2 * FS * 4, b = in.size();
  double c = 0, pl = 0, pr = 0;                                          // left/right similarity of the reverb part
  for (size_t i = a; i < b; i += 2) {
    double dl = out[i] - 0.5 * in[i], dr = out[i + 1] - 0.5 * in[i + 1];
    c += dl * dr; pl += dl * dl; pr += dr * dr;
  }
  printf("left/right correlation of the reverb part: %.2f (1 = mono)\n", c / sqrt(pl * pr));
  printf("test signal, seconds 4-10: input RMS %.3f peak %.3f | reverb on RMS %.3f peak %.3f (%+.1f dB RMS); samples soft-limited: %u (%.3f %%)\n",
         rms(in, a, b), peak(in, a, b), rms(out, a, b), peak(out, a, b), 20 * log10(rms(out, a, b) / rms(in, a, b)),
         r2.clipped(), 100.0 * r2.clipped() / double(in.size()));
  // 3. switching off: output must return exactly to the input once the fade is over
  std::vector<int16_t> o2 = in;
  Reverb r3; r3.begin();
  for (size_t i = 0; i < o2.size(); i += 1024) r3.process(&o2[i], 512, i < o2.size() / 2);
  size_t same = 0, from = o2.size() / 2 + 2 * FS * 3 / 10;                 // 0.3 s after switching off
  for (size_t i = from; i < o2.size(); ++i) same += o2[i] == in[i];
  printf("after switching off (+0.3 s): %zu of %zu samples equal the input; active=%d\n", same, o2.size() - from, r3.active());
  return 0;
}
