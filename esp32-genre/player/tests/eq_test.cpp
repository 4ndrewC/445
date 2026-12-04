// PC check of main/eq.h: writes the impulse response of the EQ (settled at the given gains) as raw float32 to stdout.
// g++ -O2 -std=c++17 -I../main eq_test.cpp -o eq_test && ./eq_test g31 g62 ... g16k   (used by tests/eq_check.py)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "eq.h"

int main(int argc, char **argv) {
  float g[GenreEq::NB] = {};
  for (int b = 0; b < GenreEq::NB && b + 1 < argc; ++b) g[b] = float(atof(argv[b + 1]));
  float pre = -GenreEq::maxResponseDb(g);
  if (pre > 0) pre = 0;
  GenreEq eq;
  std::vector<int16_t> buf(2 * 512, 0);
  for (int k = 0; k < 200; ++k) eq.process(buf.data(), 512, g, pre, true);      // let the gains reach their targets
  const int N = 16384;
  std::vector<int16_t> x(2 * N, 0);
  x[0] = x[1] = 8192;                                                          // impulse at 0.25 of full scale
  for (int i = 0; i < N; i += 512) eq.process(&x[2 * i], 512, g, pre, true);
  fprintf(stderr, "pre-gain %.2f dB, soft-limited %u\n", double(pre), eq.clipped());
  for (int i = 0; i < N; ++i) { float v = x[2 * i] / 8192.0f; fwrite(&v, 4, 1, stdout); }
  return 0;
}
