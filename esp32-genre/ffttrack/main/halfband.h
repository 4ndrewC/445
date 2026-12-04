/* 63-tap half-band low-pass (Kaiser 7), Q14: h[31] = 8192, h[31 +- (2i+1)] = hb[i], other taps 0 */
static const int16_t hb[16] = { 5197, -1686, 958, -630, 439, -311, 221, -156, 107, -71, 46, -28, 16, -8, 3, -1 };
