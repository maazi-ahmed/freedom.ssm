/* Every way to multiply weights, for every type and both kinds of processor, compared with the
 * same thing in plain C.  The numbers in the packed weights are random.
 *   nasm -f win64 -O2 -I src/ tests/kernel_speed.asm -o kernels.obj
 *   gcc -O2 tests/kernel_check.c kernels.obj -o kernel_check.exe -Wl,--image-base=0x10000000,--disable-dynamicbase
 * "kernel_check.exe speed" measures how long 32 weights take when a row meets one column: unpacked first,
 * and as it lies in the file.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <time.h>
#include <x86intrin.h>
#define K __attribute__((sysv_abi))
typedef uint8_t u8; typedef uint32_t u32;
extern uint64_t arg_r10, arg_r11;
K void use_kernels(int avx2);
typedef K void unpack_fn(void *, void *, void *, u32);
typedef K __m128 tile_fn(void *, void *, u32, void *, void *, void *);
typedef K void panel_fn(void *, void *, void *, u32, u32, u32);
typedef K void ptile_fn(void *, void *, u32, void *, void *, void *);
typedef K __m128 dot_fn(void *, void *, u32, void *);
dot_fn dot_q2k, dot_q3k, dot_q4k, dot_q5k, dot_q6k, dot_q4_0, dot_q4_1, dot_q5_0, dot_q5_1, dot_q8_0, dot_q1_0, dot_q2_0, dot_tq2_0, dot_ptq1_0, dot_pq2_0,
       dot_iq4_nl, dot_iq4_xs, dot_mxfp4, dot_iq2_xxs, dot_iq3_xxs, dot_iq3_s, dot_iq2_s, dot_iq2_xs, dot_iq1_s, dot_iq1_m, dot_tq1_0;
unpack_fn unpack_q2k, unpack_q3k, unpack_q4k, unpack_q5k, unpack_q6k, unpack_q4_0, unpack_q4_1, unpack_q5_0, unpack_q5_1,
          unpack_q8_0, unpack_f32, unpack_f16, unpack_bf16, unpack_iq4_nl, unpack_iq4_xs, unpack_mxfp4, unpack_nvfp4,
          unpack_q1_0, unpack_q2_0, unpack_tq1_0, unpack_tq2_0, unpack_iq2_xxs, unpack_iq2_xs, unpack_iq2_s, unpack_iq3_xxs,
          unpack_iq3_s, unpack_iq1_s, unpack_iq1_m, unpack_ptq1_0, unpack_pq2_0, unpack_f8_e4m3;
K void fold(float *, const float *, const float *, u32, u32), fwht(float *, const float *, const float *, u32, u32);
extern const uint16_t gw_2xxs[], gw_2xs[], gw_2s[], gw_1[], gw_3xxs[], gw_3s[];         /* the grids, see grids.asm */
tile_fn tile_k4, tile_k1, tile_b4, tile_b1, tile_o4, tile_o1, tile_f4, tile_f1;
panel_fn panel_16, panel_32, panel_b8, panel_b16, panel_b64;
ptile_fn ptile7_4, ptile7_1, ptile7b_4, ptile7b_1, ptile2_4, ptile2_1, ptile4_4, ptile4_1, ptile5_4, ptile5_1, ptile6_4, ptile6_1, ptile4b_4, ptile4b_1, ptile5b_4, ptile5b_1;
K void quant_k(void *, void *, u32, u32), quant_b(void *, void *, void *, u32);

static u32 seed = 1;
static u32 rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }
static double half(const u8 *p) {
    int h = p[0] | p[1] << 8, e = h >> 10 & 31, m = h & 1023;
    double v = e ? ldexp(1024 + m, e - 25) : ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}
static void put_half(u8 *p, int may_be_negative) {      /* somewhere around 0.01, or rarely a tiny one */
    int e = rnd() % 8 ? 5 + rnd() % 6 : 0, h = e << 10 | (rnd() & 1023) | (may_be_negative && rnd() & 1 ? 0x8000 : 0);
    p[0] = h; p[1] = h >> 8;
}

/* The decoders: weight number i of one block, as the format describes it. */
static double q4_0(const u8 *b, int i) { int v = i < 16 ? b[2 + i] & 15 : b[2 + i - 16] >> 4; return half(b) * (v - 8); }
static double q4_1(const u8 *b, int i) { int v = i < 16 ? b[4 + i] & 15 : b[4 + i - 16] >> 4; return half(b) * v + half(b + 2); }
static double q5_0(const u8 *b, int i) { int v = (i < 16 ? b[6 + i] & 15 : b[6 + i - 16] >> 4) | (b[2 + i / 8] >> i % 8 & 1) << 4; return half(b) * (v - 16); }
static double q5_1(const u8 *b, int i) { int v = (i < 16 ? b[8 + i] & 15 : b[8 + i - 16] >> 4) | (b[4 + i / 8] >> i % 8 & 1) << 4; return half(b) * v + half(b + 2); }
static double q8_0(const u8 *b, int i) { return half(b) * (int8_t)b[2 + i]; }
static double q2k(const u8 *b, int i) {
    int s = b[i / 16], v = b[16 + i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3;
    return half(b + 80) * (s & 15) * v - half(b + 82) * (s >> 4);
}
static double q3k(const u8 *b, int i) {
    const u8 *s = b + 96; int g = i / 16;
    int low = g < 8 ? s[g] & 15 : s[g - 8] >> 4, high = s[8 + g % 4] >> g / 4 * 2 & 3;
    int v = b[32 + i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3, top = b[i % 32] >> i / 32 & 1;
    return half(b + 108) * ((low | high << 4) - 32) * (v + 4 * top - 4);
}
static void k_scale(const u8 *s, int g, int *scale, int *min) {         /* 12 bytes: eight and eight 6-bit numbers */
    *scale = g < 4 ? s[g] & 63 : (s[8 + g - 4] & 15) | (s[g - 4] >> 6) << 4;
    *min = g < 4 ? s[4 + g] & 63 : s[8 + g - 4] >> 4 | (s[4 + g - 4] >> 6) << 4;
}
static double q4k(const u8 *b, int i) {
    int s, m, v = b[16 + i / 64 * 32 + i % 32] >> (i % 64 / 32 * 4) & 15; k_scale(b + 4, i / 32, &s, &m);
    return half(b) * s * v - half(b + 2) * m;
}
static double q5k(const u8 *b, int i) {
    int s, m, v = (b[48 + i / 64 * 32 + i % 32] >> (i % 64 / 32 * 4) & 15) | (b[16 + i % 32] >> i / 32 & 1) << 4; k_scale(b + 4, i / 32, &s, &m);
    return half(b) * s * v - half(b + 2) * m;
}
static double q6k(const u8 *b, int i) {
    int j = i % 128, low = b[i / 128 * 64 + j % 64] >> j / 64 * 4 & 15, high = b[128 + i / 128 * 32 + j % 32] >> j / 32 * 2 & 3;
    return half(b + 208) * (int8_t)b[192 + i / 16] * ((low | high << 4) - 32);
}
static double f32(const u8 *b, int i) { float f; memcpy(&f, b + 4 * i, 4); return f; }
static double f16(const u8 *b, int i) { return half(b + 2 * i); }
static double bf16(const u8 *b, int i) { u8 t[4] = {0, 0, b[2 * i], b[2 * i + 1]}; return f32(t, 0); }

/* the rarer ones */
static int read16(const u8 *b) { return b[0] | b[1] << 8; }
static u32 read32(const u8 *b) { return read16(b) | (u32)read16(b + 2) << 16; }
static const int8_t iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113},
                    fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static int nibble(const u8 *b, int i, int half_of) { return i < half_of ? b[i] & 15 : b[i - half_of] >> 4; }
static double iq4_nl(const u8 *b, int i) { return half(b) * iq4[nibble(b + 2, i, 16)]; }
static double iq4_xs(const u8 *b, int i) {
    int g = i / 32, s = (b[4 + g / 2] >> g % 2 * 4 & 15) | (read16(b + 2) >> 2 * g & 3) << 4;
    return half(b) * (s - 32) * iq4[nibble(b + 8 + 16 * g, i % 32, 16)];
}
static double mxfp4(const u8 *b, int i) { return b[0] < 2 ? 0 : ldexp(fp4[nibble(b + 1, i, 16)], b[0] - 128); }
static double nvfp4(const u8 *b, int i) {
    int g = i / 16, s = b[g] & 127, e = s >> 3, m = s & 7;
    return (s == 127 ? 0 : e ? ldexp(8 + m, e - 10) : ldexp(m, -9)) / 2 * fp4[nibble(b + 4 + 8 * g, i % 16, 8)];
}
static double q1_0(const u8 *b, int i) { return b[2 + i / 8] >> i % 8 & 1 ? half(b) : -half(b); }
static double q2_0(const u8 *b, int i) { return ((b[2 + i / 4] >> i % 4 * 2 & 3) - 1) * half(b); }
static double tq2_0(const u8 *b, int i) { return ((b[i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3) - 1) * half(b + 64); }
static double tq1_0(const u8 *b, int i) {
    static const int pow3[5] = {1, 3, 9, 27, 81};
    int j = i < 160 ? i : i < 240 ? i - 160 : i - 240, wide = i < 160 ? 32 : i < 240 ? 16 : 4, start = i < 160 ? 0 : i < 240 ? 32 : 48;
    u8 q = b[start + j % wide] * pow3[j / wide];
    return ((q * 3 >> 8) - 1) * half(b + 52);
}
static double ptq1_0(const u8 *b, int i) {
    static const int pow3[5] = {1, 3, 9, 27, 81};
    int j = i < 80 ? i : i < 120 ? i - 80 : i - 120, wide = i < 80 ? 16 : i < 120 ? 8 : 2, start = i < 80 ? 0 : i < 120 ? 16 : 24;
    u8 q = b[start + j % wide] * pow3[j / wide];
    return ((q * 3 >> 8) - 1) * half(b + 26);
}
static double f8_e4m3(const u8 *b, int i) {
    int s = b[i], e = s >> 3 & 15, m = s & 7; double v = e ? ldexp(8 + m, e - 10) : ldexp(m, -9);
    return s & 128 ? -v : v;
}
static int grid2(const uint16_t *t, int entry, int i) { static const int v[4] = {8, 25, 43}; return v[t[entry] >> 2 * (i % 8) & 3]; }
static int grid3(const uint16_t *t, int entry, int i) { return t[entry] >> 3 * (i % 4) & 7; }
static int sign7(u32 bits, int i) { i %= 8; return (i < 7 ? bits >> i & 1 : (u32)__builtin_parity(bits & 127)) ? -1 : 1; }
static int sign8(u8 bits, int i) { return bits >> i % 8 & 1 ? -1 : 1; }
static double iq2_xxs(const u8 *b, int i) {
    int g = i / 32, l = i % 32 / 8; u32 s = read32(b + 6 + 8 * g);
    return half(b) / 8 * (2 * (s >> 28) + 1) * grid2(gw_2xxs, b[2 + 8 * g + l], i) * sign7(s >> 7 * l, i);
}
static double iq2_xs(const u8 *b, int i) {
    int q = read16(b + 2 + i / 8 * 2), s = b[66 + i / 32] >> i % 32 / 16 * 4 & 15;
    return half(b) / 8 * (2 * s + 1) * grid2(gw_2xs, q & 511, i) * sign7(q >> 9, i);
}
static double iq2_s(const u8 *b, int i) {
    int g = i / 32, l = i % 32 / 8, s = b[74 + g] >> i % 32 / 16 * 4 & 15;
    return half(b) / 8 * (2 * s + 1) * grid2(gw_2s, b[2 + i / 8] | (b[66 + g] >> 2 * l & 3) << 8, i) * sign8(b[34 + i / 8], i);
}
static double iq3_xxs(const u8 *b, int i) {
    static const int v[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    int g = i / 32, l = i % 32 / 8; u32 s = read32(b + 66 + 4 * g);
    return half(b) / 4 * (2 * (s >> 28) + 1) * v[grid3(gw_3xxs, b[2 + i / 4], i)] * sign7(s >> 7 * l, i);
}
static double iq3_s(const u8 *b, int i) {
    int g = i / 32, s = b[106 + g / 2] >> g % 2 * 4 & 15;
    return half(b) * (2 * s + 1) * (2 * grid3(gw_3s, b[2 + i / 4] | (b[66 + g] >> i % 32 / 4 & 1) << 8, i) + 1) * sign8(b[74 + i / 8], i);
}
static double grid1(int entry, int i, int less) { static const int v[4] = {0, 1, -1}; return v[gw_1[entry] >> 2 * (i % 8) & 3] + (less ? -0.125 : 0.125); }
static double iq1_s(const u8 *b, int i) {
    int q = read16(b + 34 + i / 32 * 2), l = i % 32 / 8;
    return half(b) * (2 * (q >> 12 & 7) + 1) * grid1(b[2 + i / 8] | (q >> 3 * l & 7) << 8, i, q >> 15);
}
static double iq1_m(const u8 *b, int i) {
    int g = i / 32, l = i % 32 / 8, q = b[32 + i / 16] >> l % 2 * 4 & 15, h = 0;
    for (int k = 0; k < 4; k++) h |= read16(b + 48 + 2 * k) >> 12 << 4 * k;
    u8 d[2] = {h, h >> 8};
    return half(d) * (2 * (read16(b + 48 + g / 2 * 2) >> (g % 2 * 6 + l / 2 * 3) & 7) + 1) * grid1(b[i / 8] | (q & 7) << 8, i, q >> 3);
}

static struct { const char *name; char class; int bytes, weights, h1, h2, neg; double (*decode)(const u8 *, int); unpack_fn *unpack; int scale;
                panel_fn *panel; ptile_fn *p4, *p1; dot_fn *dot; } types[] = {
    {"F32",  'F', 64,  16,  -1, -1, 0, f32,  unpack_f32},  {"F16",  'F', 32,  16, -1, -1, 0, f16, unpack_f16}, {"BF16", 'F', 32, 16, -1, -1, 0, bf16, unpack_bf16},
    {"Q4_0", 'B', 18,  32,  0,  -1, 1, q4_0, unpack_q4_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q4_0},
    {"Q5_0", 'B', 22,  32,  0, -1, 1, q5_0, unpack_q5_0, 0, panel_b16, ptile5b_4, ptile5b_1, dot_q5_0},
    {"Q8_0", 'B', 34, 32, 0, -1, 1, q8_0, unpack_q8_0, .dot = dot_q8_0},
    {"Q4_1", 'O', 20,  32,  0,  2,  1, q4_1, unpack_q4_1, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q4_1},
    {"Q5_1", 'O', 24,  32,  0,  2, 1, q5_1, unpack_q5_1, 0, panel_b16, ptile5b_4, ptile5b_1, dot_q5_1},
    {"Q2_K", 'K', 84,  256, 80, 82, 0, q2k,  unpack_q2k, 16, panel_16, ptile2_4, ptile2_1, dot_q2k}, {"Q3_K", 'K', 110, 256, 108, -1, 1, q3k, unpack_q3k, 16, panel_16, ptile2_4, ptile2_1, dot_q3k},
    {"Q4_K", 'K', 144, 256, 0,  2,  0, q4k,  unpack_q4k, 32, panel_32, ptile4_4, ptile4_1, dot_q4k}, {"Q5_K", 'K', 176, 256, 0,   2, 0, q5k, unpack_q5k, 32, panel_32, ptile5_4, ptile5_1, dot_q5k},
    {"Q6_K", 'K', 210, 256, 208, -1, 1, q6k, unpack_q6k, 16, panel_16, ptile6_4, ptile6_1, dot_q6k},
    {"IQ4_NL", 'B', 18, 32, 0, -1, 1, iq4_nl, unpack_iq4_nl, .dot = dot_iq4_nl}, {"IQ4_XS", 'B', 136, 256, 0, -1, 1, iq4_xs, unpack_iq4_xs, .dot = dot_iq4_xs},
    {"MXFP4", 'B', 17, 32, -1, -1, 0, mxfp4, unpack_mxfp4, 0, panel_b16, ptile5b_4, ptile5b_1, .dot = dot_mxfp4}, {"NVFP4", 'F', 36, 64, -1, -1, 0, nvfp4, unpack_nvfp4},
    {"Q1_0", 'B', 18, 128, 0, -1, 1, q1_0, unpack_q1_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q1_0}, {"Q2_0", 'B', 18, 64, 0, -1, 1, q2_0, unpack_q2_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q2_0},
    {"TQ1_0", 'B', 54, 256, 52, -1, 1, tq1_0, unpack_tq1_0, 0, panel_b8, ptile4b_4, ptile4b_1, .dot = dot_tq1_0}, {"TQ2_0", 'B', 66, 256, 64, -1, 1, tq2_0, unpack_tq2_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_tq2_0},
    {"IQ2_XXS", 'B', 66, 256, 0, -1, 1, iq2_xxs, unpack_iq2_xxs, 0, panel_b64, ptile7b_4, ptile7b_1, .dot = dot_iq2_xxs}, {"IQ2_XS", 'K', 74, 256, 0, -1, 1, iq2_xs, unpack_iq2_xs, 16, panel_16, ptile7_4, ptile7_1, .dot = dot_iq2_xs},
    {"IQ2_S", 'K', 82, 256, 0, -1, 1, iq2_s, unpack_iq2_s, 16, panel_16, ptile7_4, ptile7_1, .dot = dot_iq2_s}, {"IQ3_XXS", 'B', 98, 256, 0, -1, 1, iq3_xxs, unpack_iq3_xxs, 0, panel_b64, ptile7b_4, ptile7b_1, .dot = dot_iq3_xxs},
    {"IQ3_S", 'B', 110, 256, 0, -1, 1, iq3_s, unpack_iq3_s, 0, panel_b16, ptile5b_4, ptile5b_1, .dot = dot_iq3_s}, {"IQ1_S", 'K', 50, 256, 0, -1, 1, iq1_s, unpack_iq1_s, 16, panel_16, ptile2_4, ptile2_1, .dot = dot_iq1_s},
    {"IQ1_M", 'K', 56, 256, -1, -1, 1, iq1_m, unpack_iq1_m, 16, panel_16, ptile2_4, ptile2_1, .dot = dot_iq1_m},
    {"PTQ1_0", 'B', 28, 128, 26, -1, 1, ptq1_0, unpack_ptq1_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_ptq1_0}, {"PQ2_0", 'B', 34, 128, 0, -1, 1, q2_0, unpack_pq2_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_pq2_0},
    {"F8_E4M3", 'F', 16, 16, -1, -1, 0, f8_e4m3, unpack_f8_e4m3},
};

#define N 1280
#define ROWS 8
#define COLS 4
static float x[COLS][N + 8] __attribute__((aligned(64)));
static u8 qk[COLS][N / 256 * 320] __attribute__((aligned(64))), qb[COLS][N + N / 4] __attribute__((aligned(64)));
static u8 packed[ROWS][N * 4 + 1] __attribute__((aligned(64)));
static u8 w[ROWS][N * 4] __attribute__((aligned(64))), rec[ROWS][N / 32 * 12] __attribute__((aligned(64)));
static u8 panel[N / 256 * 2880] __attribute__((aligned(64)));
static float out[COLS * 8] __attribute__((aligned(64)));
static double true_sum[ROWS][COLS], size[ROWS][COLS], worst;
static int bad;

static void compare(const char *what, int r, int c, float got) {
    double e = fabs(got - true_sum[r][c]) / size[r][c];
    if (e > worst) worst = e;
    if (!(e < 2e-6)) { if (bad++ < 10) printf("   %s row %d column %d: %g instead of %g\n", what, r, c, got, true_sum[r][c]); }
}

/* the transform of Walsh and Hadamard, by its definition */
static void check_transform(int avx) {
    static float a[2048] __attribute__((aligned(64))), from[2049], factor[2048] __attribute__((aligned(64)));
    double most = 0;
    for (int block = 1; block <= 1024; block *= 2) {
        int n = (rnd() % 2 + 1) * (block < 16 ? 16 : block);
        for (int i = 0; i < n; i++) from[i + 1] = ((int)(rnd() % 20001) - 10000) / 3000.0f, factor[i] = rnd() & 1 ? 0.5f : -0.5f;
        fold(a, from + 1, factor, n, block);
        for (int i = 0; i < n; i++) {
            double v = 0, all = 0;
            for (int k = 0, at = i / block * block; k < block; k++) {
                double x = from[1 + at + k] * (double)factor[at + k];
                v += __builtin_parity(i % block & k) ? -x : x, all += fabs(x);
            }
            most = fmax(most, fabs(a[i] - v) / (all + 1e-9));
        }
        fwht(a, 0, 0, n, block);                        /* twice is the same vector again, times the size of a block */
        for (int i = 0; i < n; i++) most = fmax(most, fabs(a[i] / block - from[1 + i] * factor[i]) / 10);
    }
    if (!(most < 1e-6)) bad++;
    printf("%s transform of Walsh and Hadamard, largest error %.1e\n", avx ? "AVX2 " : "SSSE3", most);
}

static void random_blocks(int t, u8 *p, int blocks, int round) {
    char k = types[t].class; int per = types[t].weights;
    for (int i = 0; i < blocks * types[t].bytes; i++) p[i] = rnd() >> 11;
    for (int u = 0; u < blocks; u++) {
        u8 *b = p + u * types[t].bytes;
        if (types[t].h1 >= 0) put_half(b + types[t].h1, types[t].neg);
        if (types[t].h2 >= 0) put_half(b + types[t].h2, types[t].neg);
        if (types[t].decode == mxfp4) b[0] = round % 9 ? 110 + b[0] % 16 : b[0] % 3;
        if (types[t].decode == iq1_m) { u8 h[2]; put_half(h, 1); for (int j = 0; j < 4; j++) b[49 + 2 * j] = (b[49 + 2 * j] & 15) | (read16(h) >> 4 * j & 15) << 4; }
        for (int i = 0; k == 'F' && per == 16 && i < 16; i++) {
            float f = ((int)(rnd() % 20001) - 10000) / 100000.0f;
            if (types[t].decode == f8_e4m3) continue;      /* every number is one */
            if (types[t].bytes == 64) memcpy(b + 4 * i, &f, 4);
            else if (types[t].decode == bf16) memcpy(b + 2 * i, (u8 *)&f + 2, 2);
            else put_half(b + 2 * i, 1);
        }
    }
}

/* Clock cycles for 32 weights: many short runs, each between two measurements of the clock (a chain of
 * additions takes one cycle each); of them the one that 1 of 100 beats. */
static uint64_t clock_ticks(void) {
    uint64_t n = 1500, x = 0, from = __rdtsc();
    __asm__ volatile("1: add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n dec %1\n jnz 1b" : "+r"(x), "+r"(n));
    return __rdtsc() - from;
}
static int by_size(const void *a, const void *b) { double p = *(double *)a, q = *(double *)b; return (p > q) - (p < q); }
#define TICKS(result, call) do { \
    static double c[400]; \
    for (int r = 0; r < 400; r++) { \
        uint64_t before = clock_ticks(), from = __rdtsc(); \
        for (int i = 0; i < 40; i++) { call; } \
        from = __rdtsc() - from; uint64_t after = clock_ticks(); \
        c[r] = (double)from * 12000 / (before < after ? before : after) / 40 / (N / 32); } \
    qsort(c, 400, sizeof *c, by_size); result = c[4]; } while (0)
static void speed(int avx) {
    printf("%s, clock cycles for 32 weights\n%-8s %8s %8s\n", avx ? "AVX2" : "SSSE3", "", "unpacked", "whole");
    for (int t = 0; t < (int)(sizeof types / sizeof *types); t++) {
        char k = types[t].class; int units = N / (k == 'K' ? 256 : k == 'F' ? 16 : 32), blocks = N / types[t].weights; double a, b = 0;
        random_blocks(t, packed[0], blocks, 1);
        for (int i = 0; i < N; i++) x[0][i] = ((int)(rnd() % 20001) - 10000) / 3000.0f;
        if (k == 'K') quant_k(x[0], qk[0], 0, N); else quant_b(x[0], qb[0], qb[0] + N, N);
        u8 *col = k == 'F' ? (u8 *)x[0] : k == 'K' ? qk[0] : qb[0]; arg_r11 = N;
        tile_fn *one = k == 'K' ? tile_k1 : k == 'B' ? tile_b1 : k == 'O' ? tile_o1 : tile_f1;
        TICKS(a, types[t].unpack(packed[0], w[0], rec[0], blocks); one(w[0], rec[0], units, col, 0, 0));
        if (types[t].dot) TICKS(b, types[t].dot(packed[0], 0, units, col));
        printf("%-8s %8.1f %8.1f\n", types[t].name, a, b);
    }
}

int main(int count, char **args) {
    for (int avx = 1; avx >= 0; avx--) {
        if (count > 1 && !strcmp(args[1], "speed")) { use_kernels(avx); speed(avx); continue; }
        use_kernels(avx);
        check_transform(avx);
        for (int t = 0; t < (int)(sizeof types / sizeof *types); t++) {
            char k = types[t].class; int per = types[t].weights, unit = k == 'K' ? 256 : k == 'F' ? 16 : 32, least = k == 'K' || k == 'F' ? 256 : per; worst = 0;
            for (int round = 0; round < 200; round++) {
                int n = round % 5 == 4 ? N : (rnd() % (N / least) + 1) * least, units = n / unit, blocks = n / per, rows = avx ? 8 : 4;
                /* activations: random, with an outlier, in some blocks only zeros */
                for (int c = 0; c < COLS; c++) {
                    for (int i = 0; i < n; i++) x[c][i] = ((int)(rnd() % 20001) - 10000) / 3000.0f;
                    x[c][rnd() % n] = (round & 1 ? 50 : -50) + c;
                    if (round % 7 == 3) memset(x[c], 0, (n < 256 ? n : 256) * 4);
                    if (k == 'K') quant_k(x[c], qk[c], 0, n);
                    if (k == 'B' || k == 'O') quant_b(x[c], qb[c], qb[c] + N, n);
                    for (int b = 0; k != 'F' && b < n / (k == 'K' ? 256 : 32); b++) {        /* are they the nearest numbers? */
                        int m = k == 'K' ? 256 : 32; float top = 0;
                        for (int i = 0; i < m; i++) top = fmaxf(top, fabsf(x[c][b * m + i]));
                        float d = k == 'K' ? *(float *)(qk[c] + b * 320 + 288) : *(float *)(qb[c] + N + b * 8);
                        int8_t *q = (int8_t *)(k == 'K' ? qk[c] + b * 320 : qb[c] + b * 32);
                        int fail = fabsf(d - top / 127) > 1e-6f * top;
                        for (int i = 0; i < m; i++) fail |= fabs(q[i] * (double)d - x[c][b * m + i]) > d * 0.5001;
                        if (fail && bad++ < 10) printf("   activations of block %d are wrong\n", b);
                    }
                }
                int shift = rnd() & 1;                                  /* the file does not align rows */
                for (int r = 0; r < ROWS; r++) {
                    u8 *p = packed[r] + shift;
                    random_blocks(t, p, blocks, round);
                    for (int c = 0; c < COLS; c++) true_sum[r][c] = 0, size[r][c] = 1e-30;
                    for (int i = 0; i < n; i++) {
                        double v = types[t].decode(p + i / per * types[t].bytes, i % per);
                        for (int c = 0; c < COLS; c++) {
                            double a = k == 'F' ? x[c][i] : k == 'K' ? (int8_t)qk[c][i / 256 * 320 + i % 256] * (double)*(float *)(qk[c] + i / 256 * 320 + 288)
                                                                     : (int8_t)qb[c][i] * (double)*(float *)(qb[c] + N + i / 32 * 8);
                            true_sum[r][c] += v * a; size[r][c] += fabs(v * a);
                        }
                    }
                    types[t].unpack(p, w[r], rec[r], blocks);
                }
                u8 *col[COLS];
                for (int c = 0; c < COLS; c++) col[c] = k == 'F' ? (u8 *)x[c] : k == 'K' ? qk[c] : qb[c];
                arg_r10 = (uint64_t)col[3]; arg_r11 = N;
                tile_fn *four = k == 'K' ? tile_k4 : k == 'B' ? tile_b4 : k == 'O' ? tile_o4 : tile_f4;
                tile_fn *one = k == 'K' ? tile_k1 : k == 'B' ? tile_b1 : k == 'O' ? tile_o1 : tile_f1;
                for (int r = 0; r < ROWS; r++) {
                    float f[4];
                    _mm_storeu_ps(f, four(w[r], rec[r], units, col[0], col[1], col[2]));
                    for (int c = 0; c < COLS; c++) compare("tile of 4", r, c, f[c]);
                    _mm_storeu_ps(f, one(w[r], rec[r], units, col[1], 0, 0));
                    compare("tile of 1", r, 1, f[0]);
                }
                for (int r = 0; r < ROWS && types[t].dot; r++) for (int c = 0; c < COLS; c++) {
                    float f[4];
                    _mm_storeu_ps(f, types[t].dot(packed[r] + shift, 0, units, col[c]));
                    compare("whole row", r, c, f[0]);
                }
                if (types[t].panel) {
                    types[t].panel(w, rec, panel, units, sizeof w[0], sizeof rec[0]);
                    types[t].p4(panel, out, units, col[0], col[1], col[2]);
                    for (int i = 0; i < 4 * rows; i++) compare("panel, 4", i % rows, i / rows, out[i]);
                    types[t].p1(panel, out, units, col[2], 0, 0);
                    for (int i = 0; i < rows; i++) compare("panel, 1", i, 2, out[i]);
                }
            }
            printf("%s %-7s largest error %.1e\n", avx ? "AVX2 " : "SSSE3", types[t].name, worst);
        }
    }
    if (count == 1) printf(bad ? "%d WRONG\n" : "all good\n", bad);
    return !!bad;
}
