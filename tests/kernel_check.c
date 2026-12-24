/* Every way to multiply weights, for every type and both kinds of processor, compared with the
 * same thing in plain C.  The numbers in the packed weights are random.
 *   nasm -f win64 -O2 -I src/ tests/kernel_speed.asm -o kernels.obj
 *   gcc -O2 tests/kernel_check.c kernels.obj -o kernel_check.exe -Wl,--image-base=0x10000000,--disable-dynamicbase
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <xmmintrin.h>
#define K __attribute__((sysv_abi))
typedef uint8_t u8; typedef uint32_t u32;
extern uint64_t arg_r10, arg_r11;
K void use_kernels(int avx2);
typedef K void unpack_fn(void *, void *, void *, u32);
typedef K __m128 tile_fn(void *, void *, u32, void *, void *, void *);
typedef K void panel_fn(void *, void *, void *, u32, u32, u32);
typedef K void ptile_fn(void *, void *, u32, void *, void *, void *);
typedef K __m128 dot_fn(void *, void *, u32, void *);
dot_fn dot_q4k, dot_q4_0, dot_q4_1, dot_q5_0, dot_q5_1, dot_q8_0;
unpack_fn unpack_q2k, unpack_q3k, unpack_q4k, unpack_q5k, unpack_q6k, unpack_q4_0, unpack_q4_1, unpack_q5_0, unpack_q5_1,
          unpack_q8_0, unpack_f32, unpack_f16, unpack_bf16;
tile_fn tile_k4, tile_k1, tile_b4, tile_b1, tile_o4, tile_o1, tile_f4, tile_f1;
panel_fn panel_16, panel_32, panel_b8, panel_b16;
ptile_fn ptile2_4, ptile2_1, ptile4_4, ptile4_1, ptile5_4, ptile5_1, ptile6_4, ptile6_1, ptile4b_4, ptile4b_1, ptile5b_4, ptile5b_1;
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

static struct { const char *name; char class; int bytes, weights, h1, h2, neg; double (*decode)(const u8 *, int); unpack_fn *unpack; int scale;
                panel_fn *panel; ptile_fn *p4, *p1; dot_fn *dot; } types[] = {
    {"F32",  'F', 64,  16,  -1, -1, 0, f32,  unpack_f32},  {"F16",  'F', 32,  16, -1, -1, 0, f16, unpack_f16}, {"BF16", 'F', 32, 16, -1, -1, 0, bf16, unpack_bf16},
    {"Q4_0", 'B', 18,  32,  0,  -1, 1, q4_0, unpack_q4_0, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q4_0},
    {"Q5_0", 'B', 22,  32,  0, -1, 1, q5_0, unpack_q5_0, 0, panel_b16, ptile5b_4, ptile5b_1, dot_q5_0},
    {"Q8_0", 'B', 34, 32, 0, -1, 1, q8_0, unpack_q8_0, .dot = dot_q8_0},
    {"Q4_1", 'O', 20,  32,  0,  2,  1, q4_1, unpack_q4_1, 0, panel_b8, ptile4b_4, ptile4b_1, dot_q4_1},
    {"Q5_1", 'O', 24,  32,  0,  2, 1, q5_1, unpack_q5_1, 0, panel_b16, ptile5b_4, ptile5b_1, dot_q5_1},
    {"Q2_K", 'K', 84,  256, 80, 82, 0, q2k,  unpack_q2k, 16, panel_16, ptile2_4, ptile2_1}, {"Q3_K", 'K', 110, 256, 108, -1, 1, q3k, unpack_q3k, 16, panel_16, ptile2_4, ptile2_1},
    {"Q4_K", 'K', 144, 256, 0,  2,  0, q4k,  unpack_q4k, 32, panel_32, ptile4_4, ptile4_1, dot_q4k}, {"Q5_K", 'K', 176, 256, 0,   2, 0, q5k, unpack_q5k, 32, panel_32, ptile5_4, ptile5_1},
    {"Q6_K", 'K', 210, 256, 208, -1, 1, q6k, unpack_q6k, 16, panel_16, ptile6_4, ptile6_1},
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

int main(void) {
    for (int avx = 1; avx >= 0; avx--) {
        use_kernels(avx);
        for (int t = 0; t < (int)(sizeof types / sizeof *types); t++) {
            char k = types[t].class; int per = types[t].weights; worst = 0;
            for (int round = 0; round < 200; round++) {
                int n = round % 5 == 4 ? N : k == 'B' || k == 'O' ? (rnd() % (N / 32) + 1) * 32 : (rnd() % (N / 256) + 1) * 256, units = n / per, rows = avx ? 8 : 4;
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
                    for (int i = 0; i < units * types[t].bytes; i++) p[i] = rnd() >> 11;
                    for (int u = 0; u < units; u++) {
                        u8 *b = p + u * types[t].bytes;
                        if (types[t].h1 >= 0) put_half(b + types[t].h1, types[t].neg);
                        if (types[t].h2 >= 0) put_half(b + types[t].h2, types[t].neg);
                        for (int i = 0; k == 'F' && i < 16; i++) {
                            float f = ((int)(rnd() % 20001) - 10000) / 100000.0f;
                            if (types[t].bytes == 64) memcpy(b + 4 * i, &f, 4);
                            else if (types[t].decode == bf16) memcpy(b + 2 * i, (u8 *)&f + 2, 2);
                            else put_half(b + 2 * i, 1);
                        }
                    }
                    for (int c = 0; c < COLS; c++) true_sum[r][c] = 0, size[r][c] = 1e-30;
                    for (int i = 0; i < n; i++) {
                        double v = types[t].decode(p + i / per * types[t].bytes, i % per);
                        for (int c = 0; c < COLS; c++) {
                            double a = k == 'F' ? x[c][i] : k == 'K' ? (int8_t)qk[c][i / 256 * 320 + i % 256] * (double)*(float *)(qk[c] + i / 256 * 320 + 288)
                                                                     : (int8_t)qb[c][i] * (double)*(float *)(qb[c] + N + i / 32 * 8);
                            true_sum[r][c] += v * a; size[r][c] += fabs(v * a);
                        }
                    }
                    types[t].unpack(p, w[r], rec[r], units);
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
            printf("%s %-5s largest error %.1e\n", avx ? "AVX2 " : "SSSE3", types[t].name, worst);
        }
    }
    printf(bad ? "%d WRONG\n" : "all good\n", bad);
    return !!bad;
}
