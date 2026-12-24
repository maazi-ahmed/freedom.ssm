/* How many multiplications per clock cycle does each kernel do, with everything in the
 * first-level cache?  One thread.
 *   nasm -f win64 -O2 -I src/ tests/kernel_speed.asm -o kernels.obj
 *   gcc -O2 tests/kernel_speed.c kernels.obj -o kernel_speed.exe -Wl,--image-base=0x10000000,--disable-dynamicbase
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <x86intrin.h>
#define K __attribute__((sysv_abi))
extern uint64_t arg_r10, arg_r11;
K void use_kernels(int avx2);
K void unpack_q4k(void *, void *, void *, uint32_t), unpack_q6k(void *, void *, void *, uint32_t);
K void unpack_q5_0(void *, void *, void *, uint32_t), unpack_q5_1(void *, void *, void *, uint32_t);
K float dot_q4k(void *, void *, uint32_t, void *), dot_q4_0(void *, void *, uint32_t, void *),
        dot_q5_0(void *, void *, uint32_t, void *), dot_q8_0(void *, void *, uint32_t, void *);
K void quant_k(void *, void *, uint32_t, uint32_t);
K void quant_b(void *, void *, void *, uint32_t);
K float tile_k4(void *, void *, uint32_t, void *, void *, void *), tile_k1(void *, void *, uint32_t, void *);
K float tile_b4(void *, void *, uint32_t, void *, void *, void *), tile_b1(void *, void *, uint32_t, void *);
K float tile_o4(void *, void *, uint32_t, void *, void *, void *), tile_o1(void *, void *, uint32_t, void *);
K void panel_16(void *, void *, void *, uint32_t, uint32_t, uint32_t), panel_32(void *, void *, void *, uint32_t, uint32_t, uint32_t);
#define PTILE(n) K void ptile##n(void *, void *, uint32_t, void *, void *, void *)
PTILE(4_4); PTILE(4_1); PTILE(5_4); PTILE(6_4); PTILE(2_4); PTILE(4b_4); PTILE(5b_4);
K void panel_b16(void *, void *, void *, uint32_t, uint32_t, uint32_t);
K void gelu_mul(void *, void *, uint32_t, uint32_t), rmsnorm(void *, void *, void *, uint32_t);
K void dots(void *, void *, uint32_t, void *, uint32_t);

static double now(void) { LARGE_INTEGER a, f; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a); return (double)a.QuadPart / f.QuadPart; }
static double ghz(void) {                       /* a chain of additions takes one cycle each */
    uint64_t n = 5000, x = 0; double t = now();
    __asm__ volatile("1: add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0\n dec %1\n jnz 1b" : "+r"(x), "+r"(n));
    return 5000 * 8 / (now() - t) / 1e9;
}
static int by_size(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
/* Many short runs, each between two measurements of the clock.  Of them the one that only 1 of 20
 * beats: other programs make most of them slower, and an uneven clock a few of them too fast. */
#define TIME(name, macs, call) do { \
    static double c[600]; \
    for (int r = 0; r < 600; r++) { double g = ghz(), t = now(); for (int i = 0; i < 100; i++) { call; } t = now() - t; double h = ghz(); c[r] = t * (g > h ? g : h) * 1e9 / 100; } \
    qsort(c, 600, sizeof *c, by_size); \
    printf("%-12s %8.0f cycles   %6.2f %s\n", name, c[30], (macs) / c[30], "weights per cycle"); } while (0)

int main(void) {
    char *m = _aligned_malloc(1 << 20, 64); memset(m, 0, 1 << 20);
    uint8_t *packed = (uint8_t *)m, *w = (uint8_t *)m + 65536, *ds = w + 65536, *x = ds + 65536, *f = x + 65536, *o = f + 131072, *p = o + 65536;
    for (int i = 0; i < 65536; i++) packed[i] = rand();
    for (int i = 0; i < 16384; i++) ((float *)f)[i] = (rand() % 2001 - 1000) / 500.0f;
    for (int avx = 1; avx >= 0; avx--) {
        use_kernels(avx);
        printf("%s, clock %.2f GHz\n", avx ? "AVX2" : "SSSE3", ghz());
        for (int c = 0; c < 4; c++) quant_k(f + c * 10240, x + c * 3200, 0, 2560);
        unpack_q4k(packed, w, ds, 10);
        arg_r10 = (uint64_t)(x + 9600);
        TIME("tile_k4", 4 * 2560, tile_k4(w, ds, 10, x, x + 3200, x + 6400));
        TIME("tile_k1", 2560, tile_k1(w, ds, 10, x));
        TIME("unpack_q4k", 2560, unpack_q4k(packed, w, ds, 10));
        TIME("dot_q4k", 2560, dot_q4k(packed, 0, 10, x));
        int rows = avx ? 8 : 4;                 /* 5 blocks of so many rows woven together */
        memset(w, 1, rows * 1280);
        TIME("panel_32", rows * 1280, panel_32(w, ds, p, 5, 1280, 480));
        TIME("ptile4_4", 4 * rows * 1280, ptile4_4(p, o, 5, x, x + 3200, x + 6400));
        TIME("ptile4_1", rows * 1280, ptile4_1(p, o, 5, x, 0, 0));
        TIME("ptile5_4", 4 * rows * 1280, ptile5_4(p, o, 5, x, x + 3200, x + 6400));
        TIME("panel_16", rows * 1280, panel_16(w, ds, p, 5, 1280, 480));
        TIME("ptile6_4", 4 * rows * 1280, ptile6_4(p, o, 5, x, x + 3200, x + 6400));
        TIME("ptile2_4", 4 * rows * 1280, ptile2_4(p, o, 5, x, x + 3200, x + 6400));
        TIME("unpack_q6k", 2560, unpack_q6k(packed, w, ds, 10));
        TIME("quant_k", 2560, quant_k(f, x, 0, 2560));
        unpack_q5_0(packed, w, ds, 80);
        for (int c = 0; c < 4; c++) quant_b(f + c * 10240, x + c * 3200, x + c * 3200 + 2560, 2560);
        arg_r11 = 2560;
        TIME("tile_b4", 4 * 2560, tile_b4(w, ds, 80, x, x + 3200, x + 6400));
        TIME("tile_b1", 2560, tile_b1(w, ds, 80, x));
        TIME("tile_o4", 4 * 2560, tile_o4(w, ds, 80, x, x + 3200, x + 6400));
        TIME("tile_o1", 2560, tile_o1(w, ds, 80, x));
        TIME("panel_b16", rows * 1280, panel_b16(w, ds, p, 40, 1280, 320));
        TIME("ptile4b_4", 4 * rows * 1280, ptile4b_4(p, o, 40, x, x + 3200, x + 6400));
        TIME("ptile5b_4", 4 * rows * 1280, ptile5b_4(p, o, 40, x, x + 3200, x + 6400));
        TIME("unpack_q5_0", 2560, unpack_q5_0(packed, w, ds, 80));
        TIME("unpack_q5_1", 2560, unpack_q5_1(packed, w, ds, 80));
        TIME("dot_q4_0", 2560, dot_q4_0(packed, 0, 80, x));
        TIME("dot_q5_0", 2560, dot_q5_0(packed, 0, 80, x));
        TIME("dot_q8_0", 2560, dot_q8_0(packed, 0, 80, x));
        TIME("quant_b", 2560, quant_b(f, x, x + 2560, 2560));
        TIME("gelu_mul", 2560, gelu_mul(o, f, 0, 2560));
        TIME("rmsnorm", 2560, rmsnorm(o, f, f + 10240, 2560));
        TIME("dots", 256 * 16, dots(f, f + 1024, 16, o, 256));
    }
    return 0;
}
