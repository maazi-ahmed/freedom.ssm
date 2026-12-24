/* The speed of llama.cpp, measured like "freedom bench": the time of every single step.
 *   ref_speed MODEL [read 128] [write 32] [batch 64] [threads 4] [repack 1] [rest 0]
 * The best step hardly suffers from other programs, a short quiet moment is enough for it.
 * rest: seconds between loading and measuring, because loading heats the processor.
 */
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#include "llama.h"

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)data; if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static double ms(void) {
    LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return 1e3 * (double)c.QuadPart / (double)f.QuadPart;
}

static int by_size(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}

static void show(const char *what, double *t, int n) {
    if (!n) return;
    qsort(t, n, sizeof *t, by_size);
    printf("[per token %s: median %.1f ms, best %.1f ms]\n", what, t[n / 2], t[0]);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int read = argc > 2 ? atoi(argv[2]) : 128, write = argc > 3 ? atoi(argv[3]) : 32;
    int batch = argc > 4 ? atoi(argv[4]) : 64, threads = argc > 5 ? atoi(argv[5]) : 4;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.use_extra_bufts = argc > 6 ? atoi(argv[6]) : 1;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load the model\n"); return 1; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = read + write + 8 > 512 ? read + write + 8 : 512; cp.n_batch = cp.n_ubatch = batch;
    cp.n_threads = cp.n_threads_batch = threads; cp.no_perf = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "no context\n"); return 1; }

    if (argc > 7) Sleep(1000 * atoi(argv[7]));

    static double t[4096]; int n = 0;
    struct llama_batch b = llama_batch_init(batch, 0, 1);
    for (int at = -1; at < read + write;) {             /* at -1: one token to warm up */
        int count = at < 0 || at >= read ? 1 : read - at < batch ? read - at : batch;
        b.n_tokens = count;
        for (int i = 0; i < count; i++) {
            b.token[i] = 1000 + (at + i) % 5000; b.pos[i] = at < 0 ? 0 : at + i;
            b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == count - 1;
        }
        double since = ms();
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        llama_get_logits_ith(ctx, count - 1);
        double took = (ms() - since) / count;
        if (at < 0) { llama_memory_clear(llama_get_memory(ctx), true); at = 0; continue; }
        if (n < 4096) t[n++] = took;
        at += count;
        if (at == read) { show("read", t, n); n = 0; }
    }
    show("written", t, n);
    return 0;
}
