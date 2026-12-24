/* Makes a small model with random weights for one architecture, with llama.cpp's
 * public interface: it knows which tensors every architecture has.
 *   tiny META.gguf OUT.gguf SEED
 * META.gguf holds only metadata; tests/archs.py writes it.  To build it, with L = the
 * folder of llama.cpp and B = the one with its libraries:
 *   gcc -O2 -I$L/include -I$L/ggml/include tiny.c -o tiny.exe $B/llama.dll $B/ggml-base.dll $B/ggml.dll -lm
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

static struct gguf_context *meta;
static unsigned long long state;
static double uniform(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return ((state >> 11) + 0.5) / 9007199254740992.0;
}
static double normal(void) { return sqrt(-2 * log(uniform())) * cos(6.283185307179586 * uniform()); }

static void fill(struct ggml_tensor *t, void *data) {
    state = *(unsigned long long *)data;
    for (const char *p = t->name; *p; p++) state = (state ^ (unsigned char)*p) * 1099511628211ULL;
    if (!state) state = 1;
    for (int i = 0; i < 8; i++) uniform();
    long long n = ggml_nelements(t);
    int bias = strstr(t->name, ".bias") != NULL, vector = ggml_n_dims(t) == 1;
    int norm = strstr(t->name, "norm") && !bias, ssm_a = strstr(t->name, "ssm_a") != NULL && !strstr(t->name, "alpha");
    int freqs = strstr(t->name, "rope_f") != NULL, scale = strstr(t->name, "scale") != NULL && !bias;
    double spread = vector || bias ? 0.1 : 1.0 / sqrt((double)t->ne[0]);
    if (strstr(t->name, "token_embd")) spread = 1;
    float *v = malloc(n * 4);
    for (long long i = 0; i < n; i++) {
        double x = normal() * spread;
        if (ssm_a) x = -fabs(normal());
        else if (freqs) x = 1 + 3 * uniform();
        else if (norm || scale) x = 1 + 0.2 * normal();
        v[i] = (float)x;
    }
    struct ggml_tensor copy = *t;           /* the same without the memory of the library */
    copy.buffer = NULL; copy.view_src = NULL; copy.data = v;
    if (t->type != GGML_TYPE_F32) {
        copy.data = malloc(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, v, copy.data, 0, n / t->ne[0], t->ne[0], NULL);
    }
    ggml_backend_tensor_set(t, copy.data, 0, ggml_nbytes(t));
    if (gguf_find_tensor(meta, t->name) < 0) gguf_add_tensor(meta, &copy);
}

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)data; if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    unsigned long long seed = strtoull(argv[3], NULL, 10) * 2654435761ULL + 88172645463325252ULL;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct gguf_init_params gp = { .no_alloc = true, .ctx = NULL };
    struct gguf_context *given = gguf_init_from_file(argv[1], gp);
    meta = gguf_init_from_file(argv[1], gp);
    if (!meta || !given) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_init_from_user(given, fill, &seed, mp);
    if (!model) { fprintf(stderr, "no model\n"); return 1; }
    return !gguf_write_to_file(meta, argv[2], false);
}
