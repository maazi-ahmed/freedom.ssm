// dump_eval MODEL TOKEN...: every step of llama.cpp for the last one of these tokens (the others go first, quietly):
// name, operation, shape, the first six numbers.  For tests/trace.py.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#include "ggml-backend.h"

static bool quiet;

static bool show(struct ggml_tensor *t, bool ask, void *user) {
    (void)user;
    if (ask) return !quiet;
    if (t->type != GGML_TYPE_F32) return true;
    float v[6];
    size_t n = ggml_nelements(t) < 6 ? ggml_nelements(t) : 6;
    if (!ggml_is_contiguous(t)) n = 1;
    ggml_backend_tensor_get(t, v, 0, n * 4);
    printf("%-28s %-12s [%lld %lld %lld]", t->name, ggml_op_desc(t), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2]);
    for (size_t i = 0; i < n; i++) printf(" %.7g", v[i]);
    printf("\n");
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = show;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int i = 2; i < argc; i++) {
        llama_token id = atoi(argv[i]);
        quiet = i + 1 < argc;
        if (llama_decode(ctx, llama_batch_get_one(&id, 1))) return 1;
    }
    return 0;
}
