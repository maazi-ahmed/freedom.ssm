/* Reference for the tests: the raw scores of llama.cpp for given tokens.
 *   ref_logits MODEL IDS_FILE OUT_FILE [batch] [threads] [f16|bf16|f32 cache] [repack 0|1] [LoRA adapter]
 * With -DFAST the program is ref_fast: exact caches with the fast attention, which MiniMax M3 needs to choose blocks.
 * Writes one row of floats (the whole vocabulary) per token, like freedom --ids --dump.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)data; if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    int batch = argc > 4 ? atoi(argv[4]) : 64, threads = argc > 5 ? atoi(argv[5]) : 4;
    int f32 = argc > 6 && !strcmp(argv[6], "f32"), bf16 = argc > 6 && !strcmp(argv[6], "bf16"), repack = argc > 7 && atoi(argv[7]);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.use_extra_bufts = repack;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load the model\n"); return 1; }
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    static llama_token ids[131072]; int n = 0;
    FILE *f = fopen(argv[2], "r"); if (!f) return 1;
    while (n < 131072 && fscanf(f, " %d", &ids[n]) == 1) n++;
    fclose(f);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 8 > 256 ? n + 8 : 256; cp.n_batch = cp.n_ubatch = batch;
    cp.n_threads = cp.n_threads_batch = threads; cp.no_perf = true;
    if (f32 || bf16) {      /* the fast attention would convert the cache to F16 anyway */
        cp.type_k = cp.type_v = f32 ? GGML_TYPE_F32 : GGML_TYPE_BF16;
#ifdef FAST
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
#else
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
#endif
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "no context\n"); return 1; }
    if (argc > 8) {
        struct llama_adapter_lora *lora = llama_adapter_lora_init(model, argv[8]); float one = 1;
        if (!lora || llama_set_adapters_lora(ctx, &lora, 1, &one)) { fprintf(stderr, "cannot use the adapter\n"); return 1; }
    }
    f = fopen(argv[3], "wb"); if (!f) return 1;
    struct llama_batch b = llama_batch_init(batch, 0, 1);
    for (int at = 0; at < n; at += batch) {
        b.n_tokens = n - at < batch ? n - at : batch;
        for (int i = 0; i < b.n_tokens; i++) {
            b.token[i] = ids[at + i]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < b.n_tokens; i++) fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, f);
    }
    fclose(f);
    return 0;
}
