/* Reference for the tests: the vectors of llama.cpp for a text of given tokens.
 *   ref_embed MODEL IDS_FILE OUT_FILE [none|mean|cls|last|rank] [threads] [f32|bf16 cache]
 * Writes the floats as they come out of the model, like freedom embed --ids --dump: one vector, or one for
 * every token, or the scores of a model that judges documents.  A T5 encoder is asked with llama_encode, where
 * every token sees all the others; llama_decode would let it look backwards only.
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
    const char *names[] = {"none", "mean", "cls", "last", "rank"};
    int pooling = -1, threads = argc > 5 ? atoi(argv[5]) : 4;
    for (int i = 0; argc > 4 && i < 5; i++) if (!strcmp(argv[4], names[i])) pooling = i;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.use_extra_bufts = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load the model\n"); return 1; }

    static llama_token ids[131072]; int n = 0;
    FILE *f = fopen(argv[2], "r"); if (!f) return 1;
    while (n < 131072 && fscanf(f, " %d", &ids[n]) == 1) n++;
    fclose(f);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = n + 8 > 256 ? n + 8 : 256;
    cp.n_threads = cp.n_threads_batch = threads; cp.no_perf = true;
    cp.embeddings = true; cp.pooling_type = (enum llama_pooling_type)pooling;
    if (argc > 6) {
        cp.type_k = cp.type_v = !strcmp(argv[6], "f32") ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "no context\n"); return 1; }
    struct llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) {
        b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    int encodes = llama_model_has_encoder(model) && !llama_model_has_decoder(model);
    if (encodes ? llama_encode(ctx, b) : llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    pooling = llama_pooling_type(ctx);
    int width = pooling == LLAMA_POOLING_TYPE_RANK ? (int)llama_model_n_cls_out(model) : llama_model_n_embd_out(model);
    f = fopen(argv[3], "wb"); if (!f) return 1;
    if (pooling == LLAMA_POOLING_TYPE_NONE) for (int i = 0; i < n; i++) fwrite(llama_get_embeddings_ith(ctx, i), 4, width, f);
    else fwrite(llama_get_embeddings_seq(ctx, 0), 4, width, f);
    fclose(f);
    return 0;
}
