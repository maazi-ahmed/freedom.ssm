/* Reference for the tests: T5 of llama.cpp.
 *   ref_t5 MODEL IDS_FILE OUT_FILE [batch] [tokens to write]
 * The encoder reads the ids, then the decoder reads the same ones, and a row of scores for each token goes into the
 * file.  With a number of tokens to write the decoder begins with its start token instead and takes the best token
 * every time; the tokens are printed.
 */
#include <stdio.h>
#include <stdlib.h>
#include "llama.h"
static void quiet(enum ggml_log_level l, const char *t, void *d) { (void)d; if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }
static llama_token ids[131072];
static int step(struct llama_context *ctx, struct llama_batch *b, const llama_token *t, int n, int at, int encode) {
    b->n_tokens = n;
    for (int i = 0; i < n; i++) { b->token[i] = t[i]; b->pos[i] = at + i; b->n_seq_id[i] = 1; b->seq_id[i][0] = 0; b->logits[i] = 1; }
    return encode ? llama_encode(ctx, *b) : llama_decode(ctx, *b);
}
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    int batch = argc > 4 ? atoi(argv[4]) : 32, more = argc > 5 ? atoi(argv[5]) : 0, n = 0;
    llama_log_set(quiet, NULL); llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = 0;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "cannot load the model\n"); return 1; }
    const struct llama_vocab *v = llama_model_get_vocab(m); int n_vocab = llama_vocab_n_tokens(v);
    FILE *f = fopen(argv[2], "r"); if (!f) return 1;
    while (n < 131072 && fscanf(f, " %d", &ids[n]) == 1) n++;
    fclose(f);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = n + more + 8 > 256 ? n + more + 8 : 256; cp.n_threads = cp.n_threads_batch = 1; cp.no_perf = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(m, cp); if (!ctx) return 1;
    struct llama_batch b = llama_batch_init(cp.n_batch, 0, 1);
    if (step(ctx, &b, ids, n, 0, 1)) { fprintf(stderr, "encode failed\n"); return 1; }
    if (more) {
        llama_token t = llama_model_decoder_start_token(m); if (t < 0) t = llama_vocab_bos(v);
        for (int i = 0; i < more; i++) {
            if (step(ctx, &b, &t, 1, i, 0)) return 1;
            float *s = llama_get_logits_ith(ctx, 0); int best = 0;
            for (int j = 1; j < n_vocab; j++) if (s[j] > s[best]) best = j;
            t = best; printf("%d ", t); if (llama_vocab_is_eog(v, t)) break;
        }
        printf("\n"); return 0;
    }
    f = fopen(argv[3], "wb"); if (!f) return 1;
    for (int at = 0; at < n; at += batch) {
        int k = n - at < batch ? n - at : batch;
        if (step(ctx, &b, ids + at, k, at, 0)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < k; i++) fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, f);
    }
    fclose(f); return 0;
}
