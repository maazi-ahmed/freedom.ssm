/* Reference for the tests of pictures (tests/vision.py): what llama.cpp's mtmd makes of one.
 *   ref_vision MODEL MMPROJ PICTURE BEFORE_IDS AFTER_IDS OUT_VEC OUT_SCORES
 * OUT_VEC: two 32-bit numbers (vectors, width) and the floats that come out of the projector.
 * OUT_SCORES: the scores after every token of BEFORE, every place of the picture and every token of AFTER,
 * read as llama.cpp reads them: the places of a picture in one batch in which each of them sees all of them.
 * Built against upstream's tools/mtmd and libllama:
 *   g++ -O1 -IU/include -IU/ggml/include -IU/tools/mtmd -x c++ tests/ref_vision.c libmtmd.a -lllama -lggml -lggml-base
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)data; if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static int ids_of(const char *path, llama_token *ids) {
    int n = 0;
    FILE *f = fopen(path, "r"); if (!f) exit(1);
    while (n < 4096 && fscanf(f, " %d", &ids[n]) == 1) n++;
    fclose(f);
    return n;
}

static void scores(struct llama_context *ctx, int n, int vocab, FILE *out) {
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), 4, vocab, out);
}

int main(int argc, char **argv) {
    if (argc != 8) return 2;
    llama_log_set(quiet, NULL);
    mtmd_helper_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.use_extra_bufts = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load the model\n"); return 1; }
    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = false; vp.print_timings = false; vp.n_threads = 4; vp.warmup = false;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;     // (its keys and values would be F16)
    mtmd_context *vision = mtmd_init_from_file(argv[2], model, vp);
    if (!vision) { fprintf(stderr, "cannot load the projector\n"); return 1; }

    struct mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    struct mtmd_helper_bitmap_wrapper picture = mtmd_helper_bitmap_init_from_file(vision, argv[3], false, opt);
    if (!picture.bitmap) { fprintf(stderr, "cannot read the picture\n"); return 1; }
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    mtmd_input_text text = {mtmd_default_marker(), strlen(mtmd_default_marker()), false, true};
    const mtmd_bitmap *bitmaps[1] = {picture.bitmap};
    if (mtmd_tokenize(vision, chunks, &text, bitmaps, 1)) { fprintf(stderr, "cannot place the picture\n"); return 1; }
    const mtmd_input_chunk *image = NULL;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++)
        if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE)
            image = mtmd_input_chunks_get(chunks, i);
    if (!image || mtmd_encode_chunk(vision, image)) { fprintf(stderr, "cannot encode the picture\n"); return 1; }
    int n_image = (int)mtmd_input_chunk_get_n_tokens(image);
    int width = llama_model_n_embd_inp(model);
    float *embd = mtmd_get_output_embd(vision);
    FILE *out = fopen(argv[6], "wb"); if (!out) return 1;
    fwrite(&n_image, 4, 1, out); fwrite(&width, 4, 1, out);
    fwrite(embd, 4, (size_t)n_image * width, out);
    fclose(out);

    static llama_token before[4096], after[4096];
    int nb = ids_of(argv[4], before), na = ids_of(argv[5], after);
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4; cp.no_perf = true;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    out = fopen(argv[7], "wb"); if (!out) return 1;
    struct llama_batch batch = llama_batch_init(1024, 0, 1);
    struct llama_batch vectors = llama_batch_init(1024, width, 1);
    const mtmd_image_tokens *img_toks = mtmd_input_chunk_get_tokens_image(image);
    bool use_mrope = mtmd_decode_use_mrope(vision);
    bool non_causal = mtmd_decode_use_non_causal(vision, image);
    static llama_pos pos4[4 * 4096];
    int pos = 0;
    for (int part = 0; part < 3; part++) {
        int n = part == 0 ? nb : part == 1 ? n_image : na;
        struct llama_batch *b = part == 1 ? &vectors : &batch;
        if (!n) continue;
        b->n_tokens = n;
        if (part == 1 && use_mrope) {
            b->pos = pos4;
            for (int i = 0; i < n; i++) {
                struct mtmd_decoder_pos dp = mtmd_image_tokens_get_decoder_pos(img_toks, pos, i);
                pos4[i]         = dp.t;
                pos4[i + n]     = dp.y;
                pos4[i + n * 2] = dp.x;
                pos4[i + n * 3] = dp.z;
                b->n_seq_id[i] = 1; b->seq_id[i][0] = 0; b->logits[i] = 1;
            }
        } else {
            for (int i = 0; i < n; i++) {
                if (part != 1) b->token[i] = part == 0 ? before[i] : after[i];
                b->pos[i] = pos + i; b->n_seq_id[i] = 1; b->seq_id[i][0] = 0; b->logits[i] = 1;
            }
        }
        if (part == 1) memcpy(b->embd, embd, (size_t)n * width * 4);
        llama_set_causal_attn(ctx, !(part == 1 && non_causal));
        if (llama_decode(ctx, *b)) { fprintf(stderr, "cannot read the tokens\n"); return 1; }
        scores(ctx, n, vocab, out);
        pos += part == 1 ? (int)mtmd_input_chunk_get_n_pos(image) : n;
    }
    fclose(out);
    return 0;
}
