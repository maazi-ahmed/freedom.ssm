/* The tokens of llama.cpp for the texts of a file (a zero byte between them).

       ref_tokens MODEL TEXTS plain|special      a line of numbers for every text
       ref_tokens MODEL -     ends               the tokens that end a reply
       ref_tokens MODEL -     pieces             the text of all tokens, one after the other

   Only the vocabulary of the model is loaded. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)user;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n = llama_vocab_n_tokens(vocab);
    if (!strcmp(argv[3], "ends")) {
        for (int i = 0; i < n; i++)
            if (llama_vocab_is_eog(vocab, i)) printf("%d ", i);
        printf("\n");
        return 0;
    }
    if (!strcmp(argv[3], "pieces")) {
        static char piece[1 << 16];
        for (int i = 0; i < n; i++) {
            int k = llama_token_to_piece(vocab, i, piece, sizeof piece, 0, false);
            if (k > 0) fwrite(piece, 1, k, stdout);
        }
        return 0;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    char *text = malloc(size + 1);
    size = (long)fread(text, 1, size, f);
    text[size] = 0;
    llama_token *out = malloc(sizeof *out * (4 * size + 16));
    for (long at = 0; at < size;) {
        long len = (long)strlen(text + at);
        int k = llama_tokenize(vocab, text + at, len, out, 4 * size + 16, false, !strcmp(argv[3], "special"));
        for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", out[i]);
        printf("\n");
        at += len + 1;
    }
    return 0;
}
