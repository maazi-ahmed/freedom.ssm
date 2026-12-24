// reference: MODEL IDS_FILE LENGTH STEPS EPS BLOCK ALGORITHM SEED TEMP TOP_K TOP_P -> the tokens behind the ids, one per line
#include "diffusion.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
static void quiet(enum ggml_log_level, const char *, void *) {}
int main(int c, char ** v) {
    if (c < 12) return 2;
    llama_log_set(quiet, nullptr); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
    std::vector<llama_token> ids; FILE * f = fopen(v[2], "r"); int x; while (fscanf(f, "%d", &x) == 1) ids.push_back(x); fclose(f);
    int len = atoi(v[3]);
    auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = len; cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(m, cp); if (!ctx) return 1;
    diffusion_params p; p.steps = atoi(v[4]); p.eps = atof(v[5]); p.block_length = atoi(v[6]);
    p.schedule = p.block_length ? DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED : DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED;
    p.algorithm = (diffusion_algorithm) atoi(v[7]); p.seed = atoi(v[8]); p.temperature = atof(v[9]); p.top_k = atoi(v[10]); p.top_p = atof(v[11]);
    char s[8]; p.shift_logits = llama_model_meta_val_str(m, "diffusion.shift_logits", s, sizeof s) < 0 || std::string(s) == "true";
    p.mask_token_id = llama_vocab_mask(llama_model_get_vocab(m)); p.max_length = len;
    std::vector<llama_token> out(len); int n = 0;
    diffusion_generate(ctx, ids.data(), out.data(), ids.size(), p, n);
    for (int i = ids.size(); i < n; i++) printf("%d\n", out[i]);
}
