/* The choices llama.cpp makes, for tests/sampling.py:  ref_sample CASES.txt
 * A case is a line of numbers, a line of scores and a line with the tokens before. */
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    FILE * f = fopen(argv[argc - 1], "r");
    int n, nh, draws;
    if (!f) return 1;
    while (fscanf(f, "%d %d %d", &n, &nh, &draws) == 3) {
        float temp, top_p, min_p, typ, sigma, xp, xt, dr, de, rep, pres, freq, dry, dbase, tau, eta;
        int top_k, last_n, dlen, dlast, miro, keep;
        unsigned seed;
        if (fscanf(f, "%f %d %f %f %f %f %f %f %f %f %d %f %f %f %f %f %d %d %d %f %f %d %u", &temp, &top_k, &top_p, &min_p, &typ, &sigma,
                   &xp, &xt, &dr, &de, &last_n, &rep, &pres, &freq, &dry, &dbase, &dlen, &dlast, &miro, &tau, &eta, &keep, &seed) != 23) return 2;
        float * scores = malloc(n * sizeof(float));
        llama_token_data * data = malloc(n * sizeof(*data));
        for (int i = 0; i < n; i++) if (fscanf(f, "%f", &scores[i]) != 1) return 3;
        struct llama_sampler * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (miro == 0) {
            llama_sampler_chain_add(c, llama_sampler_init_penalties(n, last_n, rep, freq, pres));
            llama_sampler_chain_add(c, llama_sampler_init_dry(NULL, dry, dbase, dlen, dlast, NULL, 0));
            llama_sampler_chain_add(c, llama_sampler_init_top_n_sigma(sigma));
            llama_sampler_chain_add(c, llama_sampler_init_top_k(top_k));
            llama_sampler_chain_add(c, llama_sampler_init_typical(typ, keep));
            llama_sampler_chain_add(c, llama_sampler_init_top_p(top_p, keep));
            llama_sampler_chain_add(c, llama_sampler_init_min_p(min_p, keep));
            llama_sampler_chain_add(c, llama_sampler_init_xtc(xp, xt, keep, seed));
            llama_sampler_chain_add(c, llama_sampler_init_temp_ext(temp, dr, de));
            llama_sampler_chain_add(c, temp == 0 && dr == 0 ? llama_sampler_init_greedy() : llama_sampler_init_dist(seed));
        } else {
            llama_sampler_chain_add(c, llama_sampler_init_temp(temp));
            llama_sampler_chain_add(c, miro == 1 ? llama_sampler_init_mirostat(n, seed, tau, eta, 100)
                                                 : llama_sampler_init_mirostat_v2(seed, tau, eta));
        }
        for (int i = 0; i < nh; i++) {
            int t;
            if (fscanf(f, "%d", &t) != 1) return 4;
            llama_sampler_accept(c, t);
        }
        for (int d = 0; d < draws; d++) {
            for (int i = 0; i < n; i++) { data[i].id = i; data[i].logit = scores[i]; data[i].p = 0; }
            llama_token_data_array a = { data, (size_t) n, -1, false };
            llama_sampler_apply(c, &a);
            int t = a.data[a.selected].id;
            llama_sampler_accept(c, t);
            printf("%d ", t);
        }
        printf("\n");
        llama_sampler_free(c);
        free(scores);
        free(data);
    }
    return 0;
}
