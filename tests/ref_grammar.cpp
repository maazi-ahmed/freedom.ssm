// What llama.cpp makes of grammars: for tests/grammars.py.
//
//   ref_grammar MODEL JOBS.json > ANSWERS.json
//
// A job is one of these:
//   {"schema": {...}}                            -> {"grammar": text}
//   {"grammar": text, "steps": n, "seed": s}     -> a random walk: {"tokens": [...], "fits": [[how many tokens fit, hash], ...]}
//   {"grammar": text, "texts": [...]}            -> {"texts": [2 = complete, 1 = it can go on, 0 = it does not fit, ...]}
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "log.h"
#include "../src/llama-grammar.h"

uint32_t unicode_cpt_from_utf8(const std::string & utf8, size_t & offset);

static std::string file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// llama.cpp lets a model write bytes that are no characters, such as F0 84 for a character that needs only three bytes, or
// halves of pairs (ED A0).  Freedom does not, so such tokens do not count here.
static bool is_text(const std::string & s) {        // it may end in the middle of a character
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = s[i];
        int len = c < 0x80 ? 1 : c < 0xC2 ? 0 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : c < 0xF5 ? 4 : 0;
        if (len == 0) return false;
        for (int k = 1; k < len && i + k < s.size(); k++) {
            unsigned char d = s[i + k], low = 0x80, high = 0xBF;
            if (k == 1 && c == 0xE0) low = 0xA0;
            if (k == 1 && c == 0xED) high = 0x9F;
            if (k == 1 && c == 0xF0) low = 0x90;
            if (k == 1 && c == 0xF4) high = 0x8F;
            if (d < low || d > high) return false;
        }
        i += len;
    }
    return true;
}
static std::string last_part(const std::string & s) {       // the beginning of a character at the end of a text
    for (size_t k = 1; k <= 3 && k <= s.size(); k++) {
        unsigned char c = s[s.size() - k];
        if (c < 0x80) return "";
        if (c >= 0xC0) return (c < 0xE0 ? 2u : c < 0xF0 ? 3u : 4u) > k ? s.substr(s.size() - k) : "";
    }
    return "";
}

static uint64_t dice;
static uint32_t chance(uint32_t n) {
    dice ^= dice << 13; dice ^= dice >> 7; dice ^= dice << 17;
    return (uint32_t) ((dice >> 16) % n);
}

int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    common_log_set_verbosity_thold(-1);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    std::vector<std::string> piece(n);
    for (int i = 0; i < n; i++) {
        char buf[4096];
        int len = llama_token_to_piece(vocab, i, buf, sizeof buf, 0, true);
        if (len > 0) piece[i].assign(buf, len);
    }
    common_json jobs = common_json::parse(file(argv[2]));
    printf("[");
    bool first = true;
    for (const auto & job : jobs) {
        common_json out = common_json::object();
        try {
            if (job.contains("schema")) {
                out["grammar"] = json_schema_to_grammar(job.at("schema"), true);
            } else {
                std::string text = job.at("grammar").get<std::string>();
                auto * g = llama_grammar_init_impl(vocab, text.c_str(), "root", false, nullptr, 0, nullptr, 0);
                if (!g) throw std::runtime_error("the grammar is refused");
                if (job.contains("texts")) {
                    common_json list = common_json::array();
                    for (const auto & t : job.at("texts")) {
                        std::string s = t.get<std::string>();
                        auto * c = llama_grammar_clone_impl(*g);
                        auto & stacks = llama_grammar_get_stacks(c);
                        size_t at = 0;
                        while (at < s.size() && !stacks.empty()) llama_grammar_accept(c, unicode_cpt_from_utf8(s, at));
                        int r = stacks.empty() ? 0 : 1;
                        for (const auto & stack : stacks) if (stack.empty()) r = 2;
                        list.push_back(r);
                        llama_grammar_free_impl(c);
                    }
                    out["texts"] = list;
                } else {
                    dice = job.at("seed").get<uint64_t>() * 0x9E3779B97F4A7C15ull + 1;
                    int steps = job.at("steps").get<int>();
                    bool by_token = text.find("!<") != std::string::npos;       // any token but some: that need not be text
                    std::string tokens, fits, written;
                    std::vector<llama_token_data> cur(n);
                    double time = 0;
                    for (int step = 0; ; step++) {
                        for (int i = 0; i < n; i++) cur[i] = { i, 0.0f, 0.0f };
                        llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
                        auto since = std::chrono::steady_clock::now();
                        llama_grammar_apply_impl(*g, &arr);
                        time += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - since).count();
                        std::vector<int> good, signs;
                        std::map<unsigned char, std::vector<int>> by;
                        uint64_t h = 0xCBF29CE484222325ull;
                        size_t count = 0;
                        bool can_end = false;
                        std::string part = last_part(written);
                        for (int i = 0; i < n; i++) if (cur[i].logit == 0.0f && (by_token || is_text(part + piece[i]))) {
                            h = (h ^ (uint64_t) i) * 0x100000001B3ull;
                            count++;
                            if (llama_vocab_is_eog(vocab, i)) { can_end = true; continue; }
                            good.push_back(i);
                            by[(unsigned char) piece[i][0]].push_back(i);
                            bool sign = true;
                            for (unsigned char c : piece[i]) if (c > 126 || isalnum(c)) sign = false;
                            if (sign) signs.push_back(i);
                        }
                        char buf[64];
                        snprintf(buf, sizeof buf, "%s[%zu,\"%016llx\"]", step ? "," : "", count, (unsigned long long) h);
                        fits += buf;
                        if (job.contains("show") && job.at("show").get<int>() == step) out["show"] = good;
                        if (step >= steps || good.empty() || (can_end && chance(6) == 0)) break;
                        int t;
                        if (!signs.empty() && chance(5) < 2) t = signs[chance(signs.size())];
                        else {
                            auto it = by.begin();
                            std::advance(it, chance(by.size()));
                            t = it->second[chance(it->second.size())];
                        }
                        llama_grammar_accept_impl(*g, t);
                        snprintf(buf, sizeof buf, "%s%d", step ? "," : "", t);
                        tokens += buf;
                        written += piece[t];
                    }
                    out["tokens"] = common_json::parse("[" + tokens + "]");
                    out["fits"] = common_json::parse("[" + fits + "]");
                    out["text"] = written;
                    out["time"] = (int64_t) time;
                }
                llama_grammar_free_impl(g);
            }
        } catch (const std::exception & e) { out["error"] = std::string(e.what()).substr(0, 400); }
        printf("%s%s", first ? "" : ",\n", out.dump_safe().c_str());
        first = false;
    }
    printf("]\n");
    return 0;
}
