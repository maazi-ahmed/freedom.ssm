// What llama.cpp makes of replies: for tests/replies.py.
//
//   ref_chat JOBS.json > ANSWERS.json
//
// JOBS is a list of {template, bos, eos, cases: [{messages, tools, answer, reply, parallel, thinking, choice, continue}]}.  "reply" is the
// text of a model; where there is none, it is what the template writes for the message "answer".
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include "chat.h"
#include "log.h"

static std::string file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    common_log_set_verbosity_thold(-1);
    common_json jobs = common_json::parse(file(argv[1]));
    printf("[");
    bool first_job = true;
    for (const auto & job : jobs) {
        printf(first_job ? "[" : ",\n[");
        first_job = false;
        common_chat_templates_ptr tmpls;
        std::string error;
        try {
            tmpls = common_chat_templates_init(nullptr, file(job.at("template").get<std::string>()), job.at("bos").get<std::string>(), job.at("eos").get<std::string>());
        } catch (const std::exception & e) { error = e.what(); }
        bool first = true;
        for (const auto & c : job.at("cases")) {
            common_json out = common_json::object();
            try {
                if (!error.empty()) throw std::runtime_error("template: " + error);
                common_chat_templates_inputs in;
                in.messages = common_chat_msgs_parse_oaicompat(c.at("messages"));
                if (c.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(c.at("tools"));
                in.parallel_tool_calls = !c.contains("parallel") || c.at("parallel").get<bool>();
                in.enable_thinking = !c.contains("thinking") || c.at("thinking").get<bool>();
                in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
                if (c.contains("continue")) {
                    in.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
                    in.add_generation_prompt = false;
                }
                if (c.contains("choice")) in.tool_choice = common_chat_tool_choice_parse_oaicompat(c.at("choice"), in.tools);
                auto params = common_chat_templates_apply(tmpls.get(), in);
                out["prompt"] = params.prompt.str();
                std::string reply;
                if (c.contains("reply")) reply = c.at("reply").get<std::string>();
                else {
                    auto more = in;
                    common_json list = common_json::array();
                    list.push_back(c.at("answer"));
                    for (auto & m : common_chat_msgs_parse_oaicompat(list)) more.messages.push_back(m);
                    more.add_generation_prompt = false;
                    std::string a = params.prompt.str(), b = common_chat_templates_apply(tmpls.get(), more).prompt.str();
                    size_t n = 0;
                    while (n < a.size() && n < b.size() && a[n] == b[n]) n++;
                    if (n < a.size()) {     // the prompt goes on with something else: a reply begins with a whole mark
                        size_t k = n;
                        auto open = [&](size_t i) { return b[i] == '<' || b[i] == '['; };
                        while (k > 0 && k < b.size() && n - k < 40 && !open(k) && (unsigned char) b[k - 1] > ' ' && b[k - 1] != '>' && b[k - 1] != ']') k--;
                        if (k < b.size() && open(k)) n = k;
                        out["cut"] = a.substr(n);
                    }
                    reply = b.substr(n);
                }
                out["reply"] = reply;
                out["begin"] = params.generation_prompt;
                common_chat_parser_params pp(params);
                pp.parser = params.parser;
                auto msg = common_chat_parse(common_chat_input(reply), false, pp);
                out["message"] = msg.to_json_oaicompat();
                if (c.contains("grammar")) { out["grammar"] = params.grammar; out["lazy"] = params.grammar_lazy; }
            } catch (const std::exception & e) { out["error"] = std::string(e.what()).substr(0, 300); }
            printf("%s%s", first ? "" : ",\n", out.dump_safe().c_str());
            first = false;
        }
        printf("]");
    }
    printf("]\n");
    return 0;
}
