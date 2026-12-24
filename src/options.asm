; ======================================================================
; options.asm - the command line
;
; The names are those of llama.cpp wherever it has the same thing, so that
; its command lines work here too.
; ======================================================================

section .bss
        alignb  8
opt_model       resq 1
opt_hf          resq 1                  ; a repository on Hugging Face, with :QUANT or without
opt_hf_file     resq 1
opt_hf_token    resq 1
opt_models_dir  resq 1
opt_prompt      resq 1
opt_prompt_file resq 1
opt_system      resq 1
opt_system_file resq 1
opt_stop        resq 1
opt_alias       resq 1
opt_host        resq 1
opt_api_key     resq 1
opt_search      resq 1
opt_remove      resq 1
opt_tokenize    resq 1
opt_detokenize  resq 1
opt_ids         resq 1
opt_dump        resq 1
opt_help        resd 1
opt_version     resd 1
opt_info        resd 1
opt_raw         resd 1
opt_bench       resd 1
opt_output      resq 1                  ; --output: the form of the table of bench
opt_special     resd 1
opt_list        resd 1
opt_devices     resd 1
opt_pull        resd 1
opt_run         resd 1                  ; in this window, even without a model
opt_serve       resd 1
opt_open        resd 1
opt_no_open     resd 1
opt_offline     resd 1
opt_no_autoload resd 1
opt_props       resd 1
                resd 1
opt_nothing     resq 1                  ; for options that change nothing here
opt_keep        resd 1                  ; --keep: tokens of the start that --context-shift leaves, -1 = all
opt_shift       resd 1                  ; --context-shift
opt_split       resq 1                  ; --split-mode
opt_main_gpu    resq 1                  ; --main-gpu
opt_cors_origins resq 1
opt_cors_methods resq 1
opt_cors_headers resq 1
opt_cors_credentials resd 1
                resd 1

section .data
        align   8, db 0
opt_ctx         dd 0                    ; 0 = as much as fits, see choose_context
opt_batch       dd -1                   ; tokens of a batch, -1 = 64, or 512 with a graphics processor
opt_threads     dd 0
opt_read        dd 512
opt_port        dd 0                    ; 0 = 8137, or the next one that is free
opt_budget      dd -1                   ; tokens for thoughts, -1 = no limit
opt_cache_ram   dd CACHE_RAM_AUTO       ; --cache-ram: millions of bytes for texts put aside, -1 = no limit
opt_ping        dd 30                   ; seconds without any data, then a stream gets a sign of life

section .rdata

OK_INT          equ 1
OK_FLOAT        equ 2
OK_TEXT         equ 3
OK_FLAG         equ 4
OK_LONG         equ 5
OK_ZERO         equ 6                   ; a flag that sets 0
OK_SKIP         equ 7                   ; known to llama.cpp, without meaning here: a flag,
OK_SKIP_VALUE   equ 8                   ;   or with a value
OK_CALL         equ 9                   ; the function gets the value

%macro OPT 3-*                          ; kind, variable, names
        dd      %1, %2
  %rotate 2
  %rep %0-2
        db      %1, 0
    %rotate 1
  %endrep
        db      0
%endmacro

option_table:
        OPT     OK_TEXT,  opt_model,       "-m", "--model"
        OPT     OK_TEXT,  opt_hf,          "-hf", "-hfr", "--hf-repo"
        OPT     OK_TEXT,  opt_hf_file,     "-hff", "--hf-file"
        OPT     OK_TEXT,  opt_hf_token,    "-hft", "--hf-token"
        OPT     OK_TEXT,  opt_models_dir,  "--models-dir"
        OPT     OK_FLAG,  opt_list,        "-cl", "--cache-list", "--list"
        OPT     OK_TEXT,  opt_search,      "--search"
        OPT     OK_FLAG,  opt_pull,        "--pull"
        OPT     OK_FLAG,  opt_run,         "--run"
        OPT     OK_FLAG,  opt_offline,     "--offline"
        OPT     OK_TEXT,  opt_prompt,      "-p", "--prompt"
        OPT     OK_TEXT,  opt_prompt_file, "-f", "--file"
        OPT     OK_TEXT,  opt_system,      "-sys", "--system-prompt"
        OPT     OK_TEXT,  opt_system_file, "-sysf", "--system-prompt-file"
        OPT     OK_FLAG,  opt_raw,         "--raw", "-no-cnv", "--no-conversation"
        OPT     OK_FLAG,  opt_special,     "--special", "-sp"
        OPT     OK_TEXT,  opt_stop,        "-r", "--reverse-prompt"
        OPT     OK_CALL,  predict_option,   "-n", "--predict", "--n-predict", "--max-tokens"
        OPT     OK_INT,   opt_sp+SMP.reuse, "--cache-reuse"
        OPT     OK_INT,   opt_ctx,         "-c", "--ctx-size"
        OPT     OK_CALL,  batch_option,    "-b", "--batch-size", "-ub", "--ubatch-size"
        OPT     OK_CALL,  threads_option,  "-t", "--threads"
        OPT     OK_TEXT,  opt_output,      "-o", "--output"
        OPT     OK_TEXT,  opt_clients,     "--clients"
        OPT     OK_INT,   opt_requests,    "--requests", "--num-prompts"
        OPT     OK_TEXT,  opt_kv,          "--kv"
        OPT     OK_TEXT,  opt_ngl,         "-ngl", "--gpu-layers", "--n-gpu-layers"
        OPT     OK_TEXT,  opt_shares,      "-ts", "--tensor-split"
        OPT     OK_FLAG,  opt_gpu_check,   "--gpu-check"
        OPT     OK_FLAG,  opt_gpu_list,    "--gpu-list"
        OPT     OK_FLAG,  opt_gpu_apart,   "--gpu-apart"
        OPT     OK_FLAG,  opt_no_coop,     "--no-coopmat"
        OPT     OK_INT,   opt_tiles,       "--tiles-from"
        OPT     OK_FLAG,  opt_gpu_times,   "--gpu-times"
        OPT     OK_INT,   opt_gpu_memory,  "--gpu-memory"
        OPT     OK_TEXT,  opt_dev,         "-dev", "--device"
        OPT     OK_TEXT,  opt_cpu,         "--cpu"
        ; the choice of words
        OPT     OK_LONG,  opt_sp+SMP.seed,  "-s", "--seed"
        OPT     OK_FLOAT, opt_sp+SMP.temp,  "--temp", "--temperature"
        OPT     OK_INT,   opt_sp+SMP.top_k, "--top-k"
        OPT     OK_FLOAT, opt_sp+SMP.top_p, "--top-p"
        OPT     OK_FLOAT, opt_sp+SMP.min_p, "--min-p"
        OPT     OK_FLOAT, opt_sp+SMP.typ_p, "--typical", "--typical-p"
        OPT     OK_FLOAT, opt_sp+SMP.sigma, "--top-nsigma", "--top-n-sigma"
        OPT     OK_FLOAT, opt_sp+SMP.xtc_p, "--xtc-probability"
        OPT     OK_FLOAT, opt_sp+SMP.xtc_t, "--xtc-threshold"
        OPT     OK_FLOAT, opt_sp+SMP.dyn_range, "--dynatemp-range"
        OPT     OK_FLOAT, opt_sp+SMP.dyn_exp, "--dynatemp-exp"
        OPT     OK_INT,   opt_sp+SMP.last_n, "--repeat-last-n"
        OPT     OK_FLOAT, opt_sp+SMP.repeat, "--repeat-penalty"
        OPT     OK_FLOAT, opt_sp+SMP.present, "--presence-penalty"
        OPT     OK_FLOAT, opt_sp+SMP.often, "--frequency-penalty"
        OPT     OK_FLOAT, opt_sp+SMP.dry,   "--dry-multiplier"
        OPT     OK_FLOAT, opt_sp+SMP.dry_base, "--dry-base"
        OPT     OK_INT,   opt_sp+SMP.dry_len, "--dry-allowed-length"
        OPT     OK_INT,   opt_sp+SMP.dry_last, "--dry-penalty-last-n"
        OPT     OK_INT,   opt_sp+SMP.miro,  "--mirostat"
        OPT     OK_FLOAT, opt_sp+SMP.miro_tau, "--mirostat-ent"
        OPT     OK_FLOAT, opt_sp+SMP.miro_eta, "--mirostat-lr"
        OPT     OK_FLAG,  opt_sp+SMP.no_eos, "--ignore-eos"
        OPT     OK_TEXT,  opt_grammar,     "--grammar"
        OPT     OK_TEXT,  opt_grammar_file, "--grammar-file"
        OPT     OK_TEXT,  opt_schema,      "-j", "--json-schema"
        OPT     OK_TEXT,  opt_schema_file, "-jf", "--json-schema-file"
        ; conversations
        OPT     OK_TEXT,  opt_template_text, "--chat-template"
        OPT     OK_TEXT,  opt_template,    "--chat-template-file"
        OPT     OK_TEXT,  opt_kwargs,      "--chat-template-kwargs"
        OPT     OK_TEXT,  opt_hints,       "--prompt-hints"
        OPT     OK_FLAG,  opt_no_prefill,  "--no-prefill-assistant"
        OPT     OK_ZERO,  opt_no_prefill,  "--prefill-assistant"
        OPT     OK_TEXT,  opt_think,       "-rea", "--reasoning"
        OPT     OK_TEXT,  opt_effort,      "--reasoning-effort"
        OPT     OK_TEXT,  opt_think_form,  "--reasoning-format"
        OPT     OK_INT,   opt_budget,      "--reasoning-budget"
        ; the server
        OPT     OK_FLAG,  opt_serve,       "--serve", "--server"
        OPT     OK_TEXT,  opt_host,        "--host"
        OPT     OK_INT,   opt_port,        "--port"
        OPT     OK_TEXT,  opt_api_key,     "--api-key"
        OPT     OK_TEXT,  opt_cors_origins, "--cors-origins"
        OPT     OK_TEXT,  opt_cors_methods, "--cors-methods"
        OPT     OK_TEXT,  opt_cors_headers, "--cors-headers"
        OPT     OK_FLAG,  opt_cors_credentials, "--cors-credentials"
        OPT     OK_ZERO,  opt_cors_credentials, "--no-cors-credentials"
        ; several computers
        OPT     OK_TEXT,  opt_workers,     "--workers", "--rpc"
        OPT     OK_TEXT,  opt_key,         "--key"
        OPT     OK_TEXT,  opt_alias,       "-a", "--alias"
        OPT     OK_FLAG,  opt_open,        "--open"
        OPT     OK_FLAG,  opt_no_open,     "--no-open", "--no-browser"
        OPT     OK_FLAG,  opt_no_autoload, "--no-models-autoload"
        OPT     OK_INT,   opt_ping,        "--sse-ping-interval"
        OPT     OK_FLAG,  opt_props,       "--props"
        OPT     OK_INT,   opt_parallel,    "-np", "--parallel"
        OPT     OK_FLAG,  opt_unified,     "-kvu", "--kv-unified"
        OPT     OK_ZERO,  opt_unified,     "-no-kvu", "--no-kv-unified"
        OPT     OK_INT,   opt_share,       "--prompt-share"
        OPT     OK_FLAG,  opt_no_slots,    "--no-slots"
        OPT     OK_ZERO,  opt_no_slots,    "--slots"
        OPT     OK_TEXT,  opt_slot_path,   "--slot-save-path"
        OPT     OK_INT,   opt_cache_ram,   "-cram", "--cache-ram"
        OPT     OK_FLAG,  opt_no_cache,    "--no-cache-prompt"
        OPT     OK_ZERO,  opt_no_cache,    "--cache-prompt"
        OPT     OK_FLAG,  opt_spm_infill,  "--spm-infill"
        ; guesses that make writing faster
        OPT     OK_CALL,  lora_option,     "--lora"
        OPT     OK_CALL,  lora_scaled_option, "--lora-scaled"
        OPT     OK_FLAG,  opt_lora_wait,   "--lora-init-without-apply"
        OPT     OK_TEXT,  opt_spec,        "--spec-type"
        OPT     OK_TEXT,  opt_draft,       "-md", "--model-draft", "--spec-draft-model"
        OPT     OK_TEXT,  opt_draft_hf,    "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"
        OPT     OK_TEXT,  opt_ngl_draft,   "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl"
        OPT     OK_TEXT,  opt_dev_draft,   "-devd", "--device-draft", "--spec-draft-device"
        OPT     OK_INT,   opt_draft_max,   "--draft-max", "--draft", "--draft-n", "--spec-draft-n-max"
        OPT     OK_INT,   opt_draft_min,   "--draft-min", "--draft-n-min", "--spec-draft-n-min"
        OPT     OK_FLOAT, opt_draft_p,     "--draft-p-min", "--spec-draft-p-min"
        OPT     OK_INT,   opt_ng_n,        "--spec-ngram-size-n", "--spec-ngram-simple-size-n", "--spec-ngram-map-k-size-n", "--spec-ngram-map-k4v-size-n"
        OPT     OK_INT,   opt_ng_m,        "--spec-ngram-size-m", "--spec-ngram-simple-size-m", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k4v-size-m"
        OPT     OK_INT,   opt_ng_hits,     "--spec-ngram-min-hits", "--spec-ngram-simple-min-hits", "--spec-ngram-map-k-min-hits", "--spec-ngram-map-k4v-min-hits"
        OPT     OK_INT,   opt_mod_n,       "--spec-ngram-mod-n-match"
        OPT     OK_INT,   opt_mod_max,     "--spec-ngram-mod-n-max"
        OPT     OK_INT,   opt_mod_min,     "--spec-ngram-mod-n-min"
        ; models that fill in blanks
        OPT     OK_INT,   opt_df_steps,    "--diffusion-steps"
        OPT     OK_FLOAT, opt_df_eps,      "--diffusion-eps"
        OPT     OK_INT,   opt_df_block,    "--diffusion-block-length"
        OPT     OK_INT,   opt_df_algo,     "--diffusion-algorithm"
        OPT     OK_FLAG,  opt_df_show,     "--diffusion-visual"
        ; vectors for texts
        OPT     OK_TEXT,  opt_pooling,     "--pooling"
        OPT     OK_TEXT,  opt_attention,   "--attention"
        OPT     OK_FLAG,  opt_rerank,      "--reranking", "--rerank"
        OPT     OK_INT,   opt_norm,        "--embd-normalize"
        OPT     OK_TEXT,  opt_vec_form,    "--embd-output-format"
        OPT     OK_TEXT,  opt_vec_cut,     "--embd-separator"
        OPT     OK_TEXT,  opt_pair_cut,    "--cls-separator"
        ; looking and measuring
        OPT     OK_FLAG,  opt_info,        "--info"
        OPT     OK_FLAG,  opt_bench,       "--bench"
        OPT     OK_INT,   opt_read,        "--read"
        OPT     OK_TEXT,  opt_tokenize,    "--tokenize"
        OPT     OK_TEXT,  opt_detokenize,  "--detokenize"
        OPT     OK_TEXT,  opt_render,      "--render"
        OPT     OK_TEXT,  opt_replies,     "--replies"
        OPT     OK_TEXT,  opt_grammars,    "--grammar-test"
        OPT     OK_TEXT,  opt_ids,         "--ids"
        OPT     OK_TEXT,  opt_dump,        "--dump"
        OPT     OK_TEXT,  opt_choose,      "--sample-test"
        OPT     OK_FLAG,  opt_keep_test,   "--keep-test"
        OPT     OK_INT,   opt_keep_test,   "--guess-test"
        OPT     OK_INT,   opt_seats_test,  "--seats-test"
        OPT     OK_TEXT,  opt_picture_test, "--picture-test"
        OPT     OK_TEXT,  opt_mmproj,      "--mmproj"
        OPT     OK_CALL,  image_option,    "--image"
        OPT     OK_FLAG,  opt_image_urls,  "--image-urls"
        OPT     OK_TEXT,  opt_vision_dump, "--vision-dump"
        OPT     OK_FLAG,  opt_rough,       "--rough-gelu"
        OPT     OK_FLAG,  opt_version,     "--version"
        OPT     OK_FLAG,  opt_help,        "-h", "--help", "--usage"
        ; what llama.cpp needs for graphics cards and the like
        OPT     OK_SKIP,  opt_nothing,     "--jinja", "-cnv", "--conversation", "-st", "--single-turn", "--mlock", "-mlock", \
                                           "--no-mmap", "--mmap", "--warmup", "--no-warmup", "--no-perf", "--perf", "-e", "--escape", "-kvo", "-nkvo", \
                                           "--kv-offload", "--no-kv-offload", "-cb", "--cont-batching", "-nocb", \
                                           "--no-cont-batching", "--metrics", \
                                           "--swa-full", "-nr", "--no-repack", "--repack", "--no-mmproj", "-ag", \
                                           "--no-display-prompt", "-co", "--color", "-i", "--interactive", "--simple-io", \
                                           "--models-autoload", \
                                           "--embedding", "--embeddings"
        OPT     OK_SKIP_VALUE, opt_nothing, "-fa", "--flash-attn", \
                                           "-tb", "--threads-batch", "--numa", "--prio", "--poll", "-ot", "--override-tensor", \
                                           "-to", "--timeout", "--threads-http", "--models-max", "-ncmoe", "--n-cpu-moe", \
                                           "-fit", "--fit", "-lm", "--load-mode", "--log-colors"
        OPT     OK_SKIP,  opt_nothing,     "--log-prefix", "--no-log-prefix", "--log-timestamps", "--no-log-timestamps"
        OPT     OK_FLAG,  opt_shift,       "--context-shift"
        OPT     OK_ZERO,  opt_shift,       "--no-context-shift"
        OPT     OK_INT,   opt_keep,        "--keep"
        OPT     OK_TEXT,  opt_split,       "-sm", "--split-mode"
        OPT     OK_TEXT,  opt_main_gpu,    "-mg", "--main-gpu"
        OPT     OK_CALL,  cache_type_option, "-ctk", "--cache-type-k", "-ctv", "--cache-type-v"
        OPT     OK_CALL,  gan_note,        "-gan", "--grp-attn-n", "-gaw", "--grp-attn-w"
        ; the choice of words
        OPT     OK_CALL,  bias_option,     "-l", "--logit-bias"
        OPT     OK_CALL,  samplers_option, "--samplers"
        OPT     OK_CALL,  sequence_option, "--sampling-seq", "--sampler-seq"
        ; positions
        OPT     OK_CALL,  rope_type_option, "--rope-scaling"
        OPT     OK_CALL,  rope_scale_option, "--rope-scale"
        OPT     OK_CALL,  rope_base_option, "--rope-freq-base"
        OPT     OK_CALL,  rope_freq_option, "--rope-freq-scale"
        OPT     OK_CALL,  yarn_orig_option, "--yarn-orig-ctx"
        OPT     OK_CALL,  yarn_ext_option, "--yarn-ext-factor"
        OPT     OK_CALL,  yarn_attn_option, "--yarn-attn-factor"
        OPT     OK_CALL,  yarn_slow_option, "--yarn-beta-slow"
        OPT     OK_CALL,  yarn_fast_option, "--yarn-beta-fast"
        OPT     OK_CALL,  kv_option,       "--override-kv"
        ; the log
        OPT     OK_TEXT,  opt_log_file,    "--log-file"
        OPT     OK_FLAG,  opt_log_off,     "--log-disable"
        OPT     OK_FLAG,  opt_verbose,     "-v", "--verbose", "--log-verbose"
        OPT     OK_CALL,  verbosity_option, "-lv", "--verbosity", "--log-verbosity"
        OPT     OK_TEXT,  opt_key_file,    "--api-key-file"
        dd      0

; words that can stand first instead of options
%macro COMMAND 2-*                         ; what it does, names
        dd      %1
  %rotate 1
  %rep %0-1
        db      %1, 0
    %rotate 1
  %endrep
        db      0
%endmacro
word_table:
        COMMAND word_run,    "run", "chat", "cli"
        COMMAND word_serve,  "serve", "server"
        COMMAND word_pull,   "pull", "download"
        COMMAND word_list,   "list", "ls", "models"
        COMMAND word_devices, "devices"
        COMMAND word_search, "search"
        COMMAND word_remove, "rm", "remove"
        COMMAND word_embed,  "embed", "embedding"
        COMMAND word_bench,  "bench"
        COMMAND word_worker, "worker"
        COMMAND word_help,   "help"
        dd      0

first_device:   db "0", 0
help_text:
        db NAME, " ", VERSION, " - runs language models from GGUF files, on processors and graphics processors.", 10
        db "Written from scratch in x86-64 assembly.  ", HOME_URL, 10, 10
        db "  freedom                                opens the chat page; choose and download a model there", 10
        db "  freedom run                            the same in this window", 10
        db "  freedom run USER/REPO[:QUANT]          a model from Hugging Face, downloaded when it is not here", 10
        db "  freedom run model.gguf                 a model file", 10
        db "  freedom run MODEL -p ", '"question"', "        one answer, then the end", 10
        db "  freedom serve [MODEL]                  chat page and API (OpenAI format) on http://127.0.0.1:8137", 10
        db "  freedom embed MODEL -p TEXT            the text as a vector, for models made for that", 10
        db "  freedom search WORDS                   looks for models on Hugging Face", 10
        db "  freedom pull | list | rm | bench       downloads, shows, deletes, measures models", 10
        db "  freedom bench MODEL -p 128,512 -n 64 -t 4,8 -ngl 0,99 -r 5 -o md|csv|json|jsonl    as llama-bench", 10
        db "  freedom bench [MODEL] --serve own|http://ADDRESS:PORT --clients 1,4,16,64 -p 128 -n 64    a server under load", 10
        db "  freedom devices                        shows and tries the graphics processors", 10, 10
        db "The options of llama.cpp work too:  freedom -hf USER/REPO:Q4_K_M -c 8192 --temp 0.7", 10, 10
        db "Model", 10
        db "  -m,  --model FILE           a GGUF file", 10
        db "  -hf, --hf-repo REPO[:QUANT] a repository on Hugging Face (QUANT: Q4_K_M if there is one)", 10
        db "  -hff, --hf-file FILE        this file of it", 10
        db "  -hft, --hf-token TOKEN      for models with restricted access (or HF_TOKEN in the environment)", 10
        db "       --models-dir DIR       where models are kept (the folder models next to the program)", 10
        db "       --offline              never use the network", 10
        db "       --mmproj FILE          the part of a model that reads pictures; --image FILE shows it one", 10
        db "       --image-urls           the server may fetch pictures from http(s) addresses", 10
        db "       --lora FILE            an adapter that changes the model, or --lora-scaled FILE:NUMBER for a part of it", 10
        db "  -c,  --ctx-size N           tokens the model can keep in mind (0 = what fits into a quarter of the memory)", 10
        db "  -t,  --threads N            processor cores to use (all)", 10
        db "  -b,  --batch-size N         tokens read together (64)", 10, 10
        db "Conversation", 10
        db "  -p,  --prompt TEXT          the question", 10
        db "  -f,  --file FILE            a file with the question", 10
        db "  -sys, --system-prompt TEXT  instructions for the model", 10
        db "  -n,  --predict N            longest reply in tokens (-1 = no limit)", 10
        db "  -rea, --reasoning on|off    whether the model thinks before it answers (auto)", 10
        db "       --reasoning-budget N   most tokens for thoughts (-1 = no limit)", 10
        db "  -r,  --reverse-prompt TEXT  the reply ends where this text appears", 10
        db "       --raw                  continues the text of -p instead of answering it", 10
        db "  -j,  --json-schema JSON     the reply is JSON of this schema ({} = any object), or --json-schema-file FILE", 10
        db "       --grammar GBNF         the reply follows this grammar, or --grammar-file FILE", 10
        db "       --chat-template-file FILE, --chat-template-kwargs JSON", 10, 10
        db "Choice of words", 10
        db "       --temp X               0 = always the most likely one (0.8)", 10
        db "       --top-k N  --top-p X  --min-p X    limits for the choice (40, 0.95, 0.05)", 10
        db "       --repeat-penalty X  --presence-penalty X  --frequency-penalty X  --repeat-last-n N", 10
        db "       --typical X  --top-nsigma X  --xtc-probability X  --xtc-threshold X", 10
        db "       --dry-multiplier X  --dynatemp-range X  --mirostat N", 10
        db "  -s,  --seed N               the same number gives the same reply", 10
        db "  -l,  --logit-bias ID+X      makes a token more (ID+X) or less (ID-X) likely; ID-inf: never", 10
        db "       --samplers A;B;C       which steps choose a token, in this order, or --sampling-seq edskypmxt", 10, 10
        db "       --keep N, --context-shift   when the context is full, the older half is forgotten but the first N tokens", 10
        db "       --cache-reuse N             what has moved in a prompt, N tokens or more, is not read again", 10
        db "       --override-kv KEY=TYPE:VALUE  another value for the metadata of the model (int, float, bool, str)", 10
        db "       --rope-scaling none|linear|yarn, --rope-freq-scale X, --yarn-orig-ctx N ...   positions, as llama.cpp", 10
        db "       --log-file FILE, --log-disable, -v", 10, 10
        db "Models that fill in a whole text at once (Dream, LLaDA, RND1); -c N is the length of the text (512)", 10
        db "       --diffusion-steps N    how often they read it (128)", 10
        db "       --diffusion-eps X      all blanks together, or --diffusion-block-length N: so many after the others", 10
        db "       --diffusion-algorithm N   which ones first: 0, 3 any, 1 entropy, 2 margin, 4 the likeliest (4)", 10
        db "       --diffusion-visual     shows the text after every step", 10, 10
        db "Vectors for texts (freedom embed, or /v1/embeddings and /v1/rerank of the server)", 10
        db "       --pooling mean|cls|last|rank|none   how one is made of those of the tokens (the model file says it)", 10
        db "       --attention causal|non-causal       do the tokens see those that follow? (the model file says it)", 10
        db "       --embd-normalize N     2 = all have the length 1, -1 = as the model gives them (2)", 10
        db "       --embd-output-format raw|array|json,  --embd-separator TEXT  between texts (a new line)", 10, 10
        db "Server", 10
        db "       --host ADDRESS         127.0.0.1 = only this computer; 0.0.0.0 = the network too", 10
        db "       --port N               (8137)", 10
        db "       --api-key KEY          programs must send this key, or --api-key-file FILE: one per line", 10
        db "       --no-open              do not open the browser", 10
        db "  -np, --parallel N           replies at the same time (4 if the memory is enough); each has a part of -c,", 10
        db "       --kv-unified           or each can have all of it", 10
        db "       --prompt-share N       tokens of new prompts in a batch while others write (a quarter of -b)", 10
        db "  -cram, --cache-ram N        MB for conversations that are put aside (an eighth of the memory; 0 = none)", 10
        db "       --slot-save-path DIR   lets programs save conversations there", 10, 10
        db "Graphics processors (Vulkan)", 10
        db "  -ngl, --gpu-layers N        layers they calculate (as many as fit; 0 = none)", 10
        db "  -dev, --device 0,1          which ones, see freedom devices; none = only the processor", 10
        db "       --gpu-memory N         MiB of each one, the most that is taken (all that is free)", 10
        db "       --no-coopmat           without their matrix units", 10, 10
        db "Several computers: the layers of one model, spread over a network (IPv4 addresses; nothing is encrypted)", 10
        db "  freedom worker [--host A] [--port N] [--key K] [-m FILE|DIR] [-ngl N] [-t N]", 10
        db "                              runs layers for a main program (127.0.0.1:50052); -m: a copy of the model", 10
        db "       --workers HOST:PORT,...     the main program: these run the first layers, it runs the last ones", 10
        db "  -ts, --tensor-split A,B,...      parts for the workers and then for this computer (free memory)", 10
        db "       --key K                the same word for both", 10, 10
        db "Guesses: several tokens are checked at once, the reply stays the same", 10
        db "  -md, --model-draft FILE     a small model with the same vocabulary guesses (or -hfd REPO[:QUANT])", 10
        db "       --draft-max N  --draft-min N  --draft-p-min X   how many tokens (3, 0), and how sure (0)", 10
        db "       --spec-type LIST       draft-simple; or without a model, from what the text repeats: ngram-simple,", 10
        db "                              ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache", 10
        db "       --spec-ngram-size-n N  so many last tokens are looked for (12); --spec-ngram-size-m N: guessed (48)", 10, 10
        db "In the chat: /new starts over, /exit ends, Ctrl+C stops a reply.", 10
help_end:

section CODE

; a word in front of the options, and what belongs to it
word_run:
        mov     dword [opt_run], 1
        jmp     word_model
word_serve:
        mov     dword [opt_serve], 1
        jmp     word_model
word_pull:
        mov     dword [opt_pull], 1
        jmp     word_model
word_devices:
        mov     dword [opt_devices], 1
        ret
word_list:
        mov     dword [opt_list], 1
        ret
word_bench:
        mov     dword [opt_bench], 1
        jmp     word_model
word_worker:
        mov     dword [net_worker], 1
        jmp     word_model
word_embed:
        mov     dword [opt_embed], 1
        jmp     word_run
word_help:
        mov     dword [opt_help], 1
        ret
word_search:                            ; all the words after it belong to it
        call    next_word
        jz      .ret
        mov     [opt_search], rdi
.more:
        call    next_word
        jz      .ret
        mov     byte [rdi-1], ' '       ; the words stand one after the other in memory, with a 0 between
        jmp     .more
.ret:
        ret
word_remove:
        call    next_word
        jz      .ret
        mov     [opt_remove], rdi
.ret:
        ret
word_model:
        call    next_word
        jz      .ret
        mov     [opt_model], rdi
.ret:
        ret

next_word:                              ; -> rdi = the next argument that is no option, ZF set: there is none
        lea     rax, [argv]
        cmp     ebx, [argc]
        jae     .none
        mov     rdi, [rax+rbx*8]
        cmp     byte [rdi], '-'
        je      .ret
        inc     ebx
        test    ebx, ebx
.ret:
        ret
.none:
        cmp     eax, eax
        ret

read_options:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     ebx, 1
        call    next_word
        jz      .next
        mov     r12, rdi
        lea     r13, [word_table]
.word:
        mov     r14d, [r13]
        test    r14d, r14d
        jz      .model
        lea     r15, [r13+4]
.word_name:
        mov     rdi, r15
        call    str_len
        mov     ebp, eax
        lea     r13, [r15+1]
        test    eax, eax
        jz      .word                   ; the names of this row are over
        call    .same
        je      .do
        lea     r15, [r15+rbp+1]
        jmp     .word_name
.do:
        lea     rax, [image_base]
        add     rax, r14
        call    rax
        jmp     .next
.model:                                 ; no word that is known: a model
        mov     [opt_model], r12
.next:
        cmp     ebx, [argc]
        jae     .done
        lea     rax, [argv]
        mov     r12, [rax+rbx*8]
        inc     ebx
        lea     r13, [option_table]
.row:
        mov     r14d, [r13]             ; kind
        test    r14d, r14d
        jz      .no_option
        lea     r15, [r13+8]
.name:
        mov     rdi, r15
        call    str_len
        mov     ebp, eax
        test    eax, eax
        jz      .row_next
        call    .same
        je      .match
        lea     r15, [r15+rbp+1]
        jmp     .name
.row_next:
        lea     r13, [r15+1]
        jmp     .row
.no_option:                             ; a model can stand anywhere
        cmp     byte [r12], '-'
        je      .unknown
        cmp     dword [opt_bench], 0    ; bench --serve: what it asks
        je      .model_name
        cmp     dword [opt_serve], 0
        je      .model_name
        cmp     dword [r12], 'own'
        je      .server_word
        cmp     dword [r12], 'http'
        jne     .model_name
.server_word:
        mov     rdi, r12
        call    lg_word
        jmp     .next
.model_name:
        cmp     qword [opt_model], 0
        jne     .unknown
        mov     [opt_model], r12
        jmp     .next
.match:
        mov     ecx, [r13+4]
        lea     r13, [image_base]
        add     r13, rcx                ; the variable
        cmp     r14d, OK_FLAG
        je      .flag
        cmp     r14d, OK_ZERO
        je      .zero
        cmp     r14d, OK_SKIP
        je      .next
        cmp     ebx, [argc]
        jae     .no_value
        lea     rax, [argv]
        mov     rdi, [rax+rbx*8]
        inc     ebx
        cmp     r14d, OK_SKIP_VALUE
        je      .next
        cmp     r14d, OK_TEXT
        je      .text
        cmp     r14d, OK_CALL
        je      .call
        cmp     r14d, OK_FLOAT
        je      .float
        xor     ebp, ebp
        cmp     byte [rdi], '-'
        jne     .int
        inc     ebp
        inc     rdi
.int:
        call    parse_dec
        test    edx, edx
        jz      .no_value
        cmp     byte [rdi], 0
        jne     .no_value
        test    ebp, ebp
        jz      .int_ok
        neg     rax
.int_ok:
        cmp     r14d, OK_LONG
        je      .long
        mov     [r13], eax
        jmp     .next
.long:
        mov     [r13], rax
        jmp     .next
.float:
        call    parse_f32
        test    edx, edx
        jz      .no_value
        cmp     byte [rdi], 0
        jne     .no_value
        movss   [r13], xmm0
        jmp     .next
.text:
        mov     [r13], rdi
        jmp     .next
.call:
        call    r13
        jmp     .next
.flag:
        mov     dword [r13], 1
        jmp     .next
.zero:
        mov     dword [r13], 0
        jmp     .next
.done:
        cmp     qword [opt_split], 0
        je      .devices
        mov     rdi, [opt_split]
        call    split_option
        mov     rdi, [opt_split]
        cmp     dword [rdi], 'none'     ; one device: the one that --main-gpu says
        jne     .devices
        cmp     qword [opt_dev], 0
        jne     .devices
        mov     rax, [opt_main_gpu]
        lea     rcx, [first_device]
        test    rax, rax
        cmovz   rax, rcx
        mov     [opt_dev], rax
.devices:
        call    flags_end
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.same:                                  ; r15, ebp = the text at r12 ?
        mov     rdi, r12
        call    str_len
        mov     rdi, r12
        mov     esi, eax
        mov     rdx, r15
        mov     ecx, ebp
        jmp     str_eq
.no_value:
        call    log_on
        PRINT   "error: this option needs a value: "
        jmp     .show
.unknown:
        call    log_on
        PRINT   "error: unknown option: "
.show:
        mov     rdi, r12
        call    out_z
        cmp     byte [r12], '-'
        jne     .lists
        call    option_guess
.lists:
        PRINT   10, "freedom --help lists the options.", 10
        mov     edi, 1
        jmp     plat_exit
