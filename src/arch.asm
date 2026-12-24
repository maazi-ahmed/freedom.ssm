; ======================================================================
; arch.asm - the families of models: what makes each one different
;
; Most language models are the same machine with other settings.  A row of
; the table gives the settings, a small function adds what depends on the
; model file, and build.asm writes the plan.
; ======================================================================

F_LN            equ 1                   ; LayerNorm, not the RMS norm
F_ADJ           equ 2                   ; positions rotate neighbours, not two halves
F_NOROPE        equ 4                   ; positions rotate nothing
F_ABS           equ 8                   ; positions have vectors of their own
F_ALIBI         equ 0x10                ; distance lowers the scores of attention
F_PAR           equ 0x20                ; attention and feed forward stand side by side
F_POST          equ 0x40                ; norms only after the two parts
F_POSTFFN       equ 0x80                ; "post_attention_norm" is the norm before feed forward
F_QKWHOLE       equ 0x100               ; the norms of queries and keys take all heads together
F_QKAFTER       equ 0x200               ;   and come after the rotation
F_BARE          equ 0x400               ; norms may have no weights
F_BAREQK        equ 0x800               ; queries and keys have a norm without weights
F_SQE           equ 0x1000              ; the embedding is multiplied with the root of its size
F_SWA           equ 0x2000              ; some layers see only a sliding window
F_DENSE1        equ 0x4000              ;   the first of every n does not, else the last
F_MNORM         equ 0x8000              ; the weights of the experts add up to 1
F_KGATE         equ 0x10000             ; the model file says how the experts are chosen,
F_KNORM         equ 0x20000             ;   whether their weights add up to 1,
F_KSCALE        equ 0x40000             ;   and a scale for them
F_KEXPERT       equ F_KGATE | F_KNORM | F_KSCALE
F_EMBDRMS       equ 0x80000             ; a norm without weights right after the embedding
F_QGATE         equ 0x100000            ; the matrix of the queries gives gates for the result too
F_BAREV         equ 0x200000            ; a norm without weights for every value
F_BAREOUT       equ 0x400000            ;   and for the result of every head
F_BAREQ         equ 0x800000            ; F_BAREQK is for layers that rotate only: these are for the queries of all layers
F_BAREK         equ 0x1000000           ;   and for the keys

BOTH_NONE       equ 0                   ; what a token sees: only those before it,
BOTH_ALL        equ 1                   ;   those that follow, too,
BOTH_WINDOW     equ 2                   ;   where a sliding window lies on both sides of the token

LAYERS_MAX      equ 512

section .mbss
        alignb  8
arch_name       resq 1
arch_len        resd 1

; the settings, see arch_defaults
rc_flags        resd 1
rc_act          resd 1
rc_moe_act      resd 1
rc_gating       resd 1
rc_moe_norm     resd 1
rc_moe_scale    resd 1
rc_moe_first    resd 1                  ; MOE_FIRST in bits 16-23, or 0
rc_moe_half     resd 1                  ; 1 = the mean of experts and shared network
rc_route_scores resd 1                  ; 1 = the numbers for the choice are added to the scores, 0 = to the weights
rc_temp_pow     resd 1                  ; 1 = the queries grow with a power of the position, not with its logarithm
rc_router       resd 1                  ; what the router looks at, if it is something else
rc_eps          resd 1
rc_post_eps     resd 1                  ;   of the norms after the parts of a layer, 0 = the same
rc_embd_scale   resd 1
rc_residual     resd 1
rc_logit_scale  resd 1
rc_final_cap    resd 1
rc_kq           resd 1                  ; scale of the scores of attention, 0 = 1/sqrt(size of a head)
rc_kq_mul       resd 1
rc_clamp        resd 1                  ; queries, keys and values are held below this
rc_vscale       resd 1
rc_swa_n        resd 1                  ; one of n layers sees everything
rc_rope_when    resd 1                  ; which layers rotate: ROPE_*
rc_rope_skip    resd 1
rc_rope_kv      resq 1                  ; a list that says it for every layer, or 0
rc_swa_plain    resd 1                  ; 1 = sliding window layers rotate without scaling
rc_rope_plain   resd 1                  ; 1 = factors for angles in the file do not count
rc_norm_halves  resd 1                  ; 1 = the two halves of a query or key are normed one by one
rc_rope_first   resd 1                  ; the first layers that rotate in any case
rc_vocab        resd 1                  ; tokens, if the matrices have rows for more
rc_groups       resd 1                  ; the experts stand in this many groups,
rc_groups_used  resd 1                  ;   and only those of the best ones are asked
rc_value_used   resd 1                  ; experts that make the values of a token
rc_norm_groups  resd 1                  ; the norms look at this many parts of a vector, one by one
rc_gate_act     resd 1                  ; what the gates of attention go through: f(x),
rc_gate_beta    resd 1                  ;   or f(b x) / b
rc_both         resd 1                  ; what a token sees: BOTH_*
rc_diffuse      resd 1                  ; not 0: it fills in blanks everywhere, so many at a time (1 = all), see diffuse.asm
rc_seq          resd 1                  ; 1 = one half of the model reads a text, the other one writes, see t5.asm
rc_whole        resd 1                  ; 1 = a text has to be read at once
rc_vector       resd 1                  ; floats of the vector that the layers leave, 0 = as many as the embedding has
rc_causal       resd 1
rc_cls_from     resd 1                  ; for scores of documents: POOL_MEAN when the file does not say it, see embed.asm
rc_cls_act      resd 1                  ;   and the activation there: ACT_* + 1, 0 = tanh
loop_count      resd 1                  ; all layers run so many times,
loop_layers     resd 1                  ;   this many of them,
loop_bare       resd 1                  ;   without a norm in between
rc_situ         resd 4                  ; the numbers of ACT_SITU
rc_clamp_act    resd 1                  ; ACT_CLAMPED or ACT_CLAMPED_IN: how the limits below work
rc_limit_same   resd 1                  ; 1 = the second of these is like the first when the file does not say it
rc_limit_exp    resd LAYERS_MAX         ; limits for gate and up of the experts of a layer, 0 = none
rc_limit_ffn    resd LAYERS_MAX         ;   and of its other networks
rc_xielu        resd 4 * LAYERS_MAX
        alignb  8
rc_shape        resq 1                  ; fills in LY for a layer,
rc_layer        resq 1                  ; writes its part of the plan,
rc_attn         resq 1                  ;   and that of its attention,
rc_begin        resq 1                  ;   and what comes before and after all layers
rc_finish       resq 1
rc_head         resq 1                  ; and the vector that the scores are made from,
rc_add          resq 1                  ; how the parts of a layer are added to its input,
rc_ffn          resq 1                  ;   and its feed forward
rc_more         resq 1                  ; or 0: more matrices with the input of attention,
rc_gates        resq 1                  ;   what is done to the ecx gates of a dense network (B_G) first,
rc_raw          resq 1                  ;   what is done to the queries, keys and values (edx floats, when one matrix made them),
rc_values       resq 1                  ;   what else is done to the values,
rc_heads        resq 1                  ;   to the results of the heads,
rc_scores       resq 1                  ;   and to the scores of the tokens

ROPE_ALWAYS     equ 0
ROPE_SWA        equ 1                   ; only sliding window layers
ROPE_NOT_LAST   equ 2                   ; all but every rc_rope_skip-th
ROPE_NOT_FIRST  equ 3                   ;   counted from the first one

hp_blocks       resd 1                  ; what the model file says about itself
hp_layers       resd 1
hp_depth        resd 1                  ; layers in the file: some run several times, then hp_layers is more
hp_embd         resd 1
hp_vocab        resd 1
hp_ctx_train    resd 1
hp_swa          resd 1                  ; tokens a sliding window layer sees
hp_hk           resd 1                  ; size of a head: keys, values
hp_hv           resd 1
hp_hk_swa       resd 1                  ;   in sliding window layers
hp_hv_swa       resd 1
hp_rot          resd 1                  ; floats of it that rotate, 0 = all
hp_rot_swa      resd 1
rope_base       resd 1
rope_base_swa   resd 1
rope_scale      resd 1
rope_mul        resd 1
rope_yarn       resd 1                  ; not 0 = YaRN; how much of it (a float), normally 1
rope_orig       resd 1
rope_fast       resd 1
rope_slow       resd 1
rope_logmul     resd 1
last_keeper     resd 1                  ; the last layer that remembers something
cropped         resd 1
        alignb  8
hp_heads_kv     resq 1                  ; entries that may have a value for every layer
hp_kvheads_kv   resq 1
hp_used_kv      resq 1
hp_swa_kv       resq 1

section .rdata
; name, flags, activation, how experts are chosen, function (or 0)
%macro ARCH 5
        dd      %2, %5
        db      %3, %4
        db      %%e - %%s
%%s:    db      %1
%%e:
%endmacro
arch_table:
  ARCH "llama",         F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "mistral3",      F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_mistral3
  ARCH "internlm2",     F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "xverse",        F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "ernie4_5",      F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "ernie4_5-moe",  F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "paddleocr",     0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "arcee",         F_ADJ,                          ACT_RELU2, GATE_SOFTMAX, 0
  ARCH "smollm3",       F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_smollm3
  ARCH "minicpm",       F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_minicpm
  ARCH "granite",       F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_granite
  ARCH "granitemoe",    F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_granite
  ARCH "granite_swa",   F_ADJ | F_MNORM | F_SWA,        ACT_SILU,  GATE_SOFTMAX, su_granite_swa
  ARCH "graniteswitch", F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_granite_switch
  ARCH "llama4",        F_ADJ | F_SWA | F_QKAFTER | F_BAREQK, ACT_SILU, GATE_SIGMOID, su_llama4
  ARCH "deci",          F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_deci
  ARCH "qwen",          0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen2",         0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen2vl",       0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen3",         0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen3vl",       0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen2moe",      0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen3moe",      F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "qwen3vlmoe",    F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "gemma",         F_SQE,                          ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "gemma2",        F_SQE | F_SWA,                  ACT_GELU,  GATE_SOFTMAX, su_gemma2
  ARCH "gemma3",        F_SQE | F_SWA,                  ACT_GELU,  GATE_SOFTMAX, su_gemma3
  ARCH "gemma4",        F_SQE | F_SWA | F_BAREV | F_MNORM, ACT_GELU, GATE_SOFTMAX, su_gemma4
  ARCH "gemma3n",       F_SQE | F_SWA | F_BAREV,        ACT_GELU,  GATE_SOFTMAX, su_gemma3n
  ARCH "phi2",          F_LN | F_PAR,                   ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "phi3",          F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_phi3
  ARCH "phimoe",        F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, su_phi3
  ARCH "gemma-embedding", F_SQE | F_SWA,                ACT_GELU,  GATE_SOFTMAX, su_gemma_embedding
  ARCH "gemma-embedding2", F_SQE | F_SWA | F_BAREV,     ACT_GELU,  GATE_SOFTMAX, su_gemma_embedding2
  ARCH "bert",          F_LN | F_NOROPE | F_ABS,        ACT_GELU,  GATE_SOFTMAX, su_bert
  ARCH "nomic-bert",    F_LN,                           ACT_SILU,  GATE_SOFTMAX, su_bert
  ARCH "nomic-bert-moe", F_LN,                          ACT_GELU,  GATE_SOFTMAX, su_bert
  ARCH "jina-bert-v2",  F_LN | F_NOROPE | F_ALIBI | F_QKWHOLE, ACT_GELU, GATE_SOFTMAX, su_bert
  ARCH "jina-bert-v3",  F_LN,                           ACT_GELU,  GATE_SOFTMAX, su_bert
  ARCH "neo-bert",      F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_neo_bert
  ARCH "modern-bert",   F_LN | F_SWA | F_DENSE1,        ACT_GELU_ERF, GATE_SOFTMAX, su_modern_bert
  ARCH "eurobert",      0,                              ACT_SILU,  GATE_SOFTMAX, su_both
  ARCH "llama-embed",   F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_both
  ARCH "t5",            F_NOROPE,                       ACT_GELU,  GATE_SOFTMAX, su_t5
  ARCH "t5encoder",     F_NOROPE,                       ACT_GELU,  GATE_SOFTMAX, su_t5encoder
  ARCH "dream",         0,                              ACT_SILU,  GATE_SOFTMAX, su_dream
  ARCH "llada",         F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_llada
  ARCH "llada-moe",     0,                              ACT_SILU,  GATE_SOFTMAX, su_llada_moe
  ARCH "rnd1",          F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, su_dream
  ARCH "gpt2",          F_LN | F_NOROPE | F_ABS,        ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "starcoder",     F_LN | F_NOROPE | F_ABS,        ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "starcoder2",    F_LN,                           ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "gptneox",       F_LN,                           ACT_GELU_ERF,  GATE_SOFTMAX, su_gptneox
  ARCH "falcon",        F_LN | F_PAR,                   ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "codeshell",     F_LN,                           ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "orion",         F_LN,                           ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "mpt",           F_LN | F_NOROPE | F_QKWHOLE,    ACT_GELU,  GATE_SOFTMAX, su_mpt
  ARCH "bloom",         F_LN | F_NOROPE | F_ALIBI,      ACT_GELU,  GATE_SOFTMAX, 0
  ARCH "refact",        F_NOROPE | F_ALIBI,             ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "jais",          F_LN | F_NOROPE | F_ALIBI,      ACT_SILU,  GATE_SOFTMAX, su_jais
  ARCH "jais2",         F_LN,                           ACT_RELU2, GATE_SOFTMAX, 0
  ARCH "baichuan",      F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_baichuan
  ARCH "stablelm",      F_LN,                           ACT_SILU,  GATE_SOFTMAX, su_stablelm
  ARCH "nemotron",      F_LN,                           ACT_RELU2, GATE_SOFTMAX, 0
  ARCH "plamo",         F_PAR,                          ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "plamo2",        0,                              ACT_SILU,  GATE_SOFTMAX, su_plamo2
  ARCH "plamo3",        F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_plamo3
  ARCH "plm",           F_ADJ,                          ACT_RELU2, GATE_SOFTMAX, su_mla
  ARCH "chameleon",     F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_chameleon
  ARCH "hrm_text",      F_BARE,                         ACT_SILU,  GATE_SOFTMAX, su_hrm_text
  ARCH "zaya1",         0,                              ACT_SILU,  GATE_SOFTMAX, su_zaya1
  ARCH "command-r",     F_ADJ | F_LN | F_PAR,           ACT_SILU,  GATE_SOFTMAX, su_command_r
  ARCH "cohere2",       F_ADJ | F_LN | F_PAR | F_SWA,   ACT_SILU,  GATE_SOFTMAX, su_cohere2
  ARCH "cohere2moe",    F_ADJ | F_PAR | F_SWA | F_KEXPERT, ACT_SILU, GATE_SIGMOID, su_cohere2moe
  ARCH "olmo",          F_ADJ | F_LN | F_BARE,          ACT_SILU,  GATE_SOFTMAX, su_clamp
  ARCH "olmo2",         F_POST | F_QKWHOLE | F_SWA,     ACT_SILU,  GATE_SOFTMAX, su_olmo2
  ARCH "olmoe",         F_QKWHOLE,                      ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "dbrx",          F_LN | F_MNORM,                 ACT_SILU,  GATE_SOFTMAX, su_clamp
  ARCH "openelm",       0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "arctic",        F_ADJ | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_arctic
  ARCH "deepseek",      F_ADJ | F_KSCALE,               ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "chatglm",       F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "glm4",          F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_glm4
  ARCH "glm4moe",       F_POSTFFN | F_KEXPERT,          ACT_SILU,  GATE_SIGMOID, 0
  ARCH "bitnet",        0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "exaone",        0,                              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "exaone4",       F_POST,                         ACT_SILU,  GATE_SOFTMAX, su_exaone4
  ARCH "exaone-moe",    F_SWA | F_KEXPERT,              ACT_SILU,  GATE_SOFTMAX, su_exaone_moe
  ARCH "bailingmoe",    F_ADJ | F_KNORM | F_KSCALE,     ACT_SILU,  GATE_SOFTMAX, su_bailingmoe
  ARCH "bailingmoe2",   F_KEXPERT,                      ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "dots1",         F_KEXPERT,                      ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "afmoe",         F_SQE | F_SWA | F_KEXPERT,      ACT_SILU,  GATE_SIGMOID, su_afmoe
  ARCH "hunyuan-dense", F_QKAFTER,                      ACT_SILU,  GATE_SOFTMAX, su_hunyuan
  ARCH "hunyuan_vl",    F_QKAFTER,                      ACT_SILU,  GATE_SOFTMAX, su_hunyuan
  ARCH "hunyuan-moe",   F_QKAFTER | F_MNORM,            ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "hy_v3",         F_KEXPERT,                      ACT_SILU,  GATE_SIGMOID, 0
  ARCH "gpt-oss",       F_SWA | F_POSTFFN,              ACT_SILU,  GATE_CHOSEN,  su_gpt_oss
  ARCH "smallthinker",  F_SWA | F_DENSE1 | F_MNORM | F_KGATE, ACT_RELU, GATE_SOFTMAX, su_smallthinker
  ARCH "seed_oss",      F_POSTFFN,                      ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "apertus",       0,                              ACT_XIELU, GATE_SOFTMAX, su_apertus
  ARCH "minimax-m2",    F_QKWHOLE | F_MNORM | F_KGATE,  ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "minimax-m3",    F_KEXPERT,                      ACT_OAI,   GATE_SIGMOID, su_minimax_m3
  ARCH "minimax-01",    F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, su_minimax01
  ARCH "mimo2",         F_SWA | F_MNORM,                ACT_SILU,  GATE_SIGMOID, su_mimo2
  ARCH "spark2_5",      F_SWA,                          ACT_GELU_ERF,  GATE_SOFTMAX, su_swa_list
  ARCH "maincoder",     F_ADJ | F_QKAFTER,              ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "muse-glimmer",  F_ADJ | F_SWA | F_EMBDRMS,      ACT_SILU,  GATE_SOFTMAX, su_muse_glimmer
  ARCH "mellum",        F_SWA | F_MNORM | F_KNORM | F_KGATE, ACT_SILU,  GATE_SOFTMAX, su_mellum
  ARCH "pangu-embedded", 0,                             ACT_SILU,  GATE_SOFTMAX, 0
  ARCH "deepseek2",     F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SOFTMAX, su_deepseek2
  ARCH "xing4_0",       F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SOFTMAX, su_xing4
  ARCH "deepseek4",     F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SOFTPLUS, su_deepseek4
  ARCH "deepseek41",    F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SOFTPLUS, su_deepseek41
  ARCH "mistral4",      F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SOFTMAX, su_mla
  ARCH "minicpm3",      0,                              ACT_SILU,  GATE_SOFTMAX, su_minicpm3
  ARCH "deepseek32",    F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_deepseek32
  ARCH "glm-dsa",       F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_glm_dsa
  ARCH "qwen35",        F_POSTFFN,                      ACT_SILU,  GATE_SOFTMAX, su_qwen35
  ARCH "qwen35moe",     F_POSTFFN | F_MNORM,            ACT_SILU,  GATE_SOFTMAX, su_qwen35
  ARCH "clover_moe",    F_POSTFFN | F_MNORM,            ACT_SILU,  GATE_SOFTMAX, su_clover
  ARCH "cogvlm",        0,                              ACT_SILU,  GATE_SOFTMAX, su_cogvlm
  ARCH "deepseek2-ocr", F_KEXPERT,                      ACT_SILU,  GATE_SOFTMAX, su_deepseek2_ocr
  ARCH "sensenova_u1",  0,                              ACT_SILU,  GATE_SOFTMAX, su_sensenova
  ARCH "qwen3next",     F_POSTFFN | F_MNORM,            ACT_SILU,  GATE_SOFTMAX, su_qwen35
  ARCH "qwen4exp",      F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, su_qwen4
  ARCH "inkling2",      F_NOROPE | F_SWA | F_KSCALE,    ACT_SITU,  GATE_SIGMOID, su_inkling2
  ARCH "inkling2_loop", F_NOROPE | F_SWA | F_KSCALE,    ACT_SITU,  GATE_SIGMOID, su_inkling2_loop
  ARCH "minicpm5_moe",  F_KEXPERT,                      ACT_SILU,  GATE_SIGMOID, 0
  ARCH "nanbeige",      F_ADJ,                          ACT_SILU,  GATE_SOFTMAX, su_nanbeige
  ARCH "k2-horizon",    F_KEXPERT,                      ACT_SILU,  GATE_SIGMOID, su_k2_horizon
  ARCH "bailingmoe3",   F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_bailingmoe3
  ARCH "kimi-linear",   F_NOROPE | F_MNORM | F_KGATE | F_KSCALE, ACT_SILU,  GATE_SIGMOID, su_kimi_linear
  ARCH "flint",         F_SWA | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_flint
  ARCH "aion",          F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_aion
  ARCH "laguna",        F_SWA | F_DENSE1 | F_KEXPERT,   ACT_SILU,  GATE_SIGMOID, su_laguna
  ARCH "maion-coder",   F_SWA | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_window_rope
  ARCH "maple",         F_SWA | F_MNORM,                ACT_SILU,  GATE_SOFTMAX, su_maple
  ARCH "bienenelfe1",   F_SWA | F_KGATE | F_KNORM,      ACT_SILU,  GATE_SIGMOID, su_bienenelfe
  ARCH "kolibri1",      F_SWA | F_KGATE | F_KNORM,      ACT_SILU,  GATE_SIGMOID, su_bienenelfe
  ARCH "step35",        F_SWA | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_step35
  ARCH "domynedge",     F_SWA | F_BAREQ,                ACT_SILU,  GATE_SOFTMAX, su_flint
  ARCH "ergo",          F_ADJ | F_SWA | F_KEXPERT,      ACT_RELU2, GATE_SIGMOID, su_ergo
  ARCH "beam",          F_SWA | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_beam
  ARCH "grok",          F_MNORM,                        ACT_GELU,  GATE_SOFTMAX, su_grok
  ARCH "ricursive",     F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_ricursive
  ARCH "talkie",        F_EMBDRMS | F_BARE | F_BAREQK | F_QKAFTER, ACT_SILU, GATE_SOFTMAX, su_talkie
  ARCH "grovemoe",      F_MNORM,                        ACT_SILU,  GATE_SOFTMAX, su_grovemoe
  ARCH "quark",         F_SWA,                          ACT_RELU2, GATE_SOFTMAX, su_quark
  ARCH "limite",        F_ADJ | F_SWA | F_EMBDRMS | F_BARE | F_BAREQ | F_BAREK, ACT_SILU, GATE_SOFTMAX, su_limite
  ARCH "muse-spark",    F_ADJ | F_SWA | F_EMBDRMS | F_BAREOUT | F_KEXPERT, ACT_SILU, GATE_SIGMOID, su_muse_spark
  ARCH "mamba",         0,                              ACT_SILU,  GATE_SOFTMAX, su_mamba
  ARCH "mamba2",        0,                              ACT_SILU,  GATE_SOFTMAX, su_mamba2
  ARCH "jamba",         F_NOROPE,                       ACT_SILU,  GATE_SOFTMAX, su_jamba
  ARCH "falcon-h1",     0,                              ACT_SILU,  GATE_SOFTMAX, su_falcon_h1
  ARCH "granitehybrid", F_ADJ | F_MNORM | F_KSCALE,     ACT_SILU,  GATE_SOFTMAX, su_granite_hybrid
  ARCH "nemotron_h",    F_NOROPE | F_KNORM | F_KSCALE,  ACT_RELU2, GATE_SIGMOID, su_nemotron_h
  ARCH "nemotron_h_moe", F_NOROPE | F_KNORM | F_KSCALE, ACT_RELU2, GATE_SIGMOID, su_nemotron_h
  ARCH "nemochonk",     F_NOROPE | F_KEXPERT,           ACT_RELU2_SOFT, GATE_SIGMOID, su_nemochonk
  ARCH "dots3note",     F_ADJ | F_SWA | F_KEXPERT,      ACT_SILU,  GATE_SIGMOID, su_dots3note
  ARCH "mistral-large4", F_ADJ | F_KEXPERT,             ACT_SILU,  GATE_SOFTMAX, su_large4
  ARCH "metis16",       F_NOROPE,                       ACT_SILU,  GATE_CHOSEN,  su_metis
  ARCH "hy_v4",         F_ADJ | F_KEXPERT,              ACT_SILU,  GATE_SIGMOID, su_hy_v4
  ARCH "hy_v4_flash",   F_ADJ | F_SWA | F_KEXPERT,      ACT_SILU,  GATE_SIGMOID, su_hy_v4_flash
  ARCH "glm5-next",     F_NOROPE | F_KEXPERT,           ACT_SILU,  GATE_SIGMOID, su_glm5next
  ARCH "kimi-k3",       F_NOROPE | F_KEXPERT,           ACT_SITU,  GATE_SIGMOID, su_kimi_k3
  ARCH "kimi-k31",      F_NOROPE | F_KEXPERT,           ACT_SITU,  GATE_SIGMOID, su_kimi_k31
  ARCH "raon1",         F_NOROPE | F_KEXPERT,           ACT_SITU,  GATE_SIGMOID, su_raon1
  ARCH "lfm2",          F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_lfm2
  ARCH "lfm2moe",       F_MNORM | F_KGATE,              ACT_SILU,  GATE_SOFTMAX, su_lfm2
  ARCH "lfm3",          F_SWA,                          ACT_SILU,  GATE_SOFTMAX, su_lfm3
  ARCH "rwkv7",         F_LN | F_NOROPE,                ACT_SILU,  GATE_SOFTMAX, su_rwkv7
  ARCH "arwkv7",        F_NOROPE,                       ACT_SILU,  GATE_SOFTMAX, su_arwkv7
  ARCH "rwkv6",         F_LN | F_NOROPE,                ACT_SILU,  GATE_SOFTMAX, su_rwkv6
  ARCH "rwkv6qwen2",    F_NOROPE,                       ACT_SILU,  GATE_SOFTMAX, su_rwkv6qwen2
        dd      0, 0
        db      0, 0, 0

        align   4, db 0
f_one:          dd 1.0
f_zero:         dd 0.0
f_1e4:          dd 10000.0
f_1e_5:         dd 1.0e-5
f_minus_1:      dd -1.0
f_1e_6:         dd 1.0e-6
f_1e_8:         dd 1.0e-8
f_2:            dd 2.0
f_4:            dd 4.0
f_8:            dd 8.0
f_12:           dd 12.0
f_30:           dd 30.0
f_32:           dd 32.0
f_50:           dd 50.0
f_256:          dd 256.0
f_1p4:          dd 1.4
f_0p1:          dd 0.1
f_ln2:          dd 0.6931471805599453

section CODE

; ---- reading settings ----------------------------------------------------------

; KEY_INT "key", variable [, default]        without a default the key must exist
%macro KEY_INT 2-3
        LSTR    rdi, esi, %1
        call    kv_arch
        test    rax, rax
        jz      %%none
        mov     rdi, rax
        xor     esi, esi
        xor     edx, edx
        call    hp_layer
        jmp     %%set
%%none:
  %if %0 == 3
        mov     eax, %3
  %else
        DIE     "the model file does not say ", %1
  %endif
%%set:
        mov     [%2], eax
%endmacro

; KEY_FLT "key", variable [, address of the default]
%macro KEY_FLT 2-3
        LSTR    rdi, esi, %1
        call    kv_arch
  %if %0 == 3
        movss   xmm0, [%3]
        test    rax, rax
        jz      %%set
  %else
        test    rax, rax
        jnz     %%there
        DIE     "the model file does not say ", %1
%%there:
  %endif
        mov     rdi, rax
        call    kv_flt
%%set:
        movss   [%2], xmm0
%endmacro

; KEY_ENTRY "key", variable     the entry itself: a number, or one for every layer
%macro KEY_ENTRY 2
        LSTR    rdi, esi, %1
        call    kv_arch
        mov     [%2], rax
%endmacro

%macro SETF 2                           ; variable, address of a float
        mov     eax, [%2]
        mov     [%1], eax
%endmacro
%macro SETFN 2                          ; variable, function
        lea     rax, [%2]
        mov     [%1], rax
%endmacro
%macro ARCH_IS 1                        ; -> ZF set when the model belongs to this family
        mov     rdi, [arch_name]
        mov     esi, [arch_len]
        LSTR    rdx, ecx, %1
        call    str_eq
%endmacro

; The value of an entry for a layer.  rdi = entry (0 = there is none), esi = layer,
; edx = what to say then -> eax
hp_layer:
        test    rdi, rdi
        jz      .none
        cmp     dword [rdi+KV.type], GV_ARR
        jne     kv_int
        mov     rax, [rdi+KV.val]
        mov     ecx, [rax]              ; type of the elements
        cmp     rsi, [rax+4]
        jae     .none
        sub     rsp, KV_size
        mov     [rsp+KV.type], ecx
        lea     rdx, [gv_size]
        movzx   edx, byte [rdx+rcx]
        imul    rdx, rsi
        lea     rax, [rax+rdx+12]
        mov     [rsp+KV.val], rax
        mov     rdi, rsp
        call    kv_int
        add     rsp, KV_size
        ret
.none:
        mov     eax, edx
        ret

hp_layer_f:                             ; the same for a float, xmm0 = what to say if there is none
        test    rdi, rdi
        jz      .ret
        cmp     dword [rdi+KV.type], GV_ARR
        jne     kv_flt
        mov     rax, [rdi+KV.val]
        cmp     dword [rax], GV_F32
        jne     .ret
        cmp     rsi, [rax+4]
        jae     .ret
        movss   xmm0, [rax+rsi*4+12]
.ret:
        ret

; ---- which family ----------------------------------------------------------------

arch_load:                              ; after gguf_open: everything up to the plan
        SAVE    rbx, rbp, r12, r13, r14, r15
        LSTR    rdi, esi, "general.architecture"
        call    kv_find
        test    rax, rax
        jnz     .named
        DIE     "the model file does not say what kind of model it is"
.named:
        mov     rdi, rax
        call    kv_text
        mov     [arch_name], rax
        mov     [arch_len], edx
        cmp     edx, 64
        ja      .unknown
        lea     rbx, [arch_table]
.row:
        movzx   ecx, byte [rbx+10]
        test    ecx, ecx
        jz      .unknown
        lea     rdx, [rbx+11]
        mov     rdi, [arch_name]
        mov     esi, [arch_len]
        lea     rbp, [rdx+rcx]
        call    str_eq
        je      .found
        mov     rbx, rbp
        jmp     .row
.unknown:
        call    fail_begin
        PRINT   "models of this kind are not supported yet: "
        mov     rdi, [arch_name]
        mov     esi, [arch_len]
        call    out_str
        jmp     fail_end
.found:
        ; settings that most families share
        lea     rdi, [rc_flags]
        mov     ecx, (hp_heads_kv - rc_flags) / 4
        xor     eax, eax
        rep     stosd
        mov     eax, [rbx]
        mov     [rc_flags], eax
        movzx   ecx, byte [rbx+8]
        mov     [rc_act], ecx
        mov     [rc_moe_act], ecx
        movzx   ecx, byte [rbx+9]
        mov     [rc_gating], ecx
        xor     ecx, ecx
        test    eax, F_MNORM
        setnz   cl
        mov     [rc_moe_norm], ecx
        mov     eax, [f_one]
        mov     [rc_moe_scale], eax
        mov     [rc_embd_scale], eax
        mov     [rc_residual], eax
        mov     [rc_logit_scale], eax
        mov     dword [rc_gate_act], ACT_SIGMOID
        SETFN   rc_shape, shape_std
        SETFN   rc_layer, layer_std
        SETFN   rc_attn, attn_std
        SETFN   rc_head, head_std
        SETFN   rc_add, add_std
        SETFN   rc_ffn, ffn_std
        mov     dword [rc_softcap], 0
        mov     dword [rc_temp_scale], 0
        mov     dword [rc_temp_first], 0
        mov     dword [rc_temp_still], 0
        mov     qword [rc_rope_kv], 0
        mov     dword [rc_deepseek], 0
        mov     dword [rc_mamba1], 0
        mov     dword [rc_ssm_rms], 0
        mov     eax, [rc_flags]
        shr     eax, 4                  ; F_ALIBI
        and     eax, 1
        mov     [rc_alibi], eax
        SETF    rc_alibi_max, f_8

        KEY_INT ".block_count",                 hp_blocks
        KEY_INT ".nextn_predict_layers",        hp_layers, 0
        mov     eax, [hp_blocks]
        sub     eax, [hp_layers]
        mov     [hp_layers], eax
        mov     [hp_depth], eax
        dec     eax
        cmp     eax, LAYERS_MAX
        jae     .bad
        lea     rdi, [model_slots]
        mov     ecx, G_SLOTS / 8
        xor     eax, eax
        rep     stosq
        lea     rdi, [layers]
        mov     ecx, LAYERS_MAX * LY_size / 8
        rep     stosq
        call    bind_tensors
        call    turns_load

        KEY_INT ".embedding_length",            hp_embd
        KEY_INT ".context_length",              hp_ctx_train, 4096
        KEY_ENTRY ".attention.head_count",      hp_heads_kv
        KEY_ENTRY ".attention.head_count_kv",   hp_kvheads_kv
        KEY_ENTRY ".expert_used_count",         hp_used_kv
        KEY_ENTRY ".attention.sliding_window_pattern", hp_swa_kv
        KEY_INT ".attention.sliding_window",    hp_swa, 0
        KEY_INT ".attention.key_length",        hp_hk, 0
        KEY_INT ".attention.value_length",      hp_hv, 0
        ; a head is as large as the embedding divided by the heads of the first layer that has some
        cmp     dword [hp_embd], 0
        je      .bad
        cmp     dword [hp_embd], 1 << 20
        ja      .bad
        xor     r14d, r14d
.head_size:
        mov     rdi, [hp_heads_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        test    eax, eax
        jnz     .heads
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .head_size
        jmp     .sized
.heads:
        mov     ecx, eax
        mov     eax, [hp_embd]
        xor     edx, edx
        div     ecx
        cmp     dword [hp_hk], 0
        jne     .keys_sized
        mov     [hp_hk], eax
.keys_sized:
        cmp     dword [hp_hv], 0
        jne     .sized
        mov     [hp_hv], eax
.sized:
        KEY_INT ".attention.key_length_swa",    hp_hk_swa, [hp_hk]
        KEY_INT ".attention.value_length_swa",  hp_hv_swa, [hp_hv]
        KEY_INT ".rope.dimension_count",        hp_rot, [hp_hk]
        KEY_INT ".rope.dimension_count_swa",    hp_rot_swa, [hp_rot]
        ; the norm of the family has its own epsilon
        test    dword [rc_flags], F_LN
        jz      .rms
        KEY_FLT ".attention.layer_norm_epsilon", rc_eps, f_1e_5
        jmp     .eps
.rms:                                   ; a few files give it the other name
        KEY_FLT ".attention.layer_norm_epsilon", rc_eps, f_1e_6
        KEY_FLT ".attention.layer_norm_rms_epsilon", rc_eps, rc_eps
.eps:
        call    rope_settings
        ; experts
        test    dword [rc_flags], F_KGATE
        jz      .no_gate_key
        mov     ecx, [rc_gating]
        push    rcx
        KEY_INT ".expert_gating_func",          rc_gating, 0
        pop     rcx
        cmp     dword [rc_gating], 0
        jne     .no_gate_key
        mov     [rc_gating], ecx
.no_gate_key:
        KEY_INT ".expert_group_count",          rc_groups, 0
        KEY_INT ".expert_group_used_count",     rc_groups_used, 0
        test    dword [rc_flags], F_KNORM
        jz      .no_norm_key
        KEY_INT ".expert_weights_norm",         rc_moe_norm, [rc_moe_norm]
.no_norm_key:
        test    dword [rc_flags], F_KSCALE
        jz      .no_scale_key
        KEY_FLT ".expert_weights_scale",        rc_moe_scale, f_one
        cmp     dword [rc_moe_scale], 0
        jne     .no_scale_key
        SETF    rc_moe_scale, f_one
.no_scale_key:
        test    dword [rc_flags], F_SQE
        jz      .no_sqe
        cvtsi2ss xmm0, dword [hp_embd]
        sqrtss  xmm0, xmm0
        movss   [rc_embd_scale], xmm0
.no_sqe:
        mov     ecx, [rbx+4]            ; what is special
        test    ecx, ecx
        jz      .set_up
        lea     rax, [image_base]
        add     rax, rcx
        call    rax
.set_up:
        call    both_settings
        xor     eax, eax
        cmp     dword [rc_both], BOTH_NONE
        setne   al
        or      eax, [rc_seq]
        mov     [rc_whole], eax
        ; the vocabulary is as large as the table of embeddings
        mov     rax, [model_slots + G_EMBD + SL.w]
        test    rax, rax
        jnz     .has_embd
        lea     rdi, [model_slots + G_EMBD]
        jmp     slot_missing
.has_embd:
        mov     eax, [rax+TN.ne1]
        mov     ecx, [rc_vocab]
        test    ecx, ecx
        jz      .all_tokens
        cmp     ecx, eax
        ja      .bad
        mov     eax, ecx
.all_tokens:
        mov     [hp_vocab], eax
        cmp     dword [rc_alibi], 0
        je      .ready
        mov     rdi, [hp_heads_kv]
        xor     esi, esi
        xor     edx, edx
        call    hp_layer
        dec     eax
        cmp     eax, 1023
        ja      .bad
        lea     edi, [rax+1]
        call    alibi_init
.ready:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad:
        DIE     "the sizes given in the model file are not supported"

both_settings:                          ; do the tokens see those that follow?
        cmp     dword [rc_seq], 0
        jne     .halves
        cmp     dword [rc_diffuse], 0
        jne     .blanks
        xor     ecx, ecx
        cmp     dword [rc_both], BOTH_NONE
        sete    cl
        mov     [rc_causal], ecx
        KEY_INT ".attention.causal", rc_causal, [rc_causal]
        mov     rdi, [opt_attention]
        test    rdi, rdi
        jz      .known
        mov     dword [rc_causal], 1
        cmp     dword [rdi], 'caus'
        je      .known
        mov     dword [rc_causal], 0
        cmp     dword [rdi], 'non-'
        je      .known
        DIE     "--attention is causal or non-causal"
.known:
        xor     eax, eax
        cmp     dword [rc_causal], 0
        jne     .set
        mov     eax, [rc_both]
        test    eax, eax
        jnz     .set
        mov     eax, BOTH_ALL
.set:
        mov     [rc_both], eax
        ret
.halves:                                ; one half does, the other one does not
        ret
.blanks:                                ; always, whatever the file says
        mov     dword [rc_causal], 0
        ret

; ---- positions ----------------------------------------------------------------------

rope_settings:
        KEY_FLT ".rope.freq_base",              rope_base, f_1e4
        KEY_FLT ".rope.freq_base_swa",          rope_base_swa, rope_base
        KEY_INT ".rope.scaling.original_context_length", rope_orig, [hp_ctx_train]
        KEY_FLT ".rope.scaling.attn_factor",    rope_mul, f_one
        KEY_FLT ".rope.scaling.yarn_beta_fast", rope_fast, f_32
        KEY_FLT ".rope.scaling.yarn_beta_slow", rope_slow, f_one
        KEY_FLT ".rope.scaling.yarn_ext_factor", rope_yarn, f_minus_1
        KEY_FLT ".rope.scale_linear",           rope_scale, f_zero
        KEY_FLT ".rope.scaling.factor",         rope_scale, rope_scale
        xorps   xmm1, xmm1
        movss   xmm0, [f_one]
        ucomiss xmm1, [rope_scale]
        je      .scale
        divss   xmm0, [rope_scale]
.scale:
        movss   [rope_scale], xmm0
        LSTR    rdi, esi, ".rope.scaling.type"
        call    kv_arch
        xorps   xmm1, xmm1
        test    rax, rax
        jz      .named
        mov     rdi, rax
        call    kv_text
        xorps   xmm1, xmm1
        cmp     edx, 4
        jne     .named
        cmp     dword [rax], 'none'
        jne     .not_none
        SETF    rope_scale, f_one
        jmp     .named
.not_none:
        cmp     dword [rax], 'yarn'
        jne     .named
        movss   xmm1, [f_one]
.named:
        call    rope_override           ; what the command line says
        movss   xmm0, [rope_yarn]       ; less than 0: the file says nothing about it
        ucomiss xmm0, [f_zero]
        jae     .set
        movaps  xmm0, xmm1
.set:
        movss   [rope_yarn], xmm0
        ucomiss xmm0, [f_zero]
        jne     yarn_mul
        KEY_FLT ".rope.scaling.yarn_attn_factor", rope_yarn, f_one
        movss   xmm0, [rope_yarn]
        mulss   xmm0, [rope_mul]
        movss   [rope_mul], xmm0
        mov     dword [rope_yarn], 0
        ret

; YaRN makes cosines and sines a little larger: 1 + 0.1 ln(factor), and models that say so
; divide that again
yarn_mul:
        movss   xmm0, [f_one]
        call    .m                      ; m(factor, 1)
        mulss   xmm0, [rope_mul]
        cmp     dword [rope_logmul], 0
        je      .set
        sub     rsp, 8
        movss   [rsp], xmm0
        movss   xmm0, [rope_logmul]
        call    .m
        movss   xmm1, [rsp]
        add     rsp, 8
        divss   xmm1, xmm0
        movaps  xmm0, xmm1
.set:
        movss   [rope_mul], xmm0
        ret
.m:                                     ; xmm0 = k -> 0.1 k ln(factor) + 1, or 1 when factor <= 1
        sub     rsp, 8
        movss   [rsp], xmm0
        movss   xmm0, [f_one]
        divss   xmm0, [rope_scale]
        ucomiss xmm0, [f_one]
        ja      .larger
        add     rsp, 8
        movss   xmm0, [f_one]
        ret
.larger:
        cvtss2sd xmm0, xmm0
        call    ln_d
        cvtsd2ss xmm0, xmm0
        mulss   xmm0, [rsp]
        mulss   xmm0, [f_0p1]
        addss   xmm0, [f_one]
        add     rsp, 8
        ret

layer_rope:                             ; r15 = layer, r14d = its number: how it rotates
        mov     qword [r15+LY.rope], 0
        test    dword [rc_flags], F_NOROPE
        jnz     .ret
        mov     rdi, [rc_rope_kv]
        test    rdi, rdi
        jz      .rule
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        test    eax, eax
        jz      .ret
.rule:
        mov     eax, [rc_rope_when]
        cmp     r14d, [rc_rope_first]
        jb      .turns
        cmp     eax, ROPE_SWA
        jb      .turns
        ja      .counted
        cmp     dword [r15+LY.swa], 0
        jne     .turns
        ret
.counted:
        mov     ecx, r14d
        cmp     eax, ROPE_NOT_FIRST
        je      .number
        inc     ecx
.number:
        mov     eax, ecx
        xor     edx, edx
        cmp     dword [rc_rope_skip], 0
        je      .turns
        div     dword [rc_rope_skip]
        test    edx, edx
        jz      .ret
.turns:
        movss   xmm0, [rope_base]
        movss   xmm1, [rope_scale]
        movss   xmm2, [rope_mul]
        mov     esi, [hp_rot]
        mov     ecx, [rope_yarn]
        cmp     dword [r15+LY.swa], 0
        je      .wide
        movss   xmm0, [rope_base_swa]
        mov     esi, [hp_rot_swa]
        cmp     dword [rc_swa_plain], 0
        je      .wide
        movss   xmm1, [f_one]
        movss   xmm2, [f_one]
        xor     ecx, ecx
.wide:
        cvtss2sd xmm0, xmm0
        cvtss2sd xmm1, xmm1
        test    esi, esi
        jz      .ret
        cmp     esi, [r15+LY.hk]
        ja      .bad
        test    esi, 1
        jnz     .bad
        push    rsi
        push    rcx
        call    rope_factors
        mov     rdi, rax
        pop     rcx
        pop     rsi
        mov     edx, [rc_flags]
        shr     edx, 1                  ; F_ADJ
        and     edx, 1
        call    rope_kind
        mov     [r15+LY.rope], rax
.ret:
        ret
.bad:
        DIE     "the sizes given in the model file are not supported"

rope_factors:                           ; -> rax = factors for the angles of this layer, or 0; xmm0-2 kept
        mov     eax, [rc_swa_plain]
        and     eax, [r15+LY.swa]
        or      eax, [rc_rope_plain]
        jnz     .plain
        sub     rsp, 24
        movsd   [rsp], xmm0
        movsd   [rsp+8], xmm1
        movss   [rsp+16], xmm2
        mov     rdi, [model_slots + G_ROPE_FREQS + SL.w]
        test    rdi, rdi
        jnz     .found
        mov     rdi, [r15 + S_ROPE_FREQS + SL.w]
        test    rdi, rdi
        jnz     .found
        mov     rdi, [model_slots + G_ROPE_LONG + SL.w]
        mov     eax, [n_ctx]
        cmp     eax, [rope_orig]
        ja      .long
        mov     rdi, [model_slots + G_ROPE_SHORT + SL.w]
.long:
        test    rdi, rdi
        jnz     .found
        mov     rdi, [r15 + S_ROPE_LONG + SL.w]
        mov     eax, [n_ctx]
        cmp     eax, [rope_orig]
        ja      .long_layer
        mov     rdi, [r15 + S_ROPE_SHORT + SL.w]
.long_layer:
        xor     eax, eax
        test    rdi, rdi
        jz      .done
.found:
        mov     esi, [rdi+TN.ne0]
        call    vec_data
.done:
        movsd   xmm0, [rsp]
        movsd   xmm1, [rsp+8]
        movss   xmm2, [rsp+16]
        add     rsp, 24
        ret
.plain:
        xor     eax, eax
        ret

; ---- what a layer is -------------------------------------------------------------------

shape_std:                              ; fills in LY from the settings
        SAVE    rbx, r12, r13
        ; a sliding window?
        xor     ebx, ebx
        test    dword [rc_flags], F_SWA
        jz      .not_swa
        cmp     dword [hp_swa], 0
        je      .not_swa
        call    swa_layer
        mov     ebx, eax
.not_swa:
        mov     [r15+LY.swa], ebx
        mov     eax, [hp_swa]
        imul    eax, ebx
        mov     [r15+LY.window], eax
        mov     rdi, [hp_heads_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        mov     r12d, eax
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        mov     edx, r12d
        call    hp_layer
        mov     r13d, eax
        mov     edi, r12d
        mov     esi, r13d
        mov     edx, [hp_hk]
        mov     ecx, [hp_hv]
        test    ebx, ebx
        jz      .sizes
        mov     edx, [hp_hk_swa]
        mov     ecx, [hp_hv_swa]
.sizes:
        call    layer_heads
        test    r12d, r12d
        jz      .none
        cmp     r12d, 1024
        ja      .bad
        test    r13d, r13d
        jz      .bad
        mov     eax, r12d
        xor     edx, edx
        div     r13d
        test    edx, edx
        jnz     .bad
        mov     eax, [r15+LY.hk]
        mov     ecx, [r15+LY.hv]
        dec     eax
        dec     ecx
        or      eax, ecx
        cmp     eax, 1 << 16
        ja      .bad
        mov     dword [r15+LY.caches], 1
        call    layer_rope
        movss   xmm0, [rc_kq]
        cmp     dword [rc_kq], 0
        jne     .scale
        cvtsi2ss xmm1, dword [r15+LY.hk]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
.scale:
        movss   [r15+LY.kq], xmm0
.none:
        RESTORE rbx, r12, r13
        ret
.bad:
        DIE     "the attention heads given in the model file are not supported"

swa_layer:                              ; r14d = number of a layer -> eax = 1 when it has a sliding window
        mov     rdi, [hp_swa_kv]
        mov     r8d, [rc_swa_n]
        test    rdi, rdi
        jz      .every
        cmp     dword [rdi+KV.type], GV_ARR
        jne     .number
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        test    eax, eax
        setnz   al
        movzx   eax, al
        ret
.number:
        call    kv_int
        mov     r8d, eax
.every:
        test    r8d, r8d
        jz      .yes
        mov     eax, r14d
        xor     edx, edx
        div     r8d
        test    dword [rc_flags], F_DENSE1
        jnz     .first
        inc     edx
        xor     eax, eax
        cmp     edx, r8d
        setne   al
        ret
.first:
        xor     eax, eax
        test    edx, edx
        setnz   al
        ret
.yes:
        mov     eax, 1
        ret

; ---- what is special in a family ---------------------------------------------------------

%macro SWA_DEFAULT 2                    ; window, one of n layers sees everything
        KEY_INT ".attention.sliding_window", hp_swa, %1
        mov     dword [rc_swa_n], %2
%endmacro
%macro KQ_HEADS 1                       ; for models with %1 layers the scores are divided by the
        cmp     dword [hp_layers], %1   ;   root of embedding / heads
        call    kq_heads
%endmacro
kq_heads:
        jne     .ret
        mov     rdi, [hp_heads_kv]
        xor     esi, esi
        mov     edx, 1
        call    hp_layer
        cvtsi2ss xmm1, eax
        cvtsi2ss xmm0, dword [hp_embd]
        divss   xmm1, xmm0
        sqrtss  xmm1, xmm1
        movss   [rc_kq], xmm1
.ret:
        ret

su_gemma2:
        SWA_DEFAULT 4096, 2
        KEY_FLT ".attn_logit_softcapping",  rc_softcap, f_50
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_30
        KQ_HEADS 46
        ret

su_gemma3:
        SWA_DEFAULT 0, 6
        KEY_FLT ".rope.freq_base_swa",      rope_base_swa, f_1e4
        mov     dword [rc_swa_plain], 1
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_zero
        KQ_HEADS 62
        ret

su_phi3:
        and     dword [rc_flags], ~F_SWA        ; the files give a window that llama.cpp does not use
        ret

section .rdata
%macro ACT_NAME 2
  %strlen name_len %2
        db      %1, name_len, %2
%endmacro
act_names:                              ; .hidden_activation
        ACT_NAME ACT_GELU_ERF, "gelu"
        ACT_NAME ACT_GELU_ERF, "gelu_python"
        ACT_NAME ACT_GELU,     "gelu_pytorch_tanh"
        ACT_NAME ACT_GELU,     "gelu_new"
        ACT_NAME ACT_GELU,     "gelu_fast"
        ACT_NAME ACT_GELU,     "gelu_accurate"
        ACT_NAME ACT_GELU,     "gelu_python_tanh"
        ACT_NAME ACT_SILU,     "silu"
        ACT_NAME ACT_SILU,     "swish"
        ACT_NAME ACT_RELU,     "relu"
        ACT_NAME ACT_GELU,     "geglu"
        ACT_NAME ACT_SILU,     "swiglu"
        ACT_NAME ACT_RELU,     "reglu"
        db      0, 0
section CODE
act_named:                              ; the activation of the file, if it names one
        LSTR    rdi, esi, ".hidden_activation"
        call    kv_arch
        test    rax, rax
        jz      .ret
        SAVE    rbx, r12, r13
        mov     rdi, rax
        call    kv_text
        mov     r12, rax
        mov     r13d, edx
        lea     rbx, [act_names]
.name:
        movzx   ecx, byte [rbx+1]
        test    ecx, ecx
        jz      .done
        lea     rdx, [rbx+2]
        mov     rdi, r12
        mov     esi, r13d
        call    str_eq
        je      .found
        movzx   ecx, byte [rbx+1]
        lea     rbx, [rbx+rcx+2]
        jmp     .name
.found:
        movzx   eax, byte [rbx]
        mov     [rc_act], eax
.done:
        RESTORE rbx, r12, r13
.ret:
        ret

su_gptneox:                             ; GPT-NeoX-20B itself has the approximation of GELU
        cmp     dword [hp_layers], 44
        jne     .activation
        mov     dword [rc_act], ACT_GELU
.activation:
        call    act_named
        KEY_INT ".use_parallel_residual", rc_vscale, 1
        cmp     dword [rc_vscale], 0
        mov     dword [rc_vscale], 0
        je      .ret
        or      dword [rc_flags], F_PAR
.ret:
        ret

su_mpt:
        KEY_FLT ".attention.max_alibi_bias", rc_alibi_max, f_zero
        cmp     dword [rc_alibi_max], 0
        je      .absolute
        mov     dword [rc_alibi], 1
.absolute:
        cmp     qword [model_slots + G_POS + SL.w], 0
        je      su_clamp
        or      dword [rc_flags], F_ABS
su_clamp:
        KEY_FLT ".attention.clamp_kqv", rc_clamp, f_zero
        ret

su_jais:
        KEY_FLT ".attention.max_alibi_bias", rc_alibi_max, f_8
        movss   xmm0, [f_one]
        cvtsi2ss xmm1, dword [hp_hk]
        divss   xmm0, xmm1
        movss   [rc_kq], xmm0
        ret

su_baichuan:
        cmp     dword [hp_layers], 40   ; the model with 13 billion weights does not rotate
        jne     .ret
        or      dword [rc_flags], F_NOROPE
        mov     dword [rc_alibi], 1
.ret:
        ret

su_stablelm:
        cmp     qword [layers + S_FFN_NORM + SL.w], 0
        jne     .ret
        or      dword [rc_flags], F_PAR
.ret:
        ret

su_plamo3:
        SWA_DEFAULT 0, 8
        ret

su_command_r:
        KEY_FLT ".logit_scale", rc_logit_scale, f_one
        ret
su_cohere2:
        SWA_DEFAULT 4096, 4
        mov     dword [rc_rope_when], ROPE_SWA
        jmp     su_command_r

su_cohere2moe:
        SWA_DEFAULT 4096, 4
        or      dword [rc_flags], F_DENSE1
        mov     dword [rc_moe_half], 1
        KEY_INT ".leading_dense_block_count", rc_rope_first, 0
        LSTR    rdi, esi, ".attention.layer_norm_rms_epsilon"
        call    kv_arch
        test    rax, rax
        jz      .layer_norm
        cmp     dword [rc_eps], 0
        jne     su_command_r
.layer_norm:
        KEY_FLT ".attention.layer_norm_epsilon", rc_eps, f_1e_5
        or      dword [rc_flags], F_LN
        jmp     su_command_r

su_olmo2:
        mov     dword [rc_swa_n], 4
        mov     dword [rc_swa_plain], 1
        ret

su_exaone4:                             ; only the layers with a window know positions, if there are some
        cmp     dword [hp_swa], 0
        je      .ret
        mov     dword [rc_swa_n], 4
        call    swa_any
        jz      .ret
        or      dword [rc_flags], F_SWA
        mov     dword [rc_rope_when], ROPE_SWA
        mov     eax, [rope_base]
        mov     [rope_base_swa], eax
.ret:
        ret
swa_any:                                ; ZF clear when a layer has a sliding window
        SAVE    r14, r15
        xor     r14d, r14d
.layer:
        call    swa_layer
        test    eax, eax
        jnz     .ret
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .layer
        xor     eax, eax
.ret:
        RESTORE r14, r15
        test    eax, eax
        ret
su_exaone_moe:
        SWA_DEFAULT 128, 4
        mov     dword [rc_rope_when], ROPE_SWA
        ret

su_bailingmoe:
        cvtsi2ss xmm1, dword [hp_rot]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rc_kq], xmm0
        ret

su_afmoe:
        SWA_DEFAULT 0, 4
su_smollm3:
        mov     dword [rc_rope_when], ROPE_NOT_LAST
        mov     dword [rc_rope_skip], 4
        ret

su_hunyuan:                             ; a longer context: base * alpha^(n / (n-2))
        KEY_FLT ".rope.scaling.alpha", rc_vscale, f_zero
        movss   xmm0, [rc_vscale]
        mov     dword [rc_vscale], 0
        xorps   xmm1, xmm1
        ucomiss xmm0, xmm1
        jbe     .ret
        cvtss2sd xmm0, xmm0
        mov     eax, [hp_rot]
        cvtsi2sd xmm1, eax
        sub     eax, 2
        cvtsi2sd xmm2, eax
        divsd   xmm1, xmm2
        call    pow_d
        cvtss2sd xmm1, [rope_base]
        mulsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        movss   [rope_base], xmm0
        movss   [rope_base_swa], xmm0
.ret:
        ret

su_gpt_oss:
        mov     dword [rc_swa_n], 2
        mov     dword [rc_moe_act], ACT_OAI
        ret

; limits for gate and up, a number for every layer or one for all
activation_limits:
        SAVE    r12, r13, r14
        LSTR    rdi, esi, ".swiglu_clamp_exp"
        call    kv_arch
        mov     r12, rax
        LSTR    rdi, esi, ".swiglu_clamp_shexp"
        call    kv_arch
        mov     r13, rax
        test    rax, rax
        jnz     .both
        cmp     dword [rc_limit_same], 0
        cmovne  r13, r12
.both:
        xor     r14d, r14d
.layer:
        mov     rdi, r12
        mov     esi, r14d
        xorps   xmm0, xmm0
        call    hp_layer_f
        lea     rax, [rc_limit_exp]
        movss   [rax+r14*4], xmm0
        mov     rdi, r13
        mov     esi, r14d
        xorps   xmm0, xmm0
        call    hp_layer_f
        lea     rax, [rc_limit_ffn]
        movss   [rax+r14*4], xmm0
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .layer
        RESTORE r12, r13, r14
        ret

su_glm4:                                ; with sections for pictures the two halves rotate
        LSTR    rdi, esi, ".rope.dimension_sections"
        call    kv_arch
        mov     rdi, rax
        mov     esi, 1
        xor     edx, edx
        call    hp_layer
        test    eax, eax
        jz      .ret
        and     dword [rc_flags], ~F_ADJ
.ret:
        ret

su_smallthinker:
        cmp     dword [hp_swa], 0
        je      .no_window
        mov     dword [hp_swa], 4096    ; whatever the file says
.no_window:
        mov     dword [rc_swa_n], 4
        KEY_INT ".attention.sliding_window_pattern", rc_rope_skip, 4
        mov     dword [rc_rope_when], ROPE_NOT_FIRST
        mov     dword [rc_router], REF(B_S, 0)
        SETFN   rc_layer, .layer
        ret
.layer:                                 ; the experts are chosen by what comes into the layer
        lea     rdi, [c_copy]
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        jmp     layer_std

su_mimo2:
        KEY_FLT ".attention.value_scale", rc_vscale, f_one
su_swa_list:
        ret

su_mellum:
        mov     dword [rc_swa_n], 4
        mov     dword [rc_swa_plain], 1
        ret

su_muse_glimmer:
        SWA_DEFAULT 0, 4
        mov     dword [rc_rope_when], ROPE_SWA
        SETF    rc_post_eps, f_1e_8
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_30
        jmp     su_command_r

su_flint:                               ; a list says which layers rotate, all of them in the same way
        mov     eax, [rope_base]
        mov     [rope_base_swa], eax
        LSTR    rdi, esi, ".attention.rope_pattern"
        call    kv_arch
        mov     [rc_rope_kv], rax
        ret

su_laguna:                              ; gates of attention that may be larger than 1
        SWA_DEFAULT 0, 4
        mov     dword [rc_gate_act], ACT_SOFTPLUS
su_aion:
        mov     dword [rc_swa_plain], 1
        ret

su_k2_horizon:
        KEY_INT ".attention.group_norm_groups", rc_norm_groups, 1
        KEY_INT ".attention.value_expert_used_count", rc_value_used, 0
        mov     dword [rc_gate_act], ACT_SOFTPLUS
        SETF    rc_gate_beta, f_ln2     ; log2(1 + 2^x)
        ret

su_nanbeige:                            ; all layers run several times, with caches of their own each time
        KEY_INT ".num_loops", loop_count, 1
        KEY_INT ".skip_loop_final_norm", loop_bare, 0
        call    ink_number
        mov     edx, [hp_layers]
        mov     [loop_layers], edx
        mov     eax, [loop_count]
        dec     eax
        cmp     eax, LAYERS_MAX
        jae     .bad
        inc     eax
        imul    eax, edx
        cmp     eax, LAYERS_MAX
        ja      .bad
        mov     [hp_layers], eax
        mov     r8d, edx
        xor     edx, edx
.repeat:
        lea     eax, [rdx+r8]
        cmp     eax, [hp_layers]
        jae     .repeated
        call    layer_copy
        inc     edx
        jmp     .repeat
.repeated:
        SETFN   rc_shape, .shape
        SETFN   rc_layer, .layer
        ret
.bad:
        DIE     "the layers of this model run too often"
.shape:
        push    r14
        mov     r14d, [r15+LY.phys]     ; what the file says about it
        call    shape_std
        pop     r14
        ret
.layer:
        call    layer_std
        lea     eax, [r14+1]
        cmp     eax, [hp_layers]
        je      .ret
        cmp     dword [loop_bare], 0
        jne     .ret
        xor     edx, edx
        div     dword [loop_layers]
        test    edx, edx
        jnz     .ret
        lea     rdi, [model_slots + G_OUT_NORM]
        jmp     plan_build.norm_x
.ret:
        ret

su_muse_spark:                          ; x = x * alpha + part(x) * beta, with experts in every layer
        mov     dword [rc_rope_when], ROPE_SWA
        mov     dword [rc_swa_plain], 1
        KEY_FLT ".post_norm_epsilon", rc_post_eps
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_zero
        KEY_FLT ".logit_scale", rc_logit_scale, f_one
        SETFN   rc_layer, .layer
        ret
.layer:
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    attn_std
        call    .post_norm
        mov     edi, S_ATTN_ALPHA
        call    .mix
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    ffn_std
        mov     edi, S_POST_FFN         ; here the weights come before the norm
        mov     esi, REF(B_T, 0)
        call    .times
        call    .post_norm
        mov     edi, S_FFN_ALPHA
.mix:
        push    rdi
        mov     esi, REF(B_X, 0)
        call    .times
        pop     rdi
        add     edi, S_ATTN_BETA - S_ATTN_ALPHA
        mov     esi, REF(B_T, 0)
        call    .times
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        jmp     e_add
.times:                                 ; esi *= the weights in the slot edi
        lea     rdi, [r15+rdi]
        mov     rdx, [rdi+SL.w]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_mulp]
        mov     ecx, [hp_embd]
        jmp     e_vector
.post_norm:                             ; without weights
        xor     edi, edi
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     ecx, [rc_post_eps]
        mov     [rax+OP.f], ecx
        ret

su_minicpm:
        KEY_FLT ".embedding_scale", rc_embd_scale, f_12
        cvtsi2ss xmm1, dword [hp_layers]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_1p4]
        divss   xmm0, xmm1
        movss   [rc_residual], xmm0
        KEY_FLT ".residual_scale", rc_residual, rc_residual
        movss   xmm0, [f_256]
        cvtsi2ss xmm1, dword [hp_embd]
        divss   xmm0, xmm1
        movss   [rc_logit_scale], xmm0
        KEY_FLT ".logit_scale", rc_logit_scale, rc_logit_scale
        jmp     granite_logits
su_granite:
        KEY_FLT ".embedding_scale", rc_embd_scale, f_one
        KEY_FLT ".residual_scale",  rc_residual, f_one
        KEY_FLT ".attention.scale", rc_kq, f_zero
        KEY_FLT ".logit_scale",     rc_logit_scale, f_one
        KEY_INT ".rope.scaling.finetuned", rc_rope_when, 1
        cmp     dword [rc_rope_when], 0
        mov     dword [rc_rope_when], 0
        jne     granite_logits
        or      dword [rc_flags], F_NOROPE
granite_logits:                         ; the scores are divided
        movss   xmm0, [f_one]
        divss   xmm0, [rc_logit_scale]
        movss   [rc_logit_scale], xmm0
        ret

su_granite_swa:
        LSTR    rdi, esi, ".attention.rope_pattern"
        call    kv_arch
        mov     [rc_rope_kv], rax
        jmp     su_granite

su_llama4:                              ; every fourth layer sees everything and does not rotate
        call    .settings
        LSTR    rdi, esi, ".attention.rope_pattern"
        call    kv_arch
        test    rax, rax
        jz      .ret
        mov     [rc_rope_kv], rax       ; but a list that says so counts more
        mov     dword [rc_rope_when], 0
        ret
.settings:
        mov     dword [rc_moe_first], MOE_FIRST << 16
        KEY_INT ".expert_count", rc_temp_len, 0
        cmp     dword [rc_temp_len], 128
        jne     .norms
        and     dword [rc_flags], ~F_BAREQK
.norms:
        SWA_DEFAULT 8192, 4
        cmp     dword [hp_swa], 0
        je      .ret
        mov     dword [hp_swa], 8192    ; whatever the file says
        mov     dword [rc_rope_when], ROPE_NOT_LAST
        mov     dword [rc_rope_skip], 4
        SETF    rc_temp_scale, f_0p1
        mov     dword [rc_temp_len], 8192
        mov     dword [rc_temp_first], 1
        mov     dword [rc_temp_still], 1
        SETFN   rc_shape, .shape
.ret:
        ret
.shape:
        mov     dword [r15+LY.chunked], 1
        jmp     shape_std

su_deci:                                ; some layers have no attention, or only its last matrix, or nothing
        SETFN   rc_shape, .shape
        SETFN   rc_layer, .layer
        SETFN   rc_attn, .attn
        ret
.shape:
        cmp     qword [r15+S_DOWN+SL.w], 0
        je      .ret
        cmp     qword [r15+S_Q+SL.w], 0
        jne     shape_std
        cmp     qword [r15+S_O+SL.w], 0
        setne   al
        movzx   eax, al
        mov     [r15+LY.heads], eax
.ret:
        ret
.layer:
        cmp     qword [r15+S_DOWN+SL.w], 0
        jne     layer_std
        UNUSED  S_ATTN_NORM, S_Q, S_K, S_V, S_O
        ret
.attn:
        cmp     dword [r15+LY.caches], 0
        jne     attn_std
        push    rdx
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_O, REF(B_A, 0), [hp_embd]
        call    g_run
        pop     rsi
        lea     rdi, [c_copy]
        mov     edx, REF(B_A, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

su_mistral3:
        KEY_FLT ".rope.scaling.yarn_log_multiplier", rope_logmul, f_zero
        call    rope_settings
        KEY_FLT ".attention.temperature_scale", rc_temp_scale, f_zero
        mov     eax, [rope_orig]
        mov     [rc_temp_len], eax
        test    eax, eax
        jnz     .ret
        mov     dword [rc_temp_scale], 0
.ret:
        ret

su_arctic:                              ; a dense network and experts, one after the other
        SETFN   rc_layer, .layer
        ret
.layer:
        SAVE    rbx, r12
        lea     rdi, [c_copy]
        mov     esi, REF(B_S, 0)        ; the experts see what the dense network saw
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     rbx, [r15+S_ROUTER+SL.w]
        mov     qword [r15+S_ROUTER+SL.w], 0
        call    layer_std
        mov     [r15+S_ROUTER+SL.w], rbx
        NORM    S_NORM_EXPS, REF(B_T, 0), REF(B_S, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    moe_std
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        RESTORE rbx, r12
        ret

su_apertus:                             ; every layer has numbers of its own for its activation
        SAVE    rbx, r12, r13, r14, r15
        lea     r15, [rc_xielu]
        xor     r14d, r14d
.layer:
        LSTR    rdi, esi, "xielu.alpha_n"
        call    .number
        call    .softplus
        movss   [r15], xmm0
        LSTR    rdi, esi, "xielu.alpha_p"
        call    .number
        call    .softplus
        movss   [r15+4], xmm0
        LSTR    rdi, esi, "xielu.beta"
        call    .number
        movss   [r15+8], xmm0
        addss   xmm0, [r15]
        movss   [r15], xmm0
        LSTR    rdi, esi, "xielu.eps"
        call    .number
        xorps   xmm0, [c_sign]
        movss   [r15+12], xmm0
        add     r15, 16
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .layer
        RESTORE rbx, r12, r13, r14, r15
        ret
.number:
        call    kv_find
        mov     rdi, rax
        mov     esi, r14d
        xorps   xmm0, xmm0
        jmp     hp_layer_f
.softplus:                              ; ln(1 + e^x)
        cvtss2sd xmm0, xmm0
        call    exp_d
        addsd   xmm0, [m_one]
        call    ln_d
        cvtsd2ss xmm0, xmm0
        ret
