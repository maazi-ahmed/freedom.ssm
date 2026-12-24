; ======================================================================
; slots.inc - every tensor of a layer and of a model that is known, by the
;             name it has in the model file
; ======================================================================

; SLOT constant, "name"
%macro LAYER_SLOTS 0
        SLOT    S_ATTN_NORM,    "attn_norm"
        SLOT    S_ATTN_NORM_2,  "attn_norm_2"
        SLOT    S_Q,            "attn_q"
        SLOT    S_K,            "attn_k"
        SLOT    S_V,            "attn_v"
        SLOT    S_QKV,          "attn_qkv"
        SLOT    S_O,            "attn_output"
        SLOT    S_Q_NORM,       "attn_q_norm"
        SLOT    S_K_NORM,       "attn_k_norm"
        SLOT    S_ATTN_GATE,    "attn_gate"
        SLOT    S_SINKS,        "attn_sinks"
        SLOT    S_SUB_NORM,     "attn_sub_norm"
        SLOT    S_OUT_NORM,     "attn_output_norm"
        SLOT    S_POST_ATTN,    "post_attention_norm"
        SLOT    S_FFN_NORM,     "ffn_norm"
        SLOT    S_POST_FFN,     "post_ffw_norm"
        SLOT    S_POST_FFN_1,   "post_ffw_norm_1"
        SLOT    S_POST_FFN_2,   "post_ffw_norm_2"
        SLOT    S_PRE_FFN_2,    "pre_ffw_norm_2"
        SLOT    S_FFN_SUB,      "ffn_sub_norm"
        SLOT    S_NORM_EXPS,    "ffn_norm_exps"
        SLOT    S_GATE,         "ffn_gate"
        SLOT    S_UP,           "ffn_up"
        SLOT    S_DOWN,         "ffn_down"
        SLOT    S_FFN_ACT,      "ffn.act.scales"
        SLOT    S_ROUTER,       "ffn_gate_inp"
        SLOT    S_GATE_EXPS,    "ffn_gate_exps"
        SLOT    S_UP_EXPS,      "ffn_up_exps"
        SLOT    S_DOWN_EXPS,    "ffn_down_exps"
        SLOT    S_GU_EXPS,      "ffn_gate_up_exps"
        SLOT    S_GATE_SH,      "ffn_gate_shexp"
        SLOT    S_UP_SH,        "ffn_up_shexp"
        SLOT    S_DOWN_SH,      "ffn_down_shexp"
        SLOT    S_ROUTER_SH,    "ffn_gate_inp_shexp"
        SLOT    S_EXP_BIAS,     "exp_probs_b"
        SLOT    S_LAT_DOWN,     "ffn_latent_down"
        SLOT    S_LAT_UP,       "ffn_latent_up"
        SLOT    S_ROUTED_DOWN,  "ffn_routed_down"
        SLOT    S_ROUTED_UP,    "ffn_routed_up"
        SLOT    S_ATTN_SCORE,   "attn_res_score"
        SLOT    S_FFN_SCORE,    "ffn_res_score"
        SLOT    S_LAYER_NORM,   "layer_output_norm"
        SLOT    S_LAYER_SCALE,  "layer_output_scale"
        SLOT    S_INP_GATE,     "inp_gate"
        SLOT    S_PROJ,         "proj"
        SLOT    S_POST_NORM,    "post_norm"
        SLOT    S_CONV,         "shortconv.conv"
        SLOT    S_CONV_IN,      "shortconv.in_proj"
        SLOT    S_CONV_OUT,     "shortconv.out_proj"
        SLOT    S_SSM_IN,       "ssm_in"
        SLOT    S_SSM_CONV,     "ssm_conv1d"
        SLOT    S_SSM_X,        "ssm_x"
        SLOT    S_SSM_DT,       "ssm_dt"
        SLOT    S_SSM_DT_NORM,  "ssm_dt_norm"
        SLOT    S_SSM_B_NORM,   "ssm_b_norm"
        SLOT    S_SSM_C_NORM,   "ssm_c_norm"
        SLOT    S_SSM_A,        "ssm_a"
        SLOT    S_SSM_D,        "ssm_d"
        SLOT    S_SSM_OUT,      "ssm_out"
        SLOT    S_SSM_NORM,     "ssm_norm"
        SLOT    S_SSM_ALPHA,    "ssm_alpha"
        SLOT    S_SSM_BETA,     "ssm_beta"
        SLOT    S_SSM_BA,       "ssm_ba"
        SLOT    S_Q_A,          "attn_q_a"
        SLOT    S_Q_B,          "attn_q_b"
        SLOT    S_Q_A_NORM,     "attn_q_a_norm"
        SLOT    S_KV_A,         "attn_kv_a_mqa"
        SLOT    S_KV_A_NORM,    "attn_kv_a_norm"
        SLOT    S_KV_B,         "attn_kv_b"
        SLOT    S_ATTN_KV,      "attn_kv"
        SLOT    S_OUT_A,        "attn_output_a"
        SLOT    S_OUT_B,        "attn_output_b"
        SLOT    S_K_B,          "attn_k_b"
        SLOT    S_V_B,          "attn_v_b"
        SLOT    S_QKV_GATE,     "attn_qkv_gate"
        SLOT    S_SSM_BETAS,    "ssm_beta_alpha"
        SLOT    S_IDX_Q,        "indexer.q_proj"
        SLOT    S_IDX_K,        "indexer.k_proj"
        SLOT    S_IDX_Q_NORM,   "indexer.q_norm"
        SLOT    S_IDX_K_NORM,   "indexer.k_norm"
        SLOT    S_IDX_KA,       "indexer.attn_k"
        SLOT    S_IDX_QB,       "indexer.attn_q_b"
        SLOT    S_IDX_PROJ,     "indexer.proj"
        SLOT    S_IDX_SSMAX,    "indexer.ssmax"
        SLOT    S_ATTN_SSMAX,   "attn_ssmax"
        SLOT    S_COMP_KV,      "attn_compressor_kv"
        SLOT    S_COMP_GATE,    "attn_compressor_gate"
        SLOT    S_COMP_APE,     "attn_compressor_ape"
        SLOT    S_COMP_NORM,    "attn_compressor_norm"
        SLOT    S_IDXC_KV,      "indexer_compressor_kv"
        SLOT    S_IDXC_GATE,    "indexer_compressor_gate"
        SLOT    S_IDXC_APE,     "indexer_compressor_ape"
        SLOT    S_IDXC_NORM,    "indexer_compressor_norm"
        SLOT    S_IDXC_VALUE,   "indexer_compressor_value"
        SLOT    S_TID2EID,      "ffn_gate_tid2eid"
        SLOT    S_EXP_BIAS_VL,  "exp_probs_b_vl"
        SLOT    S_EXP_EMBD,     "ffn_exp_embd"
        SLOT    S_PASS_DOWN,    "attn_pass_lora_down"
        SLOT    S_PASS_UP,      "attn_pass_lora_up"
        SLOT    S_PASS_GATE,    "attn_pass_gate"
        SLOT    S_ENGRAM_KV,    "engram_kv"
        SLOT    S_ENGRAM_GATE,  "engram_gate"
        SLOT    S_ENGRAM_KV_B,  "engram_kv_b"
        SLOT    S_ENGRAM_ROWS,  "engram_lookup_norm"
        SLOT    S_ENGRAM_GAMMA, "engram_pre_gamma"
        SLOT    S_ENGRAM_SCALE, "engram_hc_scale"
        SLOT    S_HC_NORM,      "hc_attn_norm"          ; five that belong together,
        SLOT    S_HC_DOWN,      "hc_attn_down"
        SLOT    S_HC_UP,        "hc_attn_up"
        SLOT    S_HC_SHARE,     "hc_attn_inject"
        SLOT    S_HC_BOTH,      "hc_attn_down_inject"
        SLOT    S_HCF_NORM,     "hc_ffn_norm"           ;   and the same for feed forward
        SLOT    S_HCF_DOWN,     "hc_ffn_down"
        SLOT    S_HCF_UP,       "hc_ffn_up"
        SLOT    S_HCF_SHARE,    "hc_ffn_inject"
        SLOT    S_HCF_BOTH,     "hc_ffn_down_inject"
        SLOT    S_HC_A_READ,    "hc_attn_read"
        SLOT    S_HC_A_MIX,     "hc_attn_mix"           ; two that belong together,
        SLOT    S_HC_A_WRITE,   "hc_attn_write"
        SLOT    S_HC_F_READ,    "hc_ffn_read"
        SLOT    S_HC_F_MIX,     "hc_ffn_mix"            ;   and two more
        SLOT    S_HC_F_WRITE,   "hc_ffn_write"
        SLOT    S_HC_E_READ,    "hc_moe_read"
        SLOT    S_HCA_FN,       "hc_attn_fn"            ; three that belong together,
        SLOT    S_HCA_BASE,     "hc_attn_base"
        SLOT    S_HCA_SCALE,    "hc_attn_scale"
        SLOT    S_HCF_FN,       "hc_ffn_fn"             ;   and the same for feed forward
        SLOT    S_HCF_BASE,     "hc_ffn_base"
        SLOT    S_HCF_SCALE,    "hc_ffn_scale"
        SLOT    S_PLE_KEY,      "ple_key"
        SLOT    S_PLE_VALUE,    "ple_value"
        SLOT    S_PLE_NORM_K,   "ple_norm_key"
        SLOT    S_PLE_NORM_Q,   "ple_norm_query"
        SLOT    S_PLE_NORM_C,   "ple_norm_conv"
        SLOT    S_PLE_CONV,     "ple_conv1d"
        SLOT    S_REL,          "attn_rel"
        SLOT    S_REL_B,        "attn_rel_b"            ; for t5.asm
        SLOT    S_REL_BIAS,     "attn_rel_bias"
        SLOT    S_REL_CLIP,     "attn_rel_clip"
        SLOT    S_Q_CLIP,       "attn_q_clip"
        SLOT    S_SINK_PROJ,    "attn_sink_proj"
        SLOT    S_Q_INP_NORM,   "attn_q_inp_norm"       ; in this order
        SLOT    S_K_INP_NORM,   "attn_k_inp_norm"
        SLOT    S_V_INP_NORM,   "attn_v_inp_norm"
        SLOT    S_K_CONV,       "attn_k_conv"
        SLOT    S_V_CONV,       "attn_v_conv"
        SLOT    S_K_TAPS,       "attn_k_conv_proj"
        SLOT    S_V_TAPS,       "attn_v_conv_proj"
        SLOT    S_ATTN_CONV,    "attn_post_conv"
        SLOT    S_FFN_CONV,     "ffn_post_conv"
        SLOT    S_ATTN_MIX,     "attn_res_query"
        SLOT    S_FFN_MIX,      "ffn_res_query"
        SLOT    S_LOOP_MIX,     "loop_msg_query"
        SLOT    S_LOOP_CTRL,    "loop_q_ctrl_down"      ; three for each of q, k, v and feed forward,
        SLOT    S_LOOP_QG,      "loop_q_ctrl_gain"      ;   in this order
        SLOT    S_LOOP_QF,      "loop_q_ctrl_forget"
        SLOT    S_LOOP_KD,      "loop_k_ctrl_down"
        SLOT    S_LOOP_KG,      "loop_k_ctrl_gain"
        SLOT    S_LOOP_KF,      "loop_k_ctrl_forget"
        SLOT    S_LOOP_VD,      "loop_v_ctrl_down"
        SLOT    S_LOOP_VG,      "loop_v_ctrl_gain"
        SLOT    S_LOOP_VF,      "loop_v_ctrl_forget"
        SLOT    S_LOOP_FD,      "loop_ffn_ctrl_down"
        SLOT    S_LOOP_FG,      "loop_ffn_ctrl_gain"
        SLOT    S_LOOP_FF,      "loop_ffn_ctrl_forget"
        SLOT    S_SSM_CONV_Q,   "ssm_conv1d_q"
        SLOT    S_SSM_CONV_K,   "ssm_conv1d_k"
        SLOT    S_SSM_CONV_V,   "ssm_conv1d_v"
        SLOT    S_SSM_F_A,      "ssm_f_a"
        SLOT    S_SSM_F_B,      "ssm_f_b"
        SLOT    S_SSM_G_A,      "ssm_g_a"
        SLOT    S_SSM_G_B,      "ssm_g_b"
        SLOT    S_SSM_G,        "ssm_g"
        SLOT    S_SSM_RDA,      "ssm_rda"
        SLOT    S_STEER,        "ffn_effort_steer"
        SLOT    S_V_GATE,       "attn_v_gate"
        SLOT    S_V_EXPS,       "attn_v_exps"
        SLOT    S_ATTN_ALPHA,   "attn_resid_alpha"
        SLOT    S_ATTN_BETA,    "attn_resid_beta"
        SLOT    S_FFN_ALPHA,    "ffn_resid_alpha"
        SLOT    S_FFN_BETA,     "ffn_resid_beta"
        SLOT    S_LAT_NORM,     "ffn_pre_exp_norm"
        SLOT    S_ROUTED_NORM,  "ffn_routed_norm"
        SLOT    S_EXP_NORM,     "ffn_post_exp_norm"
        SLOT    S_SH_NORM,      "ffn_post_shexp_norm"
        SLOT    S_ATTN_RESID,   "attn_resid_scale"
        SLOT    S_FFN_RESID,    "ffn_resid_scale"
        SLOT    S_VRES,         "attn_vres_lambda"
        SLOT    S_VRES_Z,       "attn_value_res_z"
        SLOT    S_VRES_MIX,     "attn_value_res_lambda"
        SLOT    S_LOCAL_MIX,    "local_mix"
        SLOT    S_VE_GATE,      "attn_ve_gate"
        SLOT    S_XSA,          "attn_xsa_alpha"
        SLOT    S_MUDD_DOWN,    "mudd_down"
        SLOT    S_MUDD_UP,      "mudd_up"
        SLOT    S_GATE_CH,      "ffn_gate_chexps"
        SLOT    S_UP_CH,        "ffn_up_chexps"
        SLOT    S_DOWN_CH,      "ffn_down_chexps"
        SLOT    S_ALTUP_COR,    "altup_correct_coef"
        SLOT    S_ALTUP_CORS,   "altup_correct_scale"
        SLOT    S_ALTUP_PRE,    "altup_predict_coef"
        SLOT    S_ALTUP_ROUT,   "altup_router"
        SLOT    S_ALTUP_RNORM,  "altup_router_norm"
        SLOT    S_LAUREL_L,     "laurel_l"
        SLOT    S_LAUREL_R,     "laurel_r"
        SLOT    S_LAUREL_NORM,  "laurel_post_norm"
        SLOT    S_VIS_QKV,      "vis_attn_qkv"          ; CogVLM: the same for pictures
        SLOT    S_VIS_O,        "vis_attn_output"
        SLOT    S_VIS_GATE,     "vis_gate"
        SLOT    S_VIS_DOWN,     "vis_down"
        SLOT    S_VIS_UP,       "vis_up"
        SLOT    S_ROPE_FREQS,   "rope_freqs"
        SLOT    S_ROPE_LONG,    "rope_factors_long"
        SLOT    S_ROPE_SHORT,   "rope_factors_short"
        SLOT    S_TM_W0,        "time_mix_w0"
        SLOT    S_TM_W1,        "time_mix_w1"
        SLOT    S_TM_W2,        "time_mix_w2"
        SLOT    S_TM_A0,        "time_mix_a0"
        SLOT    S_TM_A1,        "time_mix_a1"
        SLOT    S_TM_A2,        "time_mix_a2"
        SLOT    S_TM_V0,        "time_mix_v0"
        SLOT    S_TM_V1,        "time_mix_v1"
        SLOT    S_TM_V2,        "time_mix_v2"
        SLOT    S_TM_G1,        "time_mix_g1"
        SLOT    S_TM_G2,        "time_mix_g2"
        SLOT    S_TM_LERP_F,    "time_mix_lerp_fused"
        SLOT    S_TM_LERP_X,    "time_mix_lerp_x"
        SLOT    S_TM_LERP_W,    "time_mix_lerp_w"
        SLOT    S_TM_LERP_K,    "time_mix_lerp_k"
        SLOT    S_TM_LERP_V,    "time_mix_lerp_v"
        SLOT    S_TM_LERP_R,    "time_mix_lerp_r"
        SLOT    S_TM_LERP_G,    "time_mix_lerp_g"
        SLOT    S_TM_FIRST,     "time_mix_first"
        SLOT    S_TM_DECAY,     "time_mix_decay"
        SLOT    S_TM_DECAY_W1,  "time_mix_decay_w1"
        SLOT    S_TM_DECAY_W2,  "time_mix_decay_w2"
        SLOT    S_TM_K_K,       "time_mix_k_k"
        SLOT    S_TM_K_A,       "time_mix_k_a"
        SLOT    S_TM_R_K,       "time_mix_r_k"
        SLOT    S_TM_KEY,       "time_mix_key"
        SLOT    S_TM_VALUE,     "time_mix_value"
        SLOT    S_TM_RECEPT,    "time_mix_receptance"
        SLOT    S_TM_GATE,      "time_mix_gate"
        SLOT    S_TM_LN,        "time_mix_ln"
        SLOT    S_TM_OUT,       "time_mix_output"
        SLOT    S_CM_LERP_K,    "channel_mix_lerp_k"
        SLOT    S_CM_LERP_R,    "channel_mix_lerp_r"
        SLOT    S_CM_KEY,       "channel_mix_key"
        SLOT    S_CM_VALUE,     "channel_mix_value"
        SLOT    S_CM_RECEPT,    "channel_mix_receptance"
        SLOT    S_CCA_CONV_GRP, "cca_conv_grp"
        SLOT    S_CCA_TEMP,     "cca_temp"
        SLOT    S_ATTN_RES_HS,  "attn_res_scale_hs"
        SLOT    S_FFN_RES_HS,   "ffn_res_scale_hs"
        SLOT    S_ROUTER_EDA,   "ffn_router_eda"
        SLOT    S_ROUTER_NORM,  "ffn_router_norm"
        SLOT    S_ROUTER_FC1,   "ffn_router_fc1"
        SLOT    S_ROUTER_FC2,   "ffn_router_fc2"
        SLOT    S_ROUTER_OUT,   "ffn_router_out"
%endmacro
%macro MODEL_SLOTS 0
        SLOT    G_EMBD,         "token_embd"
        SLOT    G_POS,          "position_embd"
        SLOT    G_TYPES,        "token_types"
        SLOT    G_EMBD_NORM,    "token_embd_norm"
        SLOT    G_OUT_NORM,     "output_norm"
        SLOT    G_ENC_NORM,     "enc.output_norm"
        SLOT    G_OUT,          "output"
        SLOT    G_ROPE_FREQS,   "rope_freqs"
        SLOT    G_ROPE_LONG,    "rope_factors_long"
        SLOT    G_ROPE_SHORT,   "rope_factors_short"
        SLOT    G_PL_EMBD,      "per_layer_token_embd"
        SLOT    G_PL_PROJ,      "per_layer_model_proj"
        SLOT    G_PL_NORM,      "per_layer_proj_norm"
        SLOT    G_ALTUP_PROJ,   "altup_proj"
        SLOT    G_ALTUP_UN,     "altup_unembd_proj"
        SLOT    G_HC_NORM,      "output_hc_norm"
        SLOT    G_HC_DOWN,      "output_hc_down"
        SLOT    G_HC_UP,        "output_hc_up"
        SLOT    G_HC_READ,      "hc_head_read"
        SLOT    G_HC_FN,        "output_hc_fn"          ; three that belong together
        SLOT    G_HC_BASE,      "output_hc_base"
        SLOT    G_HC_SCALE,     "output_hc_scale"
        SLOT    G_MIX,          "output_res_query"
        SLOT    G_RES_SCORE,    "output_res_score"
        SLOT    G_VALUE,        "value_embd"
        SLOT    G_CLS,          "cls"                   ; for vectors of whole texts, see embed.asm
        SLOT    G_CLS_NORM,     "cls.norm"
        SLOT    G_CLS_OUT,      "cls.output"
        SLOT    G_DENSE_2,      "dense_2"
        SLOT    G_DENSE_3,      "dense_3"
        SLOT    G_HRM_ZL,       "hrm.z_l_init"
        SLOT    G_RES_SCALE_IN, "res_scale_in"
        SLOT    G_STREAMS,      "stream_embd"           ; for metis.asm
        SLOT    G_DM_WRITE,     "depth_mem_state_write"
        SLOT    G_DM_META,      "depth_mem_meta_write"
        SLOT    G_DM_ENTRY,     "depth_mem_entry_bias"
        SLOT    G_DM_QUERY,     "depth_mem_query"
        SLOT    G_DM_KEY,       "depth_mem_key"
        SLOT    G_DM_VALUE,     "depth_mem_value"
        SLOT    G_DM_OUT,       "depth_mem_out"
        SLOT    G_DM_STATE,     "depth_mem_route_state"
        SLOT    G_DM_SEEN,      "depth_mem_route_retr"
        SLOT    G_DM_CHANGE,    "depth_mem_route_diff"
        SLOT    G_DM_PAST,      "depth_mem_route_hist"
        SLOT    G_DM_ROUTE,     "depth_mem_route"
        SLOT    G_DM_GATE,      "depth_mem_stream_gate"
        SLOT    G_GO_STATE,     "cont_hidden_state"
        SLOT    G_GO_SEEN,      "cont_hidden_retr"
        SLOT    G_GO_CHANGE,    "cont_hidden_diff"
        SLOT    G_GO_ROUTE,     "cont_hidden_route"
        SLOT    G_GO_HIDDEN,    "cont_hidden"
        SLOT    G_GO_OUT,       "cont_output"
%endmacro

; the constants: offsets into the table of slots
%assign SLOT_AT 0
%macro SLOT 2
%1      equ     SLOT_AT
  %assign SLOT_AT SLOT_AT + SL_size
%endmacro
        LAYER_SLOTS
LY_SLOTS        equ SLOT_AT
%assign SLOT_AT 0
        MODEL_SLOTS
G_SLOTS         equ SLOT_AT
%unmacro SLOT 2

struc LY                        ; a layer
  .slots        resb LY_SLOTS
  .kcache       resq 1          ; keys and values of earlier tokens, a ring for every head
  .vcache       resq 1
  .source       resq 1          ; the layer whose caches are used instead, or 0
  .rope         resq 1          ; RC, or 0 = positions do not turn anything here
  .state        resq 1          ; what a recurrent layer remembers
  .state_bytes  resq 1
  .pool         resq 1          ; the keys of blocks of tokens, see sparse.asm
  .pool_norm    resq 1          ;   and weights for them, 0 = they have their length already
  .rel          resq 1          ; what distances are worth: rows of [rc_rel] floats, the farthest first,
  .bias         resq 1          ; what every head adds to a score for a distance, see t5.asm, or 0
  .maker        resq 1          ; the layer in whose cache the cells made of several tokens are, see deepseek4.asm
  .heads        resd 1
  .kv_heads     resd 1
  .hk           resd 1          ; size of a head: keys (and queries),
  .hv           resd 1          ;                 values
  .hkp          resd 1          ;   rounded up to multiples of 16
  .hvp          resd 1
  .kcell        resd 1          ; bytes of a position in the caches
  .vcell        resd 1
  .caches       resd 1          ; 1 = it has caches of its own
  .swa          resd 1          ; 1 = a sliding window layer
  .window       resd 1          ; how many positions a token sees, 0 = all
  .chunked      resd 1          ; 1 = the window does not slide, it jumps
  .ring         resd 1          ; positions its cache holds
  .kq           resd 1          ; scale of the scores
  .block        resd 1          ; tokens of a block (1 = just tokens), 0 = the layer looks at all tokens
  .blocks       resd 1          ; blocks that a token may choose
  .follows      resd 1          ;   1 = it takes the ones that the layer before has chosen
  .ratio        resd 1          ; tokens of such a cell, 0 = there are none
  .same         resd 1          ; 1 = keys are values, too
  .extent       resd 1          ;   and how many distances these are
  .dev          resd 1          ; the graphics processor that has it (+ 1), 0 = it is done here
  .picks        resd 1          ; numbers of the list of positions for each head of keys, 0 = they have one together
  .sees         resd 1          ; 0 = what is usual for the model, else SEES_*, see t5.asm
  .phys         resd 1          ; its number in the model file, where layers run several times
  .away         resd 1          ; 1 = another computer has it, see net.asm
                alignb 8        ; (whole layers are copied)
endstruc
