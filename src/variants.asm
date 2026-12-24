; ======================================================================
; variants.asm - families whose layers are the common ones but for a step
;                or two: what is added to what, what values are made from
; ======================================================================

section .mbss
        alignb  8
lim_taps_kv     resq 1                  ; which earlier layers a layer takes its input from,
lim_taps        resd 1                  ;   so many of them
lim_ff          resd 1
lim_kept        resd 1                  ; states of layers that are kept
var_eps         resd 1
grove_groups    resd 1                  ; experts that share one of the second kind,
grove_scale     resd 1                  ;   and what those count
lim_place       resd LAYERS_MAX         ; where the state of a layer is kept, 1 = the first place, 0 = nowhere

section CODE

; ---- how the parts of a layer are added ----------------------------------------------

add_weighted:                           ; x = x * weights + part
        SAVE    rbx, r12
        mov     r12d, esi
        lea     rbx, [r15+S_ATTN_RESID]
        test    edi, edi
        jz      .weights
        lea     rbx, [r15+S_FFN_RESID]
.weights:
        mov     rdi, rbx
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_weights
        mov     esi, REF(B_X, 0)
        mov     edx, r12d
        mov     ecx, [hp_embd]
        RESTORE rbx, r12
        jmp     e_add

; The k-th part that is added (the embedding is the first one) has the weight sqrt(1/k), all before it together
; sqrt((k-1)/k)
add_balanced:
        SAVE    rbx, r12
        mov     r12d, esi
        lea     ebx, [r14*2+rdi+2]
        lea     eax, [rbx-1]
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, ebx
        divsd   xmm0, xmm1
        sqrtsd  xmm0, xmm0
        cvtsd2ss xmm0, xmm0
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_scale
        cvtsi2sd xmm1, ebx
        sqrtsd  xmm1, xmm1
        movsd   xmm0, [m_one]
        divsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        mov     esi, REF(B_X, 0)
        mov     edx, r12d
        mov     ecx, [hp_embd]
        RESTORE rbx, r12
        jmp     e_addf

; ---- settings only -------------------------------------------------------------------------

su_window_rope:                         ; only the layers with a window rotate, as the others would
        mov     dword [rc_rope_when], ROPE_SWA
        mov     eax, [rope_base]
        mov     [rope_base_swa], eax
        ret

su_bienenelfe:                          ; the numbers for the choice belong to the scores
        mov     dword [rc_route_scores], 1
        jmp     su_window_rope

su_maple:
        mov     dword [rc_rope_when], ROPE_SWA
        mov     dword [rc_clamp_act], ACT_CLAMPED_IN
        jmp     activation_limits

su_step35:                              ; layers that see everything rotate only half of each head
        shr     dword [hp_rot], 1
        mov     dword [rc_swa_plain], 1
        mov     dword [rc_clamp_act], ACT_CLAMPED
        jmp     activation_limits

su_ergo:
        SWA_DEFAULT 0, 4
        SETFN   rc_add, add_weighted
        jmp     su_window_rope

su_beam:
        mov     dword [rc_rope_when], ROPE_SWA
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_zero
        KEY_FLT ".attention.temperature_scale", rc_temp_scale, f_0p1
        KEY_INT ".attention.temperature_length", rc_temp_len, 2048
        mov     eax, 1
        mov     [rc_temp_first], eax
        mov     [rc_temp_still], eax
        mov     [rc_temp_pow], eax
        SETFN   rc_add, add_balanced
        ret

; ---- Grok ------------------------------------------------------------------------------------

section .rdata
        align   4, db 0
f_grok_logits:  dd 0.5773502691896257
f_grok_embd:    dd 78.38367176906169
f_grok_kq:      dd 0.08838834764831845
f_root_half:    dd 0.7071067811865476
section CODE

su_grok:
        KEY_FLT ".logit_scale",                 rc_logit_scale, f_grok_logits
        KEY_FLT ".embedding_scale",             rc_embd_scale, f_grok_embd
        KEY_FLT ".attention.output_scale",      rc_kq, f_grok_kq
        KEY_FLT ".attn_logit_softcapping",      rc_softcap, f_30
        KEY_FLT ".final_logit_softcapping",     rc_final_cap, f_zero
        KEY_FLT ".rope.scaling.yarn_beta_fast", rope_fast, f_8
        SETFN   rc_ffn, .experts
        lea     rdi, [layers]           ; the names of two norms mean something else here
        mov     ecx, [hp_layers]
.layer:
        mov     rax, [rdi+S_OUT_NORM+SL.w]
        mov     [rdi+S_POST_ATTN+SL.w], rax
        mov     qword [rdi+S_OUT_NORM+SL.w], 0
        mov     rax, [rdi+S_LAYER_NORM+SL.w]
        test    rax, rax
        jz      .named
        mov     [rdi+S_POST_FFN+SL.w], rax
.named:
        add     rdi, LY_size
        dec     ecx
        jnz     .layer
        ret
.experts:                               ; sometimes with a dense network beside them
        HAS     S_DOWN, moe_std
        SAVE    rbx, r12
        mov     ebx, esi
        mov     r12d, edx
        mov     edx, REF(B_S, 0)
        call    ffn_dense
        mov     esi, ebx
        mov     edx, r12d
        call    moe_std
        mov     esi, r12d
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_add
        mov     esi, r12d
        mov     ecx, [hp_embd]
        movss   xmm0, [f_root_half]
        call    e_scale
        RESTORE rbx, r12
        ret

; ---- Ricursive: values that remember the embedding -----------------------------------------------

su_ricursive:
        SWA_DEFAULT 0, 5
        mov     dword [rc_rope_when], ROPE_SWA
        mov     dword [rc_clamp_act], ACT_CLAMPED_IN
        KEY_FLT ".embedding_scale", rc_embd_scale, f_one
        cmp     dword [rc_embd_scale], 0
        jne     .scaled
        SETF    rc_embd_scale, f_one
.scaled:
        SAVE    r12, r14
        LSTR    rdi, esi, ".swiglu_clamp"
        call    kv_arch
        mov     r12, rax
        xor     r14d, r14d
.layer:
        mov     rdi, r12
        mov     esi, r14d
        xorps   xmm0, xmm0
        call    hp_layer_f
        lea     rax, [rc_limit_ffn]
        movss   [rax+r14*4], xmm0
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .layer
        RESTORE r12, r14
        cmp     qword [layers+S_VRES+SL.w], 0
        je      .ret
        SETFN   rc_begin, .begin
        SETFN   rc_attn, .attn
.ret:
        ret
.begin:
        mov     esi, REF(B_P, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_copy
.attn:                                  ; esi = input, edx = result.  Values: a mixture of the input and the embedding
        SAVE    rbx, r12
        mov     ebx, esi
        mov     r12d, edx
        lea     rdi, [r15+S_VRES]
        call    slot_number
        cvtss2sd xmm0, xmm0
        xorpd   xmm0, [m_signbit]
        call    exp_d
        addsd   xmm0, [m_one]
        movsd   xmm1, [m_one]
        divsd   xmm1, xmm0              ; sigmoid
        cvtsd2ss xmm1, xmm1
        push    rax
        movss   [rsp], xmm1
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_P, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        movss   xmm0, [f_one]
        subss   xmm0, [rsp]
        mov     esi, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_scale
        movss   xmm0, [rsp]
        pop     rax
        mov     esi, REF(B_S, 0)
        mov     edx, ebx
        mov     ecx, [hp_embd]
        call    e_addf
        mov     dword [at_vin], REF(B_S, 0)
        mov     esi, ebx
        mov     edx, r12d
        call    attn_std
        mov     dword [at_vin], 0
        RESTORE rbx, r12
        ret

; ---- Talkie: every layer adds some of the embedding --------------------------------------------

su_talkie:
        KEY_FLT ".logit_scale", rc_logit_scale
        SETFN   rc_begin, su_ricursive.begin
        SETFN   rc_layer, .layer
        ret
.layer:
        cmp     qword [r15+S_Q_NORM+SL.w], 0
        je      .no_norm
        lea     rdi, [r15+S_Q_NORM+SL.w]
        mov     esi, [r15+LY.heads]
        mov     edx, [r15+LY.hk]
        call    heads_spread
.no_norm:
        call    layer_std
        lea     rdi, [r15+S_LAYER_SCALE]
        call    slot_number
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_P, 0)
        mov     ecx, [hp_embd]
        jmp     e_addf

; ---- GroveMoE: experts that stand together share a smaller one ----------------------------------

su_grovemoe:
        KEY_INT ".experts_per_group",   grove_groups
        KEY_FLT ".expert_group_scale",  grove_scale
        cmp     dword [grove_groups], 0
        je      not_supported
        SETFN   rc_ffn, .experts
        ret
.experts:                               ; esi = input, edx = result
        SAVE    rbx, rbp, r12, r13
        mov     ebx, esi
        mov     r12d, edx
        mov     edx, REF(B_S, 0)        ; the input is needed again
        call    moe_std
        mov     rdi, [hp_used_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        mov     ebp, eax
        lea     rdi, [c_regroup]
        xor     esi, esi
        xor     edx, edx
        mov     ecx, ebp
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [grove_groups]
        mov     [rax+OP.j], ecx
        mov     edi, LY_size            ; a layer with nothing but the second kind
        call    mem_alloc
        lea     rdi, [r15+S_DOWN_CH]
        mov     rcx, [rdi+SL.w]
        test    rcx, rcx
        jz      slot_missing
%macro MOVE_SLOT 2
        movups  xmm0, [r15+%1]
        movups  [rax+%2], xmm0
        mov     rcx, [r15+%1+16]
        mov     [rax+%2+16], rcx
%endmacro
        MOVE_SLOT S_GATE_CH, S_GATE_EXPS
        MOVE_SLOT S_UP_CH, S_UP_EXPS
        MOVE_SLOT S_DOWN_CH, S_DOWN_EXPS
        push    r15
        mov     r15, rax
        cmp     dword [g_rest], 1
        jne     .vector_known
        mov     ebx, REF(B_H, 0)
.vector_known:
        mov     r13d, REF(B_A, 0)
        call    moe_op
        pop     r15
        mov     esi, r12d
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        mov     esi, r12d
        mov     edx, REF(B_A, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [grove_scale]
        call    e_addf
        RESTORE rbx, rbp, r12, r13
        ret

c_regroup:                              ; not the chosen experts, but the groups of j that they belong to.  n = how many
        mov     r12d, [moe_row]
        imul    r12d, ebx
        shl     r12, 2
        add     r12, [moe_sel]
        xor     ecx, ecx
.next:
        mov     eax, [r12+rcx*4]
        xor     edx, edx
        div     dword [r15+OP.j]
        mov     [r12+rcx*4], eax
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .next
        ret

; ---- Quark: a short convolution beside attention, values of the first layer in all others -----------

su_quark:
        SWA_DEFAULT 0, 4
        mov     dword [rc_swa_plain], 1
        KEY_FLT ".rope.freq_base_swa", rope_base_swa
        cmp     qword [model_slots+G_ROPE_FREQS+SL.w], 0
        je      .no_factors
        SETF    rope_scale, f_one
        mov     dword [rope_yarn], 0
.no_factors:
        KEY_INT ".shortconv.l_cache", rc_conv
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      not_supported
        test    dword [hp_embd], 15
        jnz     not_supported
        SETFN   rc_shape, .shape
        SETFN   rc_attn, .attn
        SETFN   rc_more, .more
        SETFN   rc_values, .values
        SETFN   rc_add, add_balanced
        ret
.shape:
        call    shape_std
        cmp     dword [r15+LY.swa], 0
        je      .ret
        mov     ecx, [rc_conv]
        dec     ecx
        mov     eax, [hp_embd]
        call    state_bytes_of
        mov     [r15+LY.state_bytes], rax
.ret:
        ret
.attn:                                  ; esi = input, edx = result
        cmp     qword [r15+LY.state_bytes], 0
        je      attn_std
        SAVE    rbx, r12, r13
        mov     ebx, esi
        mov     r12d, edx
        mov     r13d, [cropped]         ; attention still needs all tokens
        mov     dword [cropped], 1
        mov     edx, REF(B_S, 0)
        call    attn_conv
        mov     [cropped], r13d
        mov     esi, ebx
        mov     edx, r12d
        call    attn_std
        mov     esi, r12d               ; convolution + (attention - convolution) * weights
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [f_minus_1]
        call    e_addf
        lea     rdi, [r15+S_LOCAL_MIX]
        mov     esi, r12d
        mov     ecx, [hp_embd]
        call    e_weights
        mov     esi, r12d
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        RESTORE rbx, r12, r13
        jmp     e_add
.numbers:                               ; -> ecx = 1 + heads in the first layer, for each head: weights for values
        lea     rcx, [layers]
        mov     ecx, [rcx+LY.kv_heads]
        inc     ecx
        imul    ecx, [r15+LY.kv_heads]
        ret
.more:
        test    r14d, r14d
        jz      .ret
        call    .numbers
        GSLOT   S_VRES_Z, REF(B_R, 0), ecx
        ret
.values:
        mov     esi, REF(B_C, 0)
        mov     edx, [at_vp]
        mov     ecx, [r15+LY.hvp]
        imul    ecx, [r15+LY.kv_heads]
        test    r14d, r14d
        jz      e_copy
        SAVE    rbx, r12
        call    .numbers
        mov     ebx, ecx
        lea     r12d, [rbx+15]
        and     r12d, -16
        add     r12d, REF(B_R, 0)       ; a copy: some become a gate, the others not
        cvtsi2ss xmm1, dword [hp_embd]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     esi, REF(B_R, 0)
        call    e_scale
        mov     esi, r12d
        mov     edx, REF(B_R, 0)
        mov     ecx, ebx
        call    e_copy
        mov     edi, ACT_SIGMOID
        mov     esi, r12d
        mov     ecx, ebx
        call    e_act
        lea     rdi, [c_softcap]        ; tanh
        mov     esi, REF(B_R, 0)
        mov     ecx, ebx
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        lea     rdi, [c_first_values]
        mov     esi, [at_vp]
        mov     edx, [r15+LY.kv_heads]
        add     edx, REF(B_R, 0)
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.kv_heads]
        mov     r9d, [r15+LY.hvp]
        call    col_op
        mov     rbx, rax
        mov     dword [rbx+OP.i], REF(B_C, 0)
        mov     [rbx+OP.j], r12d
        lea     rcx, [layers]
        mov     ecx, [rcx+LY.kv_heads]
        mov     [rbx+OP.g], ecx
        mov     rdi, [r15+S_VRES_MIX+SL.w]
        test    rdi, rdi
        jz      .missing
        mov     rax, [rdi+TN.ne1]
        cmp     eax, [r15+LY.kv_heads]
        jne     tn_check.size
        mov     esi, ecx
        call    vec_data
        mov     [rbx+OP.p], rax
        RESTORE rbx, r12
        ret
.missing:
        lea     rdi, [r15+S_VRES_MIX]
        jmp     slot_missing

; Every head (m, step) of the values a is multiplied with twice its number at j, and gets the g heads of the
; first layer at i, with the weights at b plus those at p
c_first_values:
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     [r14], rax
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     [r14+8], rax
        mov     rax, [r15+OP.p]
        mov     [r14+16], rax
        mov     eax, [r15+OP.m]
        mov     [r14+24], eax
.head:
        mov     rax, [r14+8]
        movss   xmm0, [rax]
        add     qword [r14+8], 4
        addss   xmm0, xmm0
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_scale]
        xor     ebp, ebp
.first:
        mov     rax, [r14+16]
        movss   xmm0, [r13]
        addss   xmm0, [rax]
        add     r13, 4
        add     qword [r14+16], 4
        mov     esi, [r15+OP.step]
        imul    esi, ebp
        shl     rsi, 2
        add     rsi, [r14]
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [r15+OP.g]
        jb      .first
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        dec     dword [r14+24]
        jnz     .head
        ret

; ---- Limite ------------------------------------------------------------------------------------------
; Tokens have a second embedding for the values, the result of a head loses what points in the direction of
; its own value, and some layers take a mixture of the states before earlier layers

su_limite:
        SWA_DEFAULT 0, 4
        KEY_FLT ".attention.scale",             rc_kq
        KEY_FLT ".attention.xsa_epsilon",       var_eps, f_zero
        SETFN   rc_begin, .begin
        SETFN   rc_layer, .layer
        SETFN   rc_more, .more
        SETFN   rc_values, .values
        SETFN   rc_heads, .heads
        SETFN   rc_scores, .scores
        SETFN   rc_add, add_weighted
        KEY_INT ".mudd.tap_count",              lim_taps, 0
        mov     eax, [lim_taps]
        test    eax, eax
        jz      .no_taps
        cmp     eax, LAYERS_MAX
        ja      not_supported
        KEY_INT ".mudd.feed_forward_length",    lim_ff
        KEY_ENTRY ".mudd.tap_indices",          lim_taps_kv
        SAVE    r12, r13
        xor     r12d, r12d
.layer_taps:
        lea     rax, [layers]
        imul    rcx, r12, LY_size
        cmp     qword [rax+rcx+S_MUDD_UP+SL.w], 0
        je      .next_layer
        xor     r13d, r13d
.tap:
        mov     eax, r12d
        mov     ecx, r13d
        call    .tap_of
        cmp     eax, r12d
        ja      not_supported
        lea     rcx, [lim_place]
        cmp     dword [rcx+rax*4], 0
        jne     .placed
        inc     dword [lim_kept]
        mov     edx, [lim_kept]
        mov     [rcx+rax*4], edx
.placed:
        inc     r13d
        cmp     r13d, [lim_taps]
        jb      .tap
.next_layer:
        inc     r12d
        cmp     r12d, [hp_layers]
        jb      .layer_taps
        RESTORE r12, r13
.no_taps:
        jmp     su_window_rope
.tap_of:                                ; eax = layer, ecx = number -> eax = the layer whose input it takes
        imul    eax, [lim_taps]
        lea     esi, [rax+rcx]
        mov     rdi, [lim_taps_kv]
        mov     edx, -1
        jmp     hp_layer

.begin:                                 ; the second embedding, with heads rounded up
        SAVE    rbx, r12
        lea     rbx, [layers]
        mov     r12d, [rbx+LY.hv]
        lea     rdi, [model_slots + G_VALUE]
        mov     esi, REF(B_W, 0)
        mov     edx, r12d
        imul    edx, [rbx+LY.kv_heads]
        call    e_embed
        lea     rdi, [c_heads]
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, r12d
        mov     r8d, [rbx+LY.kv_heads]
        mov     r9d, [rbx+LY.hvp]
        call    col_op
        mov     [rax+OP.i], r12d
        RESTORE rbx, r12
        ret

.layer:
        SAVE    rbx, r12
        lea     rax, [lim_place]
        mov     esi, [rax+r14*4]
        dec     esi
        js      .not_kept
        imul    esi, [hp_embd]
        add     esi, REF(B_P, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_copy
.not_kept:
        mov     ebx, REF(B_X, 0)
        HAS     S_MUDD_UP, .input
        mov     ebx, REF(B_T, 0)
        NORM    S_ATTN_NORM, ebx, REF(B_X, 0), [hp_embd]
        mov     esi, ebx
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_MUDD_DOWN, REF(B_G, 0), [lim_ff]
        call    g_run
        mov     edi, ACT_GELU_ERF
        mov     esi, REF(B_G, 0)
        mov     ecx, [lim_ff]
        call    e_act
        mov     esi, REF(B_G, 0)
        mov     edx, [lim_ff]
        call    g_begin
        mov     edx, [lim_taps]
        add     edx, edx
        GSLOT   S_MUDD_UP, REF(B_E, 0), edx
        call    g_run
        mov     esi, ebx
        xor     edx, edx
        call    .mix
        mov     esi, REF(B_X, 0)
        mov     edx, [lim_taps]
        call    .mix
.input:
        NORM    S_ATTN_NORM, REF(B_T, 0), ebx, [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    attn_std
        mov     esi, REF(B_T, 0)
        xor     edi, edi
        call    add_weighted
        RESTORE rbx, r12
        jmp     layer_ffn
.mix:                                   ; esi = the sum of the kept states, with the weights edx ... in B_E
        SAVE    rbx, r12, r13
        mov     r12d, esi
        lea     r13d, [rdx+REF(B_E, 0)]
        xor     ebx, ebx
.part:
        mov     eax, r14d
        mov     ecx, ebx
        call    .tap_of
        lea     rcx, [lim_place]
        mov     edx, [rcx+rax*4]
        dec     edx
        imul    edx, [hp_embd]
        add     edx, REF(B_P, 0)
        lea     rdi, [c_addw]
        mov     esi, r12d
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        lea     ecx, [r13+rbx]
        mov     [rax+OP.i], ecx
        mov     [rax+OP.j], ebx
        inc     ebx
        cmp     ebx, [lim_taps]
        jb      .part
        RESTORE rbx, r12, r13
        ret

.more:
        HAS     S_VE_GATE, .ret
        GSLOT   S_VE_GATE, REF(B_R, 0), [r15+LY.kv_heads]
.ret:
        ret
.values:
        HAS     S_VE_GATE, .ret
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_R, 0)
        mov     ecx, [r15+LY.kv_heads]
        call    e_act
        lea     rdi, [c_heads_addw]
        mov     esi, [at_vp]
        mov     edx, REF(B_C, 0)
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.kv_heads]
        mov     r9d, [r15+LY.hvp]
        call    col_op
        mov     dword [rax+OP.i], REF(B_R, 0)
        ret
.heads:
        test    dword [r15+LY.hv], 15
        jnz     not_supported
        HAS     S_XSA, .ret
        SAVE    rbx
        lea     rdi, [c_other_ways]
        mov     esi, REF(B_A, 0)
        mov     edx, [at_vp]
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.heads]
        mov     r9d, ecx
        call    col_op
        mov     rbx, rax
        mov     ecx, [r15+LY.hvp]
        mov     [rbx+OP.i], ecx
        mov     eax, [r15+LY.heads]
        xor     edx, edx
        div     dword [r15+LY.kv_heads]
        mov     [rbx+OP.j], eax
        mov     ecx, [var_eps]
        mov     [rbx+OP.f], ecx
        mov     rdi, [r15+S_XSA+SL.w]
        mov     esi, [r15+LY.heads]
        call    vec_data
        mov     [rbx+OP.p], rax
        RESTORE rbx
        ret
.scores:                                ; c0 * sigmoid((x + c1) / c2)
        LSTR    rdi, esi, ".final_logit_sigmoid_capping"
        call    kv_arch
        test    rax, rax
        jz      .ret
        SAVE    rbx
        mov     rbx, rax
        xor     esi, esi
        call    .cap
        movss   [rc_final_cap], xmm0    ; (not used as such)
        mov     esi, 2
        call    .cap
        movss   [var_eps], xmm0
        mov     eax, [rc_final_cap]
        test    eax, eax
        jz      .no_cap
        cmp     dword [var_eps], 0
        je      .no_cap
        lea     rdi, [c_shift]
        mov     esi, REF(B_L, 0)
        xor     edx, edx
        mov     ecx, [hp_vocab]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        push    rax
        mov     esi, 1
        call    .cap
        pop     rax
        movss   [rax+OP.g], xmm0
        movss   xmm0, [f_one]
        divss   xmm0, [var_eps]
        movss   [rax+OP.f], xmm0
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_L, 0)
        mov     ecx, [hp_vocab]
        call    e_act
        mov     esi, REF(B_L, 0)
        mov     ecx, [hp_vocab]
        movss   xmm0, [rc_final_cap]
        call    e_scale
.no_cap:
        RESTORE rbx
        ret
.cap:
        mov     rdi, rbx
        xorps   xmm0, xmm0
        jmp     hp_layer_f

c_addw:                                 ; a += b * the number at i.  j = 0: a = that
        mov     eax, [r15+OP.i]
        call    ref_at
        movss   xmm0, [rax]
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        cmp     dword [r15+OP.j], 0
        je      .first
        jmp     [k_axpy]
.first:
        xorps   xmm1, xmm1
        jmp     [k_shifted]

c_heads_addw:                           ; every head (m, step) of a += the same head of b * its number at i
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     [r14], rax
        TIMES_BEGIN
        mov     rax, [r14]
        movss   xmm0, [rax]
        add     qword [r14], 4
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        TIMES_END

; Every head (m, step) of a loses what points in the direction of its vector in b, times its number at p.
; j heads have the same vector, and there are i floats from one to the next.  f = the least length of them
c_other_ways:
        AT      r12, to
        AT      r13, from
        xor     ebp, ebp
.head:
        mov     rdi, r13
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        movss   xmm1, [r15+OP.f]
        mulss   xmm1, xmm1
        maxss   xmm0, xmm1
        xorps   xmm2, xmm2
        xor     ecx, ecx
.product:
        movups  xmm3, [r12+rcx*4]
        movups  xmm4, [r13+rcx*4]       ; zeros behind the vector
        mulps   xmm3, xmm4
        addps   xmm2, xmm3
        add     ecx, 4
        cmp     ecx, [r15+OP.n]
        jb      .product
        movhlps xmm3, xmm2
        addps   xmm2, xmm3
        movaps  xmm3, xmm2
        shufps  xmm3, xmm3, 0x55
        addss   xmm2, xmm3
        divss   xmm2, xmm0
        mov     rax, [r15+OP.p]
        mulss   xmm2, [rax+rbp*4]
        xorps   xmm0, xmm0
        subss   xmm0, xmm2
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        inc     ebp
        mov     eax, ebp
        xor     edx, edx
        div     dword [r15+OP.j]
        test    edx, edx
        jnz     .same
        mov     eax, [r15+OP.i]
        lea     r13, [r13+rax*4]
.same:
        cmp     ebp, [r15+OP.m]
        jb      .head
        ret

; ---- text parts of models that look at pictures ---------------------------------------------

rope_unscaled:                          ; positions rotate without anything that makes texts longer
        mov     dword [rc_rope_plain], 1
        SETF    rope_scale, f_one
        SETF    rope_mul, f_one
        mov     dword [rope_yarn], 0
        ret

su_cogvlm:                              ; always the usual angles, whatever the file says
        SETF    rope_base, f_1e4
        SETFN   rc_shape, .shape
        jmp     rope_unscaled
.shape:
        UNUSED  S_VIS_QKV, S_VIS_O, S_VIS_GATE, S_VIS_DOWN, S_VIS_UP
        jmp     shape_std

su_deepseek2_ocr:                       ; the layers of DeepSeek 2 with the usual attention
        cmp     dword [rc_gating], 0
        jne     .gating
        mov     dword [rc_gating], GATE_SOFTMAX
.gating:
        mov     eax, [rope_base]
        cmp     eax, [f_1e4]
        jne     .bad
        movss   xmm0, [f_one]
        ucomiss xmm0, [rope_scale]
        jne     .bad
        ucomiss xmm0, [rope_mul]
        jne     .bad
        mov     eax, [hp_hk]
        mov     [hp_rot], eax
        jmp     rope_unscaled
.bad:
        DIE     "the angles of the positions in this model file are not supported"

; The first half of a head turns with the position in the text, the second one with the place in a
; picture: for text it stays as it is
su_sensenova:
        KEY_FLT ".rope.freq_base_spatial", var_eps
        mov     dword [rc_norm_halves], 1
        mov     eax, [hp_hk]
        cmp     eax, [hp_hv]
        jne     .bad
        test    eax, 31                 ; both halves have to begin at a multiple of 16
        jnz     .bad
        shr     eax, 1
        mov     [hp_rot], eax
        jmp     rope_unscaled
.bad:
        DIE     "the sizes of the heads in this model file are not supported"

head_halves:                            ; every half of a query and a key has a length of its own
        SAVE    rbx, r12, r13
        lea     rbx, [r15+S_Q_NORM]
        QHEADS
        call    .both
        cmp     dword [r15+LY.caches], 0
        je      .done
        lea     rbx, [r15+S_K_NORM]
        KHEADS
        call    .both
.done:
        RESTORE rbx, r12, r13
        ret
.both:                                  ; rbx = slot, esi = the heads, r8d of them, one every r9d floats
        mov     r12d, esi
        mov     r13d, r8d
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jz      .missing
        mov     esi, [r15+LY.hk]
        call    vec_data
        mov     rbx, rax
        call    .half
        mov     eax, [r15+LY.hk]
        shr     eax, 1
        add     r12d, eax
        lea     rbx, [rbx+rax*4]
.half:
        xor     edi, edi
        mov     esi, r12d
        mov     edx, r12d
        mov     ecx, [r15+LY.hk]
        shr     ecx, 1
        mov     r8d, r13d
        mov     r9d, [r15+LY.hkp]
        call    e_norm
        mov     [rax+OP.p], rbx
        ret
.missing:
        mov     rdi, rbx
        jmp     slot_missing
