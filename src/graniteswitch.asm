; ======================================================================
; graniteswitch.asm - Granite Switch: Granite transformer with per-token
;                     switched LoRA adapters chosen by a single causal
;                     attention router head over activate/substitute
;                     token IDs
; ======================================================================

GSW_MAX_ADAPT   equ 4096
GSW_SLOTS       equ 14                  ; 7 projections * (lora_a, lora_b)

section .mbss
        alignb  8
gsw_loras       resq GSW_SLOTS * LAYERS_MAX
gsw_n_adapt     resd 1
gsw_rank        resd 1
gsw_gain        resd 1
gsw_act_ids     resd GSW_MAX_ADAPT
gsw_sub_ids     resd GSW_MAX_ADAPT

section .rdata
        align   4, db 0
f_gsw_gain:     dd 15.0
f_gsw_half:     dd 0.5
        align   8, db 0
gsw_suffix_names:
        db      13, "attn_q.lora_a"
        db      13, "attn_q.lora_b"
        db      13, "attn_k.lora_a"
        db      13, "attn_k.lora_b"
        db      13, "attn_v.lora_a"
        db      13, "attn_v.lora_b"
        db      18, "attn_output.lora_a"
        db      18, "attn_output.lora_b"
        db      15, "ffn_gate.lora_a"
        db      15, "ffn_gate.lora_b"
        db      13, "ffn_up.lora_a"
        db      13, "ffn_up.lora_b"
        db      15, "ffn_down.lora_a"
        db      15, "ffn_down.lora_b"
        db      0
section CODE

su_granite_switch:
        call    su_granite
        KEY_INT ".adapters.count",      gsw_n_adapt
        KEY_INT ".adapters.lora_rank",  gsw_rank
        KEY_FLT ".adapters.router_gain", gsw_gain, f_gsw_gain
        mov     eax, [gsw_n_adapt]
        cmp     eax, GSW_MAX_ADAPT
        ja      .bad
        mov     eax, [gsw_rank]
        dec     eax
        cmp     eax, GSW_MAX_ADAPT - 1
        ja      .bad
        ; read activate and substitute token ID arrays
        LSTR    rdi, esi, ".adapters.token_ids_activate"
        call    kv_arch
        test    rax, rax
        jz      .bad_arr
        mov     r12, rax
        LSTR    rdi, esi, ".adapters.token_ids_substitute"
        call    kv_arch
        test    rax, rax
        jz      .bad_arr
        mov     r13, rax
        mov     r14d, [gsw_n_adapt]
        ; verify array lengths
        test    r14d, r14d
        jz      .ids_done
        cmp     dword [r12+KV.type], GV_ARR
        jne     .bad_arr
        cmp     dword [r13+KV.type], GV_ARR
        jne     .bad_arr
        mov     rax, [r12+KV.val]
        cmp     [rax+4], r14
        jne     .bad_arr
        mov     rax, [r13+KV.val]
        cmp     [rax+4], r14
        jne     .bad_arr
        xor     r15d, r15d
.copy_id:
        mov     rdi, r12
        mov     esi, r15d
        xor     edx, edx
        call    hp_layer
        lea     rcx, [gsw_act_ids]
        mov     [rcx+r15*4], eax
        mov     rdi, r13
        mov     esi, r15d
        xor     edx, edx
        call    hp_layer
        lea     rcx, [gsw_sub_ids]
        mov     [rcx+r15*4], eax
        inc     r15d
        cmp     r15d, r14d
        jb      .copy_id
.ids_done:
        ; bind blk.%d.<proj>.lora_{a,b} tensors
        lea     rdi, [gsw_loras]
        mov     ecx, GSW_SLOTS * LAYERS_MAX
        xor     eax, eax
        rep     stosq
        call    gsw_bind_loras
        SETFN   rc_shape, .shape
        SETFN   rc_begin, .begin
        SETFN   rc_layer, .layer
        ret
.bad:
        DIE     "the adapter settings of this Granite Switch model are not supported"
.bad_arr:
        DIE     "the adapter token ID arrays of this Granite Switch model are invalid"

.shape:
        call    shape_std
        test    r14d, r14d
        jnz     .no_state
        mov     qword [r15+LY.state_bytes], 32  ; max_k, sum_w, sum_wv (f64) + count (u64)
.no_state:
        ret

.begin:
        ; validate substitute token IDs against vocabulary
        mov     r12d, [gsw_n_adapt]
        xor     r13d, r13d
.chk_sub:
        cmp     r13d, r12d
        jae     .chk_done
        lea     rax, [gsw_sub_ids]
        mov     ecx, [rax+r13*4]
        cmp     ecx, [hp_vocab]
        jae     su_granite_switch.bad_arr
        inc     r13d
        jmp     .chk_sub
.chk_done:
        ; single-head causal router + token embedding substitution
        lea     rdi, [b_gsw_route]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_P, 0)
        mov     dword [rax+OP.from], REF(B_X, 0)
        mov     ecx, [hp_embd]
        mov     [rax+OP.n], ecx
        lea     rcx, [layers]
        mov     [rax+OP.p], rcx
        mov     esi, REF(B_P, 0)
        mov     ecx, 16
        call    buf_use
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    buf_use
        ; ensure wide_x covers n_rank
        mov     eax, [gsw_rank]
        cmp     eax, [wide_x]
        jbe     .keep
        mov     [wide_x], eax
.keep:
        jmp     plan_keeps

.layer:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, [hp_embd]
        ; attn_norm -> B_T
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), ebx
        call    attn_sizes
        mov     esi, REF(B_T, 0)
        mov     edx, ebx
        call    g_begin
        mov     r12d, [at_raw]
        mov     ebp, [at_qraw]
        add     ebp, [at_kw]
        add     ebp, [at_vw]
        GSLOT   S_QKV, r12d, ebp
        call    g_run
        call    attn_apart
        ; switched LoRA deltas on Q, K, V (from B_T)
        mov     esi, REF(B_T, 0)
        mov     edx, r12d
        xor     ecx, ecx                ; attn_q
        mov     r8d, ebx
        mov     r9d, [at_qraw]
        call    gsw_add_lora
        mov     esi, REF(B_T, 0)
        mov     edx, [at_rk]
        mov     ecx, 2                  ; attn_k
        mov     r8d, ebx
        mov     r9d, [at_kw]
        call    gsw_add_lora
        mov     esi, REF(B_T, 0)
        mov     edx, [at_rv]
        mov     ecx, 4                  ; attn_v
        mov     r8d, ebx
        mov     r9d, [at_vw]
        call    gsw_add_lora
        call    attn_spread
        call    head_ropes
        call    attn_core
        ; O projection + LoRA delta
        mov     ebp, [r15+LY.hv]
        imul    ebp, [r15+LY.heads]
        mov     esi, REF(B_A, 0)
        mov     edx, ebp
        call    g_begin
        GSLOT   S_O, REF(B_T, 0), ebx
        call    g_run
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, 6                  ; attn_output
        mov     r8d, ebp
        mov     r9d, ebx
        call    gsw_add_lora
        mov     esi, REF(B_T, 0)
        xor     edi, edi
        call    [rc_add]
        ; FFN
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_X, 0), ebx
        mov     rax, [r15+S_DOWN+SL.w]
        test    rax, rax
        jnz     .has_down
        lea     rdi, [r15+S_DOWN]
        jmp     slot_missing
.has_down:
        mov     r12d, [rax+TN.ne0]      ; n_ff
        lea     ebp, [r12+15]
        and     ebp, -16
        mov     esi, REF(B_T, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_GATE, REF(B_G, 0), r12d
        lea     esi, [rbp+REF(B_G, 0)]
        GSLOT   S_UP, esi, r12d
        call    g_run
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_G, 0)
        mov     ecx, 8                  ; ffn_gate
        mov     r8d, ebx
        mov     r9d, r12d
        call    gsw_add_lora
        mov     esi, REF(B_T, 0)
        lea     edx, [rbp+REF(B_G, 0)]
        mov     ecx, 10                 ; ffn_up
        mov     r8d, ebx
        mov     r9d, r12d
        call    gsw_add_lora
        mov     edi, ACT_SILU
        mov     esi, REF(B_G, 0)
        lea     edx, [rbp+REF(B_G, 0)]
        mov     ecx, r12d
        call    e_gate
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_DOWN, REF(B_T, 0), ebx
        call    g_run
        mov     esi, REF(B_G, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, 12                 ; ffn_down
        mov     r8d, r12d
        mov     r9d, ebx
        call    gsw_add_lora
        mov     esi, REF(B_T, 0)
        mov     edi, 1
        call    [rc_add]
        RESTORE rbx, rbp, r12, r13
        ret

; ---- binding lora_a / lora_b tensors ----------------------------------------

gsw_bind_loras:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, [gg_tens]
        mov     r12, [gg_ntens]
.next:
        test    r12, r12
        jz      .done
        mov     rsi, [rbx+TN.name]
        mov     ebp, [rbx+TN.nlen]
        cmp     ebp, 12
        jb      .skip
        cmp     dword [rsi], 'blk.'
        jne     .skip
        lea     rdi, [rsi+4]
        call    parse_dec
        test    edx, edx
        jz      .skip
        cmp     byte [rdi], '.'
        jne     .skip
        cmp     eax, [hp_layers]
        jae     .skip
        mov     r13d, eax               ; layer number
        inc     rdi
        mov     rax, rdi
        sub     rax, [rbx+TN.name]
        sub     ebp, eax
        mov     r14, rdi                ; suffix start
        ; match against gsw_suffix_names
        lea     r15, [gsw_suffix_names]
        xor     eax, eax
.match:
        movzx   ecx, byte [r15]
        test    ecx, ecx
        jz      .skip
        cmp     ecx, ebp
        jne     .adv
        push    rax
        mov     rdi, r14
        mov     esi, ebp
        lea     rdx, [r15+1]
        call    str_eq
        pop     rax
        je      .found
.adv:
        movzx   ecx, byte [r15]
        lea     r15, [r15+rcx+1]
        inc     eax
        jmp     .match
.found:
        imul    r13d, GSW_SLOTS
        add     r13d, eax
        lea     rcx, [gsw_loras]
        mov     [rcx+r13*8], rbx
        mov     dword [rbx+TN.used], 1
.skip:
        add     rbx, TN_size
        dec     r12
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- adding a LoRA op -------------------------------------------------------

; esi = input ref, edx = output ref (accumulates), ecx = pair index (0,2,4,6,8,10,12),
; r8d = n_in, r9d = n_out
gsw_add_lora:
        SAVE    rbx, rbp, r12, r13
        mov     r12d, ecx
        mov     eax, r14d
        imul    eax, GSW_SLOTS
        add     eax, ecx
        lea     rcx, [gsw_loras]
        mov     rbx, [rcx+rax*8]        ; lora_a
        mov     rbp, [rcx+rax*8+8]      ; lora_b
        test    rbx, rbx
        jz      .missing
        test    rbp, rbp
        jz      .missing
        push    rsi
        push    rdx
        push    r8
        push    r9
        mov     rdi, rbx
        mov     esi, r8d
        mov     edx, [gsw_rank]
        call    tn_check
        mov     eax, [gsw_n_adapt]
        inc     eax
        cmp     [rbx+TN.ne2], rax
        jne     tn_check.size
        mov     rdi, rbp
        mov     esi, [gsw_rank]
        mov     edx, [rsp]
        call    tn_check
        mov     eax, [gsw_n_adapt]
        inc     eax
        cmp     [rbp+TN.ne2], rax
        jne     tn_check.size
        lea     rdi, [b_gsw_lora]
        call    wait_op
        pop     r9
        pop     r8
        pop     rdx
        pop     rsi
        mov     [rax+OP.to], edx
        mov     [rax+OP.from], esi
        mov     [rax+OP.n], r8d
        mov     [rax+OP.m], r9d
        mov     ecx, [gsw_rank]
        mov     [rax+OP.i], ecx
        mov     [rax+OP.p], rbx
        mov     [rax+OP.q], rbp
        mov     esi, REF(B_S, 0)
        mov     ecx, [gsw_rank]
        call    buf_use
        mov     esi, REF(B_H, 0)
        mov     ecx, r9d
        call    buf_use
        RESTORE rbx, rbp, r12, r13
        ret
.missing:
        DIE     "a Granite Switch layer is missing a LoRA tensor"

; ---- runtime operations -----------------------------------------------------

; Router: for each token, compute causal softmax attention over K = +/-gain, V = slot/0,
; round to adapter index in B_P[t][0], and write tok_embd[sub_tok] * embd_scale to B_X[t].
b_gsw_route:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 48
        mov     r14, [scr_base]
        mov     rax, [r15+OP.p]
        mov     r12, [rax+LY.state]     ; [0]=max_k(f64), [8]=sum_w(f64), [16]=sum_wv(f64)
        mov     rax, [model_slots + G_EMBD + SL.w]
        mov     [rsp+0], rax            ; tok_embd TN
        cvtss2sd xmm0, [gsw_gain]
        movsd   [rsp+8], xmm0           ; +gain
        xorpd   xmm0, [m_signbit]
        movsd   [rsp+16], xmm0          ; -gain
        xor     ebx, ebx                ; token t
.tok:
        mov     rax, [d_tokens]
        mov     ecx, [d_first]
        add     ecx, ebx
        mov     edi, [rax+rcx*4]        ; raw token ID
        mov     esi, edi                ; substitute ID (default = raw)
        xor     ebp, ebp                ; slot (default = 0)
        xor     edx, edx
.find:
        cmp     edx, [gsw_n_adapt]
        jae     .not_act
        lea     rax, [gsw_act_ids]
        cmp     [rax+rdx*4], edi
        je      .found
        inc     edx
        jmp     .find
.found:
        lea     ebp, [rdx+1]
        lea     rax, [gsw_sub_ids]
        mov     esi, [rax+rdx*4]
.not_act:
        ; save substitute token for embedding lookup
        mov     [rsp+24], esi
        ; k = +gain if ebp != 0 else -gain
        movsd   xmm0, [rsp+16]
        test    ebp, ebp
        jz      .k_set
        movsd   xmm0, [rsp+8]
.k_set:
        movsd   [rsp+32], xmm0          ; k
        cvtsi2sd xmm1, ebp
        movsd   [rsp+40], xmm1          ; v
        ; update (max_k, sum_w, sum_wv)
        movsd   xmm2, [r12+8]           ; sum_w
        ucomisd xmm2, [d_zero]
        jne     .update
        movsd   [r12+0], xmm0           ; max_k = k
        movsd   xmm2, [m_one]
        movsd   [r12+8], xmm2           ; sum_w = 1
        movsd   [r12+16], xmm1          ; sum_wv = v
        jmp     .slot_ready
.update:
        movsd   xmm3, [r12+0]           ; max_k
        ucomisd xmm0, xmm3
        jbe     .k_le
        ; k > max_k: rescale existing sums by exp(max_k - k)
        subsd   xmm3, xmm0
        movaps  xmm0, xmm3
        call    exp_d
        movsd   xmm1, [r12+8]
        mulsd   xmm1, xmm0
        addsd   xmm1, [m_one]
        movsd   [r12+8], xmm1
        movsd   xmm1, [r12+16]
        mulsd   xmm1, xmm0
        addsd   xmm1, [rsp+40]
        movsd   [r12+16], xmm1
        movsd   xmm0, [rsp+32]
        movsd   [r12+0], xmm0
        jmp     .slot_ready
.k_le:
        ; k <= max_k: add weight exp(k - max_k)
        subsd   xmm0, xmm3
        call    exp_d
        movsd   xmm1, [r12+8]
        addsd   xmm1, xmm0
        movsd   [r12+8], xmm1
        mulsd   xmm0, [rsp+40]
        addsd   xmm0, [r12+16]
        movsd   [r12+16], xmm0
.slot_ready:
        movsd   xmm0, [r12+16]
        divsd   xmm0, [r12+8]
        ; clamp [0, n_adapters], round half away from zero
        xorpd   xmm1, xmm1
        maxsd   xmm0, xmm1
        cvtsi2sd xmm1, dword [gsw_n_adapt]
        minsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        addss   xmm0, [f_gsw_half]
        cvttss2si eax, xmm0
        push    rax
        AT      rdi, to                 ; B_P[t][0] = slot
        pop     rax
        mov     [rdi], eax
        ; look up tok_embd[sub_tok] into B_X[t] and scale by rc_embd_scale
        AT      rdx, from
        push    rdx
        mov     rdi, [rsp+8]            ; tok_embd TN
        mov     esi, [rsp+32]           ; sub_tok
        call    tensor_row
        mov     rdi, [rsp+8]            ; (the table again)
        mov     esi, [rsp+32]
        mov     rdx, [rsp]
        call    lora_words_add
        pop     rdi
        movss   xmm0, [rc_embd_scale]
        mov     esi, [r15+OP.n]
        call    [k_scale]
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .tok
        add     rsp, 48
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Per-token LoRA delta: out[t] += B[slot] @ (A[slot] @ x[t])
; to = out, from = x, n = n_in, m = n_out, i = n_rank, p = lora_a TN, q = lora_b TN
b_gsw_lora:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r14, [scr_base]
        xor     ebx, ebx                ; token t
.tok:
        mov     eax, REF(B_P, 0)
        call    ref_at
        mov     ebp, [rax]              ; slot
        ; tmp = A[slot] @ x[t] -> B_S[0..n_rank)
        AT      rsi, from
        mov     rdi, [r15+OP.p]         ; lora_a
        mov     ecx, [r15+OP.n]         ; n_in
        mov     r8d, [r15+OP.i]         ; n_rank
        mov     eax, REF(B_S, 0)
        call    ref_at
        mov     rdx, rax                ; tmp
        call    gsw_matvec
        ; delta = B[slot] @ tmp -> B_H[0..n_out)
        mov     eax, REF(B_S, 0)
        call    ref_at
        mov     rsi, rax                ; tmp
        mov     rdi, [r15+OP.q]         ; lora_b
        mov     ecx, [r15+OP.i]         ; n_rank
        mov     r8d, [r15+OP.m]         ; n_out
        mov     eax, REF(B_H, 0)
        call    ref_at
        mov     rdx, rax                ; delta
        call    gsw_matvec
        ; out[t] += delta
        AT      rdi, to
        mov     eax, REF(B_H, 0)
        call    ref_at
        mov     rsi, rax
        mov     ecx, [r15+OP.m]
        call    [k_addto]
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .tok
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = 3D TN, ebp = ne2 slice, rsi = x, rdx = out, ecx = n_in, r8d = n_out, r14 = scratch
gsw_matvec:
        SAVE    rbx, rbp, r12, r13
        mov     r12, rdi
        mov     r13, rdx
        mov     rbx, rsi
        ; compute slice offset in bytes
        mov     rax, [r12+TN.rowb]
        imul    rax, [r12+TN.ne1]
        imul    rax, rbp
        mov     [jb_skip], rax
        ; quantize x if matrix is quantized
        ; direct f32/f16/bf16 dot product works for any rank (even not a multiple of 16)
        cmp     dword [r12+TN.class], CL_F
        je      .direct_f
        cmp     dword [r12+TN.class], CL_K
        je      .qk
        push    rcx
        push    r8
        mov     rdi, rbx
        mov     rsi, [buf_xb]
        mov     rdx, rsi
        add     rdx, [xb_dist]
        call    [k_quant_b]
        pop     r8
        pop     rcx
        jmp     .run
.direct_f:
        ; row = slot * n_out + o
        SAVE    r14, r15
        push    rbx                     ; [rsp] = x pointer
        mov     r14d, ebp
        imul    r14d, r8d               ; first row of slice
        mov     r15d, r8d               ; n_out
        mov     ebp, ecx                ; n_in
        xor     ebx, ebx                ; row o
.df_row:
        mov     rdi, r12
        lea     esi, [r14+rbx]
        cmp     dword [r12+TN.type], T_F32
        jne     .df_conv
        imul    rsi, [r12+TN.rowb]
        add     rsi, [r12+TN.data]
        jmp     .df_dot
.df_conv:
        mov     rdx, [scr_base]
        push    rdx
        push    r14
        mov     r14, [scr_base]
        lea     r14, [r14+rbp*4+64]
        call    tensor_row
        pop     r14
        pop     rsi
.df_dot:
        mov     rdx, [rsp]              ; x pointer
        xorps   xmm0, xmm0
        xor     eax, eax
.df_loop:
        movss   xmm1, [rsi+rax*4]
        mulss   xmm1, [rdx+rax*4]
        addss   xmm0, xmm1
        inc     eax
        cmp     eax, ebp
        jb      .df_loop
        movss   [r13+rbx*4], xmm0
        inc     ebx
        cmp     ebx, r15d
        jb      .df_row
        pop     rbx
        RESTORE r14, r15
        mov     qword [jb_skip], 0
        RESTORE rbx, rbp, r12, r13
        ret
.qk:
        push    rcx
        push    r8
        mov     rdi, rbx
        mov     rsi, [buf_xk]
        call    [k_quant_k]
        pop     r8
        pop     rcx
.run:
        mov     rdi, rbx
        xor     esi, esi
        mov     edx, 1
        call    mm_begin
        mov     qword [jb_first], 0
        mov     dword [jb_cols], 1
        mov     rdi, r12
        mov     rsi, r13
        call    mm_add
        call    mm_run
        mov     qword [jb_skip], 0
        RESTORE rbx, rbp, r12, r13
        ret
