; ======================================================================
; chameleon.asm - Chameleon: RMSNorm layers with optional post-norm
;                 (swin_norm), per-head LayerNorm Q/K norms (eps 1e-5),
;                 and image-token logits [4..8196) clamped to -FLT_MAX
; ======================================================================

section .mbss
        alignb  4
cham_swin       resd 1                  ; 1 = post-norm (swin_norm)

section .rdata
        align   4, db 0
f_cham_negmax:  dd 0xFF7FFFFF           ; -FLT_MAX
section CODE

su_chameleon:
        KEY_INT ".swin_norm", cham_swin, 0
        SETFN   rc_layer, .layer
        SETFN   rc_scores, .suppress_img
        cmp     dword [cham_swin], 0
        je      .ret
        or      dword [rc_flags], F_POST
.ret:
        ret

.layer:
        cmp     dword [cham_swin], 0
        je      .pre
        ; post-norm: attn(x) -> attn_norm -> + x -> ffn(x) -> ffn_norm -> + x
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    .attn_ln_qk
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        xor     edi, edi
        call    [rc_add]
        ; upstream chameleon.cpp passes cur (post-norm attn_out) instead of ffn_inp into FFN when swin_norm is true
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_ffn]
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edi, 1
        jmp     [rc_add]
.pre:
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    .attn_ln_qk
        mov     esi, REF(B_T, 0)
        xor     edi, edi
        call    [rc_add]
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_ffn]
        mov     esi, REF(B_T, 0)
        mov     edi, 1
        jmp     [rc_add]

; Chameleon Q/K norms are LayerNorm with eps = 1e-5 regardless of f_norm_rms_eps.
.attn_ln_qk:
        SAVE    r12, r13
        mov     r12d, [rc_flags]
        mov     r13d, [rc_eps]
        push    qword [rc_flags]
        or      dword [rc_flags], F_LN
        mov     eax, [f_1e_5]
        mov     [rc_eps], eax
        call    .attn_with_ln
        pop     qword [rc_flags]
        mov     [rc_flags], r12d
        mov     [rc_eps], r13d
        RESTORE r12, r13
        ret

.attn_with_ln:
        ; run attn with per-head LayerNorm (eps = 1e-5) and per-head Q/K norm biases
        SAVE    rbx, r12
        mov     [at_in], esi
        mov     [at_out], edx
        call    attn_sizes
        mov     esi, [at_in]
        mov     edx, [hp_embd]
        call    g_begin
        mov     r12d, [at_raw]
        HAS     S_QKV, .three
        mov     ebx, [at_qraw]
        add     ebx, [at_kw]
        add     ebx, [at_vw]
        GSLOT   S_QKV, r12d, ebx
        jmp     .mul
.three:
        GSLOT   S_Q, r12d, [at_qraw]
        mov     ebx, r12d
        add     ebx, [at_qraw]
        GSLOT   S_K, ebx, [at_kw]
        add     ebx, [at_kw]
        GSLOT   S_V, ebx, [at_vw]
.mul:
        call    g_run
        call    attn_spread
        ; per-head LayerNorm Q and K (with per-head bias applied separately)
        QHEADS
        lea     rdi, [r15+S_Q_NORM]
        call    .norm_head_bias
        KHEADS
        lea     rdi, [r15+S_K_NORM]
        call    .norm_head_bias
        call    head_ropes
        call    attn_core
        mov     ebx, [r15+LY.hv]
        imul    ebx, [r15+LY.heads]
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, r12
        ret

; rdi = slot (S_Q_NORM or S_K_NORM), esi = ref, ecx = head_dim, r8d = n_heads, r9d = step
.norm_head_bias:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, [rbx+SL.b]
        mov     qword [rbx+SL.b], 0     ; hide from e_norm so bias isn't broadcast from row 0
        push    rsi
        push    rcx
        push    r8
        push    r9
        mov     edx, esi
        call    e_norm
        mov     [rbx+SL.b], r12
        pop     r9
        pop     r8
        pop     rcx
        pop     rsi
        test    r12, r12
        jz      .nhb_done
        push    rsi
        push    rcx
        push    r8
        push    r9
        mov     rdi, r12
        mov     esi, ecx
        call    vec_data
        mov     r13, rax
        pop     r9
        pop     r8
        pop     rcx
        pop     rsi
        lea     rdi, [c_cham_qkbias]
        xor     edx, edx
        push    rcx
        call    col_op
        pop     rcx
        mov     [rax+OP.p], r13
        mov     [rax+OP.j], ecx         ; bias stride = head_dim
.nhb_done:
        RESTORE rbx, r12, r13
        ret

.suppress_img:
        lea     rdi, [c_cham_mask]
        mov     esi, REF(B_L, 0)
        xor     edx, edx
        mov     ecx, [hp_vocab]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

c_cham_qkbias:                          ; add per-head bias row p + h*j to each head
        AT      r12, to
        mov     r13, [r15+OP.p]
        mov     ebp, [r15+OP.m]
.hb_head:
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        call    [k_addv]
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        mov     eax, [r15+OP.j]
        lea     r13, [r13+rax*4]
        dec     ebp
        jnz     .hb_head
        ret

c_cham_mask:                            ; logits[4..min(8196, n)) = -FLT_MAX
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        mov     eax, 8196
        cmp     ecx, eax
        cmova   ecx, eax
        mov     eax, 4
        cmp     ecx, eax
        jbe     .ret
        sub     ecx, eax
        add     rdi, 16
        mov     eax, [f_cham_negmax]
        rep     stosd
.ret:
        ret
