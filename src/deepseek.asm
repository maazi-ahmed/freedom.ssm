; ======================================================================
; deepseek.asm - DeepSeek 3.2 and GLM 5: attention through small vectors
;                that looks only at the tokens an index finds (sparse.asm).
;                In GLM 5.2 three of four layers look where the one
;                before looked.
; ======================================================================

section .mbss
        alignb  8
dsa_types_kv    resq 1                  ; which layers ask the index themselves
dsa_rule        resd 1                  ;   if the file does not say it: 0 = all, 1 = as in GLM 5.2
dsa_pairs       resd 1                  ; small keys turn in pairs: 0 = of two halves, 1 = of neighbours

section CODE

su_deepseek32:
        mov     dword [rc_deepseek], 1
        jmp     su_dsa

su_glm_dsa:
        KEY_ENTRY ".attention.indexer.types", dsa_types_kv
        mov     dword [idx_runs], REF(B_P, 0)
        mov     dword [dsa_pairs], 1
        cmp     dword [hp_ctx_train], 1 << 20
        jb      su_dsa
        mov     dword [dsa_rule], 1
su_dsa:
        mov     eax, [idx_runs]
        push    rax
        call    tokens_settings
        pop     rax
        test    eax, eax
        jz      .runs
        mov     [idx_runs], eax
.runs:
        SETF    idx_eps, f_1e_6
        call    su_mla
        SETFN   rc_shape, shape_dsa
        ret

index_place:                            ; the small queries go behind the vector they are made from
        mov     rax, [r15+S_Q_A+SL.w]
        test    rax, rax
        jz      not_supported
        mov     eax, [rax+TN.ne1]
        add     eax, 15
        and     eax, -16
        add     eax, REF(B_C, 0)
        mov     [idx_at], eax
        ret

shape_dsa:                              ; r15 = layer, r14d = its number
        call    shape_mla
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        call    index_place
        call    tokens_shape
        cmp     dword [r15+LY.block], 0
        je      .ret
        mov     rcx, [r15+LY.rope]      ; they turn like the others
        test    rcx, rcx
        jz      not_supported
        mov     esi, [rcx+RC.n]
        cmp     esi, [idx_size]
        ja      not_supported
        movsd   xmm0, [rcx+RC.base]
        movsd   xmm1, [rcx+RC.scale]
        movss   xmm2, [rcx+RC.mul]
        mov     ecx, [rcx+RC.ext]
        xor     edi, edi
        mov     edx, [dsa_pairs]
        call    rope_kind
        mov     [idx_rope], rax
        mov     edx, 1
        cmp     dword [dsa_rule], 0
        je      .rule
        cmp     r14d, 2                 ; 1 1, then 1 0 0 0 again and again
        jb      .rule
        lea     eax, [r14-2]
        test    eax, 3
        setz    dl
.rule:
        mov     rdi, [dsa_types_kv]
        mov     esi, r14d
        call    hp_layer
        test    eax, eax
        jnz     .ret
        test    r14d, r14d
        jz      not_supported
        mov     dword [r15+LY.follows], 1
.ret:
        ret
