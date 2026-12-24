; ======================================================================
; hrm.asm - HRM-Text: alternating low and high transformer stacks that
;           run h_cycles * (l_cycles + 1) times with separate KV caches,
;           parameterless RMS norms, sigmoid attention gates, and no
;           final output norm
; ======================================================================

section .mbss
        alignb  4
hrm_lps         resd 1                  ; layers per stack
hrm_h           resd 1                  ; h_cycles
hrm_l           resd 1                  ; l_cycles
hrm_prefix      resd 1                  ; prefix_lm (causal only, same as upstream)

section CODE

su_hrm_text:
        KEY_FLT ".embedding_scale",             rc_embd_scale, f_one
        LSTR    rdi, esi, ".hrm.layers_per_stack"
        call    kv_arch
        test    rax, rax
        jz      .other_names
        KEY_INT ".hrm.layers_per_stack",        hrm_lps
        KEY_INT ".hrm.h_cycles",                hrm_h
        KEY_INT ".hrm.l_cycles",                hrm_l
        KEY_INT ".hrm.prefix_lm",               hrm_prefix, 0
        jmp     .named
.other_names:                           ; some files say it like this
        KEY_INT ".layers_per_stack",            hrm_lps
        KEY_INT ".h_cycles",                    hrm_h
        KEY_INT ".l_cycles",                    hrm_l
        KEY_INT ".prefix_lm",                   hrm_prefix, 0
.named:
        mov     eax, [hrm_lps]
        test    eax, eax
        jz      .bad
        cmp     eax, [hp_layers]
        jae     .bad
        mov     ecx, [hrm_h]
        test    ecx, ecx
        jz      .bad
        cmp     ecx, LAYERS_MAX / 2
        ja      .bad
        mov     edx, [hrm_l]
        test    edx, edx
        jz      .bad
        cmp     edx, LAYERS_MAX
        jae     .bad
        ; verify 64-bit product lps * h_cycles * (l_cycles + 1) == block_count
        inc     edx
        mov     eax, [hrm_lps]
        mul     rcx
        test    rdx, rdx
        jnz     .bad
        mov     ecx, [hrm_l]
        inc     ecx
        mul     rcx
        test    rdx, rdx
        jnz     .bad
        mov     ecx, [hp_layers]
        cmp     rax, rcx
        jne     .bad
        ; snapshot physical low [0..lps) and high [lps..2*lps) layers
        mov     eax, [hrm_lps]
        shl     eax, 1
        imul    rax, rax, LY_size
        push    rax
        mov     rdi, rax
        call    mem_alloc
        mov     r12, rax                ; saved physical layers
        pop     rcx
        mov     rdi, r12
        lea     rsi, [layers]
        shr     rcx, 3
        rep     movsq
        ; expand into cache slots: for h in 0..h_cycles-1, l in 0..l_cycles
        xor     r8d, r8d                ; h
.hloop:
        xor     r9d, r9d                ; l
.lloop:
        xor     r10d, r10d              ; il inside stack
.illoop:
        mov     eax, r8d
        mov     ecx, [hrm_l]
        inc     ecx
        imul    eax, ecx
        add     eax, r9d
        imul    eax, [hrm_lps]
        add     eax, r10d               ; slot index
        imul    rdi, rax, LY_size
        lea     rax, [layers]
        add     rdi, rax
        mov     eax, r10d
        cmp     r9d, [hrm_l]
        jne     .low
        add     eax, [hrm_lps]          ; high stack
.low:
        push    rax
        imul    rsi, rax, LY_size
        add     rsi, r12
        mov     ecx, LY_size / 8
        push    rdi
        rep     movsq
        pop     rdi
        pop     rax
        mov     [rdi+LY.phys], eax
        inc     r10d
        cmp     r10d, [hrm_lps]
        jb      .illoop
        inc     r9d
        cmp     r9d, [hrm_l]
        jbe     .lloop
        inc     r8d
        cmp     r8d, [hrm_h]
        jb      .hloop
        SETFN   rc_shape, .shape
        SETFN   rc_begin, .begin
        SETFN   rc_layer, .layer
        SETFN   rc_head, .head
        ret
.bad:
        DIE     "the HRM cycle sizes given in the model file are not supported"

.shape:
        push    r14
        mov     r14d, [r15+LY.phys]
        call    shape_std
        pop     r14
        ret

.begin:                                 ; B_C = zH (tok_embd * scale), B_P = zL (hrm.z_l_init)
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        lea     rdi, [model_slots + G_HRM_ZL]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, [hp_embd]
        call    vec_data
        push    rax
        lea     rdi, [c_hrm_load]
        mov     esi, REF(B_P, 0)
        xor     edx, edx
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        ret

.layer:
        SAVE    rbx, r12
        mov     eax, [hrm_l]
        inc     eax
        imul    eax, [hrm_lps]          ; cycle length in slots
        mov     ecx, eax
        mov     eax, r14d
        xor     edx, edx
        div     ecx                     ; edx = position in h cycle
        mov     eax, edx
        xor     edx, edx
        div     dword [hrm_lps]         ; eax = l index, edx = il inside stack
        mov     ebx, eax                ; l
        mov     r12d, edx               ; il
        test    r12d, r12d
        jnz     .run_layer
        ; start of stack: B_X = zH (B_C) + zL (B_P)
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_C, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_P, 0)
        mov     ecx, [hp_embd]
        call    e_add
.run_layer:
        call    layer_std
        lea     eax, [r12+1]
        cmp     eax, [hrm_lps]
        jne     .done
        ; end of stack: parameterless RMSNorm on B_X
        xor     edi, edi
        mov     esi, REF(B_X, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        ; update zL (B_P) for low cycles, zH (B_C) for high cycle
        mov     esi, REF(B_P, 0)
        mov     eax, REF(B_C, 0)
        cmp     ebx, [hrm_l]
        cmove   esi, eax
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_copy
.done:
        RESTORE rbx, r12
        ret

.head:                                  ; no final output norm: B_T = zH (B_C)
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_C, 0)
        mov     ecx, [hp_embd]
        jmp     e_copy

c_hrm_load:                             ; copy constant vector p into buffer a
        AT      rdi, to
        mov     rsi, [r15+OP.p]
        mov     ecx, [r15+OP.n]
        rep     movsd
        ret
