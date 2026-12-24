; ======================================================================
; kimi3.asm - Kimi K3 and K3.1: the delta nets and the attention of kimi.asm,
;             whose parts read a mixture of what the text was at several depths
;
; The layers form blocks.  The state that comes into the first layer of a
; block joins a list, and the state begins anew with what that layer finds.
; Before each part of a layer the state and all of the list are compared with
; a vector that was learned, and what the part reads is their sum, each times
; its share (softmax).
;
; In K3.1 a token looks only at those tokens that an index finds (sparse.asm).
; ======================================================================

section .mbss
        alignb  4
k3_size         resd 1                  ; layers of a block, 0 = there is no list
k3_listed       resd 1                  ; states in the list; they stand in B_P

section CODE

; ---- settings ---------------------------------------------------------------------

su_kimi_k31:
        call    tokens_settings
        KEY_FLT ".attention.layer_norm_epsilon", idx_eps, f_1e_5
        KEY_ENTRY ".attention.indexer.types", dsa_types_kv
su_kimi_k3:
        call    kda_floor_settings
        KEY_FLT ".activation.situ_beta",        rc_situ
        KEY_FLT ".activation.situ_linear_beta", rc_situ+4
        xorps   xmm0, xmm0
        ucomiss xmm0, [rc_situ]
        jae     not_supported
        maxss   xmm0, [rc_situ+4]
        movss   [rc_situ+4], xmm0
        call    situ_numbers
        call    su_kimi_linear
        SETFN   rc_shape, shape_kimi3
        mov     dword [idx_runs], REF(B_P, 0)
        KEY_INT ".attn_res.block_size", k3_size
        mov     ecx, [k3_size]
        test    ecx, ecx
        jz      .ret
        js      not_supported
        mov     eax, [hp_embd]
        test    eax, 15
        jnz     not_supported
        mov     eax, [hp_layers]        ; the chosen places go behind the list
        dec     eax
        xor     edx, edx
        div     ecx
        inc     eax
        mov     edx, [hp_embd]
        imul    rax, rdx
        cmp     rax, 1 << 23
        ja      not_supported
        add     eax, REF(B_P, 0)
        mov     [idx_runs], eax
        SETFN   rc_begin, .begin
        SETFN   rc_layer, layer_kimi3
        SETFN   rc_head, .head
.ret:
        ret
.begin:
        mov     dword [k3_listed], 0
        ret
.head:
        lea     rdi, [model_slots + G_RES_SCORE]
        lea     rdx, [model_slots + G_OUT_NORM]
        jmp     kimi3_read

routed_names:                           ; r15 = layer: these matrices have another name in some files
        lea     rsi, [r15+S_ROUTED_DOWN]
        lea     rdi, [r15+S_LAT_DOWN]
        call    shape_kimi3.move
        lea     rsi, [r15+S_ROUTED_UP]
        lea     rdi, [r15+S_LAT_UP]
        jmp     shape_kimi3.move

shape_kimi3:
        call    routed_names
        mov     dword [r15+LY.block], 0
        mov     dword [r15+LY.follows], 0
        call    shape_kda
        cmp     dword [r15+LY.caches], 0
        je      .ret
        cmp     dword [idx_tokens], 0
        je      .ret
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        call    index_place
        call    tokens_shape
        jmp     index_shared
.move:                                  ; these matrices have other names in other models
        cmp     qword [rsi+SL.w], 0
        je      .ret
        cmp     qword [rdi+SL.w], 0
        jne     not_supported
        mov     ecx, SL_size
.byte:
        mov     al, [rsi]
        mov     [rdi], al
        mov     byte [rsi], 0
        inc     rsi
        inc     rdi
        dec     ecx
        jnz     .byte
.ret:
        ret

; ---- a layer ----------------------------------------------------------------------

layer_kimi3:
        SAVE    rbx
        lea     rdi, [r15+S_ATTN_SCORE]
        lea     rdx, [r15+S_ATTN_NORM]
        call    kimi3_read
        mov     eax, r14d
        xor     edx, edx
        div     dword [k3_size]
        mov     ebx, edx                ; 0 = the first layer of a block
        test    ebx, ebx
        jnz     .listed
        mov     esi, [k3_listed]
        inc     dword [k3_listed]
        imul    esi, [hp_embd]
        add     esi, REF(B_P, 0)
        mov     edx, REF(B_X, 0)
        call    .copy
.listed:
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_attn]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        test    ebx, ebx
        jnz     .more
        call    .copy
        jmp     .found
.more:
        mov     ecx, [hp_embd]
        call    e_add
.found:
        lea     rdi, [r15+S_FFN_SCORE]
        lea     rdx, [r15+S_FFN_NORM]
        call    kimi3_read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_ffn]
        RESTORE rbx
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        jmp     e_add
.copy:                                  ; the state at edx goes to esi
        lea     rdi, [c_heads]
        mov     ecx, [hp_embd]
        mov     r8d, 1
        xor     r9d, r9d
        jmp     col_op

; B_T = norm of a mixture of the state and the list.  rdi = slot of the vector, rdx = slot of the norm
kimi3_read:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rdx
        mov     r13d, REF(B_X, 0)
        cmp     qword [rbx+SL.w], 0
        je      slot_missing
        mov     rdi, [rbx+SL.w]
        mov     esi, [hp_embd]
        call    vec_data
        cmp     dword [k3_listed], 0
        je      .alone
        mov     rbx, rax
        lea     rdi, [c_depths]
        mov     esi, REF(B_T, 0)
        mov     edx, r13d
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], rbx
        mov     ecx, [k3_listed]
        mov     [rax+OP.m], ecx
        mov     ecx, [rc_eps]
        mov     [rax+OP.f], ecx
        mov     r13d, REF(B_T, 0)
.alone:
        mov     rdi, r12
        mov     esi, REF(B_T, 0)
        mov     edx, r13d
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        RESTORE rbx, r12, r13
        jmp     e_norm

; ---- operations --------------------------------------------------------------------

; a = the sum of m states in B_P and the state b, n floats each, times softmax(x . p / root mean square of x);
; f = epsilon
c_depths:
        AT      r12, to
        mov     r13, [r15+OP.p]
        xor     ebp, ebp
.score:
        call    .state
        mov     rsi, rax
        push    rax
        lea     rcx, [r14+rbp*4]
        mov     rdi, r13
        mov     edx, 1
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        mov     rdi, [rsp]
        pop     rsi
        push    qword [r14+rbp*4]
        lea     rcx, [r14+rbp*4]
        mov     edx, 1
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        cvtsi2ss xmm1, dword [r15+OP.n]
        movss   xmm0, [r14+rbp*4]
        divss   xmm0, xmm1
        addss   xmm0, [r15+OP.f]
        sqrtss  xmm0, xmm0
        movss   xmm1, [rsp]
        divss   xmm1, xmm0
        movss   [r14+rbp*4], xmm1
        pop     rax
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jbe     .score
        mov     rdi, r14
        mov     esi, ebp
        call    [k_softmax]
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.sum:
        call    .state
        mov     rsi, rax
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r14+rbp*4]
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jbe     .sum
        ret
.state:                                 ; ebp = its number, the one of now is the last -> rax = address
        mov     eax, [r15+OP.from]
        cmp     ebp, [r15+OP.m]
        jae     ref_at
        mov     eax, ebp
        imul    eax, [r15+OP.n]
        add     eax, REF(B_P, 0)
        jmp     ref_at
