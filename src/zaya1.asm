; ======================================================================
; zaya1.asm - ZAYA1.  Queries and keys are mixed with those of the two
;             tokens before, the second of the two values is the one of the
;             token before, and a small network with a memory from layer to
;             layer chooses one expert, or none
; ======================================================================

section .mbss
        alignb  4
zaya_router     resd 1                  ; floats of the network that chooses

section .rdata
        align   4, db 0
f_zaya_eps:     dd 1.0e-12              ; (only against a division by nothing)

section CODE

su_zaya1:
        KEY_INT ".ssm.conv_kernel",     rc_conv
        KEY_INT ".router_hidden_size",  zaya_router
        cmp     dword [rc_conv], 2
        jne     .bad
        mov     eax, [zaya_router]
        dec     eax
        cmp     eax, 1 << 20
        jae     .bad
        SETFN   rc_shape, .shape
        SETFN   rc_begin, .begin
        SETFN   rc_values, zaya_mix
        SETFN   rc_layer, .layer
        ret
.bad:
        DIE     "the sizes given in the model file are not those of a ZAYA1 model"

.shape:
        call    shape_std
        cmp     dword [r15+LY.kv_heads], 2
        jne     .bad
        test    dword [r15+LY.heads], 1
        jnz     .bad
        mov     eax, [r15+LY.hk]
        test    eax, 15
        jnz     .bad
        cmp     eax, [r15+LY.hv]
        jne     .bad
        mov     rdi, [hp_used_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        cmp     eax, 1
        jne     .bad
        ; the state: queries and keys of the last token, the same after the first convolution, a value
        mov     eax, [r15+LY.heads]
        add     eax, 2
        imul    eax, [r15+LY.hk]
        mov     ecx, 2
        call    state_bytes_of
        mov     [r15+LY.state_bytes], rax
        mov     eax, [r15+LY.hv]
        mov     ecx, 1
        call    state_bytes_of
        add     [r15+LY.state_bytes], rax
        ret

.begin:                                 ; x = (x + b) * w
        mov     rdx, [model_slots+G_RES_SCALE_IN+SL.b]
        test    rdx, rdx
        jz      .no_bias
        lea     rdi, [c_addp]
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_vector
.no_bias:
        lea     rdi, [model_slots+G_RES_SCALE_IN]
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_weights

.layer:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, [hp_embd]
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), ebx
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    attn_std
        lea     rdi, [r15+S_ATTN_RES_HS]
        lea     rsi, [r15+S_ATTN_RESID]
        call    zaya_add
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_X, 0), ebx

        ; the network that chooses: what it began with in the layer before counts, too
        mov     ebp, [zaya_router]
        mov     esi, REF(B_T, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_ROUTER, REF(B_S, 0), ebp
        call    g_run
        test    r14d, r14d
        jz      .first
        lea     rdi, [r15+S_ROUTER_EDA]
        mov     esi, REF(B_P, 0)
        mov     ecx, ebp
        call    e_weights
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_P, 0)
        mov     ecx, ebp
        call    e_add
        jmp     .begun
.first:
        UNUSED  S_ROUTER_EDA
.begun:
        mov     esi, REF(B_P, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, ebp
        call    e_copy
        NORM    S_ROUTER_NORM, REF(B_S, 0), REF(B_S, 0), ebp
        mov     esi, REF(B_S, 0)
        mov     edx, ebp
        call    g_begin
        GSLOT   S_ROUTER_FC1, REF(B_G, 0), ebp
        call    g_run
        mov     edi, ACT_GELU_ERF
        mov     esi, REF(B_G, 0)
        mov     ecx, ebp
        call    e_act
        mov     esi, REF(B_G, 0)
        mov     edx, ebp
        call    g_begin
        GSLOT   S_ROUTER_FC2, REF(B_S, 0), ebp
        call    g_run
        mov     edi, ACT_GELU_ERF
        mov     esi, REF(B_S, 0)
        mov     ecx, ebp
        call    e_act
        lea     rdi, [r15+S_GU_EXPS]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     r12d, [rax+TN.ne2]      ; experts
        lea     r13d, [r12+1]           ;   and none of them
        mov     esi, REF(B_S, 0)
        mov     edx, ebp
        call    g_begin
        GSLOT   S_ROUTER_OUT, REF(B_R, 0), r13d
        call    g_run
        mov     rdi, [r15+S_EXP_BIAS+SL.b]
        mov     ecx, r13d
        mov     edx, 1
        call    e_route
        lea     rdi, [c_or_none]
        mov     esi, REF(B_R, 0)
        xor     edx, edx
        mov     ecx, r12d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op

        mov     [moe_n], ebx
        mov     esi, REF(B_T, 0)
        mov     edx, ebx
        call    g_begin
        call    moe_std.kinds
        call    g_run
        mov     r13d, REF(B_T, 0)
        mov     ebx, r13d
        mov     eax, REF(B_H, 0)
        cmp     dword [g_rest], 1       ; does the vector have to be turned for the experts?
        cmove   ebx, eax
        mov     ebp, 1
        call    moe_op
        lea     rdi, [r15+S_FFN_RES_HS]
        lea     rsi, [r15+S_FFN_RESID]
        call    zaya_add
        RESTORE rbx, rbp, r12, r13
        ret

zaya_add:                               ; x = x * w + b + t * v,  rdi = slot with v, rsi = with w and b
        SAVE    rbx, r12
        mov     r12, rdi
        mov     rbx, rsi
        mov     rdi, rsi
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_weights
        mov     rdx, [rbx+SL.b]
        test    rdx, rdx
        jz      .no_bias
        lea     rdi, [c_addp]
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_vector
.no_bias:
        mov     rdi, r12
        mov     esi, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_weights
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        RESTORE rbx, r12
        ret

c_or_none:                              ; the choice n is none of the n experts: it becomes the first, with no weight
        mov     eax, [moe_row]
        imul    eax, ebx
        mov     rdx, [moe_sel]
        mov     ecx, [r15+OP.n]
        cmp     [rdx+rax*4], ecx
        jne     .ret
        mov     dword [rdx+rax*4], 0
        mov     rdx, [moe_w]
        mov     dword [rdx+rax*4], 0
.ret:
        ret

; Between the matrices and the rotation.  c = every float of the queries and keys q with that of the token
; before; for every head  y = V c(token before) + W c + b.  Every query becomes (q + k) / 2 + y with its key
; k, every key the mean of these sums, + y.  All of them get the same length, the keys then their own
zaya_mix:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, [at_qraw]
        add     ebx, [at_kw]
        lea     ebp, [rbx+15]
        and     ebp, -16
        lea     r13d, [rbp+REF(B_G, 0)] ; c of the token before
        lea     rdi, [r15+S_SSM_CONV]
        mov     r12, [rdi+SL.b]         ; these numbers count for both, also before the first token
        mov     qword [rdi+SL.b], 0
        mov     esi, REF(B_G, 0)
        mov     edx, [at_raw]
        mov     ecx, ebx
        xor     r8d, r8d
        call    e_conv
        mov     [r15+S_SSM_CONV+SL.b], r12
        mov     esi, r13d
        mov     edx, REF(B_G, 0)
        mov     ecx, ebx
        call    e_copy
        mov     esi, r13d
        mov     ecx, ebx
        lea     edx, [rbp*4]
        call    e_before
        test    r12, r12
        jz      .no_numbers
        lea     rdi, [c_addp]
        mov     esi, REF(B_G, 0)
        mov     rdx, r12
        mov     ecx, ebx
        call    e_vector
        lea     rdi, [c_addp]
        mov     esi, r13d
        mov     rdx, r12
        mov     ecx, ebx
        call    e_vector
.no_numbers:
        mov     esi, [at_vp]            ; the second value
        add     esi, [r15+LY.hvp]
        mov     ecx, [r15+LY.hv]
        lea     edx, [rbp*8]
        call    e_before

        ; V and W stand in one tensor
        lea     rdi, [r15+S_CCA_CONV_GRP]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        cmp     qword [rdi+SL.b], 0
        je      slot_missing
        mov     dword [rax+TN.used], 1
        mov     rdi, rax
        cmp     qword [rax+TN.ne3], 2
        jne     tn_check.size
        mov     edi, 2 * TN_size
        call    mem_alloc
        mov     r12, rax
        mov     rdi, rax
        mov     edx, 2
.half:
        mov     rsi, [r15+S_CCA_CONV_GRP+SL.w]
        mov     ecx, TN_size / 8
        rep     movsq
        dec     edx
        jnz     .half
        mov     rax, [r12+TN.rowb]
        imul    rax, [r12+TN.ne1]
        imul    rax, [r12+TN.ne2]
        add     [r12+TN_size+TN.data], rax
        mov     esi, REF(B_A, 0)
        mov     edx, r13d
        call    .heads
        add     r12, TN_size
        mov     esi, REF(B_E, 0)
        mov     edx, REF(B_G, 0)
        call    .heads
        mov     r12d, [r15+LY.heads]
        add     r12d, 2
        mov     ecx, r12d
        imul    ecx, [r15+LY.hkp]
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        call    e_add

        lea     rdi, [c_zaya_mix]
        mov     esi, REF(B_Q, 0)
        mov     edx, REF(B_A, 0)
        mov     ecx, [r15+LY.hk]
        mov     r8d, [r15+LY.heads]
        shr     r8d, 1                  ; queries of one key
        mov     r9d, [r15+LY.hkp]
        call    col_op
        mov     ecx, [at_kp]
        mov     [rax+OP.i], ecx
        cvtsi2ss xmm1, dword [rax+OP.m]
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        mov     r13, rax
        mov     rdi, [r15+S_CCA_CONV_GRP+SL.b]
        mov     esi, ebx
        call    vec_data
        mov     [r13+OP.p], rax

        xor     edi, edi                ; the keys stand behind the queries
        mov     esi, REF(B_Q, 0)
        mov     edx, esi
        mov     ecx, [r15+LY.hk]
        mov     r8d, r12d
        mov     r9d, [r15+LY.hkp]
        call    e_norm
        mov     ecx, [f_zaya_eps]
        mov     [rax+OP.f], ecx
        lea     rdi, [r15+S_CCA_TEMP]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, 2
        call    vec_data
        mov     r12, rax
        movss   xmm0, [r12]
        mov     esi, [at_kp]
        mov     ecx, [r15+LY.hk]
        call    e_scale
        movss   xmm0, [r12+4]
        mov     esi, [at_kp]
        add     esi, [r15+LY.hkp]
        mov     ecx, [r15+LY.hk]
        call    e_scale
        RESTORE rbx, rbp, r12, r13
        ret
.heads:                                 ; r12 = TN: a matrix for every query and key
        push    r12
        mov     rdi, rsp                ; (a slot)
        mov     ecx, [r15+LY.hk]
        mov     r8d, ecx
        mov     r9d, [r15+LY.hkp]
        mov     r10d, ecx
        mov     r11d, [r15+LY.heads]
        add     r11d, 2
        call    e_some_mul
        pop     r12
        ret

; a = queries, i = keys: n floats every step, m queries belong to a key, two keys, f = 1 / m;
; b = what the convolutions make of them, p = numbers added to that, without gaps
c_zaya_mix:
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     rdi, rax
        mov     rsi, [r15+OP.p]
        mov     edx, [r15+OP.m]
        add     edx, edx
        mov     eax, [r15+OP.step]
        imul    eax, edx
        lea     r9, [r13+rax*4]         ; the same two for the keys
        imul    edx, [r15+OP.n]
        lea     r10, [rsi+rdx*4]
        mov     ebp, 2
.key:
        xor     ecx, ecx
.float:
        movss   xmm0, [rdi+rcx*4]
        xorps   xmm1, xmm1
        mov     eax, ecx
        mov     edx, ecx
        mov     r8d, [r15+OP.m]
.query:
        movss   xmm2, [r12+rax*4]
        addss   xmm2, xmm0
        mulss   xmm2, [f_half]
        addss   xmm1, xmm2
        movss   xmm3, [r13+rax*4]
        addss   xmm3, [rsi+rdx*4]
        addss   xmm2, xmm3
        movss   [r12+rax*4], xmm2
        add     eax, [r15+OP.step]
        add     edx, [r15+OP.n]
        dec     r8d
        jnz     .query
        mulss   xmm1, [r15+OP.f]
        movss   xmm3, [r9+rcx*4]
        addss   xmm3, [r10+rcx*4]
        addss   xmm1, xmm3
        movss   [rdi+rcx*4], xmm1
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .float
        mov     eax, [r15+OP.step]
        lea     rdi, [rdi+rax*4]
        lea     r9, [r9+rax*4]
        imul    eax, [r15+OP.m]
        lea     r12, [r12+rax*4]
        lea     r13, [r13+rax*4]
        mov     eax, [r15+OP.n]
        lea     r10, [r10+rax*4]
        imul    eax, [r15+OP.m]
        lea     rsi, [rsi+rax*4]
        dec     ebp
        jnz     .key
        ret

e_before:                               ; esi = a, ecx = n, edx = where in the state:  a = that of the token before
        push    rdx
        push    rcx
        push    rsi
        lea     rdi, [b_before]
        call    wait_op
        pop     rcx
        mov     [rax+OP.to], ecx
        pop     rcx
        mov     [rax+OP.n], ecx
        pop     rcx
        mov     [rax+OP.j], ecx
        mov     [rax+OP.p], r15
        jmp     plan_keeps

b_before:                               ; a changes places with the state, column after column
        mov     rsi, [r15+OP.p]
        mov     rsi, [rsi+LY.state]
        mov     eax, [r15+OP.j]
        add     rsi, rax
        push    rbx
        xor     ebx, ebx
.column:
        AT      rdi, to
        xor     ecx, ecx
.float:
        mov     eax, [rdi+rcx*4]
        mov     edx, [rsi+rcx*4]
        mov     [rsi+rcx*4], eax
        mov     [rdi+rcx*4], edx
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .float
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .column
        pop     rbx
        ret
