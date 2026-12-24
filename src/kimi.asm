; ======================================================================
; kimi.asm - Kimi Linear and Ling 3: delta nets (recur.asm) that forget every
;            channel at a speed of its own, and now and then a layer of
;            attention through small vectors (mla.asm)
; ======================================================================

section .mbss
        alignb  4
kda_size        resd 1                  ; floats of a head,
kda_heads       resd 1                  ;   and how many there are
kda_floor       resd 1                  ; 0, or the lowest logarithm of what stays of a state

section .text

su_bailingmoe3:
        call    su_glm4                 ; files that see pictures rotate in another way
        KEY_INT ".kda.safe_gate", rc_every, 1
        cmp     dword [rc_every], 0
        je      not_supported
        KEY_FLT ".kda.gate_lower_bound", kda_floor
        xorps   xmm0, xmm0
        ucomiss xmm0, [kda_floor]
        jbe     not_supported
        mov     dword [rc_clamp_act], ACT_CLAMPED
        call    activation_limits
su_kimi_linear:
        call    recur_settings
        KEY_INT ".kda.head_dim", kda_size
        mov     rdi, [hp_heads_kv]
        xor     esi, esi
        xor     edx, edx
        call    hp_layer
        mov     [kda_heads], eax
        dec     eax
        cmp     eax, 1023
        ja      not_supported
        mov     eax, [kda_size]
        test    eax, 15
        jnz     not_supported
        dec     eax
        cmp     eax, 1023
        ja      not_supported
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      not_supported
        call    su_mla
        SETFN   rc_shape, shape_kda
        SETFN   rc_attn, attn_kda
        ret

shape_kda:                              ; a layer without heads for keys is a delta net
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        test    eax, eax
        jnz     shape_mla
        mov     dword [r15+LY.heads], 1
        call    kda_state
        mov     ecx, [rc_conv]
        dec     ecx
        imul    ecx, [kda_heads]
        imul    ecx, [kda_size]
        lea     ecx, [rcx*3]            ; earlier tokens for three convolutions
        lea     rax, [rax+rcx*4]
        mov     [r15+LY.state_bytes], rax
        ret

kda_state:                              ; -> rax = bytes of the matrices of all heads
        mov     eax, [kda_size]
        imul    eax, eax
        imul    eax, [kda_heads]
        shl     rax, 2
        ret

kda_spread:                             ; rdi = slot with a number for every head -> rax = each of them for all
        SAVE    rbx, r12, r13           ;   floats of its head
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     rcx, [rdi+TN.ne0]       ; {1, heads} or {heads}
        mov     rsi, rcx
        imul    rcx, [rdi+TN.ne1]
        cmp     ecx, [kda_heads]
        jne     tn_check.size
        call    vec_data
        mov     rbx, rax
        mov     edi, [kda_size]
        imul    edi, [kda_heads]
        shl     rdi, 2
        call    mem_alloc
        mov     r13, rax
        mov     rdi, rax
        xor     r12d, r12d
.head:
        mov     eax, [rbx+r12*4]
        mov     ecx, [kda_size]
        rep     stosd
        inc     r12d
        cmp     r12d, [kda_heads]
        jb      .head
        mov     rax, r13
        RESTORE rbx, r12, r13
        ret

attn_kda:                               ; esi = input, edx = result
        cmp     dword [r15+LY.caches], 0
        jne     attn_mla
        SAVE    rbx, rbp, r12, r13
        mov     [at_out], edx
        mov     ebx, [kda_size]
        mov     ebp, [kda_heads]
        mov     r12d, ebx
        imul    r12d, ebp               ; floats of all heads
        mov     edx, [hp_embd]
        call    g_begin
        HAS     S_QKV, .three
        lea     edx, [r12*3]
        GSLOT   S_QKV, REF(B_C, 0), edx
        jmp     .multiplied
.three:
        GSLOT   S_Q, REF(B_C, 0), r12d
        lea     esi, [r12+REF(B_C, 0)]
        GSLOT   S_K, esi, r12d
        lea     esi, [r12*2+REF(B_C, 0)]
        GSLOT   S_V, esi, r12d
.multiplied:
        GSLOT   S_SSM_BETA, REF(B_R, 0), ebp
        ; what stays, and the gates: with one matrix, or through a small vector
        HAS     S_SSM_F_B, .stays
        GSLOT   S_SSM_F_A, REF(B_W, 0), ebx
        jmp     .gates
.stays:
        GSLOT   S_SSM_F_A, REF(B_G, 0), r12d
.gates:
        HAS     S_SSM_G_B, .gated
        lea     esi, [rbx+REF(B_W, 0)]
        GSLOT   S_SSM_G_A, esi, ebx
        jmp     .run
.gated:
        GSLOT   S_SSM_G_A, REF(B_E, 0), r12d
.run:
        call    g_run
        HAS     S_SSM_F_B, .stays_known
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_SSM_F_B, REF(B_G, 0), r12d
        call    g_run
.stays_known:
        HAS     S_SSM_G_B, .gates_known
        lea     esi, [rbx+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        GSLOT   S_SSM_G_B, REF(B_E, 0), r12d
        call    g_run
.gates_known:
        ; e^(softplus(f + bias) * a), or e^(floor * sigmoid((f + bias) * a))
        mov     rdx, [r15+S_SSM_DT+SL.b]
        lea     rdi, [r15+S_SSM_DT]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_addp]
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        call    e_vector
        cmp     dword [kda_floor], 0
        je      .no_floor
        call    .speeds
        mov     edi, ACT_SIGMOID
        call    .f_act
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        movss   xmm0, [kda_floor]
        call    e_scale
        jmp     .logarithm
.no_floor:
        mov     edi, ACT_SOFTPLUS
        call    .f_act
        call    .speeds
.logarithm:
        mov     edi, ACT_EXP
        call    .f_act
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_R, 0)
        mov     ecx, ebp
        call    e_act
        ; queries, keys and values see a few tokens before
        call    kda_state
        mov     r13d, eax               ; the state behind the matrices
        lea     rdi, [r15+S_SSM_CONV_Q]
        xor     eax, eax
        call    .convolve
        lea     rdi, [r15+S_SSM_CONV_K]
        mov     eax, r12d
        call    .convolve
        lea     rdi, [r15+S_SSM_CONV_V]
        lea     eax, [r12*2]
        call    .convolve
        mov     edi, ACT_SILU
        mov     esi, REF(B_Q, 0)
        lea     ecx, [r12*3]
        call    e_act
        ; queries and keys get the length 1, and queries are divided by the root of their size
        xor     edi, edi
        mov     esi, REF(B_Q, 0)
        mov     edx, esi
        mov     ecx, ebx
        lea     r8d, [rbp*2]
        mov     r9d, ebx
        call    e_norm
        cvtsi2ss xmm1, ebx
        movss   xmm0, [rax+OP.f]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     esi, REF(B_Q, 0)
        mov     ecx, r12d
        call    e_scale
        cvtsi2ss xmm1, ebx
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        lea     esi, [r12+REF(B_Q, 0)]
        mov     ecx, r12d
        call    e_scale
        lea     rdi, [b_delta]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     dword [rax+OP.i], REF(B_G, 0)
        mov     dword [rax+OP.g], 1     ; a number for every channel
        mov     dword [rax+OP.j], REF(B_R, 0)
        mov     [rax+OP.n], ebx
        mov     [rax+OP.m], ebp
        mov     [rax+OP.step], ebp
        mov     [rax+OP.p], r15
        mov     esi, REF(B_A, 0)
        mov     ecx, r12d
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_E) | (1 << B_P)
        call    layer_crop
        lea     rdi, [r15+S_SSM_NORM]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, ebx
        mov     r8d, ebp
        mov     r9d, ebx
        call    e_norm
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_E, 0)
        mov     ecx, r12d
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, r12d
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret
.f_act:
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        jmp     e_act
.speeds:                                ; times the number of every head
        lea     rdi, [r15+S_SSM_A]
        call    kda_spread
        push    rax
        lea     rdi, [c_mulp]
        mov     esi, REF(B_G, 0)
        xor     edx, edx
        mov     ecx, r12d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        ret
.convolve:                              ; rdi = slot, eax = the first float
        lea     esi, [rax+REF(B_Q, 0)]
        lea     edx, [rax+REF(B_C, 0)]
        mov     ecx, r12d
        mov     r8d, r13d
        mov     eax, [rc_conv]
        dec     eax
        imul    eax, r12d
        lea     r13d, [r13+rax*4]
        jmp     e_conv
