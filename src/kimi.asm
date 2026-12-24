; ======================================================================
; kimi.asm - Kimi Linear, Ling 3, Raon 1 and GLM 5.3: delta nets (recur.asm) that
;            forget every channel at a speed of its own, and now and then a
;            layer of attention through small vectors (mla.asm)
; ======================================================================

section .mbss
        alignb  4
kda_size        resd 1                  ; floats of a head,
kda_heads       resd 1                  ;   and how many there are
kda_floor       resd 1                  ; 0, or the lowest logarithm of what stays of a state
kda_eps         resd 1                  ; for the length of queries and keys, 0 = as for all norms
kda_minus       resd 1                  ; 1 = the speeds of the heads count from the other side

section CODE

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
        jmp     su_kimi_linear

su_glm5next:                            ; four streams, and an index of blocks (sparse.asm)
        call    sinkhorn_settings
        mov     eax, [hy_small]
        mov     [hy_read_add], eax
        mov     dword [rc_limit_same], 1
        mov     dword [rc_clamp_act], ACT_CLAMPED_IN
        call    activation_limits
        call    kda_floor_settings
        SETF    kda_eps, f_1e_6
        call    weights_settings
        KEY_FLT ".attention.layer_norm_epsilon", idx_eps, f_zero
        mov     dword [idx_runs], REF(B_P, 128)
        KEY_ENTRY ".attention.indexer.types", dsa_types_kv
        call    su_kimi_linear
        SETFN   rc_shape, .shape
        ret
.shape:
        mov     dword [r15+LY.block], 0
        call    shape_kda
        cmp     dword [r15+LY.caches], 0
        je      small_rope.ret
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        call    index_place
        call    blocks_shape
index_shared:                           ; a layer may look where a layer before it looked
        cmp     dword [r15+LY.block], 0
        je      small_rope.ret
        mov     rdi, [dsa_types_kv]
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        test    eax, eax
        jnz     small_rope.ret
        lea     rax, [layers]
.before:
        cmp     rax, r15
        jae     not_supported
        cmp     dword [rax+LY.block], 0
        lea     rax, [rax+LY_size]
        je      .before
        mov     dword [r15+LY.follows], 1
        mov     qword [r15+LY.state_bytes], 0
        ret

kda_floor_settings:                     ; for speeds that are less than 0 in the file
        KEY_FLT ".kda.gate_lower_bound", kda_floor, f_minus_inf
        cmp     dword [kda_floor], 0
        je      not_supported
        mov     dword [kda_minus], 1
        cmp     dword [kda_floor], __float32__(-__Infinity__)
        jne     .ret
        mov     dword [kda_floor], 0
        mov     dword [kda_minus], 0
.ret:
        ret

su_raon1:                               ; four streams (hyper.asm)
        mov     edi, HY_HELMERT
        call    hyper_settings
        KEY_FLT ".hyper_connection.epsilon",    hy_eps
        KEY_FLT ".hyper_connection.magnitude",  hy_times
        KEY_FLT ".kda.gate_lower_bound",        kda_floor, f_minus_inf
        cmp     dword [kda_floor], __float32__(-__Infinity__)
        jne     .floor
        mov     dword [kda_floor], 0
.floor:
        mov     dword [kda_minus], 1
        KEY_FLT ".activation.situ_beta",        rc_situ
        KEY_FLT ".activation.situ_linear_beta", rc_situ+4
        call    situ_numbers
        call    steer_settings
        SETFN   rc_ffn, steer_ffn
        cmp     dword [rc_moe_norm], 0
        je      su_kimi_linear
        mov     dword [rc_moe_norm], 2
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
        mov     rax, [rdi+SL.w]         ;   floats of its head
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, [kda_heads]
        mov     edx, [kda_size]
        jmp     heads_numbers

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
        HAS     S_SSM_RDA, .no_rda
        lea     esi, [rbp+15]
        and     esi, -16
        add     esi, REF(B_R, 0)
        GSLOT   S_SSM_RDA, esi, ebp
.no_rda:
        ; what stays, and the gates: with one matrix, or through a small vector
        HAS     S_SSM_F_B, .stays
        call    .rank
        GSLOT   S_SSM_F_A, REF(B_W, 0), eax
        jmp     .gates
.stays:
        GSLOT   S_SSM_F_A, REF(B_G, 0), r12d
.gates:
        HAS     S_SSM_G, .no_matrix
        GSLOT   S_SSM_G, REF(B_E, 0), r12d
        jmp     .run
.no_matrix:
        HAS     S_SSM_G_B, .gated
        call    .rank
        add     eax, 15
        and     eax, -16
        lea     esi, [rax+REF(B_W, 0)]
        GSLOT   S_SSM_G_A, esi, ebx
        jmp     .run
.gated:
        GSLOT   S_SSM_G_A, REF(B_E, 0), r12d
.run:
        call    g_run
        HAS     S_SSM_F_B, .stays_known
        call    .rank
        mov     edx, eax
        mov     esi, REF(B_W, 0)
        call    g_begin
        GSLOT   S_SSM_F_B, REF(B_G, 0), r12d
        call    g_run
.stays_known:
        HAS     S_SSM_G_B, .gates_known
        call    .rank
        add     eax, 15
        and     eax, -16
        lea     esi, [rax+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        GSLOT   S_SSM_G_B, REF(B_E, 0), r12d
        call    g_run
.gates_known:
        ; e^(softplus(f + bias) * a), or e^(floor * sigmoid((f + bias) * a));  kda_minus: e^-softplus((f + bias) * -a)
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
        cmp     dword [kda_minus], 0
        jne     .minus
        mov     edi, ACT_SOFTPLUS
        call    .f_act
        call    .speeds
        jmp     .logarithm
.minus:
        call    .speeds
        mov     edi, ACT_SOFTPLUS
        call    .f_act
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        movss   xmm0, [f_minus_1]
        call    e_scale
.logarithm:
        mov     edi, ACT_EXP
        call    .f_act
        HAS     S_SSM_RDA, .one_number
        lea     rdi, [c_learned]
        lea     r13d, [rbp+15]
        and     r13d, -16
        lea     esi, [r13*2+REF(B_R, 0)]
        mov     edx, REF(B_R, 0)
        mov     ecx, ebp
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        add     r13d, REF(B_R, 0)
        mov     [rax+OP.i], r13d
.one_number:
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
        HAS     S_SSM_RDA, .same_values
        lea     rdi, [c_heads_mul]
        lea     esi, [r12*2+REF(B_Q, 0)]
        lea     edx, [rbp+15]
        and     edx, -16
        lea     edx, [rdx*2+REF(B_R, 0)]
        mov     ecx, ebx
        mov     r8d, ebp
        mov     r9d, ebx
        call    col_op
.same_values:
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
        cmp     dword [kda_eps], 0
        je      .eps
        movss   xmm0, [kda_eps]
.eps:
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
.rank:                                  ; -> eax = floats of the small vector that says what stays
        mov     rax, [r15+S_SSM_F_A+SL.w]
        test    rax, rax
        jz      .no_rank
        mov     eax, [rax+TN.ne1]
        ret
.no_rank:
        lea     rdi, [r15+S_SSM_F_A]
        jmp     slot_missing
.speeds:                                ; times the number of every head
        lea     rdi, [r15+S_SSM_A]
        call    kda_spread
        push    rax
        cmp     dword [kda_minus], 0
        je      .signs
        mov     ecx, r12d
.sign:
        xor     dword [rax+rcx*4-4], 0x80000000
        dec     ecx
        jnz     .sign
.signs:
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

; How much more is learned than forgotten:  a = e^(softplus(-b) - softplus(-(b + the numbers at i))), n of each
c_learned:
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     ebp, [r15+OP.n]
        lea     rdi, [r14+rbp*4+60]     ; in the scratch memory: what is learned, behind what is forgotten
        and     rdi, -64
        xor     ecx, ecx
.next:
        xorps   xmm0, xmm0
        subss   xmm0, [r13+rcx*4]
        movss   [r14+rcx*4], xmm0
        subss   xmm0, [rax+rcx*4]
        movss   [rdi+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .next
        mov     r13, rdi
        mov     ecx, ebp
        call    [k_softplus]
        mov     rdi, r14
        mov     ecx, ebp
        call    [k_softplus]
        xor     ecx, ecx
.difference:
        movss   xmm0, [r14+rcx*4]
        subss   xmm0, [r13+rcx*4]
        movss   [r12+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .difference
        mov     rdi, r12
        mov     ecx, ebp
        jmp     [k_exp]
