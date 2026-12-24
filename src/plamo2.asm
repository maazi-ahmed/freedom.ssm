; ======================================================================
; plamo2.asm - PLaMo-2: Mamba-2 layers without groups (one shared B and C,
;              z and x interleaved per head, normed dt/B/C projected to
;              heads) mixed with attention layers that have per-head Q/K
;              norms and post-norms on both parts of every layer
; ======================================================================

section .mbss
        alignb  4
plamo2_dt_dim   resd 1                  ; max(64, n_embd / 16)

section CODE

su_plamo2:
        call    recur_settings
        cmp     dword [rc_group], 0     ; upstream asserts n_group == 0
        jne     not_supported
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      not_supported
        mov     eax, [rc_state]
        test    eax, eax
        jz      not_supported
        cmp     eax, 1024
        ja      not_supported
        mov     ecx, [rc_inner]
        test    ecx, ecx
        jz      not_supported
        or      eax, ecx
        test    eax, 15
        jnz     not_supported
        mov     eax, ecx
        mov     ecx, [rc_rank]
        test    ecx, ecx
        jz      not_supported
        cmp     ecx, 1024
        ja      not_supported
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
        mov     eax, [hp_embd]
        shr     eax, 4
        mov     ecx, 64
        cmp     eax, ecx
        cmovb   eax, ecx
        cmp     eax, 1024               ; the place that attn_plamo2 has for them
        ja      not_supported
        mov     [plamo2_dt_dim], eax
        SETFN   rc_shape, .shape
        SETFN   rc_attn, attn_plamo2
        ret
.shape:                                 ; layers without key heads have a state
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        test    eax, eax
        jz      .mamba
        call    shape_std
        cmp     dword [r15+LY.caches], 0
        je      .ret
        cvtsi2ss xmm1, dword [r15+LY.hv]        ; scores are scaled by 1/sqrt(head_v)
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [r15+LY.kq], xmm0
.ret:
        ret
.mamba:
        mov     dword [r15+LY.heads], 1
        mov     eax, [rc_inner]
        mov     ecx, [rc_conv]
        dec     ecx
        call    state_bytes_of
        mov     ecx, [rc_state]
        imul    ecx, [rc_inner]
        lea     rax, [rax+rcx*4]
        mov     [r15+LY.state_bytes], rax
        ret

attn_plamo2:                            ; esi = input, edx = result
        cmp     qword [r15+LY.state_bytes], 0
        je      attn_std
        SAVE    rbx, rbp, r12, r13
        mov     [at_out], edx
        mov     ebx, [rc_inner]
        mov     ebp, [rc_rank]
        mov     eax, ebx
        xor     edx, edx
        div     ebp
        mov     r12d, eax               ; floats of a head
        ; in_proj gives [z, x] interleaved per head
        mov     edx, [hp_embd]
        call    g_begin
        lea     edx, [rbx*2]
        GSLOT   S_SSM_IN, REF(B_W, 0), edx
        call    g_run
        ; gather z -> B_C[0..d_inner) and x -> B_C[d_inner..2*d_inner)
        lea     rdi, [c_heads]
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, r12d
        mov     r8d, ebp
        mov     r9d, r12d
        call    col_op
        lea     ecx, [r12*2]
        mov     [rax+OP.i], ecx
        lea     rdi, [c_heads]
        lea     esi, [rbx+REF(B_C, 0)]
        lea     edx, [r12+REF(B_W, 0)]
        mov     ecx, r12d
        mov     r8d, ebp
        mov     r9d, r12d
        call    col_op
        lea     ecx, [r12*2]
        mov     [rax+OP.i], ecx
        ; conv1d on x only, then SiLU
        lea     rdi, [r15+S_SSM_CONV]
        mov     esi, REF(B_Q, 0)
        lea     edx, [rbx+REF(B_C, 0)]
        mov     ecx, ebx
        mov     r8d, [rc_state]
        imul    r8d, ebx
        shl     r8d, 2
        call    e_conv
        mov     edi, ACT_SILU
        mov     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        ; ssm_x gives [B, C, dt_raw]
        mov     esi, REF(B_Q, 0)
        mov     edx, ebx
        call    g_begin
        mov     edx, [rc_state]
        add     edx, edx
        add     edx, [plamo2_dt_dim]
        GSLOT   S_SSM_X, REF(B_W, 0), edx
        call    g_run
        ; place B and C behind x in B_Q for b_scan, and dt_raw in B_R[0..)
        lea     esi, [rbx+REF(B_Q, 0)]
        mov     edx, REF(B_W, 0)
        mov     ecx, [rc_state]
        call    e_copy
        lea     esi, [rbx+REF(B_Q, 0)]
        add     esi, [rc_state]
        mov     edx, [rc_state]
        add     edx, REF(B_W, 0)
        mov     ecx, [rc_state]
        call    e_copy
        mov     esi, REF(B_R, 0)
        mov     edx, [rc_state]
        add     edx, edx
        add     edx, REF(B_W, 0)
        mov     ecx, [plamo2_dt_dim]
        call    e_copy
        ; RMS norm on B, C and dt_raw
        lea     rdi, [r15+S_SSM_B_NORM]
        lea     esi, [rbx+REF(B_Q, 0)]
        mov     edx, esi
        mov     ecx, [rc_state]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        lea     rdi, [r15+S_SSM_C_NORM]
        lea     esi, [rbx+REF(B_Q, 0)]
        add     esi, [rc_state]
        mov     edx, esi
        mov     ecx, [rc_state]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        lea     rdi, [r15+S_SSM_DT_NORM]
        mov     esi, REF(B_R, 0)
        mov     edx, esi
        mov     ecx, [plamo2_dt_dim]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        ; dt = ssm_dt @ dt_raw + ssm_dt.bias
        mov     esi, REF(B_R, 0)
        mov     edx, [plamo2_dt_dim]
        call    g_begin
        GSLOT   S_SSM_DT, REF(B_R, 1024), ebp
        call    g_run
        ; softplus(dt), and decay = exp(softplus(dt) * A)
        mov     edi, ACT_SOFTPLUS
        mov     esi, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_act
        mov     esi, REF(B_R, 2048)
        mov     edx, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_copy
        lea     rdi, [r15+S_SSM_A]
        mov     esi, ebp
        call    slot_floats
        push    rax
        lea     rdi, [c_mulp]
        mov     esi, REF(B_R, 2048)
        xor     edx, edx
        mov     ecx, ebp
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_EXP
        mov     esi, REF(B_R, 2048)
        mov     ecx, ebp
        call    e_act
        ; SSM scan with one shared group of B and C
        lea     rdi, [r15+S_SSM_D]
        mov     esi, ebp
        call    slot_floats
        mov     r13, rax
        lea     rdi, [b_scan]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     dword [rax+OP.i], REF(B_R, 1024)
        mov     dword [rax+OP.j], REF(B_R, 2048)
        mov     [rax+OP.m], ebp
        mov     [rax+OP.n], r12d
        mov     dword [rax+OP.step], 1
        mov     ecx, [rc_state]
        mov     [rax+OP.g], ecx
        mov     [rax+OP.p], r15
        mov     [rax+OP.q], r13
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_C)
        call    layer_crop
        ; y = y * silu(z), then out_proj
        mov     edi, ACT_SILU
        mov     esi, REF(B_C, 0)
        mov     ecx, ebx
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_C, 0)
        mov     ecx, ebx
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_SSM_OUT, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret
