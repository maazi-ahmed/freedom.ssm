; ======================================================================
; mamba.asm - state space layers: every channel has a small state that decays
;             and learns with every token (Mamba 1 and 2, and the models that
;             mix them with attention: Granite 4, Nemotron H, Falcon H1, Jamba)
; ======================================================================

SCAN_GROUP      equ 64                  ; channels of one chunk of the older kind

section .mbss
        alignb  4
rc_mamba1       resd 1                  ; 1 = the older kind
rc_ssm_eps      resd 1                  ; for the norm of the result, 0 = as for all norms
rc_ssm_rms      resd 1                  ; 1 = its parts have norms without weights
no_crop         resd 1                  ; 1 = another part of this layer still remembers something

section CODE

; ---- operations -------------------------------------------------------------------

; The newer kind.  For every token and head:  s = s * decay + x dt B',  a = s C + d x.
; b = x (m heads of n floats), B and C (step groups of g floats each);  i = dt, j = decay,
; floats per head;  p = the layer (its state begins with these), q = d, a float per head
b_scan:
        mov     [run_from], r15
        lea     rdi, [job_scan]
        mov     esi, [r15+OP.m]
        jmp     pool_run

struc Z                                 ; working variables of job_scan
  .b            resq 1
  .c            resq 1
  .x            resq 1
  .out          resq 1
  .dt           resd 1
  .decay        resd 1
  .d            resd 1
  .left         resd 1
endstruc

job_scan:                               ; one chunk per head
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, Z_size
        mov     r15, [run_from]
        mov     r13d, [r15+OP.g]        ; floats of a state
.next:
        CHUNK   ebp, .done
        xor     ebx, ebx                ; token
.token:
        AT      r14, from
        mov     eax, ebp
        imul    eax, [r15+OP.n]
        lea     rcx, [r14+rax*4]
        mov     [rsp+Z.x], rcx
        mov     r12d, eax               ; its state
        imul    r12, r13
        shl     r12, 2
        mov     rcx, [r15+OP.p]
        add     r12, [rcx+LY.state]
        AT      rcx, to
        mov     eax, ebp
        imul    eax, [r15+OP.n]
        lea     rcx, [rcx+rax*4]
        mov     [rsp+Z.out], rcx
        mov     eax, ebp                ; the group of this head
        mul     dword [r15+OP.step]
        div     dword [r15+OP.m]
        mov     ecx, [r15+OP.n]
        imul    ecx, [r15+OP.m]
        imul    eax, r13d
        add     eax, ecx
        lea     rax, [r14+rax*4]
        mov     [rsp+Z.b], rax
        mov     ecx, [r15+OP.step]
        imul    ecx, r13d
        lea     rax, [rax+rcx*4]
        mov     [rsp+Z.c], rax
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     eax, [rax+rbp*4]
        mov     [rsp+Z.dt], eax
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     eax, [rax+rbp*4]
        mov     [rsp+Z.decay], eax
        mov     rax, [r15+OP.q]
        mov     eax, [rax+rbp*4]
        mov     [rsp+Z.d], eax
        mov     r14, [rsp+Z.x]
        mov     eax, [r15+OP.n]
        mov     [rsp+Z.left], eax
.channel:
        mov     rdi, r12
        mov     rsi, [rsp+Z.b]
        mov     rdx, [rsp+Z.c]
        mov     ecx, r13d
        movss   xmm1, [rsp+Z.decay]
        movss   xmm2, [r14]
        mulss   xmm2, [rsp+Z.dt]
        call    [k_scan]
        movss   xmm1, [r14]
        mulss   xmm1, [rsp+Z.d]
        addss   xmm0, xmm1
        mov     rax, [rsp+Z.out]
        movss   [rax], xmm0
        add     rax, 4
        mov     [rsp+Z.out], rax
        add     r14, 4
        lea     r12, [r12+r13*4]
        dec     dword [rsp+Z.left]
        jnz     .channel
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        jmp     .next
.done:
        add     rsp, Z_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The older kind: every channel is a head, and every float of its state has its own decay.
; b = x (n channels);  i = dt, j = B, and C 1024 floats behind;  g = floats of a state;
; p = the layer, q = d;  f = low half of the address of A, m = high half
b_scan1:
        mov     [run_from], r15
        lea     rdi, [job_scan1]
        mov     esi, [r15+OP.n]
        add     esi, SCAN_GROUP - 1
        shr     esi, 6
        jmp     pool_run

job_scan1:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 40
        mov     r15, [run_from]
        mov     r13d, [r15+OP.g]
.next:
        CHUNK   eax, .done
        shl     eax, 6
        mov     [rsp+24], eax           ; first channel,
        add     eax, SCAN_GROUP
        cmp     eax, [r15+OP.n]
        cmova   eax, [r15+OP.n]
        mov     [rsp+28], eax           ;   and the one after the last
        xor     ebx, ebx
.token:
        AT      r14, from
        AT      rax, to
        mov     [rsp], rax
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     [rsp+8], rax
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     [rsp+16], rax
        mov     ebp, [rsp+24]
        mov     r12d, ebp
        imul    r12, r13
        shl     r12, 2                  ; bytes before its state, and before its row of A
.channel:
        mov     rdi, [r15+OP.p]
        mov     rdi, [rdi+LY.state]
        add     rdi, r12
        mov     rsi, [rsp+16]
        lea     rdx, [rsi+1024*4]
        mov     r8d, [r15+OP.f]
        mov     eax, [r15+OP.m]
        shl     rax, 32
        or      r8, rax
        add     r8, r12
        mov     ecx, r13d
        mov     rax, [rsp+8]
        movss   xmm1, [rax+rbp*4]
        movss   xmm2, [r14+rbp*4]
        mulss   xmm2, xmm1
        call    [k_scan1]
        mov     rax, [r15+OP.q]
        movss   xmm1, [rax+rbp*4]
        mulss   xmm1, [r14+rbp*4]
        addss   xmm0, xmm1
        mov     rax, [rsp]
        movss   [rax+rbp*4], xmm0
        lea     r12, [r12+r13*4]
        inc     ebp
        cmp     ebp, [rsp+28]
        jb      .channel
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        jmp     .next
.done:
        add     rsp, 40
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- settings ----------------------------------------------------------------------

mamba_settings:
        call    recur_settings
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
        mov     eax, ecx                ; heads and groups must fit
        mov     ecx, [rc_rank]
        test    ecx, ecx
        jz      not_supported
        cmp     ecx, 1024
        ja      not_supported
        cmp     dword [rc_mamba1], 0
        jne     .ret
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
        mov     eax, ecx
        mov     ecx, [rc_group]
        test    ecx, ecx
        jz      not_supported
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
.ret:
        ret

shape_mamba:                            ; the layer has a state
        mov     dword [r15+LY.heads], 1
        call    mamba_conv
        mov     ecx, [rc_conv]
        dec     ecx
        call    state_bytes_of
        mov     ecx, [rc_state]
        imul    ecx, [rc_inner]
        lea     rax, [rax+rcx*4]
        mov     [r15+LY.state_bytes], rax
        ret

mamba_conv:                             ; -> eax = channels of the convolution
        mov     eax, [rc_inner]
        cmp     dword [rc_mamba1], 0
        jne     .ret
        mov     ecx, [rc_state]
        imul    ecx, [rc_group]
        lea     eax, [rax+rcx*2]
.ret:
        ret

shape_hybrid:                           ; layers without heads for keys have a state instead
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        test    eax, eax
        jnz     shape_std
        jmp     shape_mamba

su_mamba:
        KEY_INT ".ssm.dt_b_c_rms", rc_ssm_rms, 0
        mov     dword [rc_mamba1], 1
su_mamba2:
        SETFN   rc_shape, shape_mamba
        SETFN   rc_attn, attn_mamba
        jmp     mamba_settings
su_jamba:
        mov     dword [rc_mamba1], 1
su_hybrid:
        SETFN   rc_shape, shape_hybrid
        SETFN   rc_attn, attn_mamba
        jmp     mamba_settings

su_granite_hybrid:
        call    su_granite
        jmp     su_hybrid

su_nemotron_h:                          ; every layer is one thing only
        SETFN   rc_layer, .layer
        call    su_hybrid
        SETFN   rc_shape, .shape
        ret
.shape:
        lea     rdi, [r15+S_DOWN]
        mov     rax, [rdi+SL.w]
        or      rax, [r15+S_DOWN_EXPS+SL.w]
        jz      shape_hybrid
        ret
.layer:
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        lea     rax, [ffn_std]
        cmp     dword [r15+LY.heads], 0
        cmovne  rax, [rc_attn]
        call    rax
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        jmp     e_add

su_falcon_h1:                           ; every layer has both, side by side
        call    mamba_settings
        SETFN   rc_shape, .shape
        SETFN   rc_attn, .attn
        ret
.shape:
        call    shape_std
        mov     eax, [r15+LY.heads]
        push    rax
        call    shape_mamba
        pop     rax
        mov     [r15+LY.heads], eax
        ret
.attn:
        SAVE    rbx, r12
        mov     ebx, esi
        mov     r12d, edx
        mov     dword [no_crop], 1
        mov     edx, REF(B_S, 0)
        call    attn_mamba.state
        mov     dword [no_crop], 0
        mov     esi, ebx
        mov     edx, r12d
        call    attn_std
        mov     esi, r12d
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_add
        RESTORE rbx, r12
        ret

; ---- the plan of a layer ----------------------------------------------------------------

lay_flat:                               ; rdi = TN of a vector that stands upright
        cmp     qword [rdi+TN.ne0], 1
        jne     .ret
        mov     rax, [rdi+TN.ne1]
        mov     [rdi+TN.ne0], rax
        mov     qword [rdi+TN.ne1], 1
.ret:
        ret

slot_floats:                            ; rdi = slot, esi = n -> rax = its floats
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        push    rsi
        mov     rdi, rax
        call    lay_flat
        pop     rsi
        jmp     vec_data

attn_mamba:                             ; esi = input, edx = result
        cmp     qword [r15+LY.state_bytes], 0
        je      attn_std
.state:
        SAVE    rbx, rbp, r12, r13
        mov     [at_out], edx
        mov     ebx, [rc_inner]
        call    mamba_conv
        mov     ebp, eax                ; channels of the convolution
        mov     edx, [hp_embd]
        call    g_begin
        cmp     dword [rc_mamba1], 0
        jne     .older

        ; gate, then x B C, then dt
        lea     r12d, [rbx+rbp+REF(B_C, 0)]
        lea     edx, [rbx+rbp]
        add     edx, [rc_rank]
        GSLOT   S_SSM_IN, REF(B_C, 0), edx
        call    g_run
        lea     rdi, [c_copy]
        mov     esi, REF(B_R, 1024)
        mov     edx, r12d
        mov     ecx, [rc_rank]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     rdx, [r15+S_SSM_DT+SL.b]
        lea     rdi, [r15+S_SSM_DT]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_addp]
        mov     esi, REF(B_R, 1024)
        mov     ecx, [rc_rank]
        call    e_vector
        mov     edi, ACT_SOFTPLUS
        mov     esi, REF(B_R, 1024)
        mov     ecx, [rc_rank]
        call    e_act
        lea     rdi, [c_copy]
        mov     esi, REF(B_R, 2048)
        mov     edx, REF(B_R, 1024)
        mov     ecx, [rc_rank]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        lea     rdi, [r15+S_SSM_A]
        mov     esi, [rc_rank]
        call    slot_floats
        push    rax
        lea     rdi, [c_mulp]
        mov     esi, REF(B_R, 2048)
        xor     edx, edx
        mov     ecx, [rc_rank]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_EXP
        mov     esi, REF(B_R, 2048)
        mov     ecx, [rc_rank]
        call    e_act
        lea     edx, [rbx+REF(B_C, 0)]
        call    .conv
        lea     rdi, [r15+S_SSM_D]
        mov     esi, [rc_rank]
        call    slot_floats
        mov     r13, rax
        lea     rdi, [b_scan]
        call    wait_op
        mov     dword [rax+OP.i], REF(B_R, 1024)
        mov     dword [rax+OP.j], REF(B_R, 2048)
        mov     ecx, [rc_rank]
        mov     [rax+OP.m], ecx
        mov     r12, rax
        mov     eax, ebx
        xor     edx, edx
        div     ecx
        mov     [r12+OP.n], eax
        mov     ecx, [rc_group]
        mov     [r12+OP.step], ecx
        mov     r12d, REF(B_C, 0)       ; where the gate is
        jmp     .scanned

        ; x, then the gate; dt, B and C are made of x
.older:
        lea     edx, [rbx*2]
        GSLOT   S_SSM_IN, REF(B_C, 0), edx
        call    g_run
        mov     edx, REF(B_C, 0)
        call    .conv
        mov     esi, REF(B_Q, 0)
        mov     edx, ebx
        call    g_begin
        mov     edx, [rc_state]
        add     edx, edx
        add     edx, [rc_rank]
        GSLOT   S_SSM_X, REF(B_W, 0), edx
        call    g_run
        mov     esi, REF(B_R, 1024)
        mov     edx, [rc_rank]
        add     edx, REF(B_W, 0)
        call    .state_copy
        mov     esi, REF(B_R, 2048)
        mov     edx, [rc_rank]
        add     edx, [rc_state]
        add     edx, REF(B_W, 0)
        call    .state_copy
        mov     rax, [r15+S_SSM_DT_NORM+SL.w]
        test    rax, rax
        setnz   al
        movzx   eax, al
        or      eax, [rc_ssm_rms]
        jz      .no_norms
        lea     rdi, [c_heads]          ; dt needs zeros behind it now
        mov     esi, REF(B_R, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, [rc_rank]
        mov     r8d, 1
        lea     r9d, [rcx+15]
        and     r9d, -16
        call    col_op
        lea     rdi, [r15+S_SSM_DT_NORM]
        mov     esi, REF(B_R, 0)
        mov     ecx, [rc_rank]
        call    .part_norm
        lea     rdi, [r15+S_SSM_B_NORM]
        mov     esi, REF(B_R, 1024)
        mov     ecx, [rc_state]
        call    .part_norm
        lea     rdi, [r15+S_SSM_C_NORM]
        mov     esi, REF(B_R, 2048)
        mov     ecx, [rc_state]
        call    .part_norm
        mov     esi, REF(B_R, 0)
        jmp     .dt
.no_norms:
        mov     esi, REF(B_W, 0)
.dt:
        mov     edx, [rc_rank]
        call    g_begin
        GSLOT   S_SSM_DT, REF(B_E, 0), ebx
        call    g_run
        mov     edi, ACT_SOFTPLUS
        mov     esi, REF(B_E, 0)
        mov     ecx, ebx
        call    e_act
        mov     rdi, [r15+S_SSM_A+SL.w]
        test    rdi, rdi
        jnz     .has_a
        lea     rdi, [r15+S_SSM_A]
        jmp     slot_missing
.has_a:
        mov     esi, [rc_state]
        call    vec_data
        mov     r12, rax
        lea     rdi, [r15+S_SSM_D]
        mov     esi, ebx
        call    slot_floats
        mov     r13, rax
        lea     rdi, [b_scan1]
        call    wait_op
        mov     [rax+OP.f], r12d
        shr     r12, 32
        mov     [rax+OP.m], r12d
        mov     dword [rax+OP.i], REF(B_E, 0)
        mov     dword [rax+OP.j], REF(B_R, 1024)
        mov     [rax+OP.n], ebx
        lea     r12d, [rbx+REF(B_C, 0)]

.scanned:
        mov     rax, [plan_end]
        sub     rax, OP_size
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     ecx, [rc_state]
        mov     [rax+OP.g], ecx
        mov     [rax+OP.p], r15
        mov     [rax+OP.q], r13
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_C) | (1 << B_P)
        call    layer_crop
        mov     edi, ACT_SILU
        mov     esi, r12d
        mov     ecx, ebx
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, r12d
        mov     ecx, ebx
        call    e_mul
        HAS     S_SSM_NORM, .no_norm
        mov     eax, ebx
        xor     edx, edx
        div     dword [rc_group]
        mov     ecx, eax
        lea     rdi, [r15+S_SSM_NORM]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     r8d, [rc_group]
        mov     r9d, ecx
        call    e_norm
        mov     ecx, [rc_ssm_eps]
        test    ecx, ecx
        jz      .no_norm
        mov     [rax+OP.f], ecx
.no_norm:
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_SSM_OUT, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret
.conv:                                  ; edx = input
        push    rdx
        lea     rdi, [r15+S_SSM_CONV]
        mov     esi, REF(B_Q, 0)
        mov     ecx, ebp
        mov     r8d, [rc_state]
        imul    r8d, ebx
        shl     r8d, 2
        call    e_conv
        pop     rdx
        mov     edi, ACT_SILU
        mov     esi, REF(B_Q, 0)
        mov     ecx, ebp
        jmp     e_act
.state_copy:
        lea     rdi, [c_copy]
        mov     ecx, [rc_state]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op
.part_norm:
        cmp     qword [rdi+SL.w], 0
        jne     .weights
        xor     edi, edi
.weights:
        mov     edx, esi
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm
