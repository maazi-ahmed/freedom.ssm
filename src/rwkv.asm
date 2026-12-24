; ======================================================================
; rwkv.asm - RWKV v7, ARWKV7, RWKV v6 and RWKV6-Qwen2: token shift,
;            per-head WKV7 / WKV6 / GLA state matrices, group norms,
;            and squared-ReLU channel mixing (or SwiGLU for the hybrids)
; ======================================================================

section .mbss
        alignb  4
rwkv_head       resd 1                  ; floats of a WKV head
rwkv_heads      resd 1                  ; n_embd / rwkv_head
rwkv_hybrid     resd 1                  ; 1 = ARWKV7 / RWKV6-Qwen2 (RMSNorm, SwiGLU, 1 shift slot)
rwkv_v7         resd 1                  ; 1 = v7, 0 = v6
rwkv_lora_w     resd 1                  ; decay LoRA rank (v7) / time_mix_extra_dim (v6)
rwkv_lora_a     resd 1                  ; iclr LoRA rank (v7) / time_decay_extra_dim (v6)
rwkv_lora_v     resd 1                  ; value residual mix LoRA rank (v7)
rwkv_lora_g     resd 1                  ; gate LoRA rank (v7)
rwkv_shift      resd 1                  ; token_shift_count
rwkv_rescale    resd 1                  ; rescale_every_n_layers (v6)
rwkv_state_sz   resd 1                  ; bytes of WKV matrices in a layer state

section .rdata
        align   4, db 0
f_rwkv_wmul:    dd -0.606531            ; exact constant from llama.cpp rwkv7-base.cpp
f_rwkv_gn_eps:  dd 0.00064              ; 64e-5f group norm epsilon
f_rwkv_l2_eps:  dd 1.0e-12
f_rwkv_half:    dd 0.5
section CODE

; ---- setup -------------------------------------------------------------------

su_rwkv7:
        mov     dword [rwkv_v7], 1
        mov     dword [rwkv_hybrid], 0
        jmp     rwkv_setup
su_arwkv7:
        mov     dword [rwkv_v7], 1
        mov     dword [rwkv_hybrid], 1
        jmp     rwkv_setup
su_rwkv6:
        mov     dword [rwkv_v7], 0
        mov     dword [rwkv_hybrid], 0
        jmp     rwkv_setup
su_rwkv6qwen2:
        mov     dword [rwkv_v7], 0
        mov     dword [rwkv_hybrid], 1

rwkv_setup:
        KEY_INT ".wkv.head_size",               rwkv_head
        KEY_INT ".token_shift_count",           rwkv_shift, 2
        cmp     dword [rwkv_hybrid], 0
        jne     .hybrid_shift
        cmp     dword [rwkv_shift], 2
        jne     .bad
        jmp     .dims
.hybrid_shift:
        cmp     dword [rwkv_shift], 1
        jne     .bad
.dims:
        test    dword [hp_embd], 15
        jnz     .bad
        mov     eax, [rwkv_head]
        test    eax, eax
        jz      .bad
        cmp     eax, 1024
        ja      .bad
        test    eax, 15                 ; needed for per-head group norm & SIMD loops
        jnz     .bad
        mov     eax, [hp_embd]
        xor     edx, edx
        div     dword [rwkv_head]
        test    edx, edx
        jnz     .bad
        test    eax, eax
        jz      .bad
        cmp     eax, 1024
        ja      .bad
        mov     [rwkv_heads], eax
        mov     eax, [rwkv_head]
        mov     ecx, [hp_embd]
        imul    rax, rcx
        shl     rax, 2
        cmp     rax, 1 << 30
        ja      .bad
        mov     [rwkv_state_sz], eax
        cmp     dword [rwkv_v7], 0
        je      .v6_keys
        KEY_INT ".attention.decay_lora_rank",              rwkv_lora_w
        KEY_INT ".attention.iclr_lora_rank",               rwkv_lora_a
        KEY_INT ".attention.value_residual_mix_lora_rank", rwkv_lora_v
        KEY_INT ".attention.gate_lora_rank",               rwkv_lora_g, 0
        mov     eax, [rwkv_lora_w]
        dec     eax
        cmp     eax, 4095
        ja      .bad
        mov     eax, [rwkv_lora_a]
        dec     eax
        cmp     eax, 4095
        ja      .bad
        mov     eax, [rwkv_lora_v]
        dec     eax
        cmp     eax, 4095
        ja      .bad
        jmp     .hooks
.v6_keys:
        KEY_INT ".time_mix_extra_dim",          rwkv_lora_w
        KEY_INT ".time_decay_extra_dim",        rwkv_lora_a
        KEY_INT ".rescale_every_n_layers",      rwkv_rescale, 0
        mov     eax, [rwkv_lora_w]
        dec     eax
        cmp     eax, 4095
        ja      .bad
        mov     eax, [rwkv_lora_a]
        dec     eax
        cmp     eax, 4095
        ja      .bad
.hooks:
        SETFN   rc_shape, rwkv_shape
        SETFN   rc_layer, rwkv_layer
.ret:
        ret
.bad:
        DIE     "the sizes given in the RWKV model file are not supported"

rwkv_shape:
        mov     dword [r15+LY.heads], 1
        mov     eax, [rwkv_state_sz]
        mov     ecx, [hp_embd]
        shl     ecx, 2
        imul    ecx, [rwkv_shift]
        add     eax, ecx
        mov     [r15+LY.state_bytes], rax
        ret

; ---- helpers -----------------------------------------------------------------

; rdi = slot, esi = n_slices (ne3), edx = slice width (ne0) -> rax = contiguous F32 data
rwkv_lerp_data:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, [rdi+SL.w]
        test    rbx, rbx
        jz      slot_missing
        mov     ebp, esi                ; slices
        mov     r12d, edx               ; width
        mov     rdi, rbx
        mov     esi, edx
        mov     edx, 1
        call    tn_check
        cmp     qword [rbx+TN.ne2], 1
        jne     tn_check.size
        cmp     [rbx+TN.ne3], rbp
        jne     tn_check.size
        mov     rax, [rbx+TN.data]
        cmp     dword [rbx+TN.type], T_F32
        je      .ret
        cmp     dword [rbx+TN.class], CL_F
        jne     tn_check.type
        mov     rdi, r12
        imul    rdi, rbp
        shl     rdi, 2
        lea     rcx, [rdi+256]
        push    rcx
        lea     rdi, [rcx+r12*4]
        call    mem_alloc
        pop     rcx
        mov     r13, rax
        lea     r14, [rax+rcx]
        and     r14, -64
        push    r13
        ; temporarily flatten ne3 into ne1 for tensor_row bounds check
        mov     [rbx+TN.ne1], rbp
        xor     r13d, r13d
.lrow:
        mov     rdi, rbx
        mov     esi, r13d
        mov     rdx, r13
        imul    rdx, r12
        shl     rdx, 2
        add     rdx, [rsp]
        call    tensor_row
        inc     r13d
        cmp     r13d, ebp
        jb      .lrow
        mov     qword [rbx+TN.ne1], 1
        pop     rax
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

rwkv_slot_vec:                          ; rdi = slot, esi = total floats -> rax = F32 floats
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     rcx, [rdi+TN.ne0]
        imul    rcx, [rdi+TN.ne1]
        imul    rcx, [rdi+TN.ne2]
        cmp     rcx, rsi
        jne     tn_check.size
        mov     esi, [rdi+TN.ne0]
        jmp     vec_data

; ---- operations --------------------------------------------------------------

; Token shift: sx[t] = prev[t] - cur[t], updates shift state to cur[d_cols-1].
; to = sx, from = cur, n = E, p = layer, j = byte offset of shift state in LY.state
b_rwkv_shift:
        SAVE    rbx, rbp, r12, r13
        mov     r12d, [r15+OP.n]        ; floats
        mov     rax, [r15+OP.p]
        mov     r13, [rax+LY.state]
        mov     eax, [r15+OP.j]
        add     r13, rax                ; saved prev vector
        mov     ebx, [d_cols]
        dec     ebx                     ; t = d_cols - 1 down to 0
.tok:
        AT      rbp, to                 ; sx[t]
        AT      rsi, from               ; cur[t]
        test    ebx, ebx
        jz      .first
        push    rsi
        push    rbp
        dec     ebx
        AT      rdi, from               ; cur[t-1]
        inc     ebx
        pop     rbp
        pop     rsi
        jmp     .sub
.first:
        mov     rdi, r13                ; saved state
.sub:
        xor     ecx, ecx
.elem:
        movups  xmm0, [rdi+rcx*4]
        subps   xmm0, [rsi+rcx*4]
        movups  [rbp+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, r12d
        jb      .elem
        dec     ebx
        jns     .tok
        ; save cur[d_cols - 1]
        mov     ebx, [d_cols]
        dec     ebx
        AT      rsi, from
        mov     rdi, r13
        mov     ecx, r12d
        rep     movsd
        RESTORE rbx, rbp, r12, r13
        ret

; to[s*n + c] = from[c] + (base[s*n + c] + p[s*n + c]) * i[c]
; q = 0: no base (to = from + p * i), q = 1: to = from + (to + p) * i
c_rwkv_lerp:
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     r9, rax                 ; sx
        mov     r8, [r15+OP.p]          ; lerp weights
        mov     ebp, [r15+OP.m]         ; slices
        mov     ecx, [r15+OP.n]         ; E
.slice:
        xor     eax, eax
.elem:
        movups  xmm0, [r8+rax*4]
        cmp     qword [r15+OP.q], 0
        je      .plain
        addps   xmm0, [r12+rax*4]
.plain:
        mulps   xmm0, [r9+rax*4]
        addps   xmm0, [r13+rax*4]
        movups  [r12+rax*4], xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .elem
        lea     r12, [r12+rcx*4]
        lea     r8, [r8+rcx*4]
        dec     ebp
        jnz     .slice
        ret

; v = v + (v_first - v) * gate: to = v, from = v_first, i = gate, n = E
c_rwkv7_vres:
        AT      rdi, to
        AT      rsi, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     rdx, rax                ; gate
        mov     ecx, [r15+OP.n]
        xor     eax, eax
.elem:
        movups  xmm0, [rdi+rax*4]       ; v
        movups  xmm1, [rsi+rax*4]       ; v_first
        subps   xmm1, xmm0
        mulps   xmm1, [rdx+rax*4]
        addps   xmm0, xmm1
        movups  [rdi+rax*4], xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .elem
        ret

; RWKV7 prep before WKV7:
;   kk = l2_norm_per_head(k * k_k, 1e-12)
;   a_arg (to) = -kk,  b_arg (to + E) = kk * a
;   k = k + (a * (k * k_a) - (k * k_a))
; i = k, j = a, to = a_arg, p = k_k, q = k_a, n = H, m = n_heads
c_rwkv7_prep:
        mov     ebp, [r15+OP.m]
        mov     r12d, [r15+OP.n]
        mov     r13d, ebp
        imul    r13d, r12d              ; E
        AT      r8, to                  ; a_arg = -kk
        lea     r9, [r8+r13*4]          ; b_arg = kk * a
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     rdi, rax                ; k
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     rsi, rax                ; a
        mov     rcx, [r15+OP.p]         ; k_k
        mov     rdx, [r15+OP.q]         ; k_a
.head:
        ; kk = k * k_k, and sumsq
        xorps   xmm3, xmm3
        xor     eax, eax
.kk:
        movups  xmm0, [rdi+rax*4]
        mulps   xmm0, [rcx+rax*4]
        movups  [r8+rax*4], xmm0
        mulps   xmm0, xmm0
        addps   xmm3, xmm0
        add     eax, 4
        cmp     eax, r12d
        jb      .kk
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0x4E
        addps   xmm3, xmm4
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0xB1
        addss   xmm3, xmm4
        sqrtss  xmm3, xmm3
        maxss   xmm3, [f_rwkv_l2_eps]
        movss   xmm4, [f_one]
        divss   xmm4, xmm3
        shufps  xmm4, xmm4, 0           ; inv norm
        movss   xmm5, [f_minus_1]
        shufps  xmm5, xmm5, 0
        xor     eax, eax
.norm:
        movups  xmm0, [r8+rax*4]
        mulps   xmm0, xmm4              ; kk
        movups  xmm1, [rsi+rax*4]       ; a
        movaps  xmm2, xmm0
        mulps   xmm2, xmm1
        movups  [r9+rax*4], xmm2        ; b_arg = kk * a
        mulps   xmm0, xmm5
        movups  [r8+rax*4], xmm0        ; a_arg = -kk
        ; k = k + (a * ka - ka), where ka = k * k_a
        movups  xmm0, [rdi+rax*4]       ; k
        movups  xmm2, [rdx+rax*4]       ; k_a
        mulps   xmm2, xmm0              ; ka
        mulps   xmm1, xmm2              ; a * ka
        subps   xmm1, xmm2              ; a * ka - ka
        addps   xmm0, xmm1
        movups  [rdi+rax*4], xmm0
        add     eax, 4
        cmp     eax, r12d
        jb      .norm
        lea     rdi, [rdi+r12*4]
        lea     rsi, [rsi+r12*4]
        lea     rcx, [rcx+r12*4]
        lea     rdx, [rdx+r12*4]
        lea     r8, [r8+r12*4]
        lea     r9, [r9+r12*4]
        dec     ebp
        jnz     .head
        ret

; RWKV7 bonus: for each head, out += v * sum(k * r * r_k)
; to = out, from = v, i = r, j = k, p = r_k, n = H, m = n_heads
c_rwkv7_rk:
        AT      rdi, to                 ; out
        AT      rsi, from               ; v
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     r8, rax                 ; r
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     r9, rax                 ; k
        mov     rdx, [r15+OP.p]         ; r_k
        mov     ebp, [r15+OP.m]
        mov     ecx, [r15+OP.n]
.head:
        xorps   xmm3, xmm3
        xor     eax, eax
.dot:
        movups  xmm0, [r9+rax*4]
        mulps   xmm0, [r8+rax*4]
        mulps   xmm0, [rdx+rax*4]
        addps   xmm3, xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .dot
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0x4E
        addps   xmm3, xmm4
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0xB1
        addss   xmm3, xmm4
        shufps  xmm3, xmm3, 0
        xor     eax, eax
.add:
        movups  xmm0, [rsi+rax*4]
        mulps   xmm0, xmm3
        addps   xmm0, [rdi+rax*4]
        movups  [rdi+rax*4], xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .add
        lea     rdi, [rdi+rcx*4]
        lea     rsi, [rsi+rcx*4]
        lea     r8, [r8+rcx*4]
        lea     r9, [r9+rcx*4]
        lea     rdx, [rdx+rcx*4]
        dec     ebp
        jnz     .head
        ret

; Repeat KV heads in place (from tail to head): to = k or v, n = H, m = n_heads, i = kv_heads
c_rwkv_gqa:
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        mov     eax, [r15+OP.m]
        xor     edx, edx
        div     dword [r15+OP.i]
        mov     r8d, eax                ; group size = n_heads / kv_heads
        mov     ebp, [r15+OP.m]
.head:
        dec     ebp
        mov     eax, ebp
        xor     edx, edx
        div     r8d                     ; src head = ebp / group
        imul    eax, ecx
        lea     rsi, [rdi+rax*4]
        mov     eax, ebp
        imul    eax, ecx
        lea     r9, [rdi+rax*4]
        push    rdi
        push    rcx
        mov     rdi, r9
        rep     movsd
        pop     rcx
        pop     rdi
        test    ebp, ebp
        jnz     .head
        ret

; k = k * (1 - w) for RWKV6-Qwen2 (GLA): to = k, from = w, n = E
c_rwkv6_kmul:
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        movss   xmm2, [f_one]
        shufps  xmm2, xmm2, 0
        xor     eax, eax
.elem:
        movaps  xmm0, xmm2
        subps   xmm0, [rsi+rax*4]
        mulps   xmm0, [rdi+rax*4]
        movups  [rdi+rax*4], xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .elem
        ret

; ---- WKV7 / WKV6 / GLA ------------------------------------------------------

; to = out (E), from = r,w,k,v (each E in B_Q), i = a_arg,b_arg (each E in B_C),
; n = H, m = n_heads, p = layer
b_wkv7:
        mov     [run_from], r15
        lea     rdi, [job_wkv7]
        mov     esi, [r15+OP.m]
        jmp     pool_run

job_wkv7:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 64
        mov     r15, [run_from]
        mov     r13d, [r15+OP.n]        ; H
        mov     r14d, r13d
        imul    r14d, [r15+OP.m]        ; E
        shl     r14d, 2                 ; E bytes
.next:
        CHUNK   ebp, .done
        xor     ebx, ebx                ; token
.tok:
        AT      rcx, from
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+0], rcx            ; r
        lea     rdx, [rcx+r14]
        mov     [rsp+8], rdx            ; w
        lea     rdx, [rdx+r14]
        mov     [rsp+16], rdx           ; k
        lea     rdx, [rdx+r14]
        mov     [rsp+24], rdx           ; v
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     edx, ebp
        imul    edx, r13d
        lea     rax, [rax+rdx*4]
        mov     [rsp+32], rax           ; a_arg
        lea     rdx, [rax+r14]
        mov     [rsp+40], rdx           ; b_arg
        AT      rcx, to
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+48], rcx           ; out
        ; head state matrix S[H][H]
        mov     r12d, ebp
        imul    r12d, r13d
        imul    r12, r13
        shl     r12, 2
        mov     rax, [r15+OP.p]
        add     r12, [rax+LY.state]
        xor     edi, edi                ; row i
.row:
        mov     rsi, [rsp+32]           ; a_arg
        xorps   xmm3, xmm3
        xor     eax, eax
.sa:
        movups  xmm0, [rsi+rax*4]
        mulps   xmm0, [r12+rax*4]
        addps   xmm3, xmm0
        add     eax, 4
        cmp     eax, r13d
        jb      .sa
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0x4E
        addps   xmm3, xmm4
        movaps  xmm4, xmm3
        shufps  xmm4, xmm3, 0xB1
        addss   xmm3, xmm4
        shufps  xmm3, xmm3, 0           ; sa
        mov     rax, [rsp+24]
        movss   xmm5, [rax+rdi*4]
        shufps  xmm5, xmm5, 0           ; v[i]
        mov     rsi, [rsp+0]            ; r
        mov     rdx, [rsp+8]            ; w
        mov     r8, [rsp+16]            ; k
        mov     r9, [rsp+40]            ; b_arg
        xorps   xmm6, xmm6              ; result
        xor     eax, eax
.col:
        movups  xmm0, [r12+rax*4]       ; S[i,j]
        mulps   xmm0, [rdx+rax*4]       ; * w[j]
        movups  xmm1, [r8+rax*4]        ; k[j]
        mulps   xmm1, xmm5              ; v[i] * k[j]
        addps   xmm0, xmm1
        movups  xmm2, [r9+rax*4]        ; b[j]
        mulps   xmm2, xmm3              ; sa * b[j]
        addps   xmm0, xmm2
        movups  [r12+rax*4], xmm0
        mulps   xmm0, [rsi+rax*4]       ; * r[j]
        addps   xmm6, xmm0
        add     eax, 4
        cmp     eax, r13d
        jb      .col
        movaps  xmm4, xmm6
        shufps  xmm4, xmm6, 0x4E
        addps   xmm6, xmm4
        movaps  xmm4, xmm6
        shufps  xmm4, xmm6, 0xB1
        addss   xmm6, xmm4
        mov     rax, [rsp+48]
        movss   [rax+rdi*4], xmm6
        lea     r12, [r12+r13*4]
        inc     edi
        cmp     edi, r13d
        jb      .row
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .tok
        jmp     .next
.done:
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; WKV6 / GLA: to = out (E), from = r,k,v,w (each E in B_Q),
; n = H, m = n_heads, p = layer, q = time_first (0 = GLA), f = scale (for GLA)
b_wkv6:
        mov     [run_from], r15
        lea     rdi, [job_wkv6]
        mov     esi, [r15+OP.m]
        jmp     pool_run

job_wkv6:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 56
        mov     r15, [run_from]
        mov     r13d, [r15+OP.n]        ; H
        mov     r14d, r13d
        imul    r14d, [r15+OP.m]
        shl     r14d, 2                 ; E bytes
.next:
        CHUNK   ebp, .done
        xor     ebx, ebx
.tok:
        AT      rcx, from
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+0], rcx            ; r (or q)
        lea     rdx, [rcx+r14]
        mov     [rsp+8], rdx            ; k
        lea     rdx, [rdx+r14]
        mov     [rsp+16], rdx           ; v
        lea     rdx, [rdx+r14]
        mov     [rsp+24], rdx           ; w (or g)
        AT      rcx, to
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+32], rcx           ; out
        ; zero out[0..H-1]
        mov     rdi, rcx
        mov     ecx, r13d
        xor     eax, eax
        rep     stosd
        mov     rax, [r15+OP.q]
        test    rax, rax
        jz      .no_first
        mov     ecx, ebp
        imul    ecx, r13d
        lea     rax, [rax+rcx*4]
.no_first:
        mov     [rsp+40], rax           ; time_first or 0
        mov     r12d, ebp
        imul    r12d, r13d
        imul    r12, r13
        shl     r12, 2
        mov     rax, [r15+OP.p]
        add     r12, [rax+LY.state]
        xor     edi, edi                ; row i
.row:
        mov     rax, [rsp+8]
        movss   xmm3, [rax+rdi*4]
        shufps  xmm3, xmm3, 0           ; k[i]
        mov     rax, [rsp+0]
        movss   xmm4, [rax+rdi*4]
        cmp     qword [rsp+40], 0
        jne     .r_raw
        mulss   xmm4, [r15+OP.f]        ; GLA: q[i] * scale
.r_raw:
        shufps  xmm4, xmm4, 0           ; r[i]
        mov     rax, [rsp+24]
        movss   xmm5, [rax+rdi*4]
        shufps  xmm5, xmm5, 0           ; w[i]
        mov     rax, [rsp+40]
        test    rax, rax
        jz      .gla_row
        movss   xmm6, [rax+rdi*4]
        shufps  xmm6, xmm6, 0           ; time_first[i]
        mov     rsi, [rsp+16]           ; v
        mov     rdx, [rsp+32]           ; out
        xor     eax, eax
.col6:
        movups  xmm0, [rsi+rax*4]
        mulps   xmm0, xmm3              ; kv = v[j] * k[i]
        movups  xmm1, [r12+rax*4]       ; prev state
        movaps  xmm2, xmm0
        mulps   xmm2, xmm6              ; kv * time_first[i]
        addps   xmm2, xmm1              ; temp = kv * tf + prev
        mulps   xmm2, xmm4              ; temp * r[i]
        addps   xmm2, [rdx+rax*4]
        movups  [rdx+rax*4], xmm2
        mulps   xmm1, xmm5              ; prev * w[i]
        addps   xmm1, xmm0              ; + kv
        movups  [r12+rax*4], xmm1
        add     eax, 4
        cmp     eax, r13d
        jb      .col6
        jmp     .row_done
.gla_row:
        mov     rsi, [rsp+16]           ; v
        mov     rdx, [rsp+32]           ; out
        xor     eax, eax
.col_gla:
        movups  xmm0, [rsi+rax*4]
        mulps   xmm0, xmm3              ; kv = v[j] * k[i]
        movups  xmm1, [r12+rax*4]       ; prev state
        mulps   xmm1, xmm5              ; prev * g[i]
        addps   xmm1, xmm0              ; temp = prev * g + kv
        movups  [r12+rax*4], xmm1
        mulps   xmm1, xmm4              ; temp * q[i] * scale
        addps   xmm1, [rdx+rax*4]
        movups  [rdx+rax*4], xmm1
        add     eax, 4
        cmp     eax, r13d
        jb      .col_gla
.row_done:
        lea     r12, [r12+r13*4]
        inc     edi
        cmp     edi, r13d
        jb      .row
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .tok
        jmp     .next
.done:
        add     rsp, 56
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- building a layer --------------------------------------------------------

rwkv_shift_op:                          ; esi = result (sx), edx = input (cur), ecx = shift slot (0 or 1)
        push    rcx
        push    rsi
        push    rdx
        lea     rdi, [b_rwkv_shift]
        call    wait_op
        pop     rdx
        pop     rsi
        pop     rcx
        mov     [rax+OP.to], esi
        mov     [rax+OP.from], edx
        mov     edx, [hp_embd]
        mov     [rax+OP.n], edx
        mov     [rax+OP.p], r15
        imul    ecx, edx
        shl     ecx, 2
        add     ecx, [rwkv_state_sz]
        mov     [rax+OP.j], ecx
        push    rax
        mov     esi, [rax+OP.to]
        mov     ecx, [hp_embd]
        call    buf_use
        call    plan_keeps
        pop     rax
        ret

rwkv_group_norm:                        ; group norm per head on B_A, eps = 64e-5f, then * ln + ln_b
        xor     edi, edi
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, [rwkv_head]
        mov     r8d, [rwkv_heads]
        mov     r9d, ecx
        call    e_norm
        mov     dword [rax+OP.i], 1     ; LayerNorm
        mov     ecx, [f_rwkv_gn_eps]
        mov     [rax+OP.f], ecx
        lea     rdi, [c_mulp]
        mov     esi, REF(B_A, 0)
        mov     rdx, [r15+S_TM_LN+SL.w]
        mov     ecx, [hp_embd]
        call    e_vector
        mov     rdx, [r15+S_TM_LN+SL.b]
        test    rdx, rdx
        jz      .ret
        lea     rdi, [c_addp]
        mov     esi, REF(B_A, 0)
        mov     ecx, [hp_embd]
        jmp     e_vector
.ret:
        ret

rwkv_layer:
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        cmp     dword [rwkv_v7], 0
        je      rwkv6_time_mix
        jmp     rwkv7_time_mix
rwkv_after_time:
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        cmp     dword [rwkv_hybrid], 0
        jne     rwkv_hybrid_ffn
        NORM    S_ATTN_NORM_2, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, 1                  ; ffn_shift
        call    rwkv_shift_op
        ; xk = cur + sx * lerp_k
        lea     rdi, [r15+S_CM_LERP_K]
        mov     esi, [hp_embd]
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 0
        ; if v6: also xr = cur + sx * lerp_r
        cmp     dword [rwkv_v7], 0
        jne     .no_xr
        lea     rdi, [r15+S_CM_LERP_R]
        mov     esi, [hp_embd]
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, [hp_embd]
        add     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 0
.no_xr:
        mov     edi, (1 << B_X) | (1 << B_W) | (1 << B_P)
        call    layer_crop
        ; k = relu(W_k @ xk)^2
        mov     rax, [r15+S_CM_KEY+SL.w]
        test    rax, rax
        jnz     .has_key
        lea     rdi, [r15+S_CM_KEY]
        jmp     slot_missing
.has_key:
        mov     r12d, [rax+TN.ne1]
        mov     esi, REF(B_W, 0)
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_CM_KEY, REF(B_G, 0), r12d
        call    g_run
        mov     edi, ACT_RELU2
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        call    e_act
        ; out = W_v @ k
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_CM_VALUE, REF(B_T, 0), [hp_embd]
        call    g_run
        cmp     dword [rwkv_v7], 0
        jne     .add_cm
        ; v6: out *= sigmoid(W_r @ xr)
        mov     esi, [hp_embd]
        add     esi, REF(B_W, 0)
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_CM_RECEPT, REF(B_E, 0), [hp_embd]
        call    g_run
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_E, 0)
        mov     ecx, [hp_embd]
        call    e_act
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, [hp_embd]
        call    e_mul
.add_cm:
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        cmp     dword [rwkv_v7], 0
        jne     .ret
        mov     ecx, [rwkv_rescale]
        test    ecx, ecx
        jz      .ret
        lea     eax, [r14+1]
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     .ret
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [f_rwkv_half]
        jmp     e_scale
.ret:
        ret

rwkv_hybrid_ffn:
        mov     edi, (1 << B_X) | (1 << B_P)
        call    layer_crop
        jmp     layer_ffn

; ---- RWKV7 time mix ----------------------------------------------------------

rwkv7_time_mix:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, [hp_embd]
        xor     ebp, ebp                ; has_gating
        HAS     S_TM_G1, .no_gate
        HAS     S_TM_G2, .no_gate
        mov     ebp, 1
.no_gate:
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_T, 0)
        xor     ecx, ecx                ; att_shift
        call    rwkv_shift_op
        ; lerp_fused -> B_W[0 .. (5+has_gate)*E)
        lea     r12d, [rbp+5]
        lea     rdi, [r15+S_TM_LERP_F]
        mov     esi, r12d
        mov     edx, ebx
        call    rwkv_lerp_data
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, ebx
        mov     r8d, r12d
        mov     r9d, ebx
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 0
        ; r = W_r @ xr (B_W + 0 -> B_Q + 0)
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_RECEPT, REF(B_Q, 0), ebx
        call    g_run
        ; w = exp(-0.606531 * sigmoid(W_w2 @ tanh(W_w1 @ xw) + w0)) -> B_Q + E
        lea     esi, [rbx+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_W1, REF(B_S, 0), [rwkv_lora_w]
        call    g_run
        lea     rdi, [c_softcap]
        mov     esi, REF(B_S, 0)
        xor     edx, edx
        mov     ecx, [rwkv_lora_w]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        mov     esi, REF(B_S, 0)
        mov     edx, [rwkv_lora_w]
        call    g_begin
        lea     esi, [rbx+REF(B_Q, 0)]
        GSLOT   S_TM_W2, esi, ebx
        call    g_run
        lea     rdi, [r15+S_TM_W0]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_addp]
        lea     esi, [rbx+REF(B_Q, 0)]
        xor     edx, edx
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_SIGMOID
        lea     esi, [rbx+REF(B_Q, 0)]
        mov     ecx, ebx
        call    e_act
        lea     esi, [rbx+REF(B_Q, 0)]
        mov     ecx, ebx
        movss   xmm0, [f_rwkv_wmul]
        call    e_scale
        mov     edi, ACT_EXP
        lea     esi, [rbx+REF(B_Q, 0)]
        mov     ecx, ebx
        call    e_act
        ; k = W_k @ xk (B_W + 2E -> B_Q + 2E)
        lea     esi, [rbx*2+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        lea     esi, [rbx*2+REF(B_Q, 0)]
        GSLOT   S_TM_KEY, esi, ebx
        call    g_run
        ; v = W_v @ xv (B_W + 3E -> B_Q + 3E)
        imul    esi, ebx, 3
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        GSLOT   S_TM_VALUE, esi, ebx
        call    g_run
        test    r14d, r14d
        jnz     .v_res
        ; layer 0: save v_first in B_P, v0/v1/v2 unused
        UNUSED  S_TM_V0, S_TM_V1, S_TM_V2
        mov     esi, REF(B_P, 0)
        imul    edx, ebx, 3
        add     edx, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_copy
        jmp     .v_done
.v_res:
        imul    esi, ebx, 3
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_V1, REF(B_S, 0), [rwkv_lora_v]
        call    g_run
        mov     esi, REF(B_S, 0)
        mov     edx, [rwkv_lora_v]
        call    g_begin
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        GSLOT   S_TM_V2, esi, ebx
        call    g_run
        lea     rdi, [r15+S_TM_V0]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_addp]
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_SIGMOID
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        lea     rdi, [c_rwkv7_vres]
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        mov     edx, REF(B_P, 0)
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        imul    ecx, ebx, 4
        add     ecx, REF(B_Q, 0)
        mov     [rax+OP.i], ecx
.v_done:
        ; a = sigmoid(W_a2 @ (W_a1 @ xa) + a0) -> B_Q + 4E
        imul    esi, ebx, 4
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_A1, REF(B_S, 0), [rwkv_lora_a]
        call    g_run
        mov     esi, REF(B_S, 0)
        mov     edx, [rwkv_lora_a]
        call    g_begin
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        GSLOT   S_TM_A2, esi, ebx
        call    g_run
        lea     rdi, [r15+S_TM_A0]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_addp]
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_SIGMOID
        imul    esi, ebx, 4
        add     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        ; optional gate: g = W_g2 @ sigmoid(W_g1 @ xg) -> B_E
        test    ebp, ebp
        jz      .gate_done
        mov     rax, [r15+S_TM_G1+SL.w]
        mov     r13d, [rax+TN.ne1]
        imul    esi, ebx, 5
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_G1, REF(B_S, 0), r13d
        call    g_run
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_S, 0)
        mov     ecx, r13d
        call    e_act
        mov     esi, REF(B_S, 0)
        mov     edx, r13d
        call    g_begin
        GSLOT   S_TM_G2, REF(B_E, 0), ebx
        call    g_run
.gate_done:
        ; prep kk -> B_C[0..E), b_arg -> B_C[E..2E), and update k
        lea     rdi, [r15+S_TM_K_K]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [r15+S_TM_K_A]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv7_prep]
        mov     esi, REF(B_C, 0)
        xor     edx, edx
        mov     ecx, [rwkv_head]
        mov     r8d, [rwkv_heads]
        mov     r9d, ecx
        call    col_op
        pop     qword [rax+OP.q]
        pop     qword [rax+OP.p]
        lea     ecx, [rbx*2+REF(B_Q, 0)]
        mov     [rax+OP.i], ecx
        imul    ecx, ebx, 4
        add     ecx, REF(B_Q, 0)
        mov     [rax+OP.j], ecx
        mov     esi, REF(B_C, 0)
        lea     ecx, [rbx*2]
        call    buf_use
        ; WKV7 kernel -> B_A
        lea     rdi, [b_wkv7]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     ecx, [rwkv_head]
        mov     [rax+OP.n], ecx
        mov     ecx, [rwkv_heads]
        mov     [rax+OP.m], ecx
        mov     [rax+OP.p], r15
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        call    buf_use
        call    plan_keeps
        ; group norm (optional in arwkv7)
        HAS     S_TM_LN, .no_ln
        call    rwkv_group_norm
.no_ln:
        ; bonus: out += v * sum(k * r * r_k)
        lea     rdi, [r15+S_TM_R_K]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv7_rk]
        mov     esi, REF(B_A, 0)
        imul    edx, ebx, 3
        add     edx, REF(B_Q, 0)
        mov     ecx, [rwkv_head]
        mov     r8d, [rwkv_heads]
        mov     r9d, ecx
        call    col_op
        pop     qword [rax+OP.p]
        mov     dword [rax+OP.i], REF(B_Q, 0)
        lea     ecx, [rbx*2+REF(B_Q, 0)]
        mov     [rax+OP.j], ecx
        test    ebp, ebp
        jz      .no_gmul
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, ebx
        call    e_mul
.no_gmul:
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_OUT, REF(B_T, 0), ebx
        call    g_run
        RESTORE rbx, rbp, r12, r13
        jmp     rwkv_after_time

; ---- RWKV6 / RWKV6-Qwen2 time mix --------------------------------------------

rwkv6_time_mix:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, [hp_embd]
        xor     ebp, ebp                ; is_qrwkv
        HAS     S_TM_FIRST, .qrwkv
        jmp     .have_mode
.qrwkv:
        mov     ebp, 1
.have_mode:
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_T, 0)
        xor     ecx, ecx                ; att_shift
        call    rwkv_shift_op
        ; xxx = cur + sx * lerp_x -> B_W[0..E)
        lea     rdi, [r15+S_TM_LERP_X]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 0
        ; tmp = tanh(W1 @ xxx) -> B_S[0..5*extra)
        mov     r12d, [rwkv_lora_w]
        imul    r13d, r12d, 5
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_W1, REF(B_S, 0), r13d
        call    g_run
        lea     rdi, [c_softcap]
        mov     esi, REF(B_S, 0)
        xor     edx, edx
        mov     ecx, r13d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        ; 5 slices through time_mix_w2 -> B_W[0..5E)
        xor     r13d, r13d
.w2:
        lea     rdi, [r15+S_TM_W2]
        mov     esi, r13d
        mov     edx, 1
        call    slot_part
        push    rax
        mov     esi, r13d
        imul    esi, r12d
        add     esi, REF(B_S, 0)
        mov     edx, r12d
        call    g_begin
        pop     rdi
        mov     esi, r13d
        imul    esi, ebx
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_slot
        call    g_run
        inc     r13d
        cmp     r13d, 5
        jb      .w2
        ; x_s = cur + (delta_s + lerp_s) * sx
        HAS     S_TM_LERP_F, .separate_lerp
        UNUSED  S_TM_LERP_W, S_TM_LERP_K, S_TM_LERP_V, S_TM_LERP_R, S_TM_LERP_G
        lea     rdi, [r15+S_TM_LERP_F]
        mov     esi, 5
        mov     edx, ebx
        call    rwkv_lerp_data
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, ebx
        mov     r8d, 5
        mov     r9d, ebx
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 1
        jmp     .lerped
.separate_lerp:
        mov     r13d, 0
.sep:
        lea     rdi, [r15+S_TM_LERP_W]
        mov     eax, r13d
        imul    eax, SL_size
        add     rdi, rax
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_rwkv_lerp]
        mov     esi, r13d
        imul    esi, ebx
        add     esi, REF(B_W, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     dword [rax+OP.i], REF(B_C, 0)
        mov     qword [rax+OP.q], 1
        inc     r13d
        cmp     r13d, 5
        jb      .sep
.lerped:
        ; kv size (may be GQA in rwkv6qwen2)
        mov     r12d, [rwkv_heads]
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        mov     edx, r12d
        call    hp_layer
        test    eax, eax
        cmovz   eax, r12d
        mov     r13d, eax               ; kv_heads
        mov     eax, r12d
        xor     edx, edx
        div     r13d
        test    edx, edx
        jnz     rwkv_setup.bad
        ; r = W_r @ xr (B_W+3E -> B_Q+0)
        imul    esi, ebx, 3
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_RECEPT, REF(B_Q, 0), ebx
        call    g_run
        ; k = W_k @ xk (B_W+E -> B_Q+E)
        mov     eax, r13d
        imul    eax, [rwkv_head]
        push    rax
        lea     esi, [rbx+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        lea     esi, [rbx+REF(B_Q, 0)]
        pop     rdx
        push    rdx
        GSLOT   S_TM_KEY, esi, edx
        call    g_run
        ; v = W_v @ xv (B_W+2E -> B_Q+2E)
        lea     esi, [rbx*2+REF(B_W, 0)]
        mov     edx, ebx
        call    g_begin
        lea     esi, [rbx*2+REF(B_Q, 0)]
        pop     rdx
        GSLOT   S_TM_VALUE, esi, edx
        call    g_run
        ; repeat KV heads if GQA
        cmp     r13d, r12d
        je      .no_gqa
        lea     rdi, [c_rwkv_gqa]
        lea     esi, [rbx+REF(B_Q, 0)]
        xor     edx, edx
        mov     ecx, [rwkv_head]
        mov     r8d, r12d
        mov     r9d, ecx
        call    col_op
        mov     [rax+OP.i], r13d
        lea     rdi, [c_rwkv_gqa]
        lea     esi, [rbx*2+REF(B_Q, 0)]
        xor     edx, edx
        mov     ecx, [rwkv_head]
        mov     r8d, r12d
        mov     r9d, ecx
        call    col_op
        mov     [rax+OP.i], r13d
        lea     esi, [rbx*2+REF(B_Q, 0)]
        mov     ecx, ebx
        call    buf_use
.no_gqa:
        ; g = (sigmoid or silu)(W_g @ xg) -> B_E
        imul    esi, ebx, 4
        add     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_GATE, REF(B_E, 0), ebx
        call    g_run
        mov     edi, ACT_SILU
        mov     eax, ACT_SIGMOID
        test    ebp, ebp
        cmovnz  edi, eax
        mov     esi, REF(B_E, 0)
        mov     ecx, ebx
        call    e_act
        ; w = exp(-exp(W_d2 @ tanh(W_d1 @ xw) + decay)) -> B_Q + 3E
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_DECAY_W1, REF(B_S, 0), [rwkv_lora_a]
        call    g_run
        lea     rdi, [c_softcap]
        mov     esi, REF(B_S, 0)
        xor     edx, edx
        mov     ecx, [rwkv_lora_a]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        mov     esi, REF(B_S, 0)
        mov     edx, [rwkv_lora_a]
        call    g_begin
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        GSLOT   S_TM_DECAY_W2, esi, ebx
        call    g_run
        lea     rdi, [r15+S_TM_DECAY]
        mov     esi, ebx
        call    rwkv_slot_vec
        push    rax
        lea     rdi, [c_addp]
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.p], rcx
        mov     edi, ACT_EXP
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        mov     ecx, ebx
        movss   xmm0, [f_minus_1]
        call    e_scale
        mov     edi, ACT_EXP
        imul    esi, ebx, 3
        add     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        ; GLA: k = k * (1 - w)
        test    ebp, ebp
        jz      .wkv6_op
        lea     rdi, [c_rwkv6_kmul]
        lea     esi, [rbx+REF(B_Q, 0)]
        imul    edx, ebx, 3
        add     edx, REF(B_Q, 0)
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        xor     r13d, r13d              ; time_first = 0 (GLA)
        jmp     .run_wkv6
.wkv6_op:
        lea     rdi, [r15+S_TM_FIRST]
        mov     esi, ebx
        call    rwkv_slot_vec
        mov     r13, rax
.run_wkv6:
        lea     rdi, [b_wkv6]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     [rax+OP.q], r13
        mov     ecx, [rwkv_head]
        mov     [rax+OP.n], ecx
        mov     ecx, [rwkv_heads]
        mov     [rax+OP.m], ecx
        mov     [rax+OP.p], r15
        cvtsi2ss xmm1, dword [rwkv_head]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        call    buf_use
        call    plan_keeps
        test    ebp, ebp
        jnz     .no_ln6
        call    rwkv_group_norm
.no_ln6:
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, ebx
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_TM_OUT, REF(B_T, 0), ebx
        call    g_run
        RESTORE rbx, rbp, r12, r13
        jmp     rwkv_after_time
