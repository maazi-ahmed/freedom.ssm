; ======================================================================
; mla.asm - attention through small vectors: keys and values of all heads are
;           made from one short vector per token (DeepSeek, Mistral 4, MiniCPM 3)
;
; With one matrix per head for the keys and one for the values, only the short
; vector is kept: the queries are multiplied with the first, the results of
; attention with the second.  Older files have both matrices in one tensor;
; then every head has keys and values as in other models.
; ======================================================================

section .mbss
        alignb  4
rc_kv_rank      resd 1                  ; floats of the short vector
rc_latent_eps   resd 1                  ; for the norms of both short vectors, 0 = like all others
rc_deepseek     resd 1

section CODE

; Every head has its own matrix.  a = the results, b = the vectors: n floats of each of
; m heads, every i floats;  a head of a every step floats, p = TN (n, rows, heads)
b_heads_mul:
        SAVE    r12, r13
        mov     [run_from], r15
        mov     r12, [r15+OP.p]
        lea     rdi, [job_heads_in]
        mov     esi, [d_cols]
        imul    esi, [r15+OP.m]
        call    pool_run
        mov     eax, REF(B_MD, 0)
        call    b_moe.begin
        xor     r13d, r13d              ; head
.head:
        mov     eax, [d_cols]
        mov     [jb_cols], eax
        imul    eax, r13d
        mov     [jb_first], eax
        mov     rax, [r12+TN.rowb]
        imul    rax, [r12+TN.ne1]
        imul    rax, r13
        mov     [jb_skip], rax
        mov     eax, [r15+OP.to]
        call    buf_ref
        mov     ecx, [r15+OP.step]
        imul    ecx, r13d
        lea     rsi, [rax+rcx*4]
        mov     rdi, r12
        call    mm_add
        inc     r13d
        cmp     r13d, [r15+OP.m]
        jb      .head
        call    mm_run
        call    lora_heads
        RESTORE r12, r13
        ret

job_heads_in:                           ; one chunk per head and column: its vector, and that in 8 bits
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
        mov     r13d, [r15+OP.j]
.next:
        CHUNK   ebx, .done
        mov     eax, ebx
        xor     edx, edx
        div     dword [d_cols]
        mov     ebp, eax                ; head
        push    rbx
        mov     ebx, edx                ; column
        AT      rsi, from
        pop     rbx
        mov     eax, [r15+OP.i]
        imul    eax, ebp
        lea     rsi, [rsi+rax*4]
        mov     eax, REF(B_MD, 0)
        call    ref_at
        mov     r12, rax
        mov     rdi, rax
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     ecx, [r15+OP.n]
        call    moe_quant
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

c_parts:                                ; m times n floats, from every i floats at b to every step floats at a
        TIMES_BEGIN
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        mov     eax, [r15+OP.i]
        lea     r13, [r13+rax*4]
        dec     ebp
        jnz     .time
        ret

; ---- settings ---------------------------------------------------------------------

su_deepseek2:
        mov     dword [rc_deepseek], 1
        LSTR    rdi, esi, ".expert_gating_func"
        call    kv_arch
        test    rax, rax
        jnz     su_mla
        ; an old file; GLM 4.7 Flash is known by its size
        mov     eax, [hp_layers]
        sub     eax, 47
        cmp     eax, 1
        ja      su_mla
        mov     rax, [model_slots + G_EMBD + SL.w]
        test    rax, rax
        jz      su_mla
        cmp     dword [rax+TN.ne1], 154880
        jne     su_mla
        mov     dword [rc_gating], GATE_SIGMOID
su_mla:
        cmp     dword [rc_gating], 0
        jne     .gating
        mov     dword [rc_gating], GATE_SOFTMAX
.gating:
        KEY_INT ".attention.kv_lora_rank", rc_kv_rank
        KEY_FLT ".attention.latent_norm_rms_epsilon", rc_latent_eps, f_zero
        SETFN   rc_shape, shape_mla
        SETFN   rc_attn, attn_mla
        ; the sizes of the heads that keys and values stand for
        mov     ecx, [hp_hk]
        push    rcx
        KEY_INT ".attention.key_length_mla",    hp_hk, 0
        pop     rcx
        cmp     dword [hp_hk], 0
        jne     .keys
        mov     [hp_hk], ecx
.keys:
        mov     ecx, [hp_hv]
        push    rcx
        KEY_INT ".attention.value_length_mla",  hp_hv, 0
        pop     rcx
        cmp     dword [hp_hv], 0
        jne     .values
        mov     [hp_hv], ecx
.values:
        mov     eax, [hp_hk]
        mov     [hp_hk_swa], eax
        mov     eax, [hp_hv]
        mov     [hp_hv_swa], eax
        call    su_temperature
        ; YaRN: a factor for all scores, not only for what positions rotate
        SETF    rc_vscale, f_zero
        SETF    rc_kq_mul, f_one
        cmp     dword [rope_yarn], 0
        je      .ret
        KEY_FLT ".rope.scaling.yarn_log_multiplier", rope_logmul, f_zero
        movss   xmm0, [rope_logmul]
        divss   xmm0, [f_0p1]
        movss   [rope_logmul], xmm0
        call    yarn_mul.m
        cmp     dword [rope_logmul], 0
        je      .multiplier
        movss   xmm1, [rope_mul]
        divss   xmm1, xmm0
        cmp     dword [rc_deepseek], 0
        je      .divided
        movss   xmm1, [f_one]
.divided:
        movss   [rope_mul], xmm1
.multiplier:
        mulss   xmm0, [rope_mul]
        mulss   xmm0, xmm0
        movss   [rc_kq_mul], xmm0
.ret:
        ret

su_minicpm3:
        SETF    rc_embd_scale, f_12
        cvtsi2ss xmm1, dword [hp_layers]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_1p4]
        divss   xmm0, xmm1
        movss   [rc_residual], xmm0
        movss   xmm0, [f_256]
        cvtsi2ss xmm1, dword [hp_embd]
        divss   xmm0, xmm1
        movss   [rc_logit_scale], xmm0
        jmp     su_mla

su_temperature:                         ; queries grow slowly with the position
        KEY_FLT ".attention.temperature_scale",  rc_temp_scale, f_zero
        KEY_INT ".attention.temperature_length", rc_temp_len, 0
        cmp     dword [rc_temp_len], 0
        jne     .ret
        mov     dword [rc_temp_scale], 0
.ret:
        ret

shape_mla:
        call    shape_std
        movss   xmm0, [r15+LY.kq]
        mulss   xmm0, [rc_kq_mul]
        movss   [r15+LY.kq], xmm0
        mov     eax, [hp_rot]
        cmp     eax, [hp_hk]
        jae     .bad
        mov     ecx, [hp_hk]
        or      ecx, eax
        or      ecx, [hp_hv]
        or      ecx, [rc_kv_rank]
        test    ecx, 15
        jnz     .bad
        cmp     qword [r15+S_K_B+SL.w], 0
        je      .ret
        mov     edi, [r15+LY.heads]
        mov     esi, 1
        mov     ecx, [rc_kv_rank]
        lea     edx, [rax+rcx]
        jmp     layer_heads
.ret:
        ret
.bad:
        DIE     "the attention heads given in the model file are not supported"

attn_mla:                               ; esi = input, edx = result
        SAVE    rbx, rbp, r12, r13
        sub     rsp, 16
        mov     [at_in], esi
        mov     [at_out], edx
        call    attn_sizes
        mov     ebx, [hp_rot]
        mov     ebp, [hp_hk]
        mov     dword [rsp], REF(B_Q, 0)        ; where the queries go,
        mov     dword [rsp+4], REF(B_E, 0)      ;   and the short vector
        cmp     qword [r15+S_K_B+SL.w], 0
        je      .places
        mov     dword [rsp], REF(B_W, 0)
        mov     eax, [at_kp]
        mov     [rsp+4], eax
        mov     [at_vp], eax            ; its first part is the value
.places:
        mov     r12d, ebp
        imul    r12d, [r15+LY.heads]    ; floats of all queries
        mov     esi, [at_in]
        mov     edx, [hp_embd]
        call    g_begin
        mov     r13d, [rc_kv_rank]
        add     r13d, ebx
        cmp     dword [r15+LY.caches], 0        ; (a layer may use the vectors of another one)
        je      .no_vector
        GSLOT   S_KV_A, [rsp+4], r13d
.no_vector:
        call    attn_gate_in
        call    blocks_in
        HAS     S_Q_A, .direct
        mov     rax, [r15+S_Q_A+SL.w]
        mov     r13d, [rax+TN.ne1]
        GSLOT   S_Q_A, REF(B_C, 0), r13d
        call    g_run
        NORM    S_Q_A_NORM, REF(B_C, 0), REF(B_C, 0), r13d
        call    .latent
        mov     esi, REF(B_C, 0)
        mov     edx, r13d
        call    g_begin
        GSLOT   S_Q_B, [rsp], r12d
        cmp     dword [r15+LY.block], 0
        je      .queries
        cmp     dword [r15+LY.follows], 0
        jne     .queries
        mov     ecx, [idx_heads]
        imul    ecx, [idx_size]
        GSLOT   S_IDX_QB, [idx_at], ecx
        jmp     .queries
.direct:
        GSLOT   S_Q, [rsp], r12d
.queries:
        call    g_run
        mov     r13d, [rc_kv_rank]
        cmp     dword [r15+LY.caches], 0
        je      .no_norm
        NORM    S_KV_A_NORM, [rsp+4], [rsp+4], r13d
        call    .latent
        HAS     S_K_NORM, .no_norm
        mov     esi, [rsp+4]
        add     esi, r13d
        NORM    S_K_NORM, esi, esi, ebx
.no_norm:
        ; the last floats of queries and keys rotate
        cmp     qword [r15+LY.rope], 0
        je      .no_rope
        cmp     dword [r15+LY.caches], 0
        je      .key_turned
        lea     rdi, [c_rope]
        mov     esi, [rsp+4]
        add     esi, r13d
        xor     edx, edx
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
.key_turned:
        lea     rdi, [c_rope]
        mov     esi, [rsp]
        add     esi, ebp
        sub     esi, ebx
        xor     edx, edx
        mov     ecx, ebx
        mov     r8d, [r15+LY.heads]
        mov     r9d, ebp
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
.no_rope:
        sub     ebp, ebx                ; floats that do not rotate
        HAS     S_K_B, .old

        test    ebx, ebx
        jz      .no_part
        lea     rdi, [c_parts]
        lea     esi, [r13+REF(B_Q, 0)]
        lea     edx, [rbp+REF(B_W, 0)]
        mov     ecx, ebx
        mov     r8d, [r15+LY.heads]
        mov     r9d, [r15+LY.hk]
        call    col_op
        lea     ecx, [rbp+rbx]
        mov     [rax+OP.i], ecx
.no_part:
        lea     rdi, [r15+S_K_B]
        mov     esi, REF(B_Q, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, ebp
        lea     r8d, [rbp+rbx]
        mov     r9d, [r15+LY.hk]
        mov     r10d, r13d
        call    e_heads_mul
        HAS     S_ATTN_SSMAX, .as_they_are
        lea     rdi, [r15+S_ATTN_SSMAX]
        mov     esi, REF(B_Q, 0)
        mov     ecx, [rc_kv_rank]
        add     ecx, ebx
        mov     r8d, [r15+LY.heads]
        mov     r9d, [r15+LY.hk]
        call    e_ssmax
.as_they_are:
        call    attn_core
        lea     rdi, [r15+S_V_B]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_A, 0)
        mov     ecx, r13d
        mov     r8d, r13d
        mov     r9d, [hp_hv]
        mov     r10d, r9d
        call    e_heads_mul
        mov     r12d, [at_gate]         ; a gate for every head, or for every float
        test    r12d, r12d
        jz      .no_gate
        call    gate_act
        mov     ecx, [r15+LY.heads]
        cmp     r12d, ecx
        je      .head_gates
        imul    ecx, [hp_hv]
        cmp     r12d, ecx
        jne     not_supported
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_E, 0)
        call    e_mul
        jmp     .no_gate
.head_gates:
        lea     rdi, [c_heads_mul]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, [hp_hv]
        mov     r8d, [r15+LY.heads]
        xor     r9d, r9d
        call    col_op
.no_gate:
        mov     r12d, REF(B_W, 0)
        jmp     .out

.old:                                   ; keys and values for every head
        cmp     dword [at_gate], 0
        jne     not_supported
        mov     r12d, [hp_hv]
        add     r12d, ebp
        mov     esi, [rsp+4]
        mov     edx, r13d
        call    g_begin
        mov     ecx, r12d
        imul    ecx, [r15+LY.heads]
        GSLOT   S_KV_B, REF(B_W, 0), ecx
        call    g_run
        lea     rdi, [c_parts]
        mov     esi, [at_kp]
        mov     edx, REF(B_W, 0)
        mov     ecx, ebp
        mov     r9d, [r15+LY.hk]
        call    .part
        mov     [rax+OP.i], r12d
        lea     rdi, [c_parts]
        mov     esi, [at_kp]
        add     esi, ebp
        mov     edx, [rsp+4]
        add     edx, r13d
        mov     ecx, ebx
        mov     r9d, [r15+LY.hk]
        call    .part
        lea     rdi, [c_parts]
        mov     esi, [at_vp]
        lea     edx, [rbp+REF(B_W, 0)]
        mov     ecx, [hp_hv]
        mov     r9d, ecx
        call    .part
        mov     [rax+OP.i], r12d
        call    attn_core
        mov     r12d, REF(B_A, 0)
.out:
        mov     esi, r12d
        mov     edx, [hp_hv]
        imul    edx, [r15+LY.heads]
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13
        ret
.part:
        mov     r8d, [r15+LY.heads]
        jmp     col_op
.latent:                                ; rax = the norm of a short vector
        mov     ecx, [rc_latent_eps]
        test    ecx, ecx
        jz      .usual
        mov     [rax+OP.f], ecx
.usual:
        ret

; rdi = slot, esi = results, edx = vectors, ecx = n, r8d = floats from one vector to the next,
; r9d = from one result to the next, r10d = rows
e_heads_mul:
        mov     r11d, [r15+LY.heads]
e_some_mul:                             ; r11d = heads
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     r12d, r10d
        mov     r13d, r11d
        push    r8
        push    rcx
        push    rdx
        push    rsi
        push    r9
        lea     rdi, [b_heads_mul]
        call    wait_op
        mov     rbp, rax
        pop     rax
        mov     [rbp+OP.step], eax
        pop     rax
        mov     [rbp+OP.to], eax
        pop     rax
        mov     [rbp+OP.from], eax
        pop     rax
        mov     [rbp+OP.n], eax
        pop     rcx
        mov     [rbp+OP.i], ecx
        mov     [rbp+OP.m], r13d
        cmp     r13d, [moe_used]
        jbe     .places
        mov     [moe_used], r13d        ; every head needs a place for its vector
.places:
        cmp     r13d, [heads_mats]
        jbe     .most
        mov     [heads_mats], r13d
.most:
        cmp     eax, [wide_x]
        jbe     .wide
        mov     [wide_x], eax
.wide:
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .there
        mov     rdi, rbx
        jmp     slot_missing
.there:
        mov     [rbp+OP.p], rdi
        mov     esi, eax
        mov     edx, r12d
        call    tn_check
        call    lora_mark
        jz      .no_adapter
        call    lora_moe_mark           ; (see c_lora_experts)
.no_adapter:
        mov     rdi, [rbx+SL.w]
        cmp     [rdi+TN.ne2], r13
        jne     tn_check.size
        mov     ecx, [rdi+TN.class]
        bts     dword [rbp+OP.j], ecx
        mov     esi, [rbp+OP.to]        ; results of the last head
        mov     ecx, [rbp+OP.m]
        dec     ecx
        imul    ecx, [rbp+OP.step]
        add     ecx, r12d
        call    buf_use
        mov     esi, REF(B_MD, 0)
        mov     ecx, [rbp+OP.n]
        call    buf_use
        RESTORE rbx, rbp, r12, r13
        ret
