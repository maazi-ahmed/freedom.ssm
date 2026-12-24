; ======================================================================
; nemochonk.asm - NemoChonk: every token has three streams, that a layer
;                 reads and mixes with fixed numbers.  Most layers are
;                 delta nets that learn three things from every token;
;                 the others look at the tokens that an index finds.
; ======================================================================

GDP_KEY         equ 128                 ; floats of a key,
GDP_VALUE       equ 64                  ;   and of a value
GDP_TIMES       equ 3                   ; what a head learns from one token

section .mbss
        alignb  4
gdp_heads       resd 1
gdp_floor       resd 1                  ; the lowest logarithm of what stays of a state, 0 = there is none

section CODE

su_nemochonk:
        call    recur_settings
        call    tokens_settings
        KEY_FLT ".attention.layer_norm_epsilon", idx_eps
        KEY_INT ".hyper_connection.count", hc_streams
        KEY_FLT ".ssm.decay_min", gdp_floor, f_zero
        mov     eax, [rc_group]
        mov     [gdp_heads], eax
        cmp     eax, [rc_rank]
        jne     not_supported
        dec     eax
        cmp     eax, 255
        ja      not_supported
        inc     eax
        imul    eax, eax, GDP_VALUE
        cmp     eax, [rc_inner]
        jne     not_supported
        cmp     dword [rc_state], GDP_KEY
        jne     not_supported
        cmp     dword [rc_conv], 4
        jne     not_supported
        cmp     dword [hc_streams], 3
        jne     not_supported
        cmp     dword [rc_gating], GATE_SIGMOID
        jne     not_supported
        test    dword [hp_embd], 15
        jnz     not_supported
        LSTR    rdi, esi, ".router_bias_space"
        call    kv_arch
        test    rax, rax
        jz      not_supported
        mov     rdi, rax
        call    kv_text
        cmp     edx, 5
        jne     not_supported
        cmp     dword [rax], 'scor'
        je      .bias_known
        cmp     dword [rax], 'logi'
        jne     not_supported
        mov     dword [rc_route_scores], 1
.bias_known:
        mov     dword [rc_router], REF(B_P, 0)
        SETFN   idx_query, .small_queries
        SETFN   rc_shape, .shape
        SETFN   rc_begin, streams_begin
        SETFN   rc_layer, .layer
        SETFN   rc_head, .head
        ret

.shape:                                 ; layers without heads for keys are delta nets
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        test    eax, eax
        jz      .net
        call    shape_std
        jmp     tokens_shape
.net:
        mov     dword [r15+LY.heads], 1
        mov     eax, [gdp_heads]        ; the matrices, and earlier tokens for the convolution
        imul    eax, eax, (GDP_VALUE*GDP_KEY + 3*(GDP_KEY + GDP_TIMES*(GDP_KEY+GDP_VALUE))) * 4
        mov     [r15+LY.state_bytes], rax
        ret

.small_queries:                         ; made from the input of attention
        lea     rdi, [r15+S_IDX_Q_NORM]
        mov     esi, REF(B_S, 0)
        mov     edx, [at_in]
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        call    small_norm
        mov     esi, REF(B_S, 0)
        mov     edx, [hp_embd]
        call    g_begin
        mov     ecx, [idx_heads]
        imul    ecx, [idx_size]
        GSLOT   S_IDX_QB, [idx_at], ecx
        jmp     g_run

.head:
        lea     rdi, [model_slots + G_HC_READ]
        lea     rdx, [model_slots + G_OUT_NORM]
        mov     esi, REF(B_T, 0)
        jmp     .read

.layer:
        lea     rdi, [r15+S_HC_A_READ]
        lea     rdx, [r15+S_ATTN_NORM]
        mov     esi, REF(B_T, 0)
        call    .read
        HAS     S_ROUTER, .no_experts   ; they are chosen before attention
        lea     rdi, [r15+S_HC_E_READ]
        lea     rdx, [r15+S_LAT_NORM]
        mov     esi, REF(B_P, 0)
        call    .read
.no_experts:
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        lea     rax, [attn_std]
        lea     rcx, [attn_gdp]
        cmp     dword [r15+LY.caches], 0
        cmove   rax, rcx
        call    rax
        lea     rdi, [r15+S_HC_A_MIX]
        call    .write
        HAS     S_FFN_NORM, .ret
        lea     rdi, [r15+S_HC_F_READ]
        lea     rdx, [r15+S_FFN_NORM]
        mov     esi, REF(B_T, 0)
        call    .read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_ffn]
        lea     rdi, [r15+S_HC_F_MIX]
.write:                                 ; the streams = a mixture of all of them + a number times B_T.  rdi = two slots
        push    rdi
        mov     esi, 9
        call    .numbers
        pop     rdi
        push    rax
        add     rdi, SL_size
        mov     esi, 3
        call    .numbers
        push    rax
        lea     rdi, [c_streams_write]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    .streams
        pop     qword [rax+OP.q]
        pop     qword [rax+OP.p]
.ret:
        ret

.read:                                  ; esi = norm of a sum of the streams.  rdi = slot of the numbers, rdx = of the norm
        push    rdx
        push    rsi
        mov     esi, 3
        call    .numbers
        pop     rsi
        push    rsi
        push    rax
        lea     rdi, [c_streams_read]
        mov     edx, REF(B_X, 0)
        call    .streams
        pop     qword [rax+OP.p]
        pop     rsi
        pop     rdi
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

.streams:
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [hc_streams]
        mov     [rax+OP.m], ecx
        ret

.numbers:                               ; rdi = slot -> rax = its esi numbers
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        xchg    rdi, rax
        mov     rcx, [rdi+TN.ne0]
        imul    rcx, [rdi+TN.ne1]
        cmp     rcx, rsi
        jne     tn_check.size
        mov     esi, [rdi+TN.ne0]
        jmp     vec_data

c_streams_read:                         ; a = the sum of the m streams at b, each times its number in p, or at i
        AT      r12, to
        AT      r13, from
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.stream:
        mov     rax, [r15+OP.p]
        test    rax, rax
        jnz     .numbers
        mov     eax, [r15+OP.i]
        call    ref_at
.numbers:
        mov     rdi, r12
        mov     rsi, r13
        movss   xmm0, [rax+rbp*4]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .stream
        ret

; Each of the m streams at a = all of them times a row of p + b * its number in q.  p = 0: every token has numbers of
; its own, those of q at i, and the rows 16 floats behind them
c_streams_write:
        AT      r12, to
        AT      r13, from
        xor     ebp, ebp
.update:
        mov     rax, [r15+OP.q]
        cmp     qword [r15+OP.p], 0
        jne     .numbers
        mov     eax, [r15+OP.i]
        call    ref_at
.numbers:
        movss   xmm0, [rax+rbp*4]
        mov     edi, [r15+OP.n]         ; they are made in the scratch memory
        imul    edi, ebp
        lea     rdi, [r14+rdi*4]
        mov     rsi, r13
        xorps   xmm1, xmm1
        mov     ecx, [r15+OP.n]
        call    [k_shifted]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .update
        mov     r13, [r15+OP.p]
        test    r13, r13
        jnz     streams_mixed
        mov     eax, [r15+OP.i]
        call    ref_at
        lea     r13, [rax+16*4]
streams_mixed:                          ; r12 = m streams; the ones in the scratch memory += all of them times a row of the
        push    rbx                     ;   numbers at r13, and take their place
        xor     ebx, ebx
        xor     ebp, ebp
.stream:
        mov     edi, [r15+OP.n]
        imul    edi, ebp
        lea     rdi, [r14+rdi*4]
        push    rdi
        push    r12
        push    qword [r15+OP.m]
.from:
        mov     rdi, [rsp+16]
        mov     rsi, [rsp+8]
        movss   xmm0, [r13+rbx*4]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.n]
        shl     eax, 2
        add     [rsp+8], rax
        inc     ebx
        dec     dword [rsp]
        jnz     .from
        add     rsp, 24
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .stream
        pop     rbx
        mov     rdi, r12
        mov     rsi, r14
        mov     ecx, [r15+OP.n]
        imul    ecx, ebp
        rep     movsd
        ret

; ---- the delta net -------------------------------------------------------------------------

; B_Q (and B_C before the convolution): the queries of all heads; the keys of all heads for the first time,
; for the second, for the third; and the values in the same way
attn_gdp:                               ; esi = input, edx = result
        SAVE    rbx, rbp, r12, r13
        mov     [at_out], edx
        mov     ebp, [gdp_heads]
        imul    r12d, ebp, GDP_KEY      ; floats of all queries,
        imul    r13d, ebp, GDP_VALUE    ;   and of all values for one time
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_Q, REF(B_C, 0), r12d
        lea     esi, [r12+REF(B_C, 0)]
        lea     edx, [r12*GDP_TIMES]
        GSLOT   S_K, esi, edx
        lea     esi, [r12*(GDP_TIMES+1)+REF(B_C, 0)]
        lea     edx, [r13*GDP_TIMES]
        GSLOT   S_V, esi, edx
        GSLOT   S_ATTN_GATE, REF(B_E, 0), r13d
        GSLOT   S_SSM_ALPHA, REF(B_G, 0), ebp
        lea     edx, [rbp*GDP_TIMES]
        GSLOT   S_SSM_BETA, REF(B_R, 0), edx
        call    g_run
        ; what stays: e^(softplus(alpha + bias) * a)
        lea     rdi, [r15+S_SSM_DT+SL.b]
        lea     rsi, [c_addp]
        call    .each_head
        mov     edi, ACT_SOFTPLUS
        call    .stays
        lea     rdi, [r15+S_SSM_A+SL.w]
        lea     rsi, [c_mulp]
        call    .each_head
        cmp     dword [gdp_floor], 0
        je      .no_floor
        lea     rdi, [c_clamp]
        mov     esi, REF(B_G, 0)
        xor     edx, edx
        mov     ecx, ebp
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [gdp_floor]
        mov     [rax+OP.f], ecx
        mov     dword [rax+OP.g], 0
.no_floor:
        mov     edi, ACT_EXP
        call    .stays
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_R, 0)
        lea     ecx, [rbp*GDP_TIMES]
        call    e_act
        ; queries, keys and values see three tokens before
        lea     rdi, [r15+S_SSM_CONV]
        mov     esi, REF(B_Q, 0)
        mov     edx, REF(B_C, 0)
        lea     ecx, [r12+r13]
        lea     ecx, [rcx*GDP_TIMES]
        add     ecx, r12d
        mov     ebx, ecx
        imul    r8d, ebp, GDP_VALUE*GDP_KEY*4
        call    e_conv
        mov     edi, ACT_SILU
        mov     esi, REF(B_Q, 0)
        mov     ecx, ebx
        call    e_act
        ; queries and keys get the length 1
        xor     edi, edi
        mov     esi, REF(B_Q, 0)
        mov     edx, esi
        mov     ecx, GDP_KEY
        lea     r8d, [rbp*(GDP_TIMES+1)]
        mov     r9d, ecx
        call    e_norm
        mov     dword [rax+OP.f], __float32__(7.8125e-9)        ; 1e-6 for the sum of all squares
        lea     esi, [r12+REF(B_Q, 0)]
        lea     ecx, [r12*GDP_TIMES]
        movss   xmm0, [f_root_128th]
        call    e_scale
        mov     esi, REF(B_Q, 0)        ; and what the matrices answer is divided by the root of 128
        mov     ecx, r12d
        movss   xmm0, [f_128th]
        call    e_scale
        lea     rdi, [b_gdp]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     dword [rax+OP.i], REF(B_G, 0)
        mov     dword [rax+OP.j], REF(B_R, 0)
        mov     [rax+OP.m], ebp
        mov     [rax+OP.p], r15
        mov     esi, REF(B_A, 0)
        mov     ecx, r13d
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_E) | (1 << B_P)
        call    layer_crop
        ; gates, a norm for every head, and the matrix out
        mov     edi, ACT_SILU
        mov     esi, REF(B_E, 0)
        mov     ecx, r13d
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, r13d
        call    e_mul
        lea     rdi, [r15+S_SSM_NORM]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, GDP_VALUE
        mov     r8d, ebp
        mov     r9d, ecx
        call    e_norm
        mov     esi, REF(B_A, 0)
        mov     edx, r13d
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret
.stays:                                 ; edi = activation for the number of every head
        mov     esi, REF(B_G, 0)
        mov     ecx, ebp
        jmp     e_act
.each_head:                             ; rdi -> TN with a number for every head, rsi = operation
        mov     rdx, [rdi]
        test    rdx, rdx
        jz      .missing
        mov     rdi, rsi
        mov     esi, REF(B_G, 0)
        mov     ecx, ebp
        jmp     e_vector
.missing:
        DIE     "the model file has no numbers for how fast its states change"

; a = answers, b = queries, keys and values, i = what stays of the matrices, j = how much of an error is corrected
; each time, m = heads, p = the layer
b_gdp:
        mov     [run_from], r15
        lea     rdi, [job_gdp]
        mov     esi, [r15+OP.m]
        jmp     pool_run

struc G                                 ; working variables of job_gdp
  .query        resq 1
  .out          resq 1
  .keys         resq GDP_TIMES
  .values       resq GDP_TIMES
  .betas        resd GDP_TIMES + 1
endstruc

job_gdp:                                ; one chunk per head
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, G_size
        mov     r15, [run_from]
        mov     r14d, edi
        imul    r14, [scr_bytes]
        add     r14, [scr_base]         ; for every float of a key what stays, and then ones
        lea     rdi, [r14+GDP_KEY*4]
        mov     ecx, GDP_KEY
        mov     eax, __float32__(1.0)
        rep     stosd
.next:
        CHUNK   ebp, .done
        xor     ebx, ebx                ; token
.token:
        AT      rcx, to
        imul    eax, ebp, GDP_VALUE*4
        add     rcx, rax
        mov     [rsp+G.out], rcx
        AT      rcx, from
        imul    r8d, [r15+OP.m], GDP_KEY*4      ; bytes from one time to the next: keys,
        imul    r9d, [r15+OP.m], GDP_VALUE*4    ;   values
        lea     rdx, [r8*(GDP_TIMES+1)]
        add     rdx, rcx
        imul    eax, ebp, GDP_VALUE*4
        add     rdx, rax
        imul    eax, ebp, GDP_KEY*4
        add     rcx, rax
        mov     [rsp+G.query], rcx
        mov     eax, [r15+OP.j]
        call    ref_at
        lea     rsi, [rax+rbp*4]
        mov     edi, [r15+OP.m]
        shl     edi, 2
%assign time 0
%rep GDP_TIMES
        add     rcx, r8
        mov     [rsp+G.keys+time*8], rcx
        mov     [rsp+G.values+time*8], rdx
        add     rdx, r9
        mov     eax, [rsi]
        mov     [rsp+G.betas+time*4], eax
        add     rsi, rdi
  %assign time time+1
%endrep
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     eax, [rax+rbp*4]
        mov     rdi, r14
        mov     ecx, GDP_KEY
        rep     stosd
        mov     rax, [r15+OP.p]
        imul    r12d, ebp, GDP_VALUE*GDP_KEY*4
        add     r12, [rax+LY.state]     ; the matrix of this head
        xor     r13d, r13d
.row:                                   ; it forgets once, learns three times, and answers
%assign time 0
%rep GDP_TIMES
        mov     rdi, r12
        mov     rsi, [rsp+G.keys+time*8]
        mov     rdx, [rsp+G.query]
  %if time = 0
        mov     r8, r14
  %else
        lea     r8, [r14+GDP_KEY*4]
  %endif
        mov     rax, [rsp+G.values+time*8]
        movss   xmm1, [rax+r13*4]
        movss   xmm2, [rsp+G.betas+time*4]
        mov     ecx, GDP_KEY
        call    [k_delta]
  %assign time time+1
%endrep
        mov     rax, [rsp+G.out]
        movss   [rax+r13*4], xmm0
        add     r12, GDP_KEY*4
        inc     r13d
        cmp     r13d, GDP_VALUE
        jb      .row
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        jmp     .next
.done:
        add     rsp, G_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

section .rdata
        align   4, db 0
f_root_128th:   dd 0.08838834764831845
f_128th:        dd 0.0078125
section CODE
