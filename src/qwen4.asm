; ======================================================================
; qwen4.asm - Qwen 4: a token has several states side by side ("streams"),
;             and one layer gets vectors that belong to the last few
;             tokens together
; ======================================================================

STREAMS_MAX     equ 16
PLE_HEADS       equ 64
PLE_GRAMS       equ 8

section .mbss
        alignb  8
ple_layers_kv   resq 1
ple_kv          resq 1
ple_mult        resq PLE_GRAMS          ; one number for the token itself, one for that before it ...
ple_first       resd PLE_HEADS          ; every head has rows of its own in the table: from here on,
ple_count       resd PLE_HEADS          ;   so many
hc_streams      resd 1
hc_low          resd 1                  ; floats between the two matrices that make the gates of the streams
hc_wide         resd 1                  ; floats of all streams
ple_layer       resd 1                  ; the layer with the table, or -1
ple_grams       resd 1                  ; how many tokens belong together at most,
ple_per         resd 1                  ;   heads for each number of them,
ple_heads       resd 1                  ;   heads in all,
ple_conv        resd 1                  ; tokens that the convolution sees,
ple_row         resd 1                  ; floats of a head
ple_eos         resd 1                  ; the token that ends a text
ple_state       resd 1                  ; where the state of the convolution is

section CODE

su_qwen4:
        call    su_qwen35
        mov     dword [rc_delta_act], ACT_SIGMOID
        SETF    rc_moe_scale, f_one
        SETFN   rc_shape, .shape
        call    streams_settings
        call    blocks_settings
        jmp     ple_settings
.shape:
        call    su_qwen35.shape
        cmp     dword [r15+LY.caches], 0
        je      ple_shape
        call    blocks_shape
        cmp     r14d, [ple_layer]
        je      not_supported           ; only the other layers have a place for its state
        ret

; ---- streams --------------------------------------------------------------------

streams_settings:
        KEY_INT ".hyper_connection.count",    hc_streams, 0
        KEY_INT ".hyper_connection.low_rank", hc_low, 0
        mov     eax, [hc_streams]
        sub     eax, 2
        cmp     eax, STREAMS_MAX - 2
        ja      not_supported
        cmp     dword [hc_low], 0
        je      not_supported
        mov     eax, [hp_embd]
        test    eax, 15
        jnz     not_supported
        imul    eax, [hc_streams]
        cmp     eax, 1 << 20
        ja      not_supported
        mov     [hc_wide], eax
        SETFN   rc_begin, streams_begin
        SETFN   rc_layer, layer_streams
        SETFN   rc_head, streams_head
        ret

streams_begin:                          ; all streams begin with the vector of the token
        lea     rdi, [c_heads]
        mov     esi, [hp_embd]
        add     esi, REF(B_X, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        dec     r8d
        xor     r9d, r9d
        jmp     col_op                  ; i = 0: it is always the same one

streams_head:
        lea     rdi, [model_slots + G_HC_NORM]
        xor     edx, edx
        jmp     streams_mix

layer_streams:
        cmp     r14d, [ple_layer]
        jne     .no_ple
        call    ple_part
.no_ple:
        lea     rdi, [r15+S_HC_NORM]
        mov     edx, 1
        call    streams_mix
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_attn]
        call    streams_add
        lea     rdi, [r15+S_HCF_NORM]
        mov     edx, 1
        call    streams_mix
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    ffn_std
streams_add:                            ; every stream += B_T, times its share
        lea     rdi, [c_streams_add]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     dword [rax+OP.i], REF(B_P, 0)
        mov     ecx, [hc_streams]
        mov     [rax+OP.m], ecx
        ret

; B_T = the mean of the streams, after a norm for each and gates for all their floats.
; rdi = the first of the slots that belong together; edx = 1: and a number for every stream in B_P,
; its share of what the next part of the layer gives
streams_mix:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, edx
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_X, 0)
        call    streams_norm
        mov     r13d, [hc_low]
        mov     esi, REF(B_S, 0)
        mov     edx, [hc_wide]
        call    g_begin
        test    r12d, r12d
        jz      .down
        lea     rdi, [rbx+(S_HC_BOTH-S_HC_NORM)]
        cmp     qword [rdi+SL.w], 0
        je      .down
        mov     esi, REF(B_W, 0)
        mov     edx, r13d
        add     edx, [hc_streams]
        call    g_slot
        jmp     .multiply
.down:
        lea     rdi, [rbx+(S_HC_DOWN-S_HC_NORM)]
        mov     esi, REF(B_W, 0)
        mov     edx, r13d
        call    g_slot
        test    r12d, r12d
        jz      .multiply
        lea     rdi, [rbx+(S_HC_SHARE-S_HC_NORM)]
        lea     esi, [r13+REF(B_W, 0)]
        mov     edx, [hc_streams]
        call    g_slot
.multiply:
        call    g_run
        mov     esi, REF(B_W, 0)
        mov     ecx, r13d
        test    r12d, r12d
        jz      .scale
        add     ecx, [hc_streams]
.scale:
        call    .mean
        call    e_scale
        test    r12d, r12d
        jz      .no_shares
        mov     esi, REF(B_P, 0)
        lea     edx, [r13+REF(B_W, 0)]
        mov     ecx, [hc_streams]
        call    e_copy
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_P, 0)
        mov     ecx, [hc_streams]
        call    e_act
        mov     esi, REF(B_P, 0)
        mov     ecx, [hc_streams]
        movss   xmm0, [f_2]
        call    e_scale
.no_shares:
        mov     edi, ACT_SILU
        mov     esi, REF(B_W, 0)
        mov     ecx, r13d
        call    e_act
        mov     esi, REF(B_W, 0)
        mov     edx, r13d
        call    g_begin
        lea     rdi, [rbx+(S_HC_UP-S_HC_NORM)]
        mov     esi, REF(B_G, 0)
        mov     edx, [hc_wide]
        call    g_slot
        call    g_run
        lea     rdi, [c_streams_mean]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     dword [rax+OP.i], REF(B_G, 0)
        mov     ecx, [hc_streams]
        mov     [rax+OP.m], ecx
        call    .mean
        movss   [rax+OP.f], xmm0
        RESTORE rbx, r12, r13
        ret
.mean:                                  ; -> xmm0 = 1 / streams
        cvtsi2ss xmm1, dword [hc_streams]
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        ret

streams_norm:                           ; a norm for every stream: rdi = slot, esi = a, edx = b
        SAVE    rbx, r12
        mov     rbx, rdi
        lea     rdi, [c_norm]
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        xor     r9d, r9d
        call    col_op
        mov     r12, rax
        mov     eax, [rc_eps]
        mov     [r12+OP.f], eax
        mov     eax, [hp_embd]
        mov     [r12+OP.j], eax         ; each has weights of its own
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .there
        mov     rdi, rbx
        jmp     slot_missing
.there:
        mov     rax, [rdi+TN.ne0]       ; in one row or in several
        imul    rax, [rdi+TN.ne1]
        mov     ecx, [hc_wide]
        cmp     rax, rcx
        jne     tn_check.size
        mov     esi, [rdi+TN.ne0]
        call    vec_data
        mov     [r12+OP.p], rax
        RESTORE rbx, r12
        ret

c_streams_mean:                         ; a = f * the sum of the m streams of b, each times the sigmoid of its floats at i
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     rbp, rax
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        push    qword [r15+OP.m]
.stream:
        mov     rdi, rbp
        mov     ecx, [r15+OP.n]
        call    [k_sigmoid]
        mov     rdi, r12
        mov     rsi, r13
        mov     rdx, rbp
        mov     ecx, [r15+OP.n]
        call    [k_madd3]
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        lea     rbp, [rbp+rax*4]
        dec     dword [rsp]
        jnz     .stream
        pop     rax
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        jmp     [k_scale]

c_streams_add:                          ; each of the m streams of a += b * its number at i
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        push    rbx
        mov     rbp, rax
        xor     ebx, ebx
.stream:
        mov     rdi, r12
        mov     rsi, r13
        movss   xmm0, [rbp+rbx*4]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.n]
        lea     r12, [r12+rax*4]
        inc     ebx
        cmp     ebx, [r15+OP.m]
        jb      .stream
        pop     rbx
        ret

; ---- vectors for the last tokens together ------------------------------------------
; For two tokens, for three and so on up to ple_grams there are some heads each.  The numbers of
; the tokens, mixed, say which row of the table a head takes.

ple_settings:
        SAVE    rbx, r12
        mov     dword [ple_layer], -1
        KEY_ENTRY ".ple.layers", ple_layers_kv
        mov     rdi, [ple_layers_kv]
        test    rdi, rdi
        jz      .ret
        cmp     dword [rdi+KV.type], GV_ARR
        jne     .one
        mov     rax, [rdi+KV.val]
        cmp     qword [rax+4], 1
        jb      .ret
        ja      not_supported
.one:
        KEY_INT ".ple.layers",          ple_layer
        KEY_INT ".ple.ngram_size",      ple_grams
        KEY_INT ".ple.heads_per_ngram", ple_per
        KEY_INT ".ple.conv_kernel",     ple_conv
        KEY_INT ".ple.eos_token_id",    ple_eos
        KEY_INT ".embedding_length_per_layer_input", ple_row
        mov     eax, [ple_layer]
        cmp     eax, [hp_layers]
        jae     .bad
        mov     eax, [ple_grams]
        sub     eax, 2
        cmp     eax, PLE_GRAMS - 2
        ja      .bad
        mov     ecx, [ple_per]
        dec     ecx
        cmp     ecx, PLE_HEADS - 1
        ja      .bad
        inc     ecx
        inc     eax
        imul    eax, ecx
        cmp     eax, PLE_HEADS
        ja      .bad
        mov     [ple_heads], eax
        mov     ecx, [ple_row]
        test    ecx, 15
        jnz     .bad
        imul    eax, ecx
        cmp     eax, [hp_embd]
        jne     .bad
        mov     eax, [ple_conv]
        dec     eax
        cmp     eax, 63
        ja      .bad
        mov     rbx, [model_slots + G_PL_EMBD + SL.w]
        test    rbx, rbx
        lea     rdi, [model_slots + G_PL_EMBD]
        jz      slot_missing
        mov     rdi, rbx
        mov     esi, [ple_row]
        xor     edx, edx
        call    tn_check
        KEY_ENTRY ".ple.layer_multipliers", ple_kv
        xor     r12d, r12d
.mult:
        call    .number
        lea     rcx, [ple_mult]
        mov     [rcx+r12*8], rax
        inc     r12d
        cmp     r12d, [ple_grams]
        jb      .mult
        KEY_ENTRY ".ple.head_offsets", ple_kv
        xor     r12d, r12d
.first:
        call    .number
        cmp     rax, [rbx+TN.ne1]
        jae     .bad
        lea     rcx, [ple_first]
        mov     [rcx+r12*4], eax
        inc     r12d
        cmp     r12d, [ple_heads]
        jb      .first
        KEY_ENTRY ".ple.head_vocab_sizes", ple_kv
        xor     r12d, r12d
.count:
        call    .number
        test    rax, rax
        jz      .bad
        cmp     rax, [rbx+TN.ne1]
        ja      .bad
        lea     rcx, [ple_count]
        mov     [rcx+r12*4], eax
        lea     rcx, [ple_first]
        mov     ecx, [rcx+r12*4]
        add     rax, rcx
        cmp     rax, [rbx+TN.ne1]
        ja      .bad
        inc     r12d
        cmp     r12d, [ple_heads]
        jb      .count
.ret:
        RESTORE rbx, r12
        ret
.bad:
        DIE     "the table for groups of tokens in this model is not supported"
.number:                                ; -> rax = number r12d of the list
        mov     rdi, [ple_kv]
        test    rdi, rdi
        jz      .bad
        cmp     dword [rdi+KV.type], GV_ARR
        jne     .bad
        mov     rax, [rdi+KV.val]
        cmp     [rax+4], r12
        jbe     .bad
        mov     esi, r12d
        xor     edx, edx
        jmp     hp_layer

ple_shape:                              ; r15 = a recurrent layer, r14d = its number
        cmp     r14d, [ple_layer]
        jne     .ret
        mov     rax, [r15+LY.state_bytes]
        mov     [ple_state], eax
        mov     ecx, [ple_conv]
        dec     ecx
        imul    ecx, [ple_grams]
        mov     eax, [hc_wide]
        call    state_bytes_of
        add     [r15+LY.state_bytes], rax
.ret:
        ret

ple_part:                               ; B_X += what the table says about the last tokens
        SAVE    rbx
        mov     ebx, [hc_wide]
        lea     rdi, [c_ngrams]
        mov     esi, REF(B_T, 0)
        xor     edx, edx
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     rcx, [model_slots + G_PL_EMBD + SL.w]
        mov     [rax+OP.p], rcx
        mov     rdi, [model_slots + G_PL_EMBD + SL.s]
        test    rdi, rdi
        jz      .no_scale
        mov     esi, 1
        call    vec_data
        movss   xmm0, [rax]
        mov     esi, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_scale
.no_scale:
        mov     esi, REF(B_T, 0)
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_PLE_KEY, REF(B_S, 0), ebx
        GSLOT   S_PLE_VALUE, REF(B_A, 0), [hp_embd]
        call    g_run
        lea     rdi, [r15+S_PLE_NORM_K]
        mov     esi, REF(B_S, 0)
        mov     edx, esi
        call    streams_norm
        lea     rdi, [r15+S_PLE_NORM_Q]
        mov     esi, REF(B_G, 0)
        mov     edx, REF(B_X, 0)
        call    streams_norm
        lea     rdi, [c_ple]
        mov     esi, REF(B_G, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        xor     r9d, r9d
        call    col_op
        mov     dword [rax+OP.i], REF(B_A, 0)
        cvtsi2ss xmm1, dword [hp_embd]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        lea     rdi, [r15+S_PLE_NORM_C]
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_G, 0)
        call    streams_norm
        lea     rdi, [r15+S_PLE_CONV]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, ebx
        mov     r8d, [ple_state]
        mov     r9d, [ple_conv]
        mov     r10d, [ple_grams]
        call    e_conv_far
        mov     edi, ACT_SILU
        mov     esi, REF(B_W, 0)
        mov     ecx, ebx
        call    e_act
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_G, 0)
        mov     ecx, ebx
        call    e_add
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, ebx
        RESTORE rbx
        jmp     e_add

c_ple:                                  ; every stream (m) of a = the vector i, times a gate: how well the stream of a
        AT      r12, to                 ;   fits to that of b;  j = 1: 0 is a small number more than 0
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        push    rbx
        mov     rbx, rax
        sub     rsp, 16
        mov     ebp, [r15+OP.m]
.stream:
        mov     rdi, r12
        mov     rsi, r13
        mov     edx, 1
        lea     rcx, [rsp]
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        movss   xmm0, [rsp]
        mulss   xmm0, [r15+OP.f]
        cvtss2sd xmm0, xmm0             ; sigmoid(sign(s) * root(|s|)),  |s| at least 1e-6
        movmskpd eax, xmm0
        mov     [rsp], eax
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jne     .fits
        cmp     dword [r15+OP.j], 0
        je      .zero
        mov     dword [rsp], 0
.fits:
        mulsd   xmm0, xmm0
        sqrtsd  xmm0, xmm0
        maxsd   xmm0, [d_micro]
        sqrtsd  xmm0, xmm0
        test    dword [rsp], 1
        jnz     .negative
        xorpd   xmm0, [m_signbit]
.negative:
        call    exp_d
        jmp     .gate
.zero:
        movsd   xmm0, [m_one]
.gate:                                  ; xmm0 = e^-x
        addsd   xmm0, [m_one]
        movsd   xmm1, [m_one]
        divsd   xmm1, xmm0
        cvtsd2ss xmm0, xmm1
        xorps   xmm1, xmm1
        mov     rdi, r12
        mov     rsi, rbx
        mov     ecx, [r15+OP.n]
        call    [k_shifted]
        mov     eax, [r15+OP.n]
        lea     r12, [r12+rax*4]
        lea     r13, [r13+rax*4]
        dec     ebp
        jnz     .stream
        add     rsp, 16
        pop     rbx
        ret

section .rdata
        align   8, db 0
d_micro:        dq 1.0e-6
section CODE

c_ngrams:                               ; a = the rows of the table p for the last tokens
        AT      r12, to
        mov     eax, [d_pos]
        add     eax, [d_first]
        add     eax, ebx
        push    rbx
        sub     rsp, PLE_HEADS * 4
        mov     rsi, [cache_ids]
        lea     rsi, [rsi+rax*4]        ; this token,
        mov     r9d, eax                ;   and how many are before it
        lea     r10, [ple_mult]
        mov     r11d, [ple_eos]
        mov     r8d, [rsi]
        imul    r8, [r10]               ; the mixed numbers
        mov     ecx, 1                  ; how far back
        xor     ebx, ebx                ; head
        xor     ebp, ebp                ; 1 = the text began after that
.gram:
        cmp     ecx, r9d
        ja      .cut
        test    ebp, ebp
        jnz     .cut
        mov     rax, rcx
        neg     rax
        mov     eax, [rsi+rax*4]
        cmp     eax, r11d
        jne     .mix
.cut:
        mov     ebp, 1
        mov     eax, r11d
.mix:
        imul    rax, [r10+rcx*8]
        xor     r8, rax
        mov     r13d, [ple_per]
.head:
        lea     rdi, [ple_count]
        mov     edi, [rdi+rbx*4]
        mov     rax, r8
        xor     edx, edx
        div     rdi
        lea     rdi, [ple_first]
        add     edx, [rdi+rbx*4]
        mov     [rsp+rbx*4], edx
        inc     ebx
        dec     r13d
        jnz     .head
        inc     ecx
        cmp     ecx, [ple_grams]
        jb      .gram
        xor     ebx, ebx
.row:
        mov     rdi, [r15+OP.p]
        mov     esi, [rsp+rbx*4]
        mov     rdx, r12
        call    tensor_row
        mov     eax, [ple_row]
        lea     r12, [r12+rax*4]
        inc     ebx
        cmp     ebx, [ple_heads]
        jb      .row
        add     rsp, PLE_HEADS * 4
        pop     rbx
        ret
