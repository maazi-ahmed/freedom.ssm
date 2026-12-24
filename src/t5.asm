; ======================================================================
; t5.asm - T5: one half of the model reads, the other half writes
; ======================================================================
;
; The encoder reads the whole question at once, every token sees all the
; others.  What it makes of each token stays: every layer of the decoder has
; keys and values of it.  The decoder begins with a token that stands for
; nothing, and writes one token after the other; each looks back at what was
; written so far, and at all of the question.
;
; The layers in memory: those of the encoder, then two for each layer of the
; decoder.  The first of the two looks at the reply, the second one at the
; question, and it has the feed forward network.  The plan has two parts, too:
; everything from plan_base to plan_text is done once for a question.
;
; A T5 encoder alone makes vectors.  Every token sees all the others there, as it was trained and as llama_encode of
; llama.cpp does it; llama_decode, which its embedding tool uses, lets a token see only those before it, unless the
; file says attention.causal=false.  --attention causal gives the vectors of that tool.
;
; Positions turn nothing here.  Instead a distance between two tokens is worth
; something, a number for each head that is added to their score.

SEES_TEXT       equ 1                   ; LY.sees: the whole batch, whatever other layers do,
SEES_READ       equ 2                   ;   or what the encoder has read
AWAY             equ 128                 ; all distances from here on are worth the same
AWAYS            equ 2 * AWAY + 1

section .mbss
        alignb  8
t5_enc          resd 1                  ; layers of the encoder,
t5_dec          resd 1                  ;   and of the decoder
t5_buckets      resd 1                  ; numbers that a head has for distances
t5_start        resd 1                  ; the token that a reply begins with, -1 = not said
seq_n           resd 1                  ; tokens that the encoder has read
section CODE

su_t5encoder:                           ; the first half alone makes vectors
        call    su_both
        SETFN   rc_head, head_enc
        xor     r13d, r13d
        jmp     su_t5.layers
su_t5:
        mov     dword [rc_seq], 1
        KEY_INT ".decoder_block_count",         t5_dec, [hp_layers]
        KEY_INT ".decoder_start_token_id",      t5_start, -1
        mov     r13d, [t5_dec]
        test    r13d, r13d
        jnz     .layers
        DIE     "a T5 model without a decoder cannot write, and it does not say that it makes vectors"
.layers:
        SETF    rc_kq, f_one
        SETFN   rc_shape, shape_t5
        SETFN   rc_layer, layer_t5
        SETFN   rc_attn, attn_t5
        KEY_INT ".attention.relative_buckets_count", t5_buckets
        mov     eax, [t5_buckets]
        sub     eax, 4                  ; (half of them for each direction, and half of those for single distances)
        cmp     eax, 2 * AWAY - 4
        jae     arch_load.bad
        mov     eax, [hp_layers]
        mov     [t5_enc], eax
        cmp     r13d, LAYERS_MAX
        ja      arch_load.bad
        lea     ecx, [rax+r13*2]
        cmp     ecx, LAYERS_MAX
        ja      arch_load.bad
        mov     [hp_layers], ecx
        mov     [hp_blocks], ecx
        add     eax, r13d
        mov     [hp_depth], eax

; The tensors of this family have other names.  For a moment they get those that bind_tensors knows
t5_names:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, [gg_tens]
        mov     r12, [gg_ntens]
        xor     edi, edi
        mov     rcx, r12
        mov     rax, rbx
.measure:
        mov     edx, [rax+TN.nlen]
        lea     rdi, [rdi+rdx+32]       ; the old name, and room for a new one that is a bit longer
        add     rax, TN_size
        dec     rcx
        jnz     .measure
        call    mem_alloc
        mov     r15, rax                ; address and length of the old names,
        mov     rcx, r12
        shl     rcx, 4
        lea     r14, [rax+rcx]          ;   and the new names
.tensor:
        mov     rsi, [rbx+TN.name]
        mov     ecx, [rbx+TN.nlen]
        mov     [r15], rsi
        mov     [r15+8], rcx
        call    .rename
        add     r15, 16
        add     rbx, TN_size
        dec     r12
        jnz     .tensor
        lea     rdi, [layers]
        mov     ecx, LAYERS_MAX * LY_size / 8
        xor     eax, eax
        rep     stosq
        call    bind_tensors
        mov     r12, [gg_ntens]
.back:
        sub     r15, 16
        sub     rbx, TN_size
        mov     rax, [r15]
        mov     [rbx+TN.name], rax
        mov     rax, [r15+8]
        mov     [rbx+TN.nlen], eax
        dec     r12
        jnz     .back
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.rename:                                ; rsi, ecx = the name of the tensor rbx
        cmp     ecx, 10
        jb      .ret
        mov     rax, 'enc.blk.'
        cmp     [rsi], rax
        je      .encoder
        mov     rax, 'dec.blk.'
        cmp     [rsi], rax
        je      .decoder
        mov     rax, 'dec.outp'
        cmp     [rsi], rax
        jne     .ret
        add     qword [rbx+TN.name], 4
        sub     dword [rbx+TN.nlen], 4
.ret:
        ret
.encoder:
        call    .number
        jne     .ret
        cmp     eax, [t5_enc]
        jae     .ret
        jmp     .write
.decoder:
        call    .number
        jne     .ret
        cmp     eax, [t5_dec]
        jae     .ret
        add     eax, eax
        add     eax, [t5_enc]
        cmp     ecx, 6
        jb      .write
        cmp     dword [rdi], 'ffn_'
        je      .second
        cmp     dword [rdi], 'cros'
        jne     .write
        cmp     word [rdi+4], 's_'
        jne     .ret
        add     rdi, 6
        sub     ecx, 6
.second:
        inc     eax
.write:                                 ; eax = layer, rdi, ecx = the rest of the name
        mov     rsi, rdi
        mov     r8d, ecx
        mov     [rbx+TN.name], r14
        mov     dword [r14], 'blk.'
        add     r14, 4
        xor     ecx, ecx
        mov     r9d, 10
.digit:
        xor     edx, edx
        div     r9d
        push    rdx
        inc     ecx
        test    eax, eax
        jnz     .digit
.digits:
        pop     rax
        add     al, '0'
        mov     [r14], al
        inc     r14
        dec     ecx
        jnz     .digits
        mov     byte [r14], '.'
        inc     r14
        mov     rdi, r14
        cmp     r8d, 7
        jb      .copy
        mov     eax, [rsi+3]            ; attn_o is attn_output elsewhere
        cmp     eax, 'n_o.'
        jne     .copy
        cmp     dword [rsi], 'attn'
        jne     .copy
        mov     rax, 'attn_out'
        stosq
        mov     eax, 'put'
        stosd
        dec     rdi
        add     rsi, 6
        sub     r8d, 6
.copy:
        mov     ecx, r8d
        rep     movsb
        mov     r14, rdi
        sub     rdi, [rbx+TN.name]
        mov     [rbx+TN.nlen], edi
        ret
.number:                                ; -> ZF set, eax = the number behind enc.blk., rdi, ecx = what follows
        lea     r8, [rsi+rcx]
        lea     rdi, [rsi+8]
        call    parse_dec
        test    edx, edx
        jz      .none
        mov     rcx, rax
        shr     rcx, 31
        jnz     .none                   ; (then ZF is clear)
        cmp     byte [rdi], '.'
        jne     .none
        inc     rdi
        mov     rcx, r8
        sub     rcx, rdi
        jle     .none
        cmp     ecx, ecx
        ret
.none:
        or      ecx, 1
        ret

t5_layer_name:                          ; edi = a layer, ebx = one of its slots: the beginning of its name in the file
        SAVE    r12
        mov     r12d, edi
        sub     r12d, [t5_enc]
        jns     .decoder
        PRINT   "enc.blk."
        call    out_dec
        PRINT   "."
        jmp     .ret
.decoder:
        PRINT   "dec.blk."
        mov     edi, r12d
        shr     edi, 1
        call    out_dec
        PRINT   "."
        test    r12d, 1
        jz      .ret
        cmp     ebx, S_FFN_NORM
        je      .ret
        cmp     ebx, S_GATE
        je      .ret
        cmp     ebx, S_UP
        je      .ret
        cmp     ebx, S_DOWN
        je      .ret
        PRINT   "cross_"
.ret:
        RESTORE r12
        ret

; ---- the layers ------------------------------------------------------------

shape_t5:
        SAVE    rbx, r12, r13, r14
        lea     r13, [layers]           ; the layer whose numbers for distances are used when this one has none
        xor     r12d, r12d              ; 1 = the decoder
        cmp     dword [rc_seq], 0
        je      .shape
        mov     dword [r15+LY.sees], SEES_TEXT
        mov     eax, r14d
        sub     eax, [t5_enc]
        jb      .shape
        mov     dword [r15+LY.sees], 0
        inc     r12d
        mov     ecx, [t5_enc]
        imul    rcx, rcx, LY_size
        add     r13, rcx
        mov     r14d, eax
        shr     r14d, 1
        test    al, 1
        jz      .shape
        mov     dword [r15+LY.sees], SEES_READ
.shape:
        call    shape_std
        cmp     dword [r15+LY.heads], 0
        je      shape_std.bad
        cmp     dword [r15+LY.sees], SEES_READ
        je      .ret                    ; distances to the question do not count
        mov     rdi, [r15+S_REL_B+SL.w]
        test    rdi, rdi
        jz      .shared
        mov     esi, r12d
        call    t5_distances
        jmp     .set
.shared:
        lea     rdi, [r15+S_REL_B]
        cmp     r15, r13
        je      slot_missing
        mov     eax, [r13+LY.heads]
        cmp     [r15+LY.heads], eax
        jne     shape_std.bad
        mov     rax, [r13+LY.bias]
.set:
        mov     [r15+LY.bias], rax
.ret:
        RESTORE rbx, r12, r13, r14
        ret

; rdi = TN with a number of every head for each group of distances, esi = 1: only tokens before it, r15 = the layer
; -> rax = AWAYS numbers for every head, from AWAY tokens before to AWAY tokens behind
t5_distances:
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebp, esi
        mov     esi, [r15+LY.heads]
        mov     edx, [t5_buckets]
        call    rows_data
        mov     r12, rax
        mov     edi, [r15+LY.heads]
        imul    rdi, rdi, AWAYS * 4
        call    mem_alloc
        mov     r13, rax
        mov     ebx, -AWAY
.distance:
        mov     r14d, [t5_buckets]
        test    ebp, ebp
        jnz     .before
        shr     r14d, 1                 ; a half for each direction
        mov     edi, ebx
        neg     edi
        cmovs   edi, ebx
        mov     esi, r14d
        call    .group
        test    ebx, ebx
        jle     .known
        add     eax, r14d
        jmp     .known
.before:
        mov     edi, ebx
        neg     edi
        mov     ecx, 0
        cmovs   edi, ecx                ; (nobody asks for these)
        mov     esi, r14d
        call    .group
.known:
        mov     ecx, [r15+LY.heads]
        imul    rax, rcx
        lea     rsi, [r12+rax*4]        ; the numbers of all heads
        lea     edi, [rbx+AWAY]
        lea     rdi, [r13+rdi*4]
.head:
        lodsd
        mov     [rdi], eax
        add     rdi, AWAYS * 4
        dec     ecx
        jnz     .head
        inc     ebx
        cmp     ebx, AWAY
        jle     .distance
        mov     rax, r13
        RESTORE rbx, rbp, r12, r13, r14
        ret
; edi = distance, esi = groups -> eax = its group.  The first half of them have one distance each, the others more
; and more: half + ln(distance / half) * half / ln(AWAY / half), calculated in the same kinds of numbers as elsewhere
.group:
        mov     eax, edi
        mov     ecx, esi
        shr     ecx, 1
        cmp     edi, ecx
        jb      .single
        SAVE    rbx, r12
        sub     rsp, 8
        mov     ebx, ecx
        mov     r12d, esi
        cvtsi2sd xmm0, edi
        cvtsi2sd xmm1, ebx
        divsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        cvtss2sd xmm0, xmm0
        call    ln_d
        cvtsd2ss xmm0, xmm0
        mov     eax, r12d
        sub     eax, ebx
        cvtsi2ss xmm1, eax
        mulss   xmm0, xmm1
        cvtss2sd xmm0, xmm0
        movsd   [rsp], xmm0
        mov     eax, AWAY
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, ebx
        divsd   xmm0, xmm1
        call    ln_d
        movsd   xmm1, [rsp]
        divsd   xmm1, xmm0
        cvtsi2sd xmm0, ebx
        addsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        cvttss2si eax, xmm0             ; (never negative)
        lea     ecx, [r12-1]
        cmp     eax, ecx
        cmova   eax, ecx
        add     rsp, 8
        RESTORE rbx, r12
.single:
        ret

layer_t5:
        cmp     dword [rc_seq], 0
        je      .layer
        cmp     r14d, [t5_enc]
        jne     .layer
        call    t5_between
.layer:
        mov     dword [rc_act], ACT_GELU
        cmp     qword [r15+S_GATE+SL.w], 0
        jne     layer_std
        mov     dword [rc_act], ACT_RELU
        jmp     layer_std

attn_t5:
        cmp     dword [r15+LY.sees], SEES_READ
        jne     attn_std
        UNUSED  S_REL_B                 ; some files have numbers for these distances all the same
        mov     dword [r15+LY.caches], 0        ; its keys and values are there already
        call    attn_std
        mov     dword [r15+LY.caches], 1
        ret

; The encoder is done: keys and values for the decoder are made of its results.  Then the plan for a reply begins
t5_between:
        SAVE    rbx, r12, r13, r14, r15
        call    head_enc
        mov     r12d, [t5_dec]
        inc     r14d
        add     r15, LY_size
.next:
        call    attn_sizes
        mov     esi, REF(B_T, 0)
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_K, [at_rk], [at_kw]
        GSLOT   S_V, [at_rv], [at_vw]
        call    g_run
        call    attn_spread
        lea     rdi, [c_store]
        mov     esi, [at_kp]
        mov     edx, [at_vp]
        mov     ecx, [r15+LY.hkp]
        mov     r8d, [r15+LY.kv_heads]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        add     r14d, 2
        add     r15, 2 * LY_size
        dec     r12d
        jnz     .next
        mov     rax, [plan_end]
        mov     [plan_text], rax
        lea     rdi, [model_slots + G_EMBD]
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    e_embed
        RESTORE rbx, r12, r13, r14, r15
        ret

; ---- a question and its reply ------------------------------------------------

seq_batch:                              ; after the memory has been shared out: only the encoder needs batches as large
        cmp     dword [rc_seq], 0       ;   as the context, the tokens of a reply come as for other models
        je      .ret
        mov     eax, [opt_batch]
        test    eax, eax
        jns     .said
        mov     eax, 64
.said:
        cmp     eax, 1
        adc     eax, 0
        cmp     eax, [n_batch]
        cmova   eax, [n_batch]
        mov     [n_batch], eax
.ret:
        ret

seq_read:                               ; the encoder reads: rdi = tokens, esi = how many, 1 to n_ctx.  The reply is empty then
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [d_tokens], rdi
        mov     [d_n], esi
        mov     [d_cols], esi
        mov     [seq_n], esi
        xor     eax, eax
        mov     [d_first], eax
        mov     [d_pick], eax
        mov     [d_pos], eax
        mov     [n_past], eax
        mov     [n_high], eax
        inc     eax
        mov     [d_all], eax
        mov     r12, [plan_base]
        mov     r13, [plan_text]
        call    plan_run
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

seq_ids:                                ; for tests: both halves read the ebx tokens in tokens[]
        cmp     dword [rc_seq], 0
        je      .ret
        lea     rdi, [tokens]
        mov     esi, ebx
        test    esi, esi
        jnz     seq_read
.ret:
        ret

seq_forget:                             ; a new question: nothing of the last one can be used again
        xor     edi, edi
        cmp     dword [rc_seq], 0
        jne     cache_rewind
        ret

seq_allows:                             ; before a reply of the server (in try): may it be asked for?
        cmp     dword [rc_seq], 0
        je      .ret
        call    echo_probs
        jz      .ret
        DIE     "this model does not write its prompt, so nothing says how likely the tokens of it are"
.ret:
        ret

seq_turn:                               ; the question stands in cache_ids: it is read, and the reply begins there
        cmp     dword [rc_seq], 0
        je      seq_ids.ret
        call    token_behind            ; it wants to see where the text ends
        mov     rdi, [cache_ids]
        mov     esi, [turn_count]
        test    eax, eax
        js      .whole
        cmp     [rdi+rsi*4-4], eax
        je      .whole
        mov     [rdi+rsi*4], eax        ; (there is room: it was less than n_ctx)
        inc     esi
        inc     dword [count_prompt]
.whole:
        call    seq_read
        mov     eax, [t5_start]
        test    eax, eax
        cmovs   eax, [tok_bos]
        cmp     eax, [hp_vocab]
        jae     .no_start
        mov     rdi, [cache_ids]
        mov     [rdi], eax
        xor     eax, eax
        mov     [turn_kept], eax
        mov     [turn_begin], eax
        inc     eax
        mov     [turn_count], eax
        ret
.no_start:
        DIE     "the model file does not say which token a reply begins with"

seq_told:                               ; the question is as long as it was
        cmp     dword [rc_seq], 0
        je      .ret
        mov     eax, [seq_n]
        mov     [turn_count], eax
.ret:
        ret
