; ======================================================================
; embed.asm - texts as vectors: numbers that say what a text is about, so
;             that texts can be compared, and scores of how well a document
;             answers a question
; ======================================================================
;
; A model has a vector for every token.  How one is made of them is called
; pooling; the model file says what the model was trained for.  Behind that,
; some models have matrices of their own: the head.

POOL_NONE       equ 0                   ; a vector for every token,
POOL_MEAN       equ 1                   ;   the mean of all,
POOL_FIRST      equ 2                   ;   the one of the first token,
POOL_LAST       equ 3                   ;   or of the last,
POOL_RANK       equ 4                   ;   or a score for a question and a document

struc EP                                ; a text of a request
  .tokens       resq 1
  .out          resq 1                  ; where its numbers go
  .n            resd 1                  ; tokens
  .got          resd 1                  ; vectors
endstruc

section .mbss
        alignb  8
em_template     resb VAL_size           ; how the model wants question and document to be written, or nothing
em_sum          resq 1                  ; room for the mean
em_head         resq 1                  ; the operations of the head begin here
em_head_end     resq 1
em_pool         resd 1                  ; POOL_*
em_from         resd 1                  ; the same for what goes into the head: never POOL_RANK
em_width        resd 1                  ; numbers of a result
em_in           resd 1                  ; floats of the vector that the layers leave
em_act          resd 1                  ; what stands between the matrices of a head for scores: ACT_*, -1 = tanh

section .bss
        alignb  8
opt_pooling     resq 1                  ; --pooling
opt_attention   resq 1                  ; --attention
opt_vec_form    resq 1                  ; --embd-output-format
opt_vec_cut     resq 1                  ; --embd-separator
opt_pair_cut    resq 1                  ; --cls-separator
opt_rerank      resd 1
opt_embed       resd 1
em_texts        resq 1                  ; the texts of the request that has the engine: EP
em_count        resd 1
em_tokens       resd 1                  ; tokens of all of them
em_norm         resd 1                  ; how long the vectors shall be, see vector_norm
em_form         resd 1                  ; 1 = the answer has the form of OpenAI, or of Jina
em_packed       resd 1                  ; 1 = the vectors go out as base64
em_most         resd 1                  ; that many results, the best ones
em_docs         resq 1                  ; LS of the documents

section .data
        align   4, db 0
opt_norm        dd 2                    ; --embd-normalize

section CODE

; ---- the plan ----------------------------------------------------------------------

; What the model file and the options say about vectors
embed_settings:
        LSTR    rdi, esi, "tokenizer.chat_template.rerank"
        call    kv_find
        test    rax, rax
        jz      .pooling
        mov     rdi, rax
        call    kv_text
        shl     rdx, 32
        or      rdx, V_STR
        mov     [em_template], rdx
        mov     [em_template+8], rax
.pooling:
        KEY_INT ".pooling_type", em_pool, POOL_NONE
        mov     rdi, [opt_pooling]
        test    rdi, rdi
        jz      .rerank
        call    str_len
        mov     rdx, rdi
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        IS      "none"
        mov     eax, POOL_NONE
        je      .set
        IS      "mean"
        mov     eax, POOL_MEAN
        je      .set
        IS      "cls"
        mov     eax, POOL_FIRST
        je      .set
        IS      "last"
        mov     eax, POOL_LAST
        je      .set
        IS      "rank"
        mov     eax, POOL_RANK
        je      .set
        DIE     "--pooling is one of these: none, mean, cls, last, rank"
.set:
        mov     [em_pool], eax
.rerank:
        cmp     dword [opt_rerank], 0
        je      .from
        mov     dword [em_pool], POOL_RANK
.from:
        mov     eax, [em_pool]
        mov     [em_from], eax
        cmp     eax, POOL_RANK
        ja      .unknown
        jb      .ret
        KEY_INT ".classifier.pooling_type", em_from, [rc_cls_from]
        cmp     dword [em_from], POOL_MEAN
        je      .act
        mov     eax, POOL_LAST
        mov     ecx, POOL_FIRST         ; where all tokens see each other, the first one speaks for the text
        cmp     dword [rc_both], 0
        cmovne  eax, ecx
        mov     [em_from], eax
.act:
        mov     eax, [rc_cls_act]
        dec     eax
        mov     [em_act], eax
        LSTR    rdi, esi, ".classifier.activation"
        call    kv_arch
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_text
        mov     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rax
        IS      "tanh"
        mov     eax, -1
        je      .act_set
        IS      "gelu"
        mov     eax, ACT_GELU_ERF
        je      .act_set
        IS      "silu"
        mov     eax, ACT_SILU
        jne     .unknown
.act_set:
        mov     [em_act], eax
.ret:
        ret
.unknown:
        DIE     "how this model makes one vector for a text is not known here"

; The head: operations behind the plan, for the vector in the first column of B_T (or for all columns, when
; there is one for every token)
head_build:
        SAVE    rbx, r12, r13, r14
        call    embed_settings
        xor     r14d, r14d              ; it belongs to no layer
        mov     rax, [plan_end]
        mov     [em_head], rax
        mov     r12d, REF(B_T, 0)       ; where the vector is,
        mov     r13d, [rc_vector]       ;   and its floats
        test    r13d, r13d
        cmovz   r13d, [hp_embd]
        mov     [em_in], r13d
        cmp     dword [em_pool], POOL_RANK
        jne     .vectors

        lea     rbx, [model_slots + G_CLS]
        cmp     qword [rbx+SL.w], 0
        je      .labels
        call    .matrix
        mov     edi, [em_act]
        test    edi, edi
        js      .tanh
        mov     esi, r12d
        mov     ecx, r13d
        call    e_act
        jmp     .norm
.tanh:
        lea     rdi, [c_softcap]
        mov     esi, r12d
        xor     edx, edx
        mov     ecx, r13d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
.norm:
        lea     rdi, [model_slots + G_CLS_NORM]
        cmp     qword [rdi+SL.w], 0
        je      .labels
        mov     esi, r12d
        mov     edx, r12d
        mov     ecx, r13d
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     dword [rax+OP.i], 1     ; a LayerNorm in all families
.labels:
        lea     rbx, [model_slots + G_CLS_OUT]
        call    .if_there
        ARCH_IS "qwen3"                 ; the two labels are yes and no
        je      .softmax
        ARCH_IS "qwen3vl"
        jne     .built
.softmax:
        lea     rdi, [c_softmax]
        mov     esi, r12d
        xor     edx, edx
        mov     ecx, r13d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        jmp     .built

.vectors:
        ARCH_IS "qwen35"                ; there this one makes the vector of every token
        jne     .dense
        lea     rbx, [model_slots + G_CLS_OUT]
        call    .if_there
.dense:
        lea     rbx, [model_slots + G_DENSE_2]
        call    .if_there
        lea     rbx, [model_slots + G_DENSE_3]
        call    .if_there
.built:
        mov     [em_width], r13d
        cmp     r12d, REF(B_T, 0)
        je      .in_place
        lea     rdi, [c_copy]
        mov     esi, REF(B_T, 0)
        mov     edx, r12d
        mov     ecx, r13d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
.in_place:
        mov     rax, [plan_end]
        mov     [em_head_end], rax
        mov     rax, [em_head]          ; for the scores of tokens it is not needed
        mov     [plan_end], rax
        mov     edi, [em_in]
        lea     rdi, [rdi*4+128]
        call    mem_alloc
        add     rax, 63
        and     rax, -64
        mov     [em_sum], rax
        RESTORE rbx, r12, r13, r14
        ret
.if_there:
        cmp     qword [rbx+SL.w], 0
        jne     .matrix
        ret
.matrix:                                ; the matrix in the slot rbx: the result goes into the other buffer
        mov     esi, r12d
        mov     edx, r13d
        call    g_begin
        xor     r12d, REF(B_T, 0) ^ REF(B_S, 0)
        mov     rdi, rbx
        mov     rax, [rbx+SL.w]
        mov     r13d, [rax+TN.ne1]
        mov     esi, r12d
        mov     edx, r13d
        call    g_slot
        jmp     g_run

c_softmax:                              ; a = its probabilities
        AT      rdi, to
        mov     esi, [r15+OP.n]
        jmp     [k_softmax]

; ---- from tokens to numbers --------------------------------------------------------

; A text as numbers.  rdi = tokens, esi = how many (1 to n_ctx), rdx = room for em_width floats, or for that many
; for every token with POOL_NONE -> eax = vectors, 0 = it was stopped
embed_run:
        cmp     dword [rc_seq], 0
        je      .can
        DIE     "this model reads a text to write another one, it does not make vectors"
.can:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     r14, rdx
        xor     r15d, r15d              ; vectors
        xor     ebx, ebx                ; tokens read
        xor     edi, edi
        call    cache_rewind
        mov     rax, [region_now]
        call    lora_first
        cmp     dword [em_from], POOL_MEAN
        jne     .batch
        mov     rdi, [em_sum]
        mov     ecx, [em_in]
        xor     eax, eax
        rep     stosd
.batch:
        mov     ebp, r13d
        sub     ebp, ebx
        jz      .read
        cmp     ebp, [n_batch]
        jbe     .wanted
        mov     ebp, [n_batch]
.wanted:
        mov     eax, [em_from]
        mov     edx, DO_VECTORS
        cmp     eax, POOL_FIRST
        jb      .go
        mov     edx, DO_FIRST
        je      .go
        mov     edx, DO_KEEP            ; the last one: only of the last batch
        lea     ecx, [rbx+rbp]
        cmp     ecx, r13d
        jb      .go
        mov     edx, DO_VECTOR
.go:
        lea     rdi, [r12+rbx*4]
        mov     esi, ebp
        add     ebx, ebp
        call    decode
        mov     eax, [em_from]
        cmp     eax, POOL_FIRST
        je      .read                   ; it knows nothing of the tokens that follow, or was read with all of them
        ja      .tell
        cmp     eax, POOL_MEAN
        je      .mean
        call    head_run                ; a vector for every token
        xor     ebp, ebp
.column:
        mov     eax, ebp
        call    embed_column
        mov     rsi, rax
        mov     rdi, r14
        mov     ecx, [em_width]
        rep     movsd
        mov     r14, rdi
        inc     r15d
        inc     ebp
        cmp     ebp, [d_cols]
        jb      .column
        jmp     .tell
.mean:
        xor     ebp, ebp
.sum:
        mov     eax, ebp
        call    embed_column
        mov     rsi, rax
        mov     rdi, [em_sum]
        mov     ecx, [em_in]
        movss   xmm0, [f_one]
        cvtsi2ss xmm1, r13d
        divss   xmm0, xmm1
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [d_cols]
        jb      .sum
.tell:
        mov     rax, [eval_tell]
        test    rax, rax
        jz      .stopped
        mov     edi, ebx
        mov     esi, r13d
        call    rax
.stopped:
        cmp     dword [stop_flag], 0
        je      .batch
        xor     r15d, r15d
        jmp     .done

.read:
        cmp     dword [em_from], POOL_NONE
        je      .done
        xor     eax, eax                ; the one vector goes to the first column,
        call    embed_column
        mov     rdi, rax
        mov     rsi, [em_sum]
        cmp     dword [em_from], POOL_MEAN
        je      .place
        xor     eax, eax
        cmp     dword [d_cols], 1
        cmova   eax, [d_pick]
        call    embed_column
        mov     rsi, rax
.place:
        cmp     rdi, rsi
        je      .placed
        mov     ecx, [em_in]
        rep     movsd
.placed:
        mov     dword [d_cols], 1       ;   and through the head
        mov     dword [d_first], 0
        call    head_run
        xor     eax, eax
        call    embed_column
        mov     rsi, rax
        mov     rdi, r14
        mov     ecx, [em_width]
        rep     movsd
        inc     r15d
.done:
        mov     eax, r15d
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

embed_column:                           ; eax = column -> rax = its place in B_T; keeps the other registers
        push    rdx
        mov     edx, [bufs + B_T*BF_size + BF.stride]
        imul    rax, rdx
        add     rax, [bufs + B_T*BF_size + BF.ptr]
        pop     rdx
        ret

head_run:                               ; the head, for d_cols columns
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, [em_head]
        mov     r13, [em_head_end]
        call    plan_run
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Vectors are compared by their direction, so all get the same length.  rdi = numbers, esi = how many, edx = what
; becomes 1: 2 the length, 1 the sum of all sizes, p the p-th root of the sum of their p-th powers; 0: the
; largest number becomes 32760; -1: nothing is changed
vector_norm:
        SAVE    rbx, r12, r13, r14
        sub     rsp, 8
        mov     rbx, rdi
        mov     r12d, esi
        mov     r13d, edx
        cmp     edx, -1
        je      .ret
        mov     qword [rsp], 0
        xor     r14d, r14d
.next:
        movss   xmm0, [rbx+r14*4]
        cmp     r13d, 2
        jne     .size
        mulss   xmm0, xmm0
        cvtss2sd xmm0, xmm0
        jmp     .add
.size:
        movd    eax, xmm0
        and     eax, 0x7FFFFFFF
        jz      .step
        movd    xmm0, eax
        cvtss2sd xmm0, xmm0
        test    r13d, r13d
        jz      .largest
        cvtsi2sd xmm1, r13d
        call    pow_d
.add:
        addsd   xmm0, [rsp]
        jmp     .set
.largest:
        maxsd   xmm0, [rsp]
.set:
        movsd   [rsp], xmm0
.step:
        inc     r14d
        cmp     r14d, r12d
        jb      .next
        movsd   xmm0, [rsp]
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .factor                 ; nothing but zeros: they stay so
        cmp     r13d, 2
        jne     .not_two
        sqrtsd  xmm0, xmm0
        jmp     .divide
.not_two:
        test    r13d, r13d
        jnz     .root
        divsd   xmm0, [d_int16]
        jmp     .divide
.root:
        movsd   xmm1, [m_one]
        cvtsi2sd xmm2, r13d
        divsd   xmm1, xmm2
        call    pow_d
.divide:
        movsd   xmm1, [m_one]
        divsd   xmm1, xmm0
.factor:
        cvtsd2ss xmm1, xmm1
        xor     r14d, r14d
.scale:
        movss   xmm0, [rbx+r14*4]
        mulss   xmm0, xmm1
        movss   [rbx+r14*4], xmm0
        inc     r14d
        cmp     r14d, r12d
        jb      .scale
.ret:
        add     rsp, 8
        RESTORE rbx, r12, r13, r14
        ret

section .rdata
        align   8, db 0
d_int16:        dq 32760.0
d_near:         dq 0.999999
%macro TEN 1
        dq      1.0e%1
%endmacro
TENS_FIRST      equ -55
tens:                                   ; powers of ten
%assign ten_n TENS_FIRST
%rep 111
        TEN     %[ten_n]
  %assign ten_n ten_n + 1
%endrep
section CODE

; ---- numbers as text ---------------------------------------------------------------

; A float with as few digits as it takes to read the same one back.  xmm0 = the float
put_f32:
        SAVE    rbx, rbp, r12, r13, r14
        movd    r12d, xmm0
        mov     eax, r12d
        and     eax, 0x7FFFFFFF
        cmp     eax, 0x7F800000
        jb      .number
        PUT     "null"                  ; JSON has no word for it
        jmp     put_float.ret
.number:
        btr     r12d, 31
        jnc     .positive
        mov     dil, '-'
        call    put_char
.positive:
        test    r12d, r12d
        jnz     .not_zero
        PUT     "0.0"
        jmp     put_float.ret
.not_zero:
        movd    xmm0, r12d
        cvtss2sd xmm0, xmm0
        ; how far away a number may be that is still read as this float: half of the way to its neighbour
        mov     eax, r12d
        shr     eax, 23
        mov     ecx, 1
        cmp     eax, ecx
        cmovb   eax, ecx                ; the smallest ones lie as far apart as the next larger ones
        je      .gap
        test    r12d, 0x7FFFFF
        jnz     .gap
        dec     eax                     ; below a power of two they lie closer together
.gap:
        add     eax, 1023 - 127 - 24
        shl     rax, 52
        movq    xmm5, rax
        mulsd   xmm5, [d_near]
        ; the power of ten of the first digit
        movq    rax, xmm0
        shr     rax, 52
        sub     eax, 1023
        imul    eax, eax, 1233          ; times 0.30103, the logarithm of 2: right, or one too small
        sar     eax, 12
        movsxd  rbp, eax
        lea     r8, [tens]
        ucomisd xmm0, [r8+rbp*8+(1-TENS_FIRST)*8]
        jb      .power
        inc     rbp
.power:
        mov     ebx, 9                  ; nine digits are always enough
        call    .digits
        mov     r13, rax
.shorter:
        cmp     ebx, 1
        je      .one
        dec     ebx
        call    .digits
        ucomisd xmm2, xmm5
        ja      .longer
        mov     r13, rax
        jmp     .shorter
.longer:
        inc     ebx
        jmp     put_float.found
.one:
        cmp     r13d, 10                ; a power of ten that is a little above the number
        jne     put_float.found
        mov     r13d, 1
        inc     ebp
        jmp     put_float.found
.digits:                                ; xmm0 with ebx digits -> rax = them, xmm2 = how much that differs
        lea     ecx, [rbx-1]
        sub     ecx, ebp
        movsxd  rcx, ecx
        movsd   xmm1, xmm0
        mulsd   xmm1, [r8+rcx*8-TENS_FIRST*8]
        cvtsd2si rax, xmm1
        cvtsi2sd xmm2, rax
        neg     rcx
        mulsd   xmm2, [r8+rcx*8-TENS_FIRST*8]
        subsd   xmm2, xmm0
        movq    rcx, xmm2
        btr     rcx, 63
        movq    xmm2, rcx
        ret

put_vector:                             ; rdi = floats, esi = how many: [1.5,-0.25]
        SAVE    r12, r13
        mov     r12, rdi
        mov     r13d, esi
        mov     dil, '['
        call    put_char
.next:
        movss   xmm0, [r12]
        call    put_f32
        add     r12, 4
        dec     r13d
        jz      .end
        mov     dil, ','
        call    put_char
        jmp     .next
.end:
        mov     dil, ']'
        call    put_char
        RESTORE r12, r13
        ret

put_base64:                             ; rdi = bytes, esi = how many
        SAVE    rbx, rbp, r12, r13
        mov     r12, rdi
        mov     r13d, esi
.next:
        test    r13d, r13d
        jz      .ret
        xor     ebx, ebx                ; three bytes, the first one on top
        mov     ebp, 3
.byte:
        shl     ebx, 8
        dec     r13d
        js      .none
        mov     bl, [r12]
        inc     r12
.none:
        dec     ebp
        jnz     .byte
        mov     ebp, 4                  ; four times six bits
.letter:
        mov     eax, ebx
        shl     ebx, 6
        shr     eax, 18
        and     eax, 63
        lea     rdx, [letters64]
        mov     dil, [rdx+rax]
        lea     eax, [rbp+r13]          ; those behind the last byte
        cmp     eax, 1
        jge     .put
        mov     dil, '='
.put:
        call    put_char
        dec     ebp
        jnz     .letter
        test    r13d, r13d
        jns     .next
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
section .rdata
letters64:      db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
section CODE

; ---- requests ----------------------------------------------------------------------

h_embedding:                            ; POST /embedding, /embeddings
        xor     edx, edx
        jmp     h_embeddings.both
h_embeddings:                           ; POST /v1/embeddings
        mov     edx, 1
.both:
        lea     rax, [embed_read]
        lea     rsi, [embed_write]
        jmp     embed_request

h_rerank:                               ; POST /v1/rerank
        mov     edx, 1
        lea     rax, [rerank_read]
        lea     rsi, [rerank_write]

; rax = function that fills em_texts, rsi = function that writes the answer (both get rdi = LS of the request, and
; have engine and desk), edx = em_form
embed_request:
        SAVE    r12, r13, r14, r15
        mov     r12, rax
        mov     r13, rsi
        mov     r14d, edx
        call    engine_take
        mov     rdi, [rbx+CN.sock]
        call    plat_gone               ; perhaps nobody waits for it any more
        test    eax, eax
        jnz     .leave
        mov     [rq_conn], rbx
        mov     dword [rq_kind], RK_OWN
        mov     [em_form], r14d
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rax, r12
        mov     rdi, [rbx+CN.json]
        call    try
        test    ecx, ecx
        jz      .failed
        call    desk_leave
        call    embed_longest           ; does one of them not fit?
        cmp     eax, [n_ctx]
        ja      .too_long

        mov     dword [stop_flag], 0
        lea     rax, [embed_tell]
        mov     [eval_tell], rax
        call    plat_time_us
        mov     r12, rax
        mov     r14, [em_texts]
        mov     r15d, [em_count]
.next:
        mov     rdi, r14
        call    embed_text
        jz      .stopped
        call    check_gone
        cmp     dword [stop_flag], 0
        jne     .stopped
        add     r14, EP_size
        dec     r15d
        jnz     .next
        mov     qword [eval_tell], 0

        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rdi, r12
        call    embed_speed
        mov     rax, r13
        mov     rdi, [rbx+CN.json]
        call    try
        test    ecx, ecx
        jz      .failed
        call    desk_leave
        SAVE    rax, rdx
        call    engine_leave            ; the next one may begin while this one is sent
        RESTORE rsi, rdx
        mov     edi, 200
        call    answer_json
        jmp     .ret
.too_long:
        mov     [turn_count], eax
        call    answer_too_long
        jmp     .leave
.failed:
        call    answer_failed
        jmp     .leave
.stopped:
        mov     qword [eval_tell], 0
.leave:
        call    engine_leave
.ret:
        RESTORE r12, r13, r14, r15
        ret

embed_tell:                             ; after every batch of tokens
        SAVE    rbx
        mov     rbx, [rq_conn]
        call    check_gone
        RESTORE rbx
        ret

embed_longest:                          ; -> eax = tokens of the longest text of em_texts; em_tokens = of all
        mov     rdx, [em_texts]
        mov     ecx, [em_count]
        xor     eax, eax
        mov     [em_tokens], eax
.next:
        mov     r8d, [rdx+EP.n]
        add     [em_tokens], r8d
        cmp     eax, r8d
        cmovb   eax, r8d
        add     rdx, EP_size
        dec     ecx
        jnz     .next
        ret

embed_text:                             ; rdi = EP: gets its numbers -> ZF set: it was stopped
        SAVE    rbx
        mov     rbx, rdi
        mov     rdi, [rbx+EP.tokens]
        mov     esi, [rbx+EP.n]
        mov     rdx, [rbx+EP.out]
        call    embed_run
        mov     [rbx+EP.got], eax
        test    eax, eax
        jz      .ret
        mov     ecx, [em_pool]          ; those of single tokens and scores stay as they are
        cmp     ecx, POOL_NONE
        je      .good
        cmp     ecx, POOL_RANK
        je      .good
        mov     rdi, [rbx+EP.out]
        mov     esi, [em_width]
        mov     edx, [em_norm]
        call    vector_norm
.good:
        or      eax, 1
.ret:
        RESTORE rbx
        ret

embed_speed:                            ; rdi = when it began: a line about it
        push    rdi
        call    log_on
        PRINT   "["
        mov     edi, [em_count]
        call    out_dec
        PRINT   " text"
        cmp     dword [em_count], 1
        je      .one
        PRINT   "s"
.one:
        PRINT   ", "
        mov     edi, [em_tokens]
        call    out_dec
        PRINT   " tokens, "
        call    plat_time_us
        mov     rsi, rax
        pop     rax
        sub     rsi, rax
        mov     edi, [em_tokens]
        call    show_speed.rate
        PRINT   " per second]", 10
        jmp     log_off

; Room for em_count texts, in the arena
texts_new:
        mov     edi, [em_count]
        imul    rdi, rdi, EP_size
        call    ar_alloc
        mov     [em_texts], rax
        ret

; The next text: rax = its tokens, edx = how many, r14 = EP -> r14 = the next one
texts_add:
        test    edx, edx
        jnz     .some
        DIE     "an input is empty"
.some:
        mov     [r14+EP.tokens], rax
        mov     [r14+EP.n], edx
        mov     edi, 1
        cmp     dword [em_from], POOL_NONE
        cmove   edi, edx
        mov     eax, [em_width]
        imul    rdi, rax
        lea     rdi, [rdi*4+64]
        call    ar_alloc
        mov     [r14+EP.out], rax
        add     r14, EP_size
        ret

embed_read:                             ; rdi = LS of a request for vectors
        SAVE    r12, r13, r14, r15
        mov     r12, rdi
        call    request_model
        cmp     dword [rc_seq], 0
        jne     .writes_only
        mov     eax, [em_pool]
        cmp     eax, POOL_RANK
        je      .scores_only
        test    eax, eax
        jnz     .field
        cmp     dword [em_form], 0
        jne     .no_pooling
.field:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "input"
        test    eax, eax
        jnz     .given
        mov     dword [em_form], 0      ; this name is not OpenAI's
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "content"
        test    eax, eax
        jz      .nothing
.given:
        mov     r13, rax
        mov     r14, rdx
        mov     dword [em_packed], 0
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "encoding_format"
        test    eax, eax
        jz      .norm
        cmp     eax, V_STR
        jne     .strange_form
        mov     rsi, rax
        IS      "float"
        je      .norm
        IS      "base64"
        jne     .strange_form
        mov     dword [em_packed], 1
.norm:
        mov     eax, [opt_norm]
        mov     [em_norm], eax
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "embd_normalize"
        cmp     eax, V_INT
        jne     .norm_set
        mov     [em_norm], edx
.norm_set:
        cmp     dword [em_norm], -1
        jl      .strange_norm

        ; a list with a number in it is one text, any other list has several
        mov     rax, r13
        mov     rdx, r14
        cmp     eax, V_LIST
        jne     .one
        mov     ecx, [rdx+LS.n]
        mov     rsi, [rdx+LS.at]
        test    ecx, ecx
        jz      .empty
.look:
        cmp     dword [rsi], V_INT
        je      .one
        add     rsi, 16
        dec     ecx
        jnz     .look
        mov     r15d, [rdx+LS.n]
        mov     r13, [rdx+LS.at]
        mov     [em_count], r15d
        call    texts_new
        mov     r14, rax
.several:
        mov     rax, [r13]
        mov     rdx, [r13+8]
        call    .tokens
        call    texts_add
        add     r13, 16
        dec     r15d
        jnz     .several
        jmp     .ret
.one:
        mov     dword [em_count], 1
        push    r14
        call    texts_new
        mov     r14, rax
        mov     rax, r13
        pop     rdx
        call    .tokens
        call    texts_add
.ret:
        RESTORE r12, r13, r14, r15
        ret
.tokens:                                ; rax, rdx = a text, a list of tokens and texts, or an object with one of these
        cmp     eax, V_DICT
        jne     given_tokens
        push    rdx
        mov     esi, V_DICT
        FIELD   "prompt_string"
        pop     rcx
        test    eax, eax
        jnz     given_tokens
        mov     esi, V_DICT
        mov     rdx, rcx
        FIELD   "content"               ; as in a message: {"content": [{"type": "text", "text": "..."}]}
        cmp     eax, V_LIST
        jne     given_tokens.wrong
        SAVE    r12, r13
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        SB_BEGIN
.content:
        dec     r13d
        js      .joined
        cmp     dword [r12], V_DICT
        jne     given_tokens.wrong
        mov     esi, V_DICT
        mov     rdx, [r12+8]
        FIELD   "text"
        cmp     eax, V_STR
        jne     .no_text
        mov     rdi, rdx
        mov     rsi, rax
        shr     rsi, 32
        call    put
        add     r12, 16
        jmp     .content
.no_text:
        mov     dword [rbx+CN.status], 501
        DIE     "only texts can be turned into vectors here, no pictures or sound"
.joined:
        SB_END
        RESTORE r12, r13
        jmp     given_tokens
.scores_only:
        DIE     "this model gives scores and no vectors: use /v1/rerank"
.writes_only:
        mov     dword [rbx+CN.status], 501
        DIE     "this model reads a text to write another one, it does not make vectors"
.no_pooling:
        DIE     "the model file does not say how one vector is made of those of the tokens: ", \
                "start with --pooling mean, cls or last, or use /embedding, which gives a vector for every token"
.nothing:
        DIE     "'input' is missing: a text, a list of texts, or a list of tokens"
.empty:
        DIE     "'input' is an empty list"
.strange_form:
        DIE     "encoding_format is either float or base64"
.strange_norm:
        DIE     "embd_normalize is -1 (nothing), 0 (16-bit integers), 1, 2 (usual), or a higher power"

; A prompt as tokens, in the arena.  rax, rdx = a text, or a list of tokens and texts; what the vocabulary wants in
; front of a text and behind it is there, too -> rax = tokens, edx = how many
given_tokens:
        cmp     eax, V_STR
        jne     .list
        mov     r8d, 1                  ; marks in it count as tokens
        mov     r9d, 1
        jmp     tokens_of
.list:
        cmp     eax, V_LIST
        jne     .wrong
        SAVE    r12, r13, r14, r15
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        mov     r15d, r13d
        mov     rsi, r12
        xor     edi, edi                ; room
.room:
        dec     r15d
        js      .sized
        inc     rdi
        cmp     dword [rsi], V_STR
        jne     .room_next
        mov     eax, [rsi+4]
        lea     rdi, [rdi+rax*2+4]
        add     rdi, rax
.room_next:
        add     rsi, 16
        jmp     .room
.sized:
        lea     rdi, [rdi*4+16]
        call    ar_alloc
        mov     r14, rax
        push    rax
        mov     r15d, 1                 ; the first part
.next:
        dec     r13d
        js      .done
        mov     rax, [r12]
        mov     rdx, [r12+8]
        add     r12, 16
        cmp     eax, V_STR
        je      .text
        cmp     eax, V_INT
        jne     .wrong
        mov     ecx, [hp_vocab]
        cmp     rdx, rcx
        jae     .unknown
        mov     [r14], edx
        add     r14, 4
        jmp     .part_done
.text:
        mov     r8d, 1
        mov     r9d, r15d
        call    tokens_of
        mov     rsi, rax
        mov     rdi, r14
        mov     ecx, edx
        rep     movsd
        mov     r14, rdi
.part_done:
        xor     r15d, r15d
        jmp     .next
.done:
        pop     rax
        mov     rdx, r14
        sub     rdx, rax
        shr     rdx, 2
        RESTORE r12, r13, r14, r15
        ret
.wrong:
        DIE     "a prompt has to be a text, or a list of tokens and texts"
.unknown:
        DIE     "the prompt has a token that the model does not know"

embed_write:                            ; the vectors as an answer
        SAVE    r12, r13, r14
        mov     r12, [em_texts]
        xor     r13d, r13d
        SB_BEGIN
        cmp     dword [em_form], 0
        je      .own
        PUT     '{"model":'
        mov     rsi, [rq_model]
        mov     rdx, [rq_model+8]
        call    put_text
        PUT     ',"object":"list",'
        call    put_embed_usage
        PUT     ',"data":['
.vector:
        PUT     '{"embedding":'
        mov     rdi, [r12+EP.out]
        mov     esi, [em_width]
        cmp     dword [em_packed], 0
        jne     .packed
        call    put_vector
        jmp     .index
.packed:
        shl     esi, 2
        SAVE    rdi, rsi
        PUT     '"'
        RESTORE rdi, rsi
        call    put_base64
        PUT     '"'
.index:
        PUT     ',"index":'
        mov     edi, r13d
        call    put_int
        PUT     ',"object":"embedding"'
        cmp     dword [em_packed], 0
        je      .plain
        PUT     ',"encoding_format":"base64"'
.plain:
        PUT     '}'
        call    .step
        jb      .vector
        PUT     ']}'
        jmp     .end
.own:
        PUT     '['
.text:
        PUT     '{"index":'
        mov     edi, r13d
        call    put_int
        PUT     ',"embedding":'
        mov     rdi, r12
        call    put_vectors
        PUT     '}'
        call    .step
        jb      .text
        PUT     ']'
.end:
        SB_END
        RESTORE r12, r13, r14
        ret
.step:                                  ; the next text -> CF set: there is one, and a comma in front of it
        add     r12, EP_size
        inc     r13d
        cmp     r13d, [em_count]
        jae     .step_ret
        PUT     ','
        stc
.step_ret:
        ret

put_vectors:                            ; rdi = EP: a list of all its vectors
        SAVE    r12, r13, r14
        mov     r12, [rdi+EP.out]
        mov     r13d, [rdi+EP.got]
        PUT     '['
.next:
        mov     rdi, r12
        mov     esi, [em_width]
        lea     r12, [r12+rsi*4]
        call    put_vector
        dec     r13d
        jz      .end
        PUT     ','
        jmp     .next
.end:
        PUT     ']'
        RESTORE r12, r13, r14
        ret

put_embed_usage:
        PUT     '"usage":{"prompt_tokens":'
        mov     edi, [em_tokens]
        call    put_int
        PUT     ',"total_tokens":'
        mov     edi, [em_tokens]
        call    put_int
        PUT     '}'
        ret

; ---- question and document ----------------------------------------------------------

; Two forms: {"query", "documents", "top_n"} -> {"results": [...]} as Jina has it, and
; {"query", "texts", "return_text"} -> [...] as Text Embeddings Inference
rerank_read:
        SAVE    r12, r13, r14, r15
        mov     r12, rdi
        call    request_model
        cmp     dword [em_pool], POOL_RANK
        jne     .no_scores
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "query"
        test    eax, eax
        jz      .no_query
        call    rerank_part
        push    rax
        push    rdx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "texts"
        test    eax, eax
        jz      .documents
        mov     dword [em_form], 0
.documents:
        SAVE    rax, rdx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "documents"
        RESTORE rcx, r8
        test    eax, eax
        jnz     .list
        mov     rax, rcx
        mov     rdx, r8
.list:
        cmp     eax, V_LIST
        jne     .no_documents
        mov     r15d, [rdx+LS.n]
        test    r15d, r15d
        jz      .no_documents
        mov     [em_docs], rdx
        mov     r13, [rdx+LS.at]
        mov     [em_count], r15d
        mov     [em_most], r15d
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "top_n"
        cmp     eax, V_INT
        jne     .all
        test    rdx, rdx
        js      .strange_n
        cmp     rdx, r15
        cmova   edx, r15d
        mov     [em_most], edx
.all:
        call    texts_new
        mov     r14, rax
.next:
        mov     rax, [r13]
        mov     rdx, [r13+8]
        call    rerank_part
        mov     [r13], rax              ; it may be asked for again
        mov     [r13+8], rdx
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        call    rerank_tokens
        call    texts_add
        add     r13, 16
        dec     r15d
        jnz     .next
        add     rsp, 16
        RESTORE r12, r13, r14, r15
        ret
.no_scores:
        mov     dword [rbx+CN.status], 501
        DIE     "this model does not judge documents: take one that was made for reranking (or start with --reranking)"
.no_query:
        DIE     "'query' is missing: the question"
.no_documents:
        DIE     "'documents' is missing: a list of texts"
.strange_n:
        DIE     "'top_n' has to be 0 or more"

rerank_part:                            ; rax, rdx = a text, or {"text": one or several} -> rax, rdx = the text
        cmp     eax, V_STR
        je      .ret
        cmp     eax, V_DICT
        jne     .wrong
        push    rdx
        mov     esi, V_DICT
        FIELD   "image"
        pop     rdx
        test    eax, eax
        jnz     .picture
        mov     esi, V_DICT
        FIELD   "text"
        cmp     eax, V_STR
        je      .ret
        cmp     eax, V_LIST
        jne     .wrong
        SAVE    r12, r13
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        SB_BEGIN
.next:
        dec     r13d
        js      .joined
        cmp     dword [r12], V_STR
        jne     .wrong
        mov     rdi, [r12+8]
        mov     esi, [r12+4]
        add     r12, 16
        call    put
        jmp     .next
.joined:
        SB_END
        RESTORE r12, r13
.ret:
        ret
.wrong:
        DIE     "question and documents have to be texts, or objects with a text"
.picture:
        mov     dword [rbx+CN.status], 501
        DIE     "pictures cannot be judged here"

; What the model reads.  rsi, rdx = question, rcx, r8 = document -> rax = tokens in the arena, edx = how many
rerank_tokens:
        SAVE    r12, r13, r14, r15
        mov     r12, rcx
        mov     r13, r8
        cmp     dword [em_template], V_STR
        je      .template
        mov     rax, rsi
        xor     r8d, r8d                ; marks in them are only text
        xor     r9d, r9d
        call    tokens_of
        mov     r14, rax
        mov     r15d, edx
        mov     rax, r12
        mov     rdx, r13
        xor     r8d, r8d
        xor     r9d, r9d
        call    tokens_of
        mov     r12, rax
        mov     r13d, edx
        lea     edi, [r13+r15+4]
        shl     rdi, 2
        call    ar_alloc                ; begin, question, end, separator, document, end
        push    rax
        mov     rdi, rax
        mov     eax, [tok_bos]
        mov     ecx, [add_bos]
        call    .mark
        mov     rsi, r14
        mov     ecx, r15d
        rep     movsd
        call    .end
        mov     eax, [tok_sep]
        mov     ecx, [add_sep]
        call    .mark
        mov     rsi, r12
        mov     ecx, r13d
        rep     movsd
        call    .end
        pop     rax
        mov     rdx, rdi
        sub     rdx, rax
        shr     rdx, 2
        jmp     .ret
.end:
        mov     eax, [tok_eos]
        test    eax, eax
        cmovs   eax, [tok_sep]
        mov     ecx, [add_eos]
.mark:                                  ; eax = token, ecx = 1: it is wanted
        test    ecx, ecx
        jz      .mark_ret
        test    eax, eax
        js      .mark_ret
        stosd
.mark_ret:
        ret

.template:                              ; "... {query} ... {document} ..."
        call    guard_text
        mov     r14, rax
        mov     r15, rdx
        mov     rsi, r12
        mov     rdx, r13
        call    guard_text
        mov     r12, rax
        mov     r13, rdx
        SAVE    rbx, rbp
        mov     rbx, [em_template+8]
        mov     ebp, [em_template+4]
        add     rbp, rbx
        SB_BEGIN
.letter:
        cmp     rbx, rbp
        jae     .written
        mov     rdx, rbp
        sub     rdx, rbx
        cmp     byte [rbx], '{'
        jne     .plain
        cmp     rdx, 7
        jb      .plain
        mov     eax, [rbx]
        cmp     eax, "{que"
        jne     .not_query
        mov     eax, [rbx+3]
        cmp     eax, "ery}"
        jne     .plain
        add     rbx, 7
        mov     rdi, r15
        mov     rsi, r14
        jmp     .insert
.not_query:
        cmp     rdx, 10
        jb      .plain
        mov     rax, "{documen"
        cmp     [rbx], rax
        jne     .plain
        cmp     word [rbx+8], "t}"
        jne     .plain
        add     rbx, 10
        mov     rdi, r13
        mov     rsi, r12
.insert:
        shr     rsi, 32
        call    put
        jmp     .letter
.plain:
        mov     dil, [rbx]
        inc     rbx
        call    put_char
        jmp     .letter
.written:
        SB_END
        RESTORE rbx, rbp
        mov     r8d, 1 | 2
        xor     r9d, r9d
        call    tokens_of
.ret:
        RESTORE r12, r13, r14, r15
        ret

rerank_write:                           ; the scores as an answer, the best one first
        SAVE    r12, r13, r14, r15
        mov     r12, rdi
        SB_BEGIN
        cmp     dword [em_form], 0
        je      .own
        PUT     '{"model":'
        mov     rsi, [rq_model]
        mov     rdx, [rq_model+8]
        call    put_text
        PUT     ',"object":"list",'
        call    put_embed_usage
        PUT     ',"results":'
.own:
        FLAG    r12, "return_text", 0
        mov     r14d, eax
        PUT     '['
        xor     r13d, r13d              ; how many are written
.next:
        cmp     r13d, [em_most]
        jae     .end
        ; the best one that is left
        mov     rdx, [em_texts]
        mov     r15d, -1
        xor     ecx, ecx
.look:
        cmp     dword [rdx+EP.got], 0
        je      .look_next
        mov     rax, [rdx+EP.out]
        movss   xmm1, [rax]
        cmp     r15d, -1
        je      .better
        ucomiss xmm1, xmm0
        jbe     .look_next
.better:
        movss   xmm0, xmm1
        mov     r15d, ecx
.look_next:
        add     rdx, EP_size
        inc     ecx
        cmp     ecx, [em_count]
        jb      .look
        test    r13d, r13d
        jz      .first
        PUT     ','
.first:
        inc     r13d
        PUT     '{"index":'
        mov     edi, r15d
        call    put_int
        cmp     dword [em_form], 0
        je      .short
        PUT     ',"relevance'
        PUT     '_score":'
        jmp     .score
.short:
        PUT     ',"score":'
.score:
        imul    eax, r15d, EP_size
        add     rax, [em_texts]
        mov     dword [rax+EP.got], 0   ; it is taken
        mov     rax, [rax+EP.out]
        movss   xmm0, [rax]
        call    put_f32
        cmp     dword [em_form], 0
        jne     .close
        test    r14d, r14d
        jz      .close
        PUT     ',"text":'
        mov     rdx, [em_docs]
        mov     rdx, [rdx+LS.at]
        mov     eax, r15d
        shl     rax, 4
        mov     rsi, [rdx+rax]
        mov     rdx, [rdx+rax+8]
        call    put_text
.close:
        PUT     '}'
        jmp     .next
.end:
        PUT     ']'
        cmp     dword [em_form], 0
        je      .done
        PUT     '}'
.done:
        SB_END
        RESTORE r12, r13, r14, r15
        ret

; ---- on the command line -------------------------------------------------------------

EF_LINES        equ 0                   ; a line of numbers for every vector
EF_ARRAY        equ 1                   ; [[...],[...]]
EF_JSON         equ 2                   ; as OpenAI's server writes it

; freedom embed MODEL: a vector for every line of --prompt, or of what comes in.  A model that judges documents
; gives a score for every line "question<TAB>document"
embed_texts:
        mov     eax, [opt_norm]
        mov     [em_norm], eax
        xor     r13d, r13d              ; EF_*
        mov     rdi, [opt_vec_form]
        test    rdi, rdi
        jz      .form_known
        call    str_len
        test    eax, eax
        jz      .form_known
        mov     rdx, rdi
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        IS      "raw"
        je      .form_known
        inc     r13d                    ; EF_ARRAY
        IS      "array"
        je      .form_known
        inc     r13d                    ; EF_JSON
        IS      "json"
        je      .form_known
        DIE     "--embd-output-format is one of these: raw, array, json"
.form_known:
        lea     rax, [embed_nl]
        cmp     qword [opt_vec_cut], 0
        jne     .cut_known
        mov     [opt_vec_cut], rax
.cut_known:
        lea     rax, [embed_tab]
        cmp     qword [opt_pair_cut], 0
        jne     .pair_known
        mov     [opt_pair_cut], rax
.pair_known:
        call    plat_time_us
        mov     r15, rax
        xor     r12d, r12d              ; texts
        xor     ebp, ebp                ; tokens
        cmp     r13d, EF_JSON
        jne     .open_array
        PRINT   '{"object":"list","data":['
        jmp     .begin
.open_array:
        cmp     r13d, EF_ARRAY
        jne     .begin
        PRINT   '['
.begin:
        mov     r14, [opt_prompt]
        test    r14, r14
        jz      .from_input
.next:                                  ; r14 = what is left of the text
        mov     rdi, r14
        mov     rsi, [opt_vec_cut]
        call    embed_cut               ; -> rsi, rdx = the part before the mark, r14 = behind it, or 0
        call    embed_line
        test    r14, r14
        jnz     .next
        jmp     .end
.from_input:
        lea     rdi, [line_buf]
        mov     esi, 65536
        call    plat_read_line
        test    eax, eax
        js      .end
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        lea     rdx, [line_buf]
        call    embed_line
        jmp     .from_input
.end:
        cmp     r13d, EF_JSON
        jne     .close_array
        PRINT   ']}', 10
        jmp     .speed
.close_array:
        cmp     r13d, EF_ARRAY
        jne     .speed
        PRINT   ']', 10
.speed:
        mov     [em_count], r12d
        mov     [em_tokens], ebp
        mov     rdi, r15
        call    embed_speed
        xor     edi, edi
        jmp     plat_exit

; freedom embed MODEL --ids FILE --dump FILE: the vectors for the ebx numbers in tokens[], as they come out of the model
embed_test:
        test    ebx, ebx
        jz      .end
        mov     edi, 1
        cmp     dword [em_from], POOL_NONE
        cmove   edi, ebx
        imul    edi, [em_width]
        shl     rdi, 2
        mov     r12, rdi
        add     rdi, 64
        call    plat_alloc
        mov     r13, rax
        lea     rdi, [tokens]
        mov     esi, ebx
        mov     rdx, rax
        call    embed_run
        mov     rdi, [opt_dump]
        test    rdi, rdi
        jz      .end
        mov     rsi, r13
        mov     rdx, r12
        xor     ecx, ecx
        call    save_file
.end:
        xor     edi, edi
        jmp     plat_exit

section .rdata
embed_nl:       db 10, 0
embed_tab:      db 9, 0
section CODE

; rdi = text that ends in 0, rsi = a mark that ends in 0 -> rsi, rdx = the text up to the mark as a value,
; r14 = the text behind it, or 0 if there is no mark
embed_cut:
        mov     rdx, rdi
        xor     r14d, r14d
.look:
        cmp     byte [rdi], 0
        je      .end
        xor     ecx, ecx
.same:
        mov     al, [rsi+rcx]
        test    al, al
        jz      .found
        cmp     al, [rdi+rcx]
        jne     .look_next
        inc     ecx
        jmp     .same
.found:
        test    ecx, ecx
        jz      .look_next              ; an empty mark is found nowhere
        lea     r14, [rdi+rcx]
        jmp     .end
.look_next:
        inc     rdi
        jmp     .look
.end:
        mov     rsi, rdi
        sub     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        ret

embed_line:                             ; rsi, rdx = a text: its vectors are printed.  r12d, ebp count, r13d = EF_*
        mov     rax, rsi
        shr     rax, 32
        jz      .ret                    ; an empty line
        SAVE    rbx, r14, r15
        lea     rdi, [talk_arena]
        SAVE    rsi, rdx
        call    use_arena
        mov     dword [em_count], 1
        call    texts_new
        mov     r14, rax
        mov     rbx, rax
        RESTORE rsi, rdx
        cmp     dword [em_pool], POOL_RANK
        je      .pair
        mov     rax, rsi
        call    given_tokens
        jmp     .tokens
.pair:
        push    r14
        mov     rdi, rdx
        mov     rcx, rsi                ; the line ends in 0 only for the whole text
        shr     rcx, 32
        SAVE    rcx, rdx
        lea     rdi, [rcx+16]
        call    ar_alloc
        mov     rdi, rax
        RESTORE rcx, rsi
        push    rax
        rep     movsb
        pop     rdi
        mov     rsi, [opt_pair_cut]
        call    embed_cut
        test    r14, r14
        jz      .no_pair
        SAVE    rsi, rdx
        mov     rdi, r14
        call    str_len
        mov     rcx, rax
        shl     rcx, 32
        or      rcx, V_STR
        mov     r8, r14
        RESTORE rsi, rdx
        pop     r14
        call    rerank_tokens
.tokens:
        add     ebp, edx
        cmp     edx, [n_ctx]
        ja      .too_long
        call    texts_add
        mov     rdi, rbx
        call    embed_text
        jnz     .good
        mov     edi, 130                ; Ctrl+C
        jmp     plat_exit
.good:
        test    r12d, r12d
        jz      .first
        test    r13d, r13d
        jz      .first
        PRINT   ','
.first:
        SB_BEGIN
        cmp     r13d, EF_LINES
        je      .lines
        cmp     r13d, EF_ARRAY
        je      .array
        PUT     '{"object":"embedding","index":'
        mov     edi, r12d
        call    put_int
        PUT     ',"embedding":'
        cmp     dword [em_from], POOL_NONE
        je      .all
        mov     rdi, [rbx+EP.out]
        mov     esi, [em_width]
        call    put_vector
        jmp     .object_end
.all:
        mov     rdi, rbx
        call    put_vectors
.object_end:
        PUT     '}'
        jmp     .written
.array:
        cmp     dword [em_from], POOL_NONE
        jne     .one
        mov     rdi, rbx
        call    put_vectors
        jmp     .written
.one:
        mov     rdi, [rbx+EP.out]
        mov     esi, [em_width]
        call    put_vector
        jmp     .written
.lines:
        mov     r14, [rbx+EP.out]
.vector:
        mov     r15d, [em_width]
        cmp     dword [em_pool], POOL_RANK
        jne     .number
        mov     r15d, 1                 ; only the first one is the score
.number:
        movss   xmm0, [r14]
        call    put_f32
        add     r14, 4
        dec     r15d
        jz      .line_end
        mov     dil, ' '
        call    put_char
        jmp     .number
.line_end:
        mov     dil, 10
        call    put_char
        dec     dword [rbx+EP.got]
        jnz     .vector
.written:
        SB_END
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    out_str
        inc     r12d
        RESTORE rbx, r14, r15
.ret:
        ret
.too_long:
        DIE     "a text is longer than the context: --ctx-size N makes it larger"
.no_pair:
        DIE     "every line needs a question and a document, with a tab between them (or --cls-separator TEXT)"
