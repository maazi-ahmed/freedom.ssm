; ======================================================================
; lora.asm - LoRA adapters: small matrices that change what the large ones of a model give
; ======================================================================
;
; An adapter has two small matrices A and B for some of the matrices W of a model.  Instead of W x the model gets
; W x + s B (A x).  Both parts are calculated beside each other, so W stays as it is in the file, whatever kind of
; numbers it has; and every text can have its own s, 0 for "without", also when several texts are in one batch.
;
; The files are GGUF files as llama.cpp makes them (general.type = adapter): NAME.lora_a and NAME.lora_b for a tensor
; NAME.  They are read once, when the program starts: as floats, A with a row for each of its inner numbers, and B turned
; so that it has such rows too.

LORA_WORDS      equ 64                  ; texts of --lora and --lora-scaled

struc LA                                ; an adapter
  .path         resq 1                  ; text that ends in 0
  .arch         resq 1                  ; for which kind of models it is
  .arch_n       resd 1
  .pairs        resd 1                  ; how many LQ,
  .first        resq 1                  ;   and the first of them
  .task         resq 1                  ; what the file says about it: text that ends in 0, or 0
  .prefix       resq 1
endstruc

struc LQ                                ; the change of one tensor
  .name         resq 1                  ; the name of the tensor
  .nlen         resd 1
  .adapter      resd 1                  ; whose it is
  .tensor       resq 1                  ; TN in the model that is open
  .a            resq 1                  ; rank rows for every expert, of n_in floats
  .b            resq 1                  ;   and of n_out floats
  .a_step       resq 1                  ; bytes of a row
  .b_step       resq 1
  .n_in         resq 1
  .n_out        resq 1
  .experts      resq 1
  .rank         resd 1
  .factor       resd 1                  ; alpha / rank
  .used         resd 1                  ; 1 = the plan has it
  .words        resd 1                  ; 1 = it changes the rows for the words, token_embd
endstruc

section .bss
        alignb  8
lora_words      resq LORA_WORDS         ; what the options say
lora_kinds      resd LORA_WORDS         ;   1 = with numbers
lora_words_n    resd 1
opt_lora_wait   resd 1                  ; --lora-init-without-apply
lora_n          resd 1
lora_must       resd 1                  ; 1 = an error when they do not fit the model, 0 = then it is used without
lora_sum        resd 1                  ; a checksum of all of them
                resd 1
lora_list       resb LORA_MOST * LA_size
lora_scales     resd LORA_MOST          ; how much of each, when a request says nothing
lora_wish       resd LORA_MOST          ; ... for the next reply (seat_parts)
lora_wish_end:
lx_scratch      resq 1                  ; while a file is read
lx_tensor       resb TN_size
lj_pair         resq 1                  ; for job_lora_heads: LQ

section .mbss
        alignb  8
lora_state      resd 1                  ; of the model that is open: 0 = none, 1 = they fit, 2 = they do not
lora_moe_now    resd 1                  ; matrices of the experts that are changed

section CODE

; ---- the options --------------------------------------------------------------------

lora_option:                            ; rdi = value of --lora
        xor     edx, edx
        jmp     lora_scaled_option.add
lora_scaled_option:                     ; ... of --lora-scaled
        mov     edx, 1
.add:
        mov     eax, [lora_words_n]
        cmp     eax, LORA_WORDS
        jae     .ret
        inc     dword [lora_words_n]
        lea     rcx, [lora_words]
        mov     [rcx+rax*8], rdi
        lea     rcx, [lora_kinds]
        mov     [rcx+rax*4], edx
.ret:
        ret

lora_begin:                             ; before the first model is opened: reads the files
        cmp     dword [lora_words_n], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     ebx, ebx
.word:
        lea     rax, [lora_words]
        mov     r12, [rax+rbx*8]
        lea     rax, [lora_kinds]
        mov     r13d, [rax+rbx*4]
.part:                                  ; up to a comma
        xor     ecx, ecx
        xor     r14, r14                ; the last : in it
.find:
        mov     al, [r12+rcx]
        test    al, al
        jz      .there
        cmp     al, ','
        je      .there
        cmp     al, ':'
        jne     .step
        lea     r14, [r12+rcx]
.step:
        inc     ecx
        jmp     .find
.there:
        mov     ebp, ecx
        test    ecx, ecx
        jz      .next
        mov     eax, 0x3F800000     ; 1.0
        movd    xmm0, eax
        test    r13d, r13d
        jz      .scale_known
        test    r14, r14
        jz      .no_scale
        lea     rdi, [r14+1]
        call    parse_f32
        test    edx, edx
        jz      .no_scale
        lea     rax, [r12+rbp]
        cmp     rdi, rax
        jne     .no_scale
        mov     ecx, r14d
        sub     ecx, r12d
.scale_known:
        movd    r15d, xmm0
        mov     esi, ecx
        lea     edi, [rcx+8]            ; the path as a text of its own
        push    rsi
        push    rsi
        call    plat_alloc
        pop     rcx
        pop     rcx
        mov     rsi, r12
        mov     rdi, rax
        rep     movsb
        mov     rdi, rax
        cmp     dword [lora_n], LORA_MOST
        jae     .many
        mov     ecx, [lora_n]
        lea     rdx, [lora_scales]
        cmp     dword [opt_lora_wait], 0
        je      .apply
        xor     r15d, r15d
.apply:
        mov     [rdx+rcx*4], r15d
        call    lora_read
.next:
        add     r12, rbp
        cmp     byte [r12], 0
        je      .word_done
        inc     r12
        jmp     .part
.word_done:
        inc     ebx
        cmp     ebx, [lora_words_n]
        jb      .word
        mov     dword [lora_must], 1
        call    lora_reset
        RESTORE rbx, rbp, r12, r13, r14, r15
.ret:
        ret
.no_scale:
        DIE     "--lora-scaled needs FILE:NUMBER"
.many:
        DIE     "too many adapters"

lora_text:                              ; rdi, esi = text in the file -> rax = a copy that ends in 0
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, esi
        lea     edi, [rsi+8]
        call    plat_alloc
        mov     rdi, rax
        mov     rsi, rbx
        mov     ecx, r12d
        rep     movsb
        RESTORE rbx, r12
        ret

lora_key:                               ; rdi, esi = key -> rax = its text as a copy, 0 = there is none
        call    kv_find
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        jmp     lora_text
.ret:
        ret

; One more adapter.  rdi = path.  The variables of the model are used for its file, and empty afterwards
lora_read:
        SAVE    rbx, rbp, r12, r13, r14, r15
        imul    ebx, [lora_n], LA_size
        lea     rax, [lora_list]
        add     rbx, rax
        mov     [rbx+LA.path], rdi
        call    gguf_open
        LSTR    rdi, esi, "general.type"
        LSTR    rdx, ecx, "adapter"
        call    .must
        LSTR    rdi, esi, "adapter.type"
        LSTR    rdx, ecx, "lora"
        call    .must
        LSTR    rdi, esi, "adapter.alora.invocation_tokens"
        call    kv_find
        test    rax, rax
        jnz     .from_words
        LSTR    rdi, esi, "general.architecture"
        call    lora_key
        test    rax, rax
        jz      .no_adapter
        mov     [rbx+LA.arch], rax
        mov     rdi, rax
        call    str_len
        mov     [rbx+LA.arch_n], eax
        LSTR    rdi, esi, "adapter.lora.task_name"
        call    lora_key
        mov     [rbx+LA.task], rax
        LSTR    rdi, esi, "adapter.lora.prompt_prefix"
        call    lora_key
        mov     [rbx+LA.prefix], rax
        xorps   xmm0, xmm0
        LSTR    rdi, esi, "adapter.lora.alpha"
        call    kv_find
        test    rax, rax
        jz      .alpha
        mov     rdi, rax
        call    kv_flt
.alpha:
        movd    r15d, xmm0
        ; scratch memory for the longest row
        mov     r12, [gg_tens]
        mov     r13, [gg_ntens]
        xor     ebp, ebp
        xor     r14d, r14d              ; bytes of a row in the file
        xor     ecx, ecx                ; pairs
        test    r13, r13
        jz      .nothing
.size:
        cmp     rbp, [r12+TN.ne0]
        cmovb   rbp, [r12+TN.ne0]
        cmp     r14, [r12+TN.rowb]
        cmovb   r14, [r12+TN.rowb]
        inc     ecx
        add     r12, TN_size
        dec     r13
        jnz     .size
        mov     eax, 1 << 30
        cmp     rbp, rax
        ja      .shape
        imul    edi, ecx, LQ_size
        push    rcx
        push    rcx
        call    plat_alloc
        mov     [rbx+LA.first], rax
        pop     rcx
        pop     rcx
        lea     rdi, [rbp*4+1024+63]    ; numbers of a row in small bytes,
        and     rdi, -64
        mov     [scr_desc], rdi
        lea     rax, [rbp+512]          ;   what belongs to them,
        shr     rax, 5
        shl     rax, 7
        add     rdi, rax
        lea     rdi, [rdi+rbp*4+256]    ;   the row itself,
        lea     rdi, [rdi+r14+4096]     ;   and as it is in the file
        call    plat_alloc
        mov     [lx_scratch], rax

        mov     r12, [gg_tens]
        mov     r13, [gg_ntens]
.tensor:
        mov     rdi, [r12+TN.name]
        mov     esi, [r12+TN.nlen]
        cmp     esi, 7
        jbe     .other
        lea     rax, [rdi+rsi-7]
        cmp     dword [rax], '.lor'
        jne     .other
        cmp     word [rax+4], 'a_'
        jne     .other
        cmp     byte [rax+6], 'b'
        je      .second
        cmp     byte [rax+6], 'a'
        jne     .other
        call    .pair
        jmp     .next
.second:                                ; it comes with the first one; but is there one?
        call    lora_text
        push    rax
        push    rax
        mov     esi, [r12+TN.nlen]
        mov     byte [rax+rsi-1], 'a'
        mov     rdi, rax
        call    tensor_find
        pop     rdi
        pop     rcx
        push    rax
        push    rax
        call    plat_free
        pop     rax
        pop     rcx
        test    rax, rax
        jz      .alone
        jmp     .next
.other:                                 ; what belongs to norms changes little: llama.cpp leaves it out too
        cmp     esi, 12
        jb      .strange
        lea     rax, [rdi+rsi-12]
        mov     rcx, '_norm.we'
        cmp     [rax], rcx
        jne     .strange
.next:
        add     r12, TN_size
        dec     r13
        jnz     .tensor
        mov     rdi, [lx_scratch]
        call    plat_free
        cmp     dword [rbx+LA.pairs], 0
        je      .nothing
        inc     dword [lora_n]
        call    draft_empty             ; (nothing of the file stays)
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.must:                                  ; the key rdi, esi has to have the value rdx, ecx
        SAVE    rdx, rcx
        call    kv_find
        test    rax, rax
        jz      .no_adapter
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        RESTORE rdx, rcx
        call    str_eq
        jne     .no_adapter
        ret
.no_adapter:
        call    fail_begin
        PRINT   "this file is no LoRA adapter: "
        jmp     .path
.from_words:
        call    fail_begin
        PRINT   "adapters that begin with certain words of the text (aLoRA) are not supported: "
        jmp     .path
.nothing:
        call    fail_begin
        PRINT   "there is nothing in this adapter: "
        jmp     .path
.path:
        mov     rdi, [rbx+LA.path]
        call    out_z
        jmp     fail_end
.alone:
        call    fail_begin
        PRINT   "half of a pair is missing in the adapter: "
        jmp     .tensor_name
.strange:
        call    fail_begin
        PRINT   "an adapter with something that is not known: "
        jmp     .tensor_name
.shape:
        mov     r12, [gg_tens]
.bad_shape:
        call    fail_begin
        PRINT   "a matrix of the adapter has a size that cannot be: "
        jmp     .tensor_name
.bad_type:
        call    fail_begin
        PRINT   "a matrix of the adapter has a type of numbers that is not supported: "
.tensor_name:
        mov     rdi, [r12+TN.name]
        mov     esi, [r12+TN.nlen]
        call    out_str
        jmp     fail_end

.pair:                                  ; r12 = the tensor ....lora_a, r15d = alpha
        SAVE    r13, r14, r15
        imul    r14d, [rbx+LA.pairs], LQ_size
        add     r14, [rbx+LA.first]
        inc     dword [rbx+LA.pairs]
        mov     eax, [lora_n]
        mov     [r14+LQ.adapter], eax
        mov     rdi, [r12+TN.name]
        mov     esi, [r12+TN.nlen]
        call    lora_text
        mov     [r14+LQ.name], rax
        mov     esi, [r12+TN.nlen]
        mov     byte [rax+rsi-1], 'b'
        mov     rdi, rax
        call    tensor_find
        test    rax, rax
        jz      .alone
        mov     r13, rax                ; ....lora_b
        mov     esi, [r12+TN.nlen]
        sub     esi, 7
        mov     [r14+LQ.nlen], esi
        mov     rax, [r14+LQ.name]
        mov     byte [rax+rsi], 0
        mov     rdi, rax
        LSTR    rdx, ecx, "token_embd.weight"
        call    str_eq
        sete    al
        movzx   eax, al
        mov     [r14+LQ.words], eax
        ; A: n_in x rank x experts, B: rank x n_out x experts.  For the words both are as in W = (B A) turned
        mov     rcx, [r12+TN.ne1]
        test    eax, eax
        jz      .rank
        mov     rcx, [r12+TN.ne0]
.rank:
        cmp     rcx, 1
        jb      .bad_shape
        cmp     rcx, 65536
        ja      .bad_shape
        cmp     [r13+TN.ne0], rcx
        jne     .bad_shape
        mov     [r14+LQ.rank], ecx
        mov     rax, [r12+TN.ne2]
        cmp     [r13+TN.ne2], rax
        jne     .bad_shape
        mov     [r14+LQ.experts], rax
        cmp     qword [r12+TN.ne3], 1
        jne     .bad_shape
        cmp     qword [r13+TN.ne3], 1
        jne     .bad_shape
        cvtsi2ss xmm1, ecx              ; alpha / rank, or 1 when nothing is said
        movd    xmm0, r15d
        divss   xmm0, xmm1
        test    r15d, 0x7FFFFFFF
        jnz     .factor
        mov     eax, 0x3F800000     ; 1.0
        movd    xmm0, eax
.factor:
        movss   [r14+LQ.factor], xmm0
        cmp     dword [r14+LQ.words], 0
        jne     .for_words
        mov     rdi, r12
        call    lora_rows
        mov     [r14+LQ.a], rax
        mov     [r14+LQ.a_step], rdx
        mov     rax, [r12+TN.ne0]
        mov     [r14+LQ.n_in], rax
        jmp     .b
.for_words:                             ; what is A there has a row for every word, B one for every number of the vector
        cmp     qword [r12+TN.ne2], 1
        jne     .bad_shape
        mov     rdi, r12
        call    lora_turned
        mov     [r14+LQ.b], rax
        mov     [r14+LQ.b_step], rdx
        mov     rax, [r12+TN.ne1]
        mov     [r14+LQ.n_out], rax
        mov     rdi, r13
        call    lora_turned
        mov     [r14+LQ.a], rax
        mov     [r14+LQ.a_step], rdx
        mov     rax, [r13+TN.ne1]
        mov     [r14+LQ.n_in], rax
        jmp     .pair_done
.b:
        mov     rdi, r13
        call    lora_turned
        mov     [r14+LQ.b], rax
        mov     [r14+LQ.b_step], rdx
        mov     rax, [r13+TN.ne1]
        mov     [r14+LQ.n_out], rax
.pair_done:
        RESTORE r13, r14, r15
        ret

; rdi = TN, esi = row -> xmm0, rax = its floats (in lx_scratch).  A copy of the row is read, because the functions for
; rows read some bytes behind the end
lora_row:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        xor     r10d, r10d
        call    kernel_of
        test    rax, rax
        jz      lora_read.bad_type
        mov     rsi, r12
        lea     rdi, [lx_tensor]
        mov     ecx, TN_size / 8
        rep     movsq
        mov     r14, [lx_scratch]
        mov     r15, [scr_desc]
        add     r15, r14
        mov     rax, [r12+TN.ne0]
        add     rax, 512
        shr     rax, 5
        shl     rax, 7
        add     r15, rax                ; the result,
        mov     rax, [r12+TN.ne0]
        lea     rdi, [r15+rax*4+128+63] ;   and the copy behind it
        and     rdi, -64
        mov     [lx_tensor+TN.data], rdi
        mov     esi, r13d
        imul    rsi, [r12+TN.rowb]
        add     rsi, [r12+TN.data]
        mov     rcx, [r12+TN.rowb]
        rep     movsb
        mov     ecx, 256
        xor     eax, eax
        rep     stosb
        lea     rdi, [lx_tensor]
        xor     esi, esi
        mov     rdx, r15
        call    tensor_row
        mov     rax, r15
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

lora_room:                              ; rdi = rows, rsi = floats of each -> rax = memory, rdx = bytes of a row
        add     rsi, 15
        and     rsi, -16
        shl     rsi, 2
        push    rsi
        imul    rdi, rsi
        add     rdi, 64
        call    plat_alloc
        pop     rdx
        ret

lora_count:                             ; more of the checksum: xmm0 = a number
        movd    ecx, xmm0
        add     ecx, [lora_sum]
        rol     ecx, 5
        mov     [lora_sum], ecx
        ret

lora_rows:                              ; rdi = TN -> rax = all of its rows as floats, rdx = bytes of a row
        SAVE    rbx, r12, r13, r14, r15
        mov     rbx, rdi
        mov     r12, [rbx+TN.ne1]
        imul    r12, [rbx+TN.ne2]
        mov     rdi, r12
        mov     rsi, [rbx+TN.ne0]
        call    lora_room
        mov     r13, rax
        mov     r14, rdx
        xor     r15d, r15d
.row:
        mov     rdi, rbx
        mov     esi, r15d
        call    lora_row
        mov     rsi, rax
        movss   xmm0, [rsi]
        call    lora_count
        mov     rdi, r15
        imul    rdi, r14
        add     rdi, r13
        mov     rcx, [rbx+TN.ne0]
        rep     movsd
        inc     r15
        cmp     r15, r12
        jb      .row
        mov     rax, r13
        mov     rdx, r14
        RESTORE rbx, r12, r13, r14, r15
        ret

lora_turned:                            ; the same, but every matrix turned: its columns become rows
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     rdi, [rbx+TN.ne0]
        imul    rdi, [rbx+TN.ne2]
        mov     rsi, [rbx+TN.ne1]
        call    lora_room
        mov     r13, rax
        mov     r14, rdx
        push    rax
        push    rdx
        xor     r15d, r15d              ; row of the file
        xor     ebp, ebp                ; expert
.expert:
        xor     r12d, r12d              ; row of the matrix
.row:
        mov     rdi, rbx
        mov     esi, r15d
        call    lora_row
        movss   xmm0, [rax]
        call    lora_count
        lea     rdi, [r13+r12*4]
        mov     rcx, [rbx+TN.ne0]
.number:
        mov     edx, [rax]
        mov     [rdi], edx
        add     rax, 4
        add     rdi, r14
        dec     rcx
        jnz     .number
        inc     r15
        inc     r12
        cmp     r12, [rbx+TN.ne1]
        jb      .row
        mov     rax, [rbx+TN.ne0]
        imul    rax, r14
        add     r13, rax
        inc     rbp
        cmp     rbp, [rbx+TN.ne2]
        jb      .expert
        pop     rdx
        pop     rax
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- a model and its adapters -----------------------------------------------------------

; Two moments: before the plan is made (are all tensors there?) and after it (does the plan have all of them?).  With the
; first model it is an error when they do not fit; another one is used without them, and the plan is made again
lora_fit:
        cmp     dword [lora_n], 0
        je      lora_none
        cmp     dword [draft_inside], 0
        jne     lora_none
        cmp     dword [lora_state], 2
        je      lora_none
        mov     dword [lora_state], 1
        lea     rax, [lora_look]
        jmp     lora_check
lora_used:                              ; -> ZF clear: the plan has to be made again
        cmp     dword [lora_state], 1
        jne     lora_none
        lea     rax, [lora_all_used]
lora_check:                             ; rax = function that ends the program, or goes back to try, when they do not fit
        cmp     dword [lora_must], 0
        je      .try
        call    rax
        jmp     lora_none
.try:
        call    try
        test    ecx, ecx
        jnz     lora_none
        mov     dword [lora_state], 2
        call    log_on
        PRINT   "without adapters: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
        call    log_off
        or      eax, 1
        ret
lora_none:
        cmp     eax, eax
        ret

lora_look:
        SAVE    rbx, rbp, r12, r13
        lea     r12, [lora_list]
        mov     r13d, [lora_n]
.adapter:
        mov     rdi, [r12+LA.arch]
        mov     esi, [r12+LA.arch_n]
        mov     rdx, [arch_name]
        mov     ecx, [arch_len]
        call    str_eq
        jne     .other_kind
        mov     rbx, [r12+LA.first]
        mov     ebp, [r12+LA.pairs]
.pair:
        mov     dword [rbx+LQ.used], 0
        mov     rdi, [rbx+LQ.name]
        mov     esi, [rbx+LQ.nlen]
        call    tensor_find
        mov     [rbx+LQ.tensor], rax
        test    rax, rax
        jz      .no_tensor
        mov     rcx, [rbx+LQ.n_in]
        cmp     [rax+TN.ne0], rcx
        jne     .size
        mov     rcx, [rbx+LQ.n_out]
        cmp     [rax+TN.ne1], rcx
        jne     .size
        mov     rcx, [rbx+LQ.experts]
        cmp     [rax+TN.ne2], rcx
        jne     .size
        cmp     qword [rax+TN.ne3], 1
        jne     .size
        add     rbx, LQ_size
        dec     ebp
        jnz     .pair
        add     r12, LA_size
        dec     r13d
        jnz     .adapter
        RESTORE rbx, rbp, r12, r13
        ret
.other_kind:
        call    fail_begin
        PRINT   "the adapter is for another kind of model: "
        mov     rdi, [r12+LA.path]
        call    out_z
        jmp     fail_end
.no_tensor:
        call    fail_begin
        PRINT   "the adapter changes a tensor that the model does not have: "
        jmp     .name
.size:
        call    fail_begin
        PRINT   "the adapter is for a model of another size: "
        jmp     .name
.not_used:
        call    fail_begin
        PRINT   "this tensor cannot be changed by an adapter here: "
.name:
        mov     rdi, [rbx+LQ.name]
        mov     esi, [rbx+LQ.nlen]
        call    out_str
        jmp     fail_end

lora_all_used:
        SAVE    rbx, rbp, r12, r13
        lea     r12, [lora_list]
        mov     r13d, [lora_n]
.adapter:
        mov     rbx, [r12+LA.first]
        mov     ebp, [r12+LA.pairs]
.pair:
        cmp     dword [rbx+LQ.used], 0
        jne     .used
        mov     rax, [rbx+LQ.tensor]    ; (what the plan does not need cannot be missing in it)
        cmp     dword [rax+TN.used], 1
        je      lora_look.not_used
.used:
        add     rbx, LQ_size
        dec     ebp
        jnz     .pair
        add     r12, LA_size
        dec     r13d
        jnz     .adapter
        RESTORE rbx, rbp, r12, r13
        ret

; The next change of a tensor.  rdi = TN, rax = the LQ before, 0 = from the beginning -> rax = LQ or 0, ZF set: 0.
; Keeps all but rax, rcx, r8, r9
lora_next:
        cmp     dword [lora_state], 1
        jne     .none
        lea     r8, [lora_list]
        mov     r9d, [lora_n]
        test    rax, rax
        jz      .adapter
        mov     ecx, [rax+LQ.adapter]   ; where was that?
        sub     r9d, ecx
        imul    ecx, ecx, LA_size
        add     r8, rcx
        mov     ecx, [r8+LA.pairs]
        imul    ecx, ecx, LQ_size
        add     rcx, [r8+LA.first]
        jmp     .step
.adapter:
        mov     rax, [r8+LA.first]
        mov     ecx, [r8+LA.pairs]
        imul    ecx, ecx, LQ_size
        add     rcx, rax
.look:
        cmp     [rax+LQ.tensor], rdi
        je      .found
.step:
        add     rax, LQ_size
        cmp     rax, rcx
        jb      .look
        add     r8, LA_size
        dec     r9d
        jnz     .adapter
.none:
        xor     eax, eax
        ret
.found:
        test    rax, rax
        ret

; For the plan.  The result of a matrix has been calculated, and its changes come to it.
; rdi = TN, esi = where the result is, edx = the vector, which has zeros behind it up to a multiple of 16
e_lora:
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        mov     r14d, edx
        xor     eax, eax
.next:
        mov     rdi, r12
        call    lora_next
        jz      .ret
        mov     rbx, rax
        mov     dword [rbx+LQ.used], 1
        lea     rdi, [c_lora]
        call    op_new
        mov     [rax+OP.to], r13d
        mov     [rax+OP.from], r14d
        mov     [rax+OP.p], rbx
        mov     rax, rbx
        jmp     .next
.ret:
        RESTORE rbx, r12, r13, r14
        ret

; The same for the rows of the words.  rdi = TN, esi = result; rax kept
e_lora_words:
        SAVE    rax, rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        xor     eax, eax
.next:
        mov     rdi, r12
        call    lora_next
        jz      .ret
        cmp     dword [rax+LQ.words], 0
        je      .next
        mov     rbx, rax
        mov     dword [rbx+LQ.used], 1
        lea     rdi, [c_lora_word]
        call    op_new
        mov     [rax+OP.to], r13d
        mov     [rax+OP.p], rbx
        mov     rax, rbx
        jmp     .next
.ret:
        RESTORE rax, rbx, r12, r13
        ret

; Does an adapter change the matrices of the experts?  rdi = slot, or its tensor can be 0 -> ZF clear: yes
lora_expert:
        mov     rdi, [rdi+SL.w]
        test    rdi, rdi
        jz      .no
        test    dword [rdi+TN.turned], TURN_IN
        jnz     .no                     ; (the vector is there only turned)
        jmp     lora_mark
.no:
        cmp     eax, eax
        ret
lora_mark:                              ; rdi = TN, kept: its changes are in the plan -> ZF clear: there are some
        xor     eax, eax
.next:
        call    lora_next
        jz      .there
        mov     dword [rax+LQ.used], 1
        jmp     .next
.there:
        xor     eax, eax
        jmp     lora_next

lora_moe:                               ; in moe_op, r15 = the layer: the kinds in ebx get one more, when the vectors have to be there as floats
        mov     dword [lora_moe_now], 0
        lea     rdi, [r15+S_DOWN_EXPS]
        call    lora_expert
        jz      .in
        inc     dword [lora_moe_now]
.in:
        lea     rdi, [r15+S_GATE_EXPS]
        call    .one
        lea     rdi, [r15+S_UP_EXPS]
        call    .one
        lea     rdi, [r15+S_GU_EXPS]
.one:
        call    lora_expert
        jz      .ret
        inc     dword [lora_moe_now]
        or      ebx, 1 << CL_F
.ret:
        ret
lora_moe_end:                           ; behind the experts; rax kept
        cmp     dword [lora_moe_now], 0
        je      .ret
lora_moe_mark:
        push    rax
        lea     rdi, [c_lora_experts]
        call    op_new
        pop     rax
lora_moe_end.ret:
        ret

; ---- the calculation ------------------------------------------------------------------------

lora_of_column:                         ; ebx = column -> rax = how much of each adapter its text wants
        cmp     dword [ba_active], 0
        je      .alone
        mov     rcx, [ba_runs]
        mov     r8d, [ba_n]
.run:
        mov     eax, ebx
        sub     eax, [rcx+RUN.first]
        cmp     eax, [rcx+RUN.cols]
        jb      .found
        add     rcx, RUN_size
        dec     r8d
        jnz     .run
.alone:
        mov     rax, [region_now]
        add     rax, RG.lora
        ret
.found:
        mov     rax, [rcx+RUN.region]
        add     rax, RG.lora
        ret

c_lora:                                 ; a += s B (A b);  p = LQ
        AT      r12, to
        AT      r13, from
        call    lora_of_column
        mov     r8, [r15+OP.p]
        xor     edx, edx

; r12 += s B (A r13).  r8 = LQ, edx = expert, rax = scales
lora_add:
        SAVE    rbx, rbp, r14, r15
        mov     r15, r8
        mov     ecx, [r15+LQ.adapter]
        movss   xmm0, [rax+rcx*4]
        xorps   xmm1, xmm1
        ucomiss xmm0, xmm1
        je      .ret
        mulss   xmm0, [r15+LQ.factor]
        push    rax
        push    rax
        movss   [rsp], xmm0
        mov     ebx, [r15+LQ.rank]
        imul    rdx, rbx
        mov     rbp, rdx
        imul    rbp, [r15+LQ.a_step]
        add     rbp, [r15+LQ.a]
        mov     r14, rdx
        imul    r14, [r15+LQ.b_step]
        add     r14, [r15+LQ.b]
.next:
        mov     rdi, rbp
        mov     rcx, r13
        mov     rdx, [r15+LQ.a_step]
        shr     edx, 6
        call    [k_tile_f1]
        mulss   xmm0, [rsp]
        mov     rdi, r12
        mov     rsi, r14
        mov     ecx, [r15+LQ.n_out]
        call    [k_axpy]
        add     rbp, [r15+LQ.a_step]
        add     r14, [r15+LQ.b_step]
        dec     ebx
        jnz     .next
        pop     rax
        pop     rax
.ret:
        RESTORE rbx, rbp, r14, r15
        ret

c_lora_word:                            ; a += s A' b,  b = the row of this word in B;  p = LQ
        AT      r12, to
        mov     r8, [r15+OP.p]
        mov     rax, [d_tokens]
        mov     edx, [rax+rbx*4]

; r12 += s A' (row edx of B).  r8 = LQ
lora_word:
        SAVE    rbx, rbp, r14, r15
        mov     r15, r8
        mov     ebp, edx
        shl     rbp, 2
        add     rbp, [r15+LQ.b]
        mov     r14, [r15+LQ.a]
        mov     rax, [region_now]
        mov     ecx, [r15+LQ.adapter]
        movss   xmm0, [rax+RG.lora+rcx*4]
        xorps   xmm1, xmm1
        ucomiss xmm0, xmm1
        je      .ret
        mulss   xmm0, [r15+LQ.factor]
        push    rax
        push    rax
        movss   [rsp], xmm0
        mov     ebx, [r15+LQ.rank]
.next:
        movss   xmm0, [rsp]
        mulss   xmm0, [rbp]
        mov     rdi, r12
        mov     rsi, r14
        mov     ecx, [r15+LQ.n_in]
        call    [k_axpy]
        add     rbp, [r15+LQ.b_step]
        add     r14, [r15+LQ.a_step]
        dec     ebx
        jnz     .next
        pop     rax
        pop     rax
.ret:
        RESTORE rbx, rbp, r14, r15
        ret

; For a family that takes rows of the words by itself (graniteswitch.asm): the changes of the word esi go to rdx.
; rdi = TN of the table
lora_words_add:
        SAVE    r12, r13, r14
        mov     r12, rdx
        mov     r13d, esi
        mov     r14, rdi
        xor     eax, eax
.next:
        mov     rdi, r14
        call    lora_next
        jz      .ret
        cmp     dword [rax+LQ.words], 0
        je      .next
        push    rax
        push    rax
        mov     r8, rax
        mov     edx, r13d
        call    lora_word
        pop     rax
        pop     rax
        jmp     .next
.ret:
        RESTORE r12, r13, r14
        ret

c_lora_experts:                         ; stands behind experts that adapters change, so that nobody else calculates them
        ret

; What an expert says, before its bias comes to it: in moe_more, rbx = slot, r12 = the result, r13 = SL of the matrices,
; r15 = the operation; all of them are kept
lora_slot:
        cmp     dword [lora_state], 1
        jne     .ret
        SAVE    rbx, rbp, r13, r14
        mov     rbp, [r13+SL.w]
        test    rbp, rbp
        jz      .done
        mov     eax, REF(B_MD, 0)       ; what goes in,
        mov     rcx, [r15+OP.p]
        add     rcx, S_DOWN_EXPS
        cmp     r13, rcx
        jne     .from
        mov     eax, REF(B_MG, 0)       ;   and for the matrix that goes out
.from:
        call    ref_at
        mov     r13, rax
        mov     rax, [moe_exp]
        mov     r14d, [rax+rbx*4]       ; expert
        mov     rax, [moe_col]
        mov     ebx, [rax+rbx*4]        ; column
        xor     eax, eax
.next:
        mov     rdi, rbp
        call    lora_next
        jz      .done
        push    rax
        push    rax
        mov     r8, rax
        mov     edx, r14d
        cmp     rdx, [r8+LQ.experts]
        jae     .added
        push    r8
        push    rdx
        call    lora_of_column
        pop     rdx
        pop     r8
        call    lora_add
.added:
        pop     rax
        pop     rax
        jmp     .next
.done:
        RESTORE rbx, rbp, r13, r14
.ret:
        ret

; The change of the matrices of heads: in b_heads_mul, r12 = TN, r15 = the operation
lora_heads:
        xor     eax, eax
.next:
        mov     rdi, r12
        call    lora_next
        jz      .ret
        mov     [lj_pair], rax
        lea     rdi, [job_lora_heads]
        mov     esi, [d_cols]
        imul    esi, [r15+OP.m]
        call    pool_run
        mov     rax, [lj_pair]
        jmp     .next
.ret:
        ret

job_lora_heads:                         ; one chunk per head and column
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
.next:
        CHUNK   ebx, .done
        mov     eax, REF(B_MD, 0)
        call    ref_at
        mov     r13, rax
        mov     eax, ebx
        xor     edx, edx
        div     dword [d_cols]
        mov     r14d, eax               ; head
        mov     ebx, edx                ; column
        AT      r12, to
        mov     eax, [r15+OP.step]
        imul    eax, r14d
        lea     r12, [r12+rax*4]
        call    lora_of_column
        mov     r8, [lj_pair]
        mov     edx, r14d
        call    lora_add
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- replies ---------------------------------------------------------------------------------

lora_copy:                              ; the scales at rsi go to rdi
        movups  xmm0, [rsi]
        movups  xmm1, [rsi+16]
        movups  xmm2, [rsi+32]
        movups  xmm3, [rsi+48]
        movups  [rdi], xmm0
        movups  [rdi+16], xmm1
        movups  [rdi+32], xmm2
        movups  [rdi+48], xmm3
        ret
lora_same:                              ; are those at rsi and rdi the same?  -> ZF; keeps all but rax, xmm0-3
        movups  xmm0, [rsi]
        movups  xmm1, [rsi+16]
        movups  xmm2, [rdi]
        movups  xmm3, [rdi+16]
        pcmpeqd xmm0, xmm2
        pcmpeqd xmm1, xmm3
        pand    xmm0, xmm1
        movups  xmm1, [rsi+32]
        movups  xmm2, [rdi+32]
        pcmpeqd xmm1, xmm2
        pand    xmm0, xmm1
        movups  xmm1, [rsi+48]
        movups  xmm2, [rdi+48]
        pcmpeqd xmm1, xmm2
        pand    xmm0, xmm1
        pmovmskb eax, xmm0
        cmp     eax, 0xFFFF
        ret
%if LORA_MOST != 16
  %error "lora_copy and lora_same count with 16 adapters"
%endif

lora_reset:                             ; the next request may say nothing about them
        lea     rsi, [lora_scales]
        lea     rdi, [lora_wish]
        jmp     lora_copy

lora_first:                             ; the text rax = RG begins with what was said for all
        lea     rsi, [lora_scales]
        lea     rdi, [rax+RG.lora]
        jmp     lora_copy

lora_change:                            ; the text of now gets what the reply wants -> ZF set: it had that already
        mov     rdi, [region_now]
        add     rdi, RG.lora
        lea     rsi, [lora_wish]
        call    lora_same
        pushfq
        call    lora_copy
        popfq
        ret

; "lora" of a request: [{"id": 0, "scale": 0.5}, ...].  Those that are not named are not used.
; rax, rdx = the list, or V_UNDEF; the result goes to rdi
lora_choose:
        cmp     eax, V_LIST
        jne     .no_list
        SAVE    rbx, r12, r13
        mov     r13, rdi
        mov     r12d, [rdx+LS.n]
        mov     rbx, [rdx+LS.at]
        mov     ecx, LORA_MOST
        xor     eax, eax
        rep     stosd
.next:
        dec     r12d
        js      .done
        cmp     dword [rbx], V_DICT
        jne     .bad
        mov     esi, V_DICT
        mov     rdx, [rbx+8]
        FIELD   "id"
        cmp     eax, V_INT
        jne     .bad
        mov     eax, [lora_n]
        cmp     rdx, rax
        jae     .unknown
        push    rdx
        push    rdx
        mov     esi, V_DICT
        mov     rdx, [rbx+8]
        FIELD   "scale"
        call    as_float
        pop     rcx
        pop     rcx
        jz      .bad
        cvtsd2ss xmm0, xmm0
        movd    eax, xmm0
        and     eax, 0x7F800000
        cmp     eax, 0x7F800000
        je      .bad
        movss   [r13+rcx*4], xmm0
        add     rbx, 16
        jmp     .next
.done:
        RESTORE rbx, r12, r13
.ret:
        ret
.no_list:
        cmp     eax, V_NONE
        jbe     .ret
.bad:
        DIE     'lora has to be a list like [{"id": 0, "scale": 0.5}]'
.unknown:
        DIE     "there is no adapter with this id, see GET /lora-adapters"

h_loras:                                ; GET /lora-adapters
        SAVE    r12, r13
        SB_BEGIN
        PUT     '['
        lea     r12, [lora_list]
        xor     r13d, r13d
.next:
        cmp     r13d, [lora_n]
        jae     .end
        test    r13d, r13d
        jz      .first
        PUT     ','
.first:
        PUT     '{"id":'
        mov     edi, r13d
        call    put_int
        PUT     ',"path":'
        mov     rdi, [r12+LA.path]
        call    put_z_text
        PUT     ',"scale":'
        lea     rax, [lora_scales]
        cvtss2sd xmm0, [rax+r13*4]
        movq    rdi, xmm0
        call    put_float
        PUT     ',"task_name":'
        mov     rdi, [r12+LA.task]
        call    .text
        PUT     ',"prompt_prefix":'
        mov     rdi, [r12+LA.prefix]
        call    .text
        PUT     '}'
        add     r12, LA_size
        inc     r13d
        jmp     .next
.end:
        PUT     ']'
        SB_END
        RESTORE r12, r13
        ret
.text:
        lea     rax, [.nothing]
        test    rdi, rdi
        cmovz   rdi, rax
        jmp     put_z_text
section .rdata
.nothing:       db 0
section CODE

h_loras_set:                            ; POST /lora-adapters: how much of each for all requests that say nothing
        lea     rdi, [lora_scales]
        mov     rax, [rbx+CN.json_kind]
        mov     rdx, [rbx+CN.json]
        cmp     eax, V_LIST
        jne     lora_choose.bad
        push    rdi
        sub     rsp, LORA_MOST * 4
        mov     rdi, rsp                ; (a request with a mistake changes nothing)
        call    lora_choose
        mov     rsi, rsp
        lea     rdi, [lora_scales]
        call    lora_copy
        add     rsp, LORA_MOST * 4
        pop     rdi
        jmp     success

put_loras:                              ; rsi = scales: [{"id":0,"scale":0.5}, ...]
        SAVE    r12, r13, r14
        mov     r12, rsi
        xor     r13d, r13d
        PUT     '['
.next:
        cmp     r13d, [lora_n]
        jae     .end
        test    r13d, r13d
        jz      .first
        PUT     ','
.first:
        PUT     '{"id":'
        mov     edi, r13d
        call    put_int
        PUT     ',"scale":'
        cvtss2sd xmm0, [r12+r13*4]
        movq    rdi, xmm0
        call    put_float
        PUT     '}'
        inc     r13d
        jmp     .next
.end:
        PUT     ']'
        RESTORE r12, r13, r14
        ret
