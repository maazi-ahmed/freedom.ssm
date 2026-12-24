; ======================================================================
; engram.asm - layers that look up the last few tokens in a large table
;              (DeepSeek 4.1, Hunyuan 4 Flash).  As in qwen4.asm the numbers
;              of the tokens, mixed, say which rows; here several layers do
;              it, each with rows and factors of its own, and tokens that
;              only differ in small things have the same number
; ======================================================================

EN_MODULES      equ 32                  ; layers that look something up
EN_FACTORS      equ 64                  ; all of them together: factors for the tokens,
EN_HEADS        equ 512                 ;   and rows that are looked up

section .mbss
        alignb  8
en_kv           resq 1
en_map          resq 1                  ; the number of every token here, -1 = it has none
en_pad          resq 1                  ; the number that stands for no token
en_factors      resq EN_FACTORS
en_first        resd EN_HEADS           ; every head has rows of its own in the table: from here on,
en_count        resd EN_HEADS           ;   so many
en_layers       resd EN_MODULES
en_modules      resd 1                  ; 0 = the model has nothing like this
en_grams        resd 1                  ; how many tokens belong together at most,
en_per          resd 1                  ;   heads for each number of them,
en_heads        resd 1                  ;   heads of a layer
en_row          resd 1                  ; floats of a row
en_eps          resd 1                  ; for the length of streams and keys, 0 = as for all norms
en_only         resd 1                  ; 1 = a token without a number does not hide those before it

section CODE

engram_settings:
        SAVE    rbx, rbp, r12, r13
        KEY_ENTRY ".ple.layers", en_kv
        call    .length
        test    eax, eax
        jz      .ret
        cmp     eax, EN_MODULES
        ja      .bad
        mov     [en_modules], eax
        mov     r13d, -1                ; the layers, one after the other
        xor     r12d, r12d
.layer:
        call    .number
        cmp     eax, [hp_layers]
        jae     .bad
        cmp     eax, r13d
        jle     .bad
        mov     r13d, eax
        lea     rcx, [en_layers]
        mov     [rcx+r12*4], eax
        inc     r12d
        cmp     r12d, [en_modules]
        jb      .layer
        KEY_INT ".ple.ngram_size",      en_grams
        KEY_INT ".ple.heads_per_ngram", en_per
        KEY_INT ".embedding_length_per_layer_input", en_row
        mov     eax, [en_grams]
        sub     eax, 2
        cmp     eax, EN_FACTORS - 2
        ja      .bad
        mov     ecx, [en_per]
        dec     ecx
        cmp     ecx, EN_HEADS - 1
        ja      .bad
        inc     ecx
        inc     eax
        imul    eax, ecx
        mov     [en_heads], eax
        mov     ecx, [en_row]
        test    ecx, 15
        jnz     .bad
        dec     ecx
        cmp     ecx, 1 << 16
        ja      .bad
        lea     rdi, [model_slots + G_PL_EMBD]
        mov     rbx, [rdi+SL.w]
        test    rbx, rbx
        jz      slot_missing
        mov     rdi, rbx
        mov     esi, [en_row]
        xor     edx, edx
        call    tn_check

        mov     r13d, [en_grams]
        imul    r13d, [en_modules]
        cmp     r13d, EN_FACTORS
        ja      .bad
        KEY_ENTRY ".ple.layer_multipliers", en_kv
        call    .exactly
.factor:
        call    .number
        lea     rcx, [en_factors]
        mov     [rcx+r12*8], rax
        inc     r12d
        cmp     r12d, r13d
        jb      .factor
        mov     r13d, [en_heads]
        cmp     r13d, EN_HEADS
        ja      .bad
        imul    r13d, [en_modules]
        cmp     r13d, EN_HEADS
        ja      .bad
        KEY_ENTRY ".ple.head_offsets", en_kv
        call    .exactly
.first:
        call    .number
        cmp     rax, [rbx+TN.ne1]
        jae     .bad
        lea     rcx, [en_first]
        mov     [rcx+r12*4], eax
        inc     r12d
        cmp     r12d, r13d
        jb      .first
        KEY_ENTRY ".ple.head_vocab_sizes", en_kv
        call    .exactly
.count:
        call    .number
        cmp     rax, 2
        jb      .bad
        cmp     rax, [rbx+TN.ne1]
        ja      .bad
        lea     rcx, [en_count]
        mov     [rcx+r12*4], eax
        lea     rcx, [en_first]
        mov     ecx, [rcx+r12*4]
        add     rax, rcx
        cmp     rax, [rbx+TN.ne1]
        ja      .bad
        inc     r12d
        cmp     r12d, r13d
        jb      .count

        KEY_ENTRY ".engram.token_map", en_kv
        call    .length
        mov     r13d, eax
        mov     rax, [model_slots + G_EMBD + SL.w]
        test    rax, rax
        jz      .bad
        mov     ebp, [rax+TN.ne1]       ; tokens that a text may have
        mov     edi, ebp
        shl     rdi, 2
        call    mem_alloc
        mov     [en_map], rax
        xor     r12d, r12d
.token:
        mov     rax, -1
        cmp     r12d, r13d
        jae     .token_known
        call    .number
        movsxd  rax, eax
        cmp     rax, -1
        jl      .bad
.token_known:
        mov     rcx, [en_map]
        mov     [rcx+r12*4], eax
        inc     r12d
        cmp     r12d, ebp
        jb      .token
        KEY_INT ".engram.pad_token_id", en_pad
        mov     r12d, [en_pad]
        cmp     r12d, r13d
        jae     .bad
        call    .number
        movsxd  rax, eax
        mov     [en_pad], rax
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.bad:
        DIE     "the table for groups of tokens in this model is not supported"
.exactly:                               ; the list has r13d numbers;  r12d = 0
        xor     r12d, r12d
        call    .length
        cmp     eax, r13d
        jne     .bad
        ret
.length:                                ; -> eax = numbers of the list en_kv
        xor     eax, eax
        mov     rdi, [en_kv]
        test    rdi, rdi
        jz      .no_list
        cmp     dword [rdi+KV.type], GV_ARR
        jne     .bad
        mov     rax, [rdi+KV.val]
        mov     rax, [rax+4]
        mov     ecx, 1 << 24
        cmp     rax, rcx
        ja      .bad
.no_list:
        ret
.number:                                ; -> rax = number r12d of the list
        mov     rdi, [en_kv]
        mov     esi, r12d
        xor     edx, edx
        jmp     hp_layer

engram_module:                          ; r14d = layer -> eax = the how manyth it is that looks something up, or -1
        xor     eax, eax
        lea     rcx, [en_layers]
.next:
        cmp     eax, [en_modules]
        jae     .none
        cmp     [rcx+rax*4], r14d
        je      .ret
        inc     eax
        jmp     .next
.none:
        mov     eax, -1
.ret:
        ret

e_engram:                               ; eax = the number from engram_module, esi = where all rows for the last tokens go
        SAVE    rbx, r12, r13
        mov     r12d, eax
        mov     r13d, esi
        lea     rdi, [c_engram]
        xor     edx, edx
        mov     ecx, [en_heads]
        imul    ecx, [en_row]
        mov     ebx, ecx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.i], r12d
        mov     rcx, [model_slots + G_PL_EMBD + SL.w]
        mov     [rax+OP.p], rcx
        mov     rdi, [model_slots + G_PL_EMBD + SL.s]
        test    rdi, rdi
        jz      .ret
        mov     esi, 1
        call    vec_data
        movss   xmm0, [rax]
        mov     esi, r13d
        mov     ecx, ebx
        call    e_scale
.ret:
        RESTORE rbx, r12, r13
        ret

c_engram:                               ; a = the rows of the table p for the last tokens;  i = whose
        AT      r12, to
        mov     eax, [d_pos]
        add     eax, [d_first]
        add     eax, ebx
        push    rbx
        sub     rsp, EN_HEADS * 4
        mov     r9d, eax                ; tokens before this one,
        mov     rsi, [cache_ids]
        lea     rsi, [rsi+rax*4]        ;   and where it is itself
        mov     eax, [r15+OP.i]
        imul    eax, [en_grams]
        lea     r10, [en_factors]
        lea     r10, [r10+rax*8]
        mov     r11d, [r15+OP.i]
        imul    r11d, [en_heads]        ; its first head
        xor     r8d, r8d                ; the mixed numbers
        xor     ecx, ecx                ; how far back
        xor     ebx, ebx                ; head
        xor     ebp, ebp                ; 1 = what comes before is hidden
.gram:
        mov     rax, [en_pad]
        test    ebp, ebp
        jnz     .mix
        cmp     ecx, r9d
        ja      .hides
        mov     rax, rcx
        neg     rax
        mov     eax, [rsi+rax*4]
        mov     rdi, [en_map]
        movsxd  rax, dword [rdi+rax*4]
        test    rax, rax
        jns     .mix
        mov     rax, [en_pad]
        cmp     dword [en_only], 0
        jne     .mix
.hides:
        mov     ebp, 1
.mix:
        imul    rax, [r10+rcx*8]
        xor     r8, rax
        test    ecx, ecx
        jz      .next
        mov     r13d, [en_per]
.head:
        lea     edx, [r11+rbx]
        lea     rdi, [en_count]
        mov     edi, [rdi+rdx*4]
        push    rdx
        mov     rax, r8
        xor     edx, edx
        div     rdi
        mov     eax, edx
        pop     rdx
        lea     rdi, [en_first]
        add     eax, [rdi+rdx*4]
        mov     [rsp+rbx*4], eax
        inc     ebx
        dec     r13d
        jnz     .head
.next:
        inc     ecx
        cmp     ecx, [en_grams]
        jb      .gram
        xor     ebx, ebx
.row:
        mov     rdi, [r15+OP.p]
        mov     esi, [rsp+rbx*4]
        mov     rdx, r12
        call    tensor_row
        mov     eax, [en_row]
        lea     r12, [r12+rax*4]
        inc     ebx
        cmp     ebx, [en_heads]
        jb      .row
        add     rsp, EN_HEADS * 4
        pop     rbx
        ret

; How well the streams fit to their keys, for c_ple: the m streams at esi and keys at edx, each with the length 1, and
; the weights in the slot rdi are multiplied with the streams -> B_G and edx
engram_fit:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, edx
        xor     edi, edi
        mov     edx, esi
        mov     esi, REF(B_G, 0)
        call    .norm
        xor     edi, edi
        mov     esi, r12d
        mov     edx, r12d
        call    .norm
        mov     rdx, [rbx+SL.w]
        test    rdx, rdx
        mov     rdi, rbx
        jz      slot_missing
        mov     ecx, [hc_streams]
        cmp     [rdx+TN.ne1], rcx
        mov     rdi, rdx
        jne     tn_check.size
        mov     esi, [hp_embd]
        call    vec_data
        mov     r13, rax
        lea     rdi, [c_mulp]
        mov     esi, REF(B_G, 0)
        xor     edx, edx
        mov     ecx, [hc_wide]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r13
        RESTORE rbx, r12, r13
        ret
.norm:
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        xor     r9d, r9d
        call    e_norm
        mov     ecx, [en_eps]
        test    ecx, ecx
        jz      .usual
        mov     [rax+OP.f], ecx
.usual:
        ret
