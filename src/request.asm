; ======================================================================
; request.asm - what a request says about the choice of words
; ======================================================================

section .bss
        alignb  8
opt_choose      resq 1                  ; --sample-test

section CODE

as_float:                               ; rax, rdx = value -> xmm0, ZF set: it is no number
        cmp     eax, V_FLOAT
        je      .float
        cmp     eax, V_INT
        je      .int
        cmp     eax, V_BOOL
        je      .int
        cmp     eax, eax
        ret
.int:
        cvtsi2sd xmm0, rdx
        or      eax, 1
        ret
.float:
        movq    xmm0, rdx
        or      eax, 1
        ret

as_int:                                 ; rax, rdx = value -> rax = whole number within 32 bits, ZF set: it is no number
        cmp     eax, V_FLOAT
        je      .float
        cmp     eax, V_INT
        je      .int
        cmp     eax, V_BOOL
        je      .int
        cmp     eax, eax
        ret
.float:
        movq    xmm0, rdx
        cvttsd2si rdx, xmm0
.int:
        mov     rax, rdx
        mov     rcx, 0x7FFFFFFF
        cmp     rax, rcx
        cmovg   rax, rcx
        neg     rcx
        cmp     rax, rcx
        cmovl   rax, rcx
        or      ecx, 1
        ret

name_of_row:                            ; r9 = name with its length in front -> rsi, rdx = the text
        movzx   esi, byte [r9]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [r9+1]
        ret

; The settings in an object go into choice.  rdi = LS of it
sp_request:
        SAVE    rbx, rbp, r12, r13
        mov     r12, rdi
        lea     rbx, [sp_table]
.next:
        call    sp_row
        je      .others
        lea     r13, [choice]
        lea     r13, [r13+rcx*4]
        mov     ebp, r8d
        call    name_of_row
        mov     rdi, r12
        call    dict_get
        cmp     ebp, SK_FLOAT
        je      .float
        call    as_int
        jz      .next
        mov     [r13], eax
        jmp     .next
.float:
        call    as_float
        jz      .next
        cvtsd2ss xmm0, xmm0
        movss   [r13], xmm0
        jmp     .next
.others:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "max_tokens"
        call    .most
        FIELD   "max_completion_tokens"
        call    .most
        FIELD   "max_output_tokens"
        call    .most
        FIELD   "n_predict"
        call    .most
        FIELD   "seed"
        cmp     eax, V_INT
        jne     .limits
        mov     [choice+SMP.seed], rdx
.limits:                                ; values that make no sense
        lea     rbx, [choice]
        xor     eax, eax
        cmp     [rbx+SMP.top_k], eax
        cmovl   ecx, eax
        jge     .top_k
        mov     [rbx+SMP.top_k], eax
.top_k:
        cmp     [rbx+SMP.min_keep], eax
        jge     .min_keep
        mov     [rbx+SMP.min_keep], eax
.min_keep:
        movss   xmm0, [rbx+SMP.dry_base]
        ucomiss xmm0, [f_one]
        jae     .dry_base
        mov     eax, [def_sp+SMP.dry_base]
        mov     [rbx+SMP.dry_base], eax
.dry_base:
        xorps   xmm0, xmm0
        ucomiss xmm0, [rbx+SMP.repeat]
        jb      .repeat
        mov     eax, [f_one]
        mov     [rbx+SMP.repeat], eax
.repeat:
        call    .samplers
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "logit_bias"
        cmp     eax, V_LIST
        je      .bias_new
        cmp     eax, V_DICT
        jne     .ret
.bias_new:                              ; a request that says it replaces what the command line says
        mov     dword [bias_n], 0
        cmp     eax, V_LIST
        je      .bias_list
        cmp     eax, V_DICT
        je      .bias_dict
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.samplers:                              ; "samplers": ["top_k", "temperature"], or letters as in --sampling-seq
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "samplers"
        cmp     eax, V_LIST
        je      .names
        ret
.names:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        xor     r12, r12
        xor     ebp, ebp
.name:
        dec     r13d
        js      .named
        mov     rsi, [rbx]
        mov     rdi, [rbx+8]
        add     rbx, 16
        cmp     esi, V_STR
        jne     .name
        shr     rsi, 32
        call    step_of
        mov     rdi, r12
        mov     esi, ebp
        call    step_add
        mov     r12, rdi
        mov     ebp, esi
        jmp     .name
.named:
        mov     rdi, r12
        mov     esi, ebp
        call    step_end
        mov     [choice+SMP.seq], rax
        RESTORE rbx, rbp, r12, r13
        ret
.most:                                  ; -> again rsi, rdx for the next FIELD
        call    as_int
        jz      .most_ret
        mov     [choice+SMP.max], eax
.most_ret:
        mov     esi, V_DICT
        mov     rdx, r12
        ret

.bias_list:                             ; [[token or text, number or false], ...]
        mov     rbx, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
.bias_next:
        dec     r13d
        js      .ret
        cmp     dword [rbx], V_LIST
        mov     rdx, [rbx+8]
        lea     rbx, [rbx+16]
        jne     .bias_next
        cmp     dword [rdx+LS.n], 2
        jne     .bias_next
        mov     rcx, [rdx+LS.at]
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        mov     rax, [rcx+16]
        mov     r8, [rcx+24]
        call    .bias
        jmp     .bias_next
.bias_dict:                             ; {"token": number, ...}
        mov     rbx, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
.bias_pair:
        dec     r13d
        js      .ret
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        mov     rax, [rbx+16]
        mov     r8, [rbx+24]
        add     rbx, 32
        call    .bias
        jmp     .bias_pair
.bias:                                  ; rsi, rdx = token or text, rax, r8 = what is added
        SAVE    rsi, rdx
        mov     rdx, r8
        cmp     eax, V_BOOL
        jne     .bias_number
        mov     ebp, [f_minus_inf]
        test    rdx, rdx
        jz      .bias_what
        jmp     .bias_no
.bias_number:
        call    as_float
        jz      .bias_no
        cvtsd2ss xmm0, xmm0
        movd    ebp, xmm0
.bias_what:
        RESTORE rsi, rdx
        cmp     esi, V_INT
        je      .bias_token
        cmp     esi, V_STR
        jne     .bias_ret
        mov     rdi, rdx                ; a number written as a text?
        shr     rsi, 32
        jz      .bias_ret
        call    whole_number
        jz      .bias_text
        mov     edx, eax
.bias_token:
        mov     ecx, [bias_n]
        cmp     ecx, BIAS_MAX
        jae     .bias_ret
        lea     rax, [bias_id]
        mov     [rax+rcx*4], edx
        lea     rax, [bias_add]
        mov     [rax+rcx*4], ebp
        inc     dword [bias_n]
.bias_ret:
        ret
.bias_text:                             ; all tokens of the text
        lea     rdx, [tokens]
        mov     ecx, 256
        xor     r8d, r8d
        call    tok_encode
        test    eax, eax
        jle     .bias_ret
        push    rbx
        mov     ebx, eax
.bias_each:
        dec     ebx
        js      .bias_each_done
        lea     rax, [tokens]
        mov     edx, [rax+rbx*4]
        call    .bias_token
        jmp     .bias_each
.bias_each_done:
        pop     rbx
        ret
.bias_no:
        RESTORE rsi, rdx
        ret

whole_number:                           ; rdi, rsi = text -> eax = the number, ZF set: it is something else; rdi, rsi kept
        xor     eax, eax
        xor     ecx, ecx
.next:
        movzx   edx, byte [rdi+rcx]
        sub     edx, '0'
        cmp     edx, 9
        ja      .no
        imul    eax, eax, 10
        add     eax, edx
        inc     ecx
        cmp     ecx, 9
        ja      .no
        cmp     rcx, rsi
        jb      .next
        test    ecx, ecx
        ret
.no:
        cmp     eax, eax
        ret

; --sample-test FILE: a JSON list of {"scores": [...], "history": [...], "settings": {...}, "draws": N}.
; For each of them a line with N tokens that are chosen one after the other
sample_test:
        lea     rdi, [talk_arena]
        call    use_arena
        mov     rdi, [opt_choose]
        call    plat_map_file
        test    rax, rax
        jz      .bad
        mov     rdi, rax
        mov     rsi, rdx
        call    json_read
        cmp     eax, V_LIST
        jne     .bad
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        call    sp_defaults
.case:
        dec     r12d
        js      .done
        mov     r13, [rbx+8]
        add     rbx, 16
        mov     esi, V_DICT
        mov     rdx, r13
        FIELD   "scores"
        mov     r14, rdx
        mov     eax, [r14+LS.n]
        mov     [hp_vocab], eax
        call    sample_alloc
        mov     edi, [hp_vocab]
        shl     rdi, 2
        call    mem_alloc
        mov     [logits], rax
        mov     rcx, [r14+LS.at]
        mov     r14d, [r14+LS.n]
        mov     r15, rax
.score:
        mov     rax, [rcx]
        mov     rdx, [rcx+8]
        add     rcx, 16
        call    as_float
        cvtsd2ss xmm0, xmm0
        movss   [r15], xmm0
        add     r15, 4
        dec     r14d
        jnz     .score
        mov     esi, V_DICT
        mov     rdx, r13
        FIELD   "history"
        mov     ecx, [rdx+LS.n]
        mov     [n_past], ecx
        mov     rsi, [rdx+LS.at]
        mov     rdi, [cache_ids]
        test    ecx, ecx
        jz      .settings
.token:
        mov     eax, [rsi+8]
        mov     [rdi], eax
        add     rsi, 16
        add     rdi, 4
        dec     ecx
        jnz     .token
.settings:
        call    sp_begin
        mov     esi, V_DICT
        mov     rdx, r13
        FIELD   "settings"
        mov     rdi, rdx
        call    sp_request
        call    sample_begin
        mov     esi, V_DICT
        mov     rdx, r13
        FIELD   "draws"
        mov     r14d, edx
.draw:
        call    sample
        mov     ecx, [n_past]
        mov     rdx, [cache_ids]
        mov     [rdx+rcx*4], eax
        inc     dword [n_past]
        mov     edi, eax
        call    out_dec
        PRINT   " "
        dec     r14d
        jnz     .draw
        PRINT   10
        jmp     .case
.bad:
        DIE     "--sample-test needs a JSON file"
.done:
        xor     edi, edi
        jmp     plat_exit
