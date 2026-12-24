; ======================================================================
; infill.asm - POST /infill: what stands between a prefix and a suffix
; ======================================================================
;
; Models for code have tokens for that.  Texts of other files go in front, in the way that
; Qwen has shown: <repo>name <file>name text <file>name text ... <prefix> <suffix> <middle>

FIM_PRE         equ 0
FIM_SUF         equ 1
FIM_MID         equ 2
FIM_REP         equ 3
FIM_SEP         equ 4
FIM_MOST        equ 2048                ; the prefix and the suffix have at most so many tokens, three quarters and one

section .bss
        alignb  8
opt_spm_infill  resd 1                  ; --spm-infill: the suffix comes first
in_quarter      resd 1                  ; a quarter of the tokens for prefix and suffix

section .rdata
; for each of them: the keys in the model file, "", and the names in vocabularies
fim_keys:       NAMES   "tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.prefix_token_id"
                NAMES   "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<PRE>", "<|code_prefix|>", "<|prefix|>", \
                        "<|plamo:fim_prefix|>", `\xE2\x96\x81<PRE>`, `<\xEF\xBD\x9Cfim\xE2\x96\x81begin\xEF\xBD\x9C>`
                NAMES   "tokenizer.ggml.fim_suf_token_id", "tokenizer.ggml.suffix_token_id"
                NAMES   "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<SUF>", "<|code_suffix|>", "<|suffix|>", \
                        "<|plamo:fim_suffix|>", `\xE2\x96\x81<SUF>`, `<\xEF\xBD\x9Cfim\xE2\x96\x81hole\xEF\xBD\x9C>`
                NAMES   "tokenizer.ggml.fim_mid_token_id", "tokenizer.ggml.middle_token_id"
                NAMES   "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<MID>", "<|code_middle|>", "<|middle|>", \
                        "<|plamo:fim_middle|>", `\xE2\x96\x81<MID>`, `<\xEF\xBD\x9Cfim\xE2\x96\x81end\xEF\xBD\x9C>`
                NAMES   "tokenizer.ggml.fim_rep_token_id"
                NAMES   "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"
                NAMES   "tokenizer.ggml.fim_sep_token_id"
                NAMES   "<|file_sep|>", "<|plamo:file_separator|>"
section CODE

fim_token:                              ; edi = FIM_* -> eax = this token, SF set: the model has none
        SAVE    rbx, r12
        lea     rbx, [fim_keys]
        lea     r12d, [rdi*2]
.list:                                  ; past the lists before
        test    r12d, r12d
        jz      .key
        movzx   eax, byte [rbx]
        lea     rbx, [rbx+rax+1]
        test    eax, eax
        jnz     .list
        dec     r12d
        jmp     .list
.key:
        movzx   esi, byte [rbx]
        lea     rdi, [rbx+1]
        lea     rbx, [rdi+rsi]
        test    esi, esi
        jz      .name
        call    kv_find
        test    rax, rax
        jz      .key
        mov     rdi, rax
        call    kv_int
        mov     ecx, [vt_n]
        cmp     rax, rcx
        jae     .key
        jmp     .ret
.name:
        movzx   esi, byte [rbx]
        mov     eax, -1
        test    esi, esi
        jz      .ret
        lea     rdi, [rbx+1]
        lea     rbx, [rdi+rsi]
        call    vocab_find
        test    eax, eax
        js      .name
.ret:
        test    eax, eax
        RESTORE rbx, r12
        ret

h_infill:                               ; POST /infill
        mov     esi, RK_OWN
        lea     rax, [infill_prepare]
        jmp     reply_request

infill_prepare:                         ; rdi = LS of the request, like text_prepare
        SAVE    rbp, r12, r13, r14, r15
        mov     r12, rdi
        call    rq_common
        mov     dword [rbx+CN.status], 501
        mov     edi, FIM_PRE
        call    fim_token
        js      .no_prefix
        mov     edi, FIM_SUF
        call    fim_token
        js      .no_suffix
        mov     edi, FIM_MID
        call    fim_token
        js      .no_middle
        mov     dword [rbx+CN.status], 400
        mov     qword [call_tools], 0
        mov     dword [turn_count], 0
        mov     dword [turn_begin], 0
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "prompt"
        cmp     eax, V_STR
        je      .prompt
        cmp     eax, V_NONE
        ja      .prompt_wrong
        VTEXT   ""
.prompt:
        mov     [rq_prompt], rax
        mov     [rq_prompt+8], rdx

        ; the other files
        mov     edi, FIM_REP
        call    fim_token
        js      .no_name
        call    .put
        LSTR    rdi, esi, "myproject", 10
        xor     edx, edx
        call    turn_add
.no_name:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "input_extra"
        cmp     eax, V_NONE
        jbe     .files_done
        cmp     eax, V_LIST
        jne     .extra_wrong
        mov     r14, [rdx+LS.at]
        mov     r15d, [rdx+LS.n]
.file:
        dec     r15d
        js      .files_done
        mov     edi, FIM_SEP
        call    fim_token
        js      .no_sign
        call    .put
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        FIELD   "filename"
        cmp     eax, V_STR
        je      .file_name
        cmp     eax, V_NONE
        ja      .file_wrong
        VTEXT   "tmp"
.file_name:
        push    rbx
        mov     rbx, rdx
        mov     rbp, rax
        SB_BEGIN
        mov     rsi, rbp
        mov     rdx, rbx
        call    put_val
        PUT     10
        SB_END
        pop     rbx
        call    .text
        jmp     .file_text
.no_sign:
        LSTR    rdi, esi, 10, 10, "--- snippet ---", 10, 10
        xor     edx, edx
        call    turn_add
.file_text:
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        add     r14, 16
        FIELD   "text"
        cmp     eax, V_STR
        jne     .file_wrong
        call    .text
        jmp     .file
.files_done:
        mov     edi, FIM_SEP
        call    fim_token
        js      .files_cut
        call    .put
        LSTR    rdi, esi, "filename", 10
        xor     edx, edx
        call    turn_add
.files_cut:                             ; they get what the context has room for beside the rest; the last ones stay
        mov     eax, [n_ctx]
        mov     ecx, eax                ; (a small context is shared by both)
        shr     ecx, 1
        mov     edx, FIM_MOST
        cmp     ecx, edx
        cmova   ecx, edx
        and     ecx, -4
        sub     eax, ecx
        shr     ecx, 2
        mov     [in_quarter], ecx
        mov     ecx, [choice+SMP.max]
        add     ecx, ecx
        sub     eax, ecx
        mov     ecx, 0
        cmovs   eax, ecx
        mov     ecx, [turn_count]
        cmp     ecx, TOKENS_MAX         ; (then not all of them are there)
        jae     .files_fit
        sub     ecx, eax
        jbe     .files_fit
        lea     rdi, [tokens]
        lea     rsi, [rdi+rcx*4]
        mov     ecx, eax
        rep     movsd
        mov     [turn_count], eax
.files_fit:

        ; the prefix with the prompt, and the suffix
        mov     rax, [rq_prompt]
        mov     rdx, [rq_prompt+8]
        mov     r8d, 1
        xor     r9d, r9d
        call    tokens_of
        SAVE    rax, rdx                ; [rsp+8] the prompt, [rsp] its tokens
        mov     esi, V_DICT
        mov     rdx, r12
        LSTR    rdi, ecx, "input_prefix"
        call    text_of
        xor     r8d, r8d
        xor     r9d, r9d
        call    tokens_of
        imul    r13d, [in_quarter], 3
        mov     ecx, edx
        sub     ecx, r13d
        cmova   edx, r13d
        jbe     .prefix_whole
        lea     rax, [rax+rcx*4]        ; its end
.prefix_whole:
        mov     r13, rax
        mov     r14d, edx
        mov     esi, V_DICT
        mov     rdx, r12
        LSTR    rdi, ecx, "input_suffix"
        call    text_of
        xor     r8d, r8d
        xor     r9d, r9d
        call    tokens_of
        mov     ecx, [in_quarter]
        sub     ecx, 2
        sub     ecx, [rsp]
        mov     esi, 0
        cmovs   ecx, esi
        cmp     edx, ecx
        cmova   edx, ecx
        mov     r15, rax
        mov     ebp, edx
        cmp     dword [add_bos], 0
        je      .no_bos
        mov     eax, [tok_bos]
        call    .put
.no_bos:
        cmp     dword [opt_spm_infill], 0
        jne     .suffix_first
        call    .prefix
        call    .suffix
        jmp     .middle
.suffix_first:
        call    .suffix
        call    .prefix
.middle:
        RESTORE rcx, rdx                ; (they are not needed any more)
        mov     edi, FIM_MID
        call    fim_token
        call    .put
        mov     rdi, r12
        call    text_form
        xor     eax, eax
        RESTORE rbp, r12, r13, r14, r15
        ret

.prefix:
        mov     edi, FIM_PRE
        call    fim_token
        call    .put
        mov     rsi, r13
        mov     ecx, r14d
        call    .copy
        mov     rsi, [rsp+16]
        mov     ecx, [rsp+8]
        jmp     .copy
.suffix:
        mov     edi, FIM_SUF
        call    fim_token
        call    .put
        mov     rsi, r15
        mov     ecx, ebp
.copy:                                  ; rsi, ecx = tokens
        mov     eax, [turn_count]
        lea     edx, [rax+rcx]
        cmp     edx, TOKENS_MAX
        ja      .copy_ret
        mov     [turn_count], edx
        lea     rdi, [tokens]
        lea     rdi, [rdi+rax*4]
        rep     movsd
.copy_ret:
        ret
.put:                                   ; eax = token
        mov     ecx, [turn_count]
        cmp     ecx, TOKENS_MAX
        jae     .copy_ret
        lea     rdx, [tokens]
        mov     [rdx+rcx*4], eax
        inc     dword [turn_count]
        ret
.text:                                  ; rax, rdx = text: its tokens
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        xor     edx, edx
        jmp     turn_add
.no_prefix:
        DIE     "Infill is not supported by this model: prefix token is missing. "
.no_suffix:
        DIE     "Infill is not supported by this model: suffix token is missing. "
.no_middle:
        DIE     "Infill is not supported by this model: middle token is missing. "
.prompt_wrong:
        DIE     '"prompt" must be a string'
.extra_wrong:
        DIE     '"input_extra" must be an array of {"filename": string, "text": string}'
.file_wrong:
        DIE     '"input_extra" needs objects with "text" and perhaps "filename", both texts'
