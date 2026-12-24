; ======================================================================
; shapes.asm - tool calls as a grammar: the shape that the chat template
;              gives to calls, with the tools of a request in it
; ======================================================================
;
; calls.asm reads what a model has written; this is the other direction.  The text with two calls that
; the template has made is cut at their arguments:
;
;     <tool_call>\n{"name": "NAME", "arguments":        ARGUMENTS
;     }\n</tool_call>\n<tool_call>\n{"name": "NAME", "arguments":        ARGUMENTS
;     }\n</tool_call>
;
; These are fs_first, fs_next and fs_end.  For every tool they get its name, and its schema makes a rule for the
; arguments.  When tool_choice demands a call, the reply has to follow this grammar from the beginning.  In all
; other cases it waits until a reply shows the first mark of a call: from there on nothing can go wrong with it.

FA_NONE         equ 0                   ; the shape of calls is not known.  The arguments are:
FA_JSON         equ 1                   ;   an object
FA_TEXT         equ 2                   ;   an object as a text in an object: "{\"a\": 1}"
FA_PAIRS        equ 3                   ;   (a="x", b=1) or {a:<|"|>x<|"|>,b:1}
FA_TAGS         equ 4                   ;   each between marks
FA_HEAD         equ 5                   ;   an object after a header, the way of gpt-oss

section .bss
        alignb  8
fs_vars:
fs_first        resb VAL_size           ; from the beginning of the reply to the arguments of the first call
fs_late         resb VAL_size           ;   the same from the first mark of calls on, "" = there is none
fs_next         resb VAL_size           ; from the arguments of a call to those of the next one, "" = there is only one
fs_end          resb VAL_size           ; after the last arguments
fp_open         resb VAL_size           ; FA_PAIRS: before the first name,
fp_text         resb VAL_size           ;   between a name and a text, with a quote,
fp_raw          resb VAL_size           ;   between a name and something else,
fp_quote        resb VAL_size           ;   the quote after a text,
fp_sep          resb VAL_size           ;   between two arguments,
fp_close        resb VAL_size           ;   and after the last one
fs_args         resd 1                  ; FA_*
fs_nine         resd 1                  ; 1 = an id must have nine letters
fs_plain        resd 1                  ; 1 = quotes in a text are written as they are: f(a="say "hi"")
fs_sorted       resd 1                  ; 1 = the names in an object are in the order of the alphabet
fs_vars_end:
fs_first_at     resd 2                  ; from, to in the text of the template: what became fs_first,
fs_next_at      resd 2                  ;   fs_next
fs_end_at       resd 2                  ;   and fs_end
test_ends       resq 1                  ; for --replies, where the vocabulary has no tokens: LS of the texts that end a reply
lr_key_mark     resd 1                  ; where the mark before the first name of an argument begins
pl_ka           resd 1                  ; places in (zq_ka="zq_va", zq_kb="zq_vb", zq_kd=7341)
pl_va           resd 1
pl_kb           resd 1
pl_vb           resd 1
pl_kd           resd 1
pl_num          resd 1

section .text

; ---- the shape -----------------------------------------------------------

; r14 = place in the text rbx, r15 = its bytes -> r14 = where the next token is that ends a reply, or r15
end_token:
        cmp     r14d, r15d
        jae     .ret
        lea     rdi, [rbx+r14]
        lea     rsi, [rbx+r15]
        cmp     qword [test_ends], 0
        jne     .test
        call    special_at
        test    eax, eax
        js      .next
        mov     edi, eax
        call    is_eog
        je      .ret
.next:
        inc     r14d
        jmp     end_token
.ret:
        ret
.test:
        SAVE    r12, r13
        mov     r13, rsi
        mov     r12, rdi
        mov     r9, [test_ends]
        mov     r8d, [r9+LS.n]
        mov     r9, [r9+LS.at]
.test_next:
        dec     r8d
        js      .test_no
        mov     ecx, [r9+4]
        mov     rsi, [r9+8]
        add     r9, 16
        lea     rax, [r12+rcx]
        cmp     rax, r13
        ja      .test_next
        mov     rdi, r12
        repe    cmpsb
        jne     .test_next
        RESTORE r12, r13
        ret
.test_no:
        RESTORE r12, r13
        jmp     .next

; The prompt r13 of r12 bytes, and the text rbx of r15 bytes that goes on with a reply: -> r14 = where that begins
differs:
        mov     rcx, r12
        cmp     rcx, r15
        cmova   rcx, r15
        xor     r14d, r14d
.same:
        cmp     r14, rcx
        jae     .ret
        mov     al, [rbx+r14]
        cmp     al, [r13+r14]
        jne     .different
        inc     r14
        jmp     .same
.different:                             ; but not in the middle of a mark
        cmp     r14, r15
        jae     .ret
        mov     al, [rbx+r14]
        cmp     al, '<'
        je      .ret
        cmp     al, '['
        je      .ret
        test    r14, r14
        jz      .ret
        mov     al, [rbx+r14-1]
        cmp     al, ' '
        jbe     .ret
        cmp     al, '>'
        je      .ret
        cmp     al, ']'
        je      .ret
        dec     r14
        jmp     .different
.ret:
        ret

front_marks:                            ; r14d goes over white space and over marks of thoughts, not beyond r15d
        cmp     r14d, r15d
        jae     .ret
        cmp     byte [rbx+r14], ' '
        ja      .marks
        inc     r14d
        jmp     front_marks
.marks:
        lea     rsi, [think_table]
        call    mark_at
        jnz     front_marks
        mov     ecx, [an_close+4]       ; one that only this template knows
        test    ecx, ecx
        jz      .ret
        lea     eax, [r14+rcx]
        cmp     eax, r15d
        ja      .ret
        mov     rsi, [an_close+8]
        lea     rdi, [rbx+r14]
        repe    cmpsb
        jne     .ret
        mov     r14d, eax
        jmp     front_marks
.ret:
        ret

mark_at:                                ; does one of the marks rsi stand at r14d?  Then r14d goes over it -> ZF clear
        SAVE    r12
        mov     r12, rsi
.next:
        movzx   ecx, byte [r12]
        test    ecx, ecx
        jz      .ret
        lea     rsi, [r12+1]
        lea     r12, [rsi+rcx]
        lea     eax, [r14+rcx]
        cmp     eax, r15d
        ja      .next
        lea     rdi, [rbx+r14]
        repe    cmpsb
        jne     .next
        mov     r14d, eax
        or      eax, 1
.ret:
        RESTORE r12
        ret

shape_clear:
        lea     rdi, [fs_vars]
        mov     ecx, fs_vars_end - fs_vars
        xor     eax, eax
        rep     stosb
        lea     rdi, [fs_vars]
        mov     ecx, (fs_args - fs_vars) / VAL_size
        mov     eax, V_STR
.text:
        mov     [rdi], rax
        add     rdi, VAL_size
        dec     ecx
        jnz     .text
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        HAS_TEXT "length != 9"
        mov     [fs_nine], ecx
        ret

; PART variable, from, to     keeps this part of the text, and where it was in [variable_at]
%macro PART 3
        mov     esi, %2
        mov     edx, %3
        mov     [%1_at], esi
        mov     [%1_at+4], edx
        call    lr_slice
        call    lit_keep
        mov     [%1], rax
        mov     [%1+8], rdx
%endmacro

; What calls look like: rbx, r12d = the text of the template with two calls, or one, lr_* = what calls_learn knows of it
shape_learn:
        SAVE    rbp, r12, r13, r14, r15
        call    shape_clear
        call    .begin                  ; r13d = there the reply begins
        mov     eax, [fm_kind]
        cmp     eax, FK_JSON
        je      .json
        cmp     eax, FK_NAME
        je      .name
        cmp     eax, FK_TAGS
        je      .tags
        jmp     .ret

.json:
        mov     eax, [lr_args]
        call    .object
        mov     [fs_args], ecx
        PART    fs_first, r13d, r14d
        mov     ebp, r15d
        LAST    "zq_kc", ebp, r12d
        js      .one
        LAST    "{", ebp, eax
        js      .one
        call    .object
        PART    fs_next, ebp, r14d
        mov     ebp, r15d
        jmp     .one

.name:
        mov     r14d, [lr_args]
        mov     r15d, [lr_args_end]
        PART    fs_first, r13d, r14d
        mov     eax, r14d
.inside:
        inc     eax
        cmp     eax, r15d
        jae     .none
        cmp     byte [rbx+rax], ' '
        jbe     .inside
        mov     ecx, FA_JSON
        cmp     byte [rbx+rax], '"'
        je      .name_kind
        call    pairs_learn
        jz      .none
        call    quotes_learn
        mov     ecx, FA_PAIRS
.name_kind:
        mov     [fs_args], ecx
        mov     ebp, r15d
        cmp     dword [lr_second], 0
        jl      .one
        LAST    "zq_kc", [lr_second], r12d
        js      .one
.bracket:
        dec     eax
        cmp     byte [rbx+rax], '{'
        je      .bracket_found
        cmp     byte [rbx+rax], '('
        jne     .bracket
.bracket_found:
        PART    fs_next, ebp, eax
        mov     ebp, [lr_tail]
        jmp     .one

.tags:
        call    value_mark              ; a value must have an end that can be found
        jz      .none
        PART    fs_first, r13d, [lr_key_mark]
        mov     ebp, [lr_args_end]
        cmp     dword [lr_second], 0
        jl      .tags_end
        LAST    "zq_vc", [lr_second], r12d
        js      .tags_end
        LAST    "zq_kc", [lr_second], eax ; (it can stand behind the value once more)
        js      .tags_end
        sub     eax, [lr_key]           ; its mark is as long as that of the first name
        add     eax, [lr_key_mark]
        PART    fs_next, ebp, eax
        lea     rcx, [fs_next]
        call    .without_end
        jnz     .none
        mov     ebp, [lr_tail]
.tags_end:
        call    .end
        lea     rcx, [fs_end]
        call    .without_end
        jnz     .none
        mov     dword [fs_args], FA_TAGS
        jmp     .late

.one:
        call    .end
.late:                                  ; every call names its tool before the arguments, and nowhere else
        LAST    "zq_second", [fs_first_at], [fs_first_at+4]
        jns     .none
        LAST    "zq_first", [fs_end_at], [fs_end_at+4]
        jns     .none
        LAST    "zq_second", [fs_end_at], [fs_end_at+4]
        jns     .none
        cmp     dword [fm_by_id], 0     ; (or its id does it)
        jne     .late_ids
        LAST    "zq_first", [fs_first_at], [fs_first_at+4]
        js      .none
        cmp     dword [fs_next+4], 0
        je      .names_good
        LAST    "zq_first", [fs_next_at], [fs_next_at+4]
        jns     .none
        LAST    "zq_second", [fs_next_at], [fs_next_at+4]
        js      .none
        jmp     .names_good
.late_ids:
        LAST    "call00001", [fs_first_at], [fs_first_at+4]
        js      .none
        cmp     dword [fs_next+4], 0
        je      .names_good
        LAST    "call00002", [fs_next_at], [fs_next_at+4]
        js      .none
.names_good:                            ; the mark that the reader waits for
        mov     rsi, [fs_first]
        mov     rdx, [fs_first+8]
        xor     eax, eax
        cmp     dword [fm_starts_n], 0
        je      .late_known             ; no marks: a reply begins with the call
        mov     rcx, [fm_starts]
        mov     r8, [fm_starts+8]
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .ret
.late_known:
        add     rdx, rax
        shl     rax, 32
        sub     rsi, rax
        mov     [fs_late], rsi
        mov     [fs_late+8], rdx
        cmp     dword [fs_args], FA_JSON
        jne     .ret
        call    order_learn
        jmp     .ret
.none:
        mov     dword [fs_args], FA_NONE
.ret:
        RESTORE rbp, r12, r13, r14, r15
        ret

.begin:                                 ; -> r13d = where the reply begins: the prompt of the same conversation ends there
        SAVE    r12, r14, r15
        mov     r15d, r12d
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"}],', ZQ_TOOLS, ',"add_generation_prompt":true}'
        call    json_read
        mov     rdi, rdx
        call    prompt_text
        mov     r14d, [lr_begin]
        cmp     eax, V_STR
        jne     .begin_known
        mov     r13, rdx
        shr     rax, 32
        mov     r12, rax
        call    differs
        push    r14
        call    front_marks
        pop     rax
        cmp     eax, r12d               ; the whole prompt is there: nothing can be more exact
        je      .begin_known
        mov     eax, [lr_begin]         ; both must be right
        cmp     r14d, eax
        cmova   r14d, eax
.begin_known:
        mov     r13d, r14d
        RESTORE r12, r14, r15
        ret

.object:                                ; eax = place of a { -> r14d, r15d = the object, or the text that it stands in, ecx = FA_*
        mov     r14d, eax
        mov     ecx, FA_JSON
        test    eax, eax
        jz      .object_end
        cmp     byte [rbx+rax-1], '"'
        jne     .object_end
        dec     r14d
        mov     ecx, FA_TEXT
.object_end:
        push    rcx
        mov     eax, r14d
        call    whole_end
        mov     r15d, eax
        pop     rcx
        ret

.end:                                   ; what follows the last arguments, which end at ebp
        mov     r14d, ebp
        mov     r15d, r12d
        call    end_token
        mov     esi, ebp
        mov     edx, r14d
        mov     [fs_end_at], esi
        mov     [fs_end_at+4], edx
        call    lr_slice
        mov     rsi, rax
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        call    lit_keep
        mov     [fs_end], rax
        mov     [fs_end+8], rdx
        ret

.without_end:                           ; the text [rcx] begins with the mark after a value: it goes -> ZF clear: it does not
        mov     rdi, [rcx+8]
        mov     r8d, [rcx+4]
        mov     rsi, [fm_val_end+8]
        mov     r9d, [fm_val_end+4]
.trim:
        test    r9d, r9d
        jz      .without_ret
        cmp     byte [rsi+r9-1], ' '
        ja      .trimmed
        dec     r9d
        jmp     .trim
.trimmed:
        cmp     r8d, r9d
        jb      .without_no
        mov     r10, rcx
        mov     ecx, r9d
        repe    cmpsb
        jne     .without_ret
        mov     [r10+8], rdi
        sub     r8d, r9d
        mov     [r10+4], r8d
        cmp     eax, eax
.without_ret:
        ret
.without_no:
        or      eax, 1
        ret

; Arguments like (a="x", b=1): r14d, r15d = where they are in the text rbx -> fp_*, ZF set: they are of another kind
pairs_learn:
        SAVE    rbp
%macro PLACE 2                          ; text, variable
        LAST    %1, r14d, r15d
        js      .none
        mov     [%2], eax
%endmacro
        PLACE   "zq_ka", pl_ka
        PLACE   "zq_va", pl_va
        PLACE   "zq_kb", pl_kb
        PLACE   "zq_vb", pl_vb
        PLACE   "zq_kd", pl_kd
        PLACE   "7341", pl_num
        KEEP    fp_open, r14d, [pl_ka]
        mov     ebp, [pl_ka]
        add     ebp, 5
        KEEP    fp_text, ebp, [pl_va]
        mov     ebp, [pl_va]
        add     ebp, 5
        KEEP    fp_sep, ebp, [pl_kb]
        mov     ebp, [pl_kd]
        add     ebp, 5
        KEEP    fp_raw, ebp, [pl_num]
        mov     ebp, [pl_num]
        add     ebp, 4
        KEEP    fp_close, ebp, r15d
        ; a text has a quote more in front of it, and the same one behind it
        mov     eax, [fp_text+4]
        mov     ecx, [fp_raw+4]
        sub     eax, ecx
        jle     .none
        mov     rdx, [fp_text+8]
        mov     rsi, rdx
        mov     rdi, [fp_raw+8]
        add     rdx, rcx                ; the quote, of eax bytes
        repe    cmpsb
        jne     .none
        cmp     [fp_sep+4], eax
        jb      .none
        mov     ecx, eax
        mov     rsi, rdx
        mov     rdi, [fp_sep+8]
        mov     [fp_quote+8], rdi
        repe    cmpsb
        jne     .none
        mov     [fp_quote+4], eax
        mov     [fp_sep+8], rdi
        sub     [fp_sep+4], eax
        or      eax, 1
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbp
        ret

; Does the template write the names in an object in the order of the alphabet?  -> [fs_sorted]
order_learn:
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        HAS_TEXT "sort_keys"
        test    ecx, ecx
        jz      .ret
        SAVE    rbx
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","content":"","tool_calls":[{"id":"call00001",', \
                '"type":"function","function":{"name":"zq_first","arguments":{"zq_kb":1,"zq_ka":2}}}]}],', ZQ_TOOLS, ',"add_generation_prompt":false}'
        call    json_read
        mov     rdi, rdx
        call    prompt_text
        cmp     eax, V_STR
        jne     .end
        mov     rsi, rax
        VTEXT_IN rcx, r8, "@u@"         ; (the list of tools stands before it)
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .end
        mov     rbx, rax
        VTEXT_IN rcx, r8, "zq_kb"
        mov     rdi, rbx
        call    find_text
        xchg    rbx, rax
        VTEXT_IN rcx, r8, "zq_ka"
        mov     rdi, rax
        call    find_text
        cmp     rax, rbx
        setl    al
        movzx   eax, al
        mov     [fs_sorted], eax
.end:
        RESTORE rbx
.ret:
        ret

; The way of gpt-oss, with the name of a tool in a header: can a reply have several calls?  What is between them -> fs_next
heads_learn:
        SAVE    rbx, r12, r13
        mov     dword [ct_calls], 1
        xor     edx, edx
        xor     ecx, ecx
        call    zq_render
        cmp     eax, V_STR
        jne     .ret
        mov     rbx, rdx
        shr     rax, 32
        mov     r12d, eax
        LAST    "@u@", 0, r12d
        js      .ret
        mov     r13d, eax
        LAST    "zq_second", r13d, r12d
        js      .ret
        mov     r12d, eax
        LAST    "zq_first", r13d, r12d
        js      .ret
        LAST    "<|start|>assistant", eax, r12d
        js      .ret
        mov     r12d, eax
        LAST    "}", r13d, r12d         ; the end of the first arguments
        js      .ret
        lea     r13d, [r12+18]
        inc     eax
        KEEP    fs_next, eax, r13d
        mov     dword [ct_calls], 3
.ret:
        RESTORE rbx, r12, r13
        ret

; Does the template write quotes that stand in a text as they are?  -> [fs_plain]
quotes_learn:
        cmp     dword [fp_quote+4], 1
        jne     .ret
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","content":"","tool_calls":[{"id":"call00001",', \
                '"type":"function","function":{"name":"zq_first","arguments":{"zq_ka":"zq', "'", 'a\"b"}}}]}],', ZQ_TOOLS, ',"add_generation_prompt":false}'
        call    json_read
        mov     rdi, rdx
        call    prompt_text
        cmp     eax, V_STR
        jne     .ret
        HAS_TEXT "zq'a", '"b'
        mov     [fs_plain], ecx
.ret:
        ret

; The mark that ends a value: fm_val_end without white space -> rsi = where it is, rcx = its bytes, ZF set: there is none
value_mark:
        mov     rsi, [fm_val_end+8]
        mov     edx, [fm_val_end+4]
        add     rdx, rsi
.white:
        cmp     rsi, rdx
        jae     .none
        cmp     byte [rsi], ' '
        ja      .mark
        inc     rsi
        jmp     .white
.mark:
        mov     rcx, rsi
.next:
        inc     rcx
        cmp     rcx, rdx
        jae     .end
        cmp     byte [rcx], ' '
        ja      .next
.end:
        sub     rcx, rsi
        ret
.none:
        xor     ecx, ecx
        ret

; ---- models whose template writes no calls ----------------------------------

; SHAPE variable, text
%macro SHAPE 2+
        VTEXT   %2
        mov     [%1], rax
        mov     [%1+8], rdx
%endmacro

calls_guess:                            ; what calls_learn could not find out: fm_* and fs_* as most of the others have them
        mov     dword [fm_starts_n], 1
        LSTR    rdi, esi, "<|tool_call_start|>"
        call    .known
        jnz     .python
        VTEXT_IN rcx, r8, "List of tools: "
        call    .in_template
        jnz     .python
        LSTR    rdi, esi, "<|tool_call|>"
        call    .known
        jnz     .list

        mov     dword [fm_kind], FK_JSON
        SHAPE   fm_lead, "<tool_call>"
        SHAPE   fm_starts, "<tool_call>"
        SHAPE   fm_rest, "</tool_call>"
        SHAPE   fs_first, "<tool_call>", 10, '{"name": "', H_NAME, '", "arguments": '
        SHAPE   fs_next, "}", 10, "</tool_call>", 10, "<tool_call>", 10, '{"name": "', H_NAME, '", "arguments": '
        SHAPE   fs_end, "}", 10, "</tool_call>"
        mov     dword [fs_args], FA_JSON
        jmp     .late

.list:                                  ; Granite 3, Phi 4 mini
        mov     dword [fm_kind], FK_JSON
        SHAPE   fm_lead, "<|tool_call|>"
        SHAPE   fm_starts, "<|tool_call|>"
        SHAPE   fm_rest, "<|/tool_call|>"
        SHAPE   fs_first, '<|tool_call|>[{"name": "', H_NAME, '", "arguments": '
        SHAPE   fs_next, '}, {"name": "', H_NAME, '", "arguments": '
        SHAPE   fs_end, "}]"
        mov     dword [fs_args], FA_JSON
        LSTR    rdi, esi, "<|/tool_call|>"
        call    .known
        jz      .late
        SHAPE   fs_end, "}]<|/tool_call|>"
        jmp     .late

.python:                                ; LFM2
        mov     dword [fm_kind], FK_NAME
        mov     dword [fm_loose], 1
        SHAPE   fm_lead, "<|tool_call_start|>"
        SHAPE   fm_starts, "<|tool_call_start|>"
        SHAPE   fm_rest, ", ]<|tool_call_end|>"
        SHAPE   fs_first, "<|tool_call_start|>[", H_NAME
        SHAPE   fs_next, ", ", H_NAME
        SHAPE   fs_end, "]<|tool_call_end|>"
        SHAPE   fp_open, "("
        SHAPE   fp_text, '="'
        SHAPE   fp_raw, "="
        SHAPE   fp_quote, '"'
        SHAPE   fp_sep, ", "
        SHAPE   fp_close, ")"
        mov     dword [fs_args], FA_PAIRS
.late:
        mov     rax, [fs_first]
        mov     rdx, [fs_first+8]
        mov     [fs_late], rax
        mov     [fs_late+8], rdx
        ret
.known:                                 ; rdi, esi = a mark -> ZF clear: the template speaks of it, or the vocabulary has it
        mov     eax, -1
        SAVE    rdi, rsi
        cmp     qword [vt_tab], 0       ; (for tests there is none)
        je      .no_vocab
        call    vocab_find
.no_vocab:
        RESTORE r8, rcx
        inc     eax
        jnz     .known_ret
        shl     rcx, 32
        or      rcx, V_STR
.in_template:                           ; rcx, r8 = text
        mov     rsi, [ct_text]
        mov     rdx, [ct_text+8]
        xor     edi, edi
        call    find_text
        inc     rax
.known_ret:
        ret

; ---- from the shape to rules -----------------------------------------------

section .bss
        alignb  8
sh_name         resb VAL_size           ; the tool of which the rules are,
sh_rule         resb VAL_size           ;   what their names begin with,
sh_key          resb VAL_size           ;   and the argument
sh_rules        resq 1                  ; LS: the rule of every argument
sh_need         resq 1                  ; the arguments that must be there, a bit for each,
sh_seen         resq 1                  ;   and those that can be there only once
sh_late         resd 1                  ; 1 = the grammar begins with the first mark of a call
sh_simple       resd 1                  ; 1 = the arguments can be anything: with their schemas it is too much
sh_unknown      resd 1                  ; 1 = there is a tool that cannot be described
                resd 1
sh_word         resb VAL_size           ; the type of a value in place of "number", or V_UNDEF
section .text

shape_text:                             ; rsi, rdx = a literal -> rax, rdx = it with names in place of the holes
        SAVE    r12, r13
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        add     r13, rdx
        SB_BEGIN
.next:
        cmp     r12, r13
        jae     .end
        movzx   edi, byte [r12]
        inc     r12
        lea     rcx, [sh_name]
        cmp     edi, H_NAME
        je      .hole
        lea     rcx, [sh_key]
        cmp     edi, H_KEY
        je      .hole
        call    put_char
        jmp     .next
.hole:
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        call    put_val
        jmp     .next
.end:
        SB_END
        RESTORE r12, r13
        ret

; [rcx] = a literal: as a part of a rule.  White space between marks can also be left out or be longer
put_shape:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [rcx+8]
        mov     r13d, [rcx+4]
        add     r13, r12
        mov     rbp, r12                ; the beginning of it all
.run:
        mov     r14, r12
.next:
        cmp     r12, r13
        jae     .last
        movzx   eax, byte [r12]
        cmp     eax, ' '
        jbe     .white
        cmp     eax, H_ID
        je      .hole
        cmp     eax, H_NAME
        je      .hole
        cmp     eax, H_KEY
        je      .hole
        call    .digits                 ; the number of a call, "0": it can be any number
        jnz     .number
.step:
        inc     r12
        jmp     .next
.last:
        call    .flush
        RESTORE rbx, rbp, r12, r13, r14
        ret

.white:
        mov     rbx, r12
.white_next:
        inc     rbx
        cmp     rbx, r13
        jae     .at_end
        cmp     byte [rbx], ' '
        jbe     .white_next
        mov     al, [rbx]               ; what follows it: a mark or a bracket?
        cmp     al, '<'
        je      .free
        call    .bracket
        je      .before
        cmp     al, '"'
        jne     .exact
.before:
        cmp     r12, rbp
        je      .free
        mov     al, [r12-1]             ; and what stands before it is no word
        call    .word
        jne     .free
        jmp     .exact
.at_end:
        cmp     r12, rbp
        je      .free
        mov     al, [r12-1]
        cmp     al, ':'
        je      .free
        cmp     al, ','
        je      .free
        cmp     al, '>'
        je      .free
        call    .bracket
        je      .free
.exact:
        mov     r12, rbx
        jmp     .next
.free:
        call    .flush
        PUT     "reply-gap "
        mov     r12, rbx
        jmp     .run

.number:                                ; "1" with rbx = the second quote
        inc     r12
        call    .flush
        PUT     "[0-9]+ "
        mov     r12, rbx
        jmp     .run

.hole:
        push    rax
        call    .flush
        pop     rax
        inc     r12
        cmp     eax, H_ID
        je      .id
        lea     rcx, [sh_name]
        lea     rdx, [sh_key]
        cmp     eax, H_KEY
        cmove   rcx, rdx
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        call    put_literal
        PUT     " "
        lea     rbx, [r12+1]            ; f:0 is the first call, and all others count on
        cmp     rbx, r13
        jae     .run
        cmp     byte [r12], ':'
        jne     .run
        call    .digit_here
        ja      .run
.count:
        inc     rbx
        cmp     rbx, r13
        jae     .count_end
        call    .digit_here
        jbe     .count
.count_end:
        PUT     '":" [0-9]{1,4} '
        mov     r12, rbx
        jmp     .run
.digit_here:                            ; -> flags: "above" = no digit at rbx
        mov     al, [rbx]
        sub     al, '0'
        cmp     al, 9
        ret
.id:
        cmp     dword [fm_by_id], 0
        jne     .id_name
        PUT     "reply-id "
        jmp     .run
.id_name:                               ; functions.f:0
        PUT     '"functions." '
        mov     rsi, [sh_name]
        mov     rdx, [sh_name+8]
        call    put_literal
        PUT     ' ":" [0-9]{1,4} '
        jmp     .run

.flush:                                 ; the characters from r14 to r12
        mov     rsi, r12
        sub     rsi, r14
        jz      .flush_ret
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r14
        call    put_literal
        PUT     " "
.flush_ret:
        ret
.digits:                                ; does a number in quotes begin at r12? -> ZF clear: yes, rbx = the second quote
        cmp     byte [r12], '"'
        jne     .digits_no
        mov     rbx, r12
.digit:
        inc     rbx
        cmp     rbx, r13
        jae     .digits_no
        mov     al, [rbx]
        cmp     al, '"'
        je      .digits_end
        sub     al, '0'
        cmp     al, 9
        jbe     .digit
.digits_no:
        cmp     eax, eax
        ret
.digits_end:
        mov     rax, rbx
        sub     rax, r12
        dec     rax
        ret
.bracket:                               ; al = one of { } [ ] ( ) -> ZF set
        cmp     al, '{'
        je      .bracket_ret
        cmp     al, '}'
        je      .bracket_ret
        cmp     al, '['
        je      .bracket_ret
        cmp     al, ']'
        je      .bracket_ret
        cmp     al, '('
        je      .bracket_ret
        cmp     al, ')'
.bracket_ret:
        ret
.word:                                  ; al = letter or digit -> ZF set
        mov     ah, al
        or      ah, 0x20
        sub     ah, 'a'
        cmp     ah, 25
        jbe     .word_yes
        mov     ah, al
        sub     ah, '0'
        cmp     ah, 9
        ja      .word_ret
.word_yes:
        cmp     al, al
.word_ret:
        ret

; The rules for calls of the tools of the request.  edi = 1: from the first mark on -> rax, rdx = a text with
; the names of the rules in it, for a rule that stands for all of them; V_UNDEF: there is no grammar for them
calls_rules:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [sh_late], edi
        mov     dword [sh_unknown], 0
        mov     dword [sh_word], V_UNDEF
        cmp     dword [fs_args], FA_NONE
        je      .none
        lea     rcx, [fs_first]
        lea     rax, [fs_late]
        test    edi, edi
        cmovnz  rcx, rax
        mov     r15, rcx                ; what stands before the first arguments
        cmp     dword [fs_args], FA_HEAD
        je      .begin
        cmp     dword [rcx+4], 0
        je      .none
.begin:
        call    list_new
        mov     r13, rdx                ; the numbers of the tools
        mov     rbx, [call_tools]
        xor     r12d, r12d
.tool:
        cmp     r12d, [rbx+LS.n]
        jae     .tools_done
        mov     eax, r12d
        shl     eax, 4
        add     rax, [rbx+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        cmp     esi, V_DICT
        jne     .tool_next
        call    tool_part
        FIELD   "name"
        cmp     eax, V_STR
        jne     .tool_next
        mov     [sh_name], rax
        mov     [sh_name+8], rdx
        mov     [cl_name], rax
        mov     [cl_name+8], rdx
        call    .allowed
        jz      .tool_next
        call    tool_find
        SB_BEGIN
        PUT     "tool-"
        mov     edi, r12d
        call    put_int
        SB_END
        mov     [sh_rule], rax
        mov     [sh_rule+8], rdx
        call    tool_args               ; rax, rdx = the rule of its arguments
        mov     r14, rax
        mov     rbp, rdx
        SB_BEGIN
        call    .put_first
        mov     rsi, r14
        mov     rdx, rbp
        call    put_val
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "-first"
        call    shape_rule
        cmp     dword [fs_next+4], 0
        je      .one
        SB_BEGIN
        lea     rcx, [fs_next]
        call    put_shape
        cmp     dword [fs_args], FA_HEAD
        jne     .next_args
        call    .whole_head
.next_args:
        mov     rsi, r14
        mov     rdx, rbp
        call    put_val
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "-next"
        call    shape_rule
.one:
        mov     rdi, r13
        mov     esi, V_INT
        mov     edx, r12d
        call    list_add
.tool_next:
        inc     r12d
        jmp     .tool
.tools_done:
        cmp     dword [r13+LS.n], 0
        je      .none
        cmp     dword [sh_unknown], 0
        jne     .none
        VTEXT_IN rcx, r8, "[ \t\n]{0,24}"
        DICT_SET [sc_rules], "reply-gap"
        VTEXT_IN rcx, r8, "[a-zA-Z0-9_-]{1,64}"
        cmp     dword [fs_nine], 0
        je      .id
        VTEXT_IN rcx, r8, "[a-zA-Z0-9]{9}"
.id:
        DICT_SET [sc_rules], "reply-id"
        SB_BEGIN
        call    .put_gap
        VTEXT   "-first"
        call    .put_all
        cmp     dword [fs_next+4], 0
        je      .no_more
        cmp     dword [rq_one_call], 0
        jne     .no_more
        PUT     " "
        VTEXT   "-next"
        call    .put_all
        PUT     "*"
.no_more:
        PUT     " "
        lea     rcx, [fs_end]
        call    put_shape
        cmp     dword [fs_args], FA_HEAD
        je      .complete
        PUT     "[ \t\n]{0,2}"          ; (more would only cost time: all is said)
.complete:
        SB_END
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.put_gap:                               ; many models write a new line before their calls
        cmp     dword [fs_args], FA_HEAD
        je      .put_gap_ret
        PUT     "reply-gap "
.put_gap_ret:
        ret

.put_all:                               ; (tool-0-first | tool-1-first): rax, rdx = the end of these names
        SAVE    r12, r14, r15
        mov     r14, rax
        mov     r15, rdx
        PUT     "("
        xor     r12d, r12d
.put_next:
        test    r12d, r12d
        jz      .put_first_one
        PUT     " | "
.put_first_one:
        PUT     "tool-"
        mov     eax, r12d
        shl     eax, 4
        add     rax, [r13+LS.at]
        mov     edi, [rax+8]
        call    put_int
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        inc     r12d
        cmp     r12d, [r13+LS.n]
        jb      .put_next
        PUT     ")"
        RESTORE r12, r14, r15
        ret

.put_first:                             ; what stands before the arguments of the first call
        mov     rcx, r15
        cmp     dword [fs_args], FA_HEAD
        jne     put_shape
        mov     rsi, [sh_name]
        mov     rdx, [sh_name+8]
        cmp     dword [sh_late], 0      ; then the reader has read the header already, only the name is told
        je      .whole_head
        call    put_literal
        PUT     ' "\n" '
        ret
.whole_head:
        PUT     '('
        call    .channel
        PUT     '" to=functions." '
        call    .put_name
        PUT     ' | reply-gap "to=functions." '
        call    .put_name
        PUT     ' '
        call    .channel
        PUT     ') reply-gap ("<|constrain|>"? reply-gap "json")? "<|message|>" '
        ret
.channel:
        PUT     '"<|channel|>" ("commentary" | "analysis") '
        ret
.put_name:
        mov     rsi, [sh_name]
        mov     rdx, [sh_name+8]
        jmp     put_literal

.allowed:                               ; -> ZF clear: the request allows this tool
        mov     r9, [rq_names]
        test    r9, r9
        jz      .allowed_yes
        mov     r8d, [r9+LS.n]
        mov     r9, [r9+LS.at]
.allowed_next:
        dec     r8d
        js      .allowed_no
        mov     rsi, [r9]
        mov     rdx, [r9+8]
        add     r9, 16
        SAVE    r8, r9
        mov     rcx, [sh_name]
        mov     r8, [sh_name+8]
        call    same_text
        RESTORE r8, r9
        jne     .allowed_next
.allowed_yes:
        or      eax, 1
        ret
.allowed_no:
        xor     eax, eax
        ret

shape_rule:                             ; rsi, rdx = end of its name, rcx, r8 = its text -> rax, rdx = the name of the new rule
        SAVE    rcx, r8
        call    shape_name
        mov     rsi, rax
        RESTORE rcx, r8
        jmp     rule_add
shape_name:                             ; rsi, rdx = text -> rax, rdx = tool-N and this
        SAVE    r12, r13
        mov     r12, rsi
        mov     r13, rdx
        SB_BEGIN
        mov     rsi, [sh_rule]
        mov     rdx, [sh_rule+8]
        call    put_val
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        SB_END
        RESTORE r12, r13
        ret

; ---- arguments ---------------------------------------------------------

; The arguments of the tool [sh_name], [cl_schema] = what they can be -> rax, rdx = the rule that stands for them
tool_args:
        SAVE    rbx, r12
        mov     rbx, [sc_rules]
        mov     r12d, [rbx+LS.n]
        lea     rax, [.rules]
        call    try
        test    ecx, ecx
        jnz     .ret
        ; A schema that nobody understands is no reason to give up: then they can be anything
        mov     [rbx+LS.n], r12d
        call    dict_new
        mov     [sc_busy], rdx
        mov     dword [sc_deep], 0
        mov     qword [sc_type], 0
        mov     dword [cl_schema], V_NONE
        call    .rules
.ret:
        RESTORE rbx, r12
        ret

.rules:
        VTEXT_IN rsi, rdx, "-"          ; rules for $ref belong to this tool
        call    shape_name
        mov     [sc_refs], rax
        mov     [sc_refs+8], rdx
        mov     eax, [fs_args]
        cmp     eax, FA_TEXT
        je      .text
        cmp     eax, FA_PAIRS
        je      members_rule
        cmp     eax, FA_TAGS
        je      members_rule
        cmp     dword [sh_simple], 0
        jne     .any
        cmp     dword [fs_sorted], 0    ; the rules for a schema want the names in the order that it has
        jne     .any
        cmp     dword [cl_schema], V_UNDEF
        je      .empty
        cmp     dword [cl_schema], V_DICT
        jne     .any
        mov     rdx, [cl_schema+8]
        cmp     dword [rdx+LS.n], 0
        je      .any
        VTEXT_IN rsi, rdx, "-args"
        call    shape_name
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [cl_schema]
        mov     rdx, [cl_schema+8]
        jmp     schema_rules
.empty:                                 ; a tool that says nothing of parameters has none
        VTEXT   '"{" space "}"'
        ret
.any:
        BASIC_RULE "object"
        ret
.text:
        BASIC_RULE "string"
        ret

; Arguments that are no object: in brackets or between marks, every one with its name.  In which order they come does
; not matter: the rules know which ones have been there -> rax, rdx
members_rule:
        SAVE    rbx, rbp, r12, r13, r14, r15
        call    list_new
        mov     [sh_rules], rdx
        call    list_new
        mov     r14, rdx                ; LS of PM
        mov     qword [sh_need], 0
        mov     rsi, [cl_schema]
        mov     rdx, [cl_schema+8]
        cmp     esi, V_UNDEF
        je      .nothing
        cmp     esi, V_DICT
        jne     .any
        cmp     dword [sh_simple], 0
        jne     .any
        mov     [sc_root], rsi
        mov     [sc_root+8], rdx
        VTEXT_IN rcx, r8, "#"
        mov     [sc_where], rcx
        mov     [sc_where+8], r8
        call    schema_new
        mov     rbx, rax
        mov     rax, [sh_rule]
        mov     rdx, [sh_rule+8]
        mov     [rbx+SV.name], rax
        mov     [rbx+SV.name+8], rdx
        SC_GET  "properties"
        cmp     eax, V_DICT
        jne     .any
        mov     ebp, -1
        call    members_of
        xor     r12d, r12d
.member:
        cmp     r12d, [r14+LS.n]
        jae     .members_done
        mov     r13d, r12d
        shl     r13, 6
        add     r13, [r14+LS.at]
        call    member_rule
        mov     rdi, [sh_rules]
        mov     rsi, rax
        call    list_add
        cmp     qword [r13+PM.need], 0
        je      .free
        cmp     r12d, 63
        ja      .free
        bts     [sh_need], r12
.free:
        inc     r12d
        jmp     .member
.members_done:
        test    r12d, r12d
        jz      .nothing
        jmp     .order
.any:                                   ; nobody knows their names
        cmp     dword [fs_args], FA_TAGS
        jne     .any_begin
        mov     rsi, [fm_val_end+8]     ; the mark after a value has the name in it once more?  That cannot be said
        mov     ecx, [fm_val_end+4]
.any_hole:
        dec     ecx
        js      .any_begin
        cmp     byte [rsi+rcx], H_KEY
        jne     .any_hole
        mov     dword [sh_unknown], 1
.any_begin:
        SB_BEGIN
        cmp     dword [fs_args], FA_TAGS
        je      .any_tags
        lea     rcx, [fp_open]
        call    put_shape
        PUT     "(reply-pair ("
        lea     rcx, [fp_sep]
        call    put_shape
        PUT     "reply-pair)*)? "
        lea     rcx, [fp_close]
        call    put_shape
        SB_END
        SAVE    rax, rdx
        SB_BEGIN
        PUT     "[a-zA-Z0-9_-]+ "
        lea     rcx, [fp_raw]
        call    put_shape
        call    put_bare
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [sc_rules], "reply-pair"
        RESTORE rcx, r8
        jmp     .rule
.any_tags:
        PUT     "("
        lea     rcx, [fm_key]
        call    put_shape
        PUT     "[a-zA-Z0-9_-]+ "
        lea     rcx, [fm_key_text]
        call    put_shape
        call    put_free_text
        PUT     ")*"
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        jmp     .rule
.nothing:                               ; there are none
        SB_BEGIN
        cmp     dword [fs_args], FA_TAGS
        je      .nothing_end
        lea     rcx, [fp_open]
        call    put_shape
        lea     rcx, [fp_close]
        call    put_shape
.nothing_end:
        SB_END
        jmp     .ret                    ; (as it is, not as a rule: that may not be empty)

.order:                                 ; r12d = how many
        mov     r15, [sh_need]
        mov     rcx, r15
        call    count_bits
        cmp     r12d, 4
        ja      .many
        mov     ecx, r12d
        mov     eax, 1
        shl     eax, cl
        dec     eax
        mov     r15, rax
        jmp     .rules
.many:
        cmp     ecx, 4
        ja      .in_order
.rules:                                 ; r15 = those that are watched: a rule for every set of them that may be left
        mov     [sh_seen], r15
        xor     ebp, ebp
.set:
        SB_BEGIN
        mov     rsi, rbp
        mov     edi, 1
        call    .choices
        SB_END
        mov     rcx, rax
        shr     rcx, 32
        jz      .set_next
        SAVE    rax, rdx
        mov     rdi, rbp
        call    .set_name
        mov     rsi, rax
        RESTORE rcx, r8
        call    rule_add
.set_next:
        sub     rbp, r15
        and     rbp, r15
        jnz     .set
        SB_BEGIN
        cmp     dword [fs_args], FA_TAGS
        je      .args_first
        lea     rcx, [fp_open]
        call    put_shape
.args_first:
        PUT     "("
        mov     rsi, r15
        xor     edi, edi
        call    .choices
        PUT     ") "
        cmp     dword [fs_args], FA_TAGS
        je      .args_end
        lea     rcx, [fp_close]
        call    put_shape
.args_end:
        SB_END
        mov     rcx, rax
        mov     r8, rdx
.rule:                                  ; rcx, r8 = the text of the rule
        VTEXT_IN rsi, rdx, "-args"
        call    shape_rule
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.in_order:                              ; too many must be there: first these, one after the other, then the others
        SB_BEGIN
        cmp     dword [fs_args], FA_TAGS
        je      .in_order_first
        lea     rcx, [fp_open]
        call    put_shape
.in_order_first:
        xor     ebp, ebp
        xor     ebx, ebx
.in_order_next:
        cmp     ebp, 63
        ja      .in_order_step
        bt      r15, rbp
        jnc     .in_order_step
        test    ebx, ebx
        jz      .in_order_put
        call    .put_sep
.in_order_put:
        inc     ebx
        mov     edi, ebp
        call    .put_rule
        PUT     " "
.in_order_step:
        inc     ebp
        cmp     ebp, r12d
        jb      .in_order_next
        cmp     ebx, r12d
        jae     .in_order_end
        PUT     "("
        call    .put_sep
        PUT     "("
        xor     ebp, ebp
        xor     ebx, ebx
.other:
        cmp     ebp, 63
        ja      .other_new
        bt      r15, rbp
        jc      .other_step
.other_new:
        test    ebx, ebx
        jz      .other_put
        PUT     " | "
.other_put:
        inc     ebx
        mov     edi, ebp
        call    .put_rule
.other_step:
        inc     ebp
        cmp     ebp, r12d
        jb      .other
        PUT     "))* "
.in_order_end:
        cmp     dword [fs_args], FA_TAGS
        je      .args_end
        lea     rcx, [fp_close]
        call    put_shape
        jmp     .args_end

.put_sep:
        cmp     dword [fs_args], FA_TAGS
        je      .put_sep_ret
        lea     rcx, [fp_sep]
        call    put_shape
.put_sep_ret:
        ret
.put_rule:                              ; edi = number of an argument
        mov     eax, edi
        shl     rax, 4
        mov     rcx, [sh_rules]
        add     rax, [rcx+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        jmp     put_val
.set_name:                              ; rdi = a set -> rax, rdx = the name of its rule
        SB_BEGIN
        push    rdi
        PUT     "-more-"
        pop     rdi
        call    put_int
        SB_END
        mov     rsi, rax
        jmp     shape_name

; The arguments that can follow when those of the set rsi are left (of the ones in r15), edi = 1: with what separates them
.choices:
        SAVE    rbx, rbp, r13, r14
        mov     rbp, rsi
        mov     r13d, edi
        xor     ebx, ebx                ; possibilities
        test    rbp, [sh_need]
        jnz     .choice_first
        test    rbp, rbp                ; nothing has to follow
        jnz     .choice_end
        mov     rcx, r15                ; (no rule when nothing can)
        call    count_bits
        cmp     ecx, r12d
        je      .choices_ret
.choice_end:
        PUT     "| "
.choice_first:
        xor     r14d, r14d
.choice:
        mov     rax, rbp
        cmp     r14d, 63
        ja      .choice_put
        bt      r15, r14
        jnc     .choice_put             ; it can come as often as it wants
        btr     rax, r14
        jnc     .choice_next            ; it has been there
.choice_put:
        push    rax
        test    ebx, ebx
        jz      .choice_begin
        PUT     " | "
.choice_begin:
        inc     ebx
        test    r13d, r13d
        jz      .choice_rule
        call    .put_sep
.choice_rule:
        mov     edi, r14d
        call    .put_rule
        pop     rdi
        test    rdi, rdi
        jnz     .choice_more
        mov     rcx, r15
        call    count_bits
        cmp     ecx, r12d
        je      .choice_next            ; that was the last one
.choice_more:
        push    rdi
        PUT     " "
        pop     rdi
        call    .set_name
        mov     rsi, rax
        call    put_val
.choice_next:
        inc     r14d
        cmp     r14d, r12d
        jb      .choice
.choices_ret:
        RESTORE rbx, rbp, r13, r14
        ret

count_bits:                             ; rcx = a set -> ecx = how many are in it; changes only rax, r8
        xor     eax, eax
.next:
        test    rcx, rcx
        jz      .ret
        inc     eax
        lea     r8, [rcx-1]
        and     rcx, r8
        jmp     .next
.ret:
        mov     ecx, eax
        ret

; One argument: r13 = its PM, rbx = SV of all arguments -> rax, rdx = its rule
member_rule:
        SAVE    rbp, r12, r14, r15
        mov     rax, [r13+PM.name]
        mov     rdx, [r13+PM.name+8]
        mov     [sh_key], rax
        mov     [sh_key+8], rdx
        mov     rsi, [r13+PM.schema]
        mov     rdx, [r13+PM.schema+8]
        xor     edi, edi
        call    schema_types
        mov     ebp, eax                ; TY_*
        cmp     dword [fs_args], FA_PAIRS
        je      .pairs

        ; between marks
        mov     rsi, [fm_key_text]      ; texts and all others have marks of their own?
        mov     rdx, [fm_key_text+8]
        mov     rcx, [fm_key_raw]
        mov     r8, [fm_key_raw+8]
        call    same_text
        sete    r15b
        call    .value                  ; rax, rdx = the rule of a value in JSON
        mov     r12, rax
        mov     r14, rdx
        call    .type_word
        SB_BEGIN
        lea     rcx, [fm_key]
        call    put_shape
        mov     rsi, [sh_key]
        mov     rdx, [sh_key+8]
        call    put_literal
        PUT     " "
        test    ebp, TY_STR
        jz      .raw
        test    ebp, ~TY_STR
        jz      .text
        test    r15b, r15b
        jnz     .text                   ; the same marks: then anything can stand there
        PUT     "("
        call    .put_text
        PUT     " | "
        call    .put_raw
        PUT     ")"
        jmp     .end
.text:
        call    .put_text
        jmp     .end
.raw:
        test    ebp, TY_OBJ | TY_LIST
        jz      .raw_json
        mov     rcx, [fm_val_end+8]     ; <name>...</name>: then there can be more of that kind inside
        mov     eax, [fm_val_end+4]
.raw_key:
        dec     eax
        js      .raw_json
        cmp     byte [rcx+rax], H_KEY
        jne     .raw_key
        lea     rcx, [fm_key_raw]
        call    put_shape
        call    put_free_text
        jmp     .end
.raw_json:
        call    .put_raw
        jmp     .end

.pairs:                                 ; name="text", name=1
        call    .value
        mov     r12, rax
        mov     r14, rdx
        SB_BEGIN
        mov     rsi, [sh_key]
        mov     rdx, [sh_key+8]
        call    put_literal
        PUT     " "
        lea     rcx, [fp_raw]
        call    put_shape
        cmp     dword [fp_quote+4], 1
        jne     .own_quotes
        ; everything as in Python, or as in JSON
        test    ebp, TY_OBJ | TY_LIST
        jnz     .bare
        cmp     ebp, TY_STR
        je      .python_text
        test    ebp, TY_STR
        jnz     .bare                   ; one of several kinds
        call    .put_json
        jmp     .end
.python_text:
        call    .list
        jz      .python_free
        mov     r15, r10
        PUT     '("\"" '
        mov     r10, r15
        call    .put_list
        PUT     '"\"" | "', "'", '" '
        mov     r10, r15
        call    .put_list
        PUT     '"', "'", '")'
        jmp     .end
.python_free:
        call    put_quoted
        jmp     .end
.own_quotes:
        test    ebp, TY_STR
        jz      .no_text
        cmp     ebp, TY_STR
        jne     .bare                   ; one of several kinds
        call    .list                   ; is it one of certain texts?
        jz      .free
        mov     r15, r10
        PUT     "("
        lea     rcx, [fp_quote]
        call    put_shape
        mov     r10, r15
        call    .put_list
        lea     rcx, [fp_quote]
        call    put_shape
        PUT     ")"
        jmp     .end
.free:
        call    put_quoted
        jmp     .end
.no_text:
        test    ebp, TY_OBJ | TY_LIST
        jnz     .bare
        mov     rsi, r12
        mov     rdx, r14
        call    put_val
        jmp     .end
.bare:
        call    put_bare
.end:
        SB_END
        SAVE    rax, rdx
        SB_BEGIN
        PUT     "-arg-"
        mov     rsi, [sh_key]
        mov     rdx, [sh_key+8]
        call    put_val
        SB_END
        mov     rsi, rax
        RESTORE rcx, r8
        call    shape_rule
        RESTORE rbp, r12, r14, r15
        ret

.value:                                 ; the rule of the value in JSON, for all that is no text
        VTEXT   ""
        cmp     ebp, TY_STR
        jne     .value_json
        cmp     dword [fs_args], FA_TAGS
        je      .value_ret
.value_json:
        SB_BEGIN
        PUT     "-arg-"
        mov     rsi, [sh_key]
        mov     rdx, [sh_key+8]
        call    put_val
        PUT     "-v"
        SB_END
        mov     rsi, rax
        call    shape_name
        mov     rcx, rax
        mov     r8, rdx
        mov     rax, [r13+PM.where]
        mov     rdx, [r13+PM.where+8]
        mov     [sc_where], rax
        mov     [sc_where+8], rdx
        mov     rsi, [r13+PM.schema]
        mov     rdx, [r13+PM.schema+8]
        jmp     schema_visit
.value_ret:
        ret

.put_raw:
        lea     rcx, [fm_key_raw]
        call    .put_typed
        call    .put_json
        lea     rcx, [fm_val_end]
        jmp     put_shape
.put_json:                              ; a value that is no text: r12, r14 = its rule
        PUT     "("
        mov     rsi, r12
        mov     rdx, r14
        call    put_val
        test    ebp, TY_BOOL            ; many templates write them as in Python
        jz      .no_bool
        PUT     ' | "True" | "False"'
.no_bool:
        test    ebp, TY_NULL
        jz      .no_null
        PUT     ' | "None"'
.no_null:
        PUT     ") "
        ret

.put_text:
        lea     rcx, [fm_key_text]
        call    put_shape
        call    .list
        jz      put_free_text
        call    .put_list
        lea     rcx, [fm_val_end]
        jmp     put_shape

.list:                                  ; is it one of certain texts? -> ZF clear: yes, r10 = LS of them
        mov     rsi, [r13+PM.schema]
        cmp     esi, V_DICT
        jne     .list_no
        mov     rdx, [r13+PM.schema+8]
        FIELD   "enum"
        cmp     eax, V_LIST
        jne     .list_no
        mov     r10, rdx
        mov     ecx, [rdx+LS.n]
        mov     rax, [rdx+LS.at]
        test    ecx, ecx
        jz      .list_ret
.list_next:
        cmp     dword [rax], V_STR
        jne     .list_no
        add     rax, 16
        dec     ecx
        jnz     .list_next
        or      eax, 1
.list_ret:
        ret
.list_no:
        cmp     eax, eax
        ret
.put_list:                              ; the texts of r10
        SAVE    r12, r14
        mov     r12, [r10+LS.at]
        mov     r14d, [r10+LS.n]
        PUT     "("
.put_list_next:
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    put_literal
        add     r12, 16
        dec     r14d
        jz      .put_list_end
        PUT     " | "
        jmp     .put_list_next
.put_list_end:
        PUT     ") "
        RESTORE r12, r14
        ret

.type_word:                             ; marks that name the type of the value: type="number" -> [sh_word] for this one
        mov     dword [sh_word], V_UNDEF
        mov     rsi, [fm_key_raw]
        mov     rdx, [fm_key_raw+8]
        VTEXT_IN rcx, r8, "number"
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .type_ret
        test    ebp, TY_NUM
        jnz     .type_ret
        VTEXT   "boolean"
        test    ebp, TY_BOOL
        jnz     .type_set
        VTEXT   "object"
        test    ebp, TY_OBJ
        jnz     .type_set
        VTEXT   "array"
        test    ebp, TY_LIST
        jnz     .type_set
        VTEXT   "null"
        cmp     ebp, TY_NULL
        jne     .type_ret
.type_set:
        mov     [sh_word], rax
        mov     [sh_word+8], rdx
.type_ret:
        ret
.put_typed:                             ; [rcx] = the marks before a value that is no text
        cmp     dword [sh_word], V_UNDEF
        je      put_shape
        SAVE    r12, r13, rbx
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        mov     r12, rsi
        mov     r13, rdx
        VTEXT_IN rcx, r8, "number"
        xor     edi, edi
        call    find_text
        mov     rbx, rax
        SB_BEGIN
        mov     rsi, rbx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    put_val
        mov     rsi, [sh_word]
        mov     rdx, [sh_word+8]
        call    put_val
        lea     rdx, [r13+rbx+6]
        lea     rax, [rbx+6]
        shl     rax, 32
        mov     rsi, r12
        sub     rsi, rax
        call    put_val
        SB_END
        push    rdx
        push    rax
        mov     rcx, rsp
        call    put_shape
        add     rsp, 16
        RESTORE r12, r13, rbx
        ret

put_free_text:                          ; any text, until the mark after a value, and all that comes with it
        SAVE    rbx, r12
        call    value_mark
        mov     rbx, rdx
        lea     r12, [rsi+rcx]
        shl     rcx, 32
        lea     rdx, [rsi]
        lea     rsi, [rcx+V_STR]
        call    shape_text
        SAVE    rax, rdx
        PUT     "~"
        RESTORE rsi, rdx
        call    put_literal
        PUT     " "
        sub     rbx, r12
        shl     rbx, 32
        or      rbx, V_STR
        push    r12
        push    rbx
        mov     rcx, rsp
        call    put_shape
        add     rsp, 16
        RESTORE rbx, r12
        ret

put_quoted:                             ; a text with the quotes of the family
        cmp     dword [fp_quote+4], 1
        jne     .mark
        PUT     "reply-text "
        ; Quotes in it need a \ .  Where the template does not care, the end is where a comma or a bracket follows
        VTEXT_IN rcx, r8, '"\"" ([^"\\] | "\\" .)* "\"" | "', "'", '" ([^', "'", '\\] | "\\" .)* "', "'", '"'
        cmp     dword [fs_plain], 0
        je      .rule
        VTEXT_IN rcx, r8, '"\"" ([^"\\] | "\\" . | "\"" [^,)])* "\"" | "', "'", '" ([^', "'", '\\] | "\\" . | "', "'", '" [^,)])* "', "'", '"'
.rule:
        DICT_SET [sc_rules], "reply-text"
        ret
.mark:
        lea     rcx, [fp_quote]
        call    put_shape
        PUT     "~"
        mov     rsi, [fp_quote]
        mov     rdx, [fp_quote+8]
        call    put_literal
        PUT     " "
        ret

; A value of any kind the way the family writes it: with its own quotes, and names without any
put_bare:
        SAVE    r12, r13
        SB_BEGIN
        PUT     '"true" | "false" | "null" | "True" | "False" | "None" | number | '
        call    put_quoted
        PUT     ' | "[" space (reply-bare ("," space reply-bare)*)? space "]"'
        PUT     ' | "{" space (reply-bare-kv ("," space reply-bare-kv)*)? space "}"'
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [sc_rules], "reply-bare"
        VTEXT_IN rcx, r8, '(string | "', "'", '" [^', "'", ']* "', "'", '" | [^:{}<>,"', "'", '\x5B\x5D\x00-\x20]+) ":" space reply-bare'
        DICT_SET [sc_rules], "reply-bare-kv"
        BASIC_RULE "number"
        BASIC_RULE "string"
        PUT     "reply-bare "
        RESTORE r12, r13
        ret

; ---- while a reply is written -------------------------------------------------

grammar_late:                           ; the reader has found the first mark of a call: now the grammar begins to count
        cmp     dword [gr_on], GR_WAIT
        jne     .ret
        cmp     dword [rp_call_bare], 0 ; {"name": ... can be something else: the name of a tool decides
        je      .begin
        call    .named
        jz      .ret
.begin:
        call    grammar_begin
        cmp     dword [rp_head], V_STR
        jne     .text
        mov     rdi, [rp_head+8]        ; a header has named the tool
        mov     esi, [rp_head+4]
        call    grammar_text
        test    eax, eax
        jz      .off
        LSTR    rdi, esi, 10
        call    grammar_text
.text:
        mov     eax, [rp_call_from]
        mov     rdi, [rp_call]
        add     rdi, rax
        mov     rsi, [rp_call+8]
        sub     rsi, rax
        call    grammar_text
        test    eax, eax
        jz      .off                    ; it is written in another way: then without a grammar
        mov     dword [gr_on], GR_ON
.ret:
        ret
.off:
        mov     dword [gr_on], GR_OFF
        ret

.named:                                 ; is there "f" or f( with the name of a tool? -> ZF clear: yes
        SAVE    rbx, r12, r13, r14
        mov     eax, [rp_call_from]
        mov     r12, [rp_call]
        add     r12, rax
        mov     r13, [rp_call+8]
        sub     r13, rax
        shl     r13, 32
        or      r13, V_STR
        mov     rbx, [call_tools]
        mov     r14d, [rbx+LS.n]
        mov     rbx, [rbx+LS.at]
.tool:
        dec     r14d
        js      .none
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    tool_part
        FIELD   "name"
        cmp     eax, V_STR
        jne     .tool
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, r13
        mov     rdx, r12
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .tool
        shr     rcx, 32
        add     rax, rcx
        shr     rsi, 32
        cmp     rax, rsi                ; what follows it?
        jae     .tool
        mov     al, [rdx+rax]
        cmp     al, '"'
        je      .yes
        cmp     al, '('
        jne     .tool
.yes:
        or      eax, 1
        jmp     .named_ret
.none:
        xor     eax, eax
.named_ret:
        RESTORE rbx, r12, r13, r14
        ret
