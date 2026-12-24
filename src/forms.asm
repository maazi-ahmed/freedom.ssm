; ======================================================================
; forms.asm - what a reply has to look like: a grammar, or JSON of a
;             certain schema
; ======================================================================
;
; Such a grammar describes the answer.  But a model writes more than that: thoughts before
; the answer, and the marks of its family around both.  The chat template shows where these
; stand, so the grammar for a whole reply is made here, around the one for the answer.
; A grammar that speaks of such marks itself is taken as it is.

section .bss
        alignb  8
opt_grammar     resq 1                  ; --grammar
opt_grammar_file resq 1
opt_schema      resq 1                  ; --json-schema
opt_schema_file resq 1
form_default    resb VAL_size           ; the form of every reply: a text is a grammar, an object a schema, V_UNDEF = none
rq_form         resb VAL_size           ; the one of a request
an_begin:
an_lead         resb VAL_size           ; what the template writes before an answer, without thoughts,
an_tail         resb VAL_size           ;   and what after it
an_open         resb VAL_size           ; before thoughts, "" = they follow the prompt at once,
an_close        resb VAL_size           ;   the mark that ends them, "" = it does not show them,
an_next         resb VAL_size           ;   and all that follows until the answer
an_direct       resb VAL_size           ; a prompt that ends like this has begun thoughts, without a mark; "" = there is none
AN_TEXTS        equ ($ - an_begin) / VAL_size
pf_lead         resb VAL_size           ; for put_front: what comes after it, without thoughts
pf_next         resb VAL_size           ;   and after them: an_lead and an_next, or less when calls can follow
pf_body         resb VAL_size
AN_MAX          equ 128                 ; longer texts are no marks

section CODE

form_options:                           ; the form that the command line asks for
        mov     rdi, [opt_grammar]
        test    rdi, rdi
        jz      .schema
        cmp     qword [opt_schema], 0
        jne     .both
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        jz      .ret
        or      rax, V_STR
        jmp     .set
.schema:
        mov     rdi, [opt_schema]
        test    rdi, rdi
        jz      .ret
        call    str_len
        mov     rsi, rax
        call    json_read
        cmp     eax, V_DICT
        jne     .bad
.set:
        mov     [form_default], rax
        mov     [form_default+8], rdx
.ret:
        ret
.both:
        DIE     "--grammar and --json-schema exclude each other"
.bad:
        DIE     "--json-schema needs a schema: an object in JSON"

; The form that a request asks for.  rdi = LS of the request -> [rq_form]
form_fields:
        SAVE    rbx
        mov     rbx, rdi
        mov     dword [rq_form], V_UNDEF
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "grammar"
        cmp     eax, V_STR
        jne     .schema
        mov     rcx, rax
        shr     rcx, 32
        jz      .schema
        call    .set
.schema:
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "json_schema"
        cmp     eax, V_DICT
        jne     .format
        cmp     dword [rq_form], V_UNDEF
        jne     .both
        call    .set
.format:
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "response_format"
        cmp     eax, V_DICT
        jne     .ret
        push    rdx
        mov     esi, eax
        FIELD   "type"
        pop     r8
        cmp     eax, V_UNDEF            ; {}: nothing was said
        je      .ret
        cmp     eax, V_STR
        jne     .strange
        mov     rsi, rax                ; (r8 = the format)
        push    r8
        VTEXT_IN rcx, r8, "text"
        call    same_text
        je      .any
        VTEXT_IN rcx, r8, "json_object"
        call    same_text
        je      .object
        VTEXT_IN rcx, r8, "json_schema"
        call    same_text
        pop     rdx
        jne     .strange
        mov     esi, V_DICT             ; {"type": "json_schema", "json_schema": {"schema": ...}}
        push    rdx
        FIELD   "json_schema"
        cmp     eax, V_DICT
        jne     .object                 ; or without the one around it
        mov     [rsp], rdx
.object:
        pop     rdx
        mov     esi, V_DICT
        FIELD   "schema"
        cmp     dword [rq_form], V_STR
        je      .both
        cmp     eax, V_DICT
        je      .take
        cmp     eax, V_UNDEF
        jne     .no_schema
        call    dict_new
        mov     eax, V_DICT
.take:
        call    .set
        jmp     .ret
.any:
        pop     r8
.ret:
        RESTORE rbx
        ret
.set:
        mov     [rq_form], rax
        mov     [rq_form+8], rdx
        ret
.both:
        DIE     "a reply can follow a grammar or a JSON schema, not both"
.strange:
        DIE     "response_format: the type must be text, json_object or json_schema"
.no_schema:
        DIE     "response_format: the schema must be an object"

; The grammar that the answer has to follow -> rax, rdx = its text, V_UNDEF = there is none
form_text:
        mov     dword [gr_ready], 0
        mov     dword [gr_lazy], 0
        VTEXT   "root"
        mov     [gr_start], rax
        mov     [gr_start+8], rdx
        mov     rax, [rq_form]
        mov     rdx, [rq_form+8]
        cmp     eax, V_UNDEF
        jne     .kind
        mov     rax, [form_default]
        mov     rdx, [form_default+8]
.kind:
        cmp     eax, V_DICT
        je      .schema
        ret
.schema:
        call    form_schema.of
        jmp     schema_grammar

form_schema:                            ; -> rsi, rdx = the schema that the request asks for
        mov     rax, [rq_form]
        mov     rdx, [rq_form+8]
.of:
        cmp     dword [rdx+LS.n], 0
        jne     .given
        LSTR    rdi, esi, '{"type":"object"}' ; {}: any object
        call    json_read
.given:
        mov     rsi, rax
        ret

text_form:                              ; the next reply goes on with a text: only the grammar itself counts
        call    form_text
        cmp     eax, V_STR
        jne     .ret
        mov     rsi, rax
        jmp     grammar_use
.ret:
        ret

; The next reply is one in a conversation: rdi = LS of the variables of the template, rsi, rdx = the prompt
chat_form:
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        cmp     qword [call_tools], 0
        jne     .tools
.answer:
        call    form_text
        cmp     eax, V_STR
        jne     .ret
        SAVE    rax, rdx
        cmp     dword [rq_form], V_DICT
        je      .good
        mov     rsi, rax                ; a grammar that somebody has written: are there errors in it?
        call    grammar_use
.good:
        RESTORE rsi, rdx
        call    form_knows
        jnz     .use
        SAVE    rsi, rdx
        VTEXT   "root"
        call    answer_part
        mov     rcx, rax
        mov     r8, rdx
        RESTORE rsi, rdx
        call    form_whole
        mov     rsi, rax
.use:
        call    grammar_use
.ret:
        RESTORE rbx, r12, r13, r14
        ret

        ; There are tools: the grammar tells how they are called.  What the command line says of answers does not count
.tools:
        mov     dword [gr_ready], 0
        mov     dword [gr_lazy], 0
        cmp     dword [rq_form], V_STR
        je      .no_grammar
        cmp     dword [fs_args], FA_NONE
        jne     .known
        cmp     dword [rq_must], 0      ; nobody knows how: only an answer can have a form
        jne     .ret
        cmp     dword [rq_form], V_DICT
        je      .answer
        jmp     .ret
.known:
        xor     r14d, r14d
.try:
        mov     [sh_simple], r14d
        lea     rax, [tools_form]
        call    try
        test    ecx, ecx
        jnz     .ret
        mov     dword [gr_ready], 0
        inc     r14d                    ; it was too much, or a schema is wrong: once more without the schemas of the tools
        cmp     r14d, 1
        je      .try
        cmp     dword [rq_must], 0
        jne     fail_end
        cmp     dword [rq_form], V_DICT
        je      fail_end
        jmp     .ret                    ; it is only a help
.no_grammar:
        DIE     "a grammar cannot be used together with tools"

; The grammar of a reply that can or must have calls.  rbx = LS of the variables, r12, r13 = the prompt
tools_form:
        SAVE    r14, r15
        call    rules_begin
        cmp     dword [rq_must], 0
        jne     .must
        cmp     dword [rq_form], V_DICT
        je      .both
        ; it waits for the first mark of a call
        mov     edi, 1
        call    calls_rules
        cmp     eax, V_STR
        jne     .ret
        mov     r14, rax
        mov     r15, rdx
        call    rules_text
        SAVE    rax, rdx
        call    reply_named
        RESTORE rsi, rdx
        SB_BEGIN
        call    put_val
        PUT     "reply-start ::= "
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        PUT     10
        SB_END
        mov     dword [gr_lazy], 1
        jmp     .use

.must:
        xor     edi, edi
        call    calls_rules
        cmp     eax, V_STR
        jne     .ret
        jmp     .whole

.both:                                  ; an answer in the form that was asked for, or calls
        call    form_schema
        VTEXT_IN rcx, r8, "answer"
        call    schema_rules
        call    answer_part
        mov     [pf_body], rax
        mov     [pf_body+8], rdx
        xor     edi, edi
        call    calls_rules
        mov     r14, rax
        mov     r15, rdx
        SB_BEGIN
        PUT     "("
        lea     rcx, [an_lead]
        call    put_mark
        mov     rsi, [pf_body]
        mov     rdx, [pf_body+8]
        call    put_val
        cmp     r14d, V_STR
        jne     .no_calls
        PUT     " | "
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
.no_calls:
        PUT     ")"
        SB_END
.whole:
        mov     r14, rax
        mov     r15, rdx
        call    rules_text
        mov     rsi, rax
        mov     rcx, r14
        mov     r8, r15
        call    front_calls
        call    form_whole
.use:
        mov     rsi, rax
        call    grammar_use
.ret:
        RESTORE r14, r15
        ret

form_check:                             ; when a model has been loaded: can the form of the command line be used?
        cmp     dword [form_default], V_UNDEF
        je      .ret
        mov     dword [rq_form], V_UNDEF
        push    qword [ar_now]
        lea     rdi, [run_arena]
        call    use_arena
        call    text_form
        pop     qword [ar_now]
        mov     dword [gr_ready], 0
.ret:
        ret

; ---- the whole reply ---------------------------------------------------

; A grammar for the answer becomes one for all that the model writes.  rsi, rdx = its rules, rcx, r8 = the part of
; a rule that stands for the answer; rbx = LS of the variables, r12, r13 = the prompt -> rax, rdx
form_whole:
        SAVE    r14, r15
        mov     r14, rsi
        mov     r15, rdx
        mov     [pf_body], rcx
        mov     [pf_body+8], r8
        call    reply_named
        SB_BEGIN
        PUT     'reply-space ::= | " " | "\n"{1,2} [ \t]{0,20}', 10, 'reply-start ::= '
        call    put_front
        mov     rsi, [pf_body]
        mov     rdx, [pf_body+8]
        call    put_val
        PUT     10
        mov     rsi, r14                ; at the end: a text that ends with | would take the rule after it for an alternative
        mov     rdx, r15
        call    put_val
        SB_END
        RESTORE r14, r15
        ret

reply_named:                            ; the rule of the whole reply; changes only rax and rdx
        VTEXT   "reply-start"
        mov     [gr_start], rax
        mov     [gr_start+8], rdx
        ret

; An answer with what the template writes behind it: rax, rdx = its rule -> rax, rdx = a part of a rule.  What
; stands before it is up to put_front
answer_part:
        SAVE    rax, rdx
        mov     rax, [an_lead]
        mov     rdx, [an_lead+8]
        mov     [pf_lead], rax
        mov     [pf_lead+8], rdx
        mov     rax, [an_next]
        mov     rdx, [an_next+8]
        mov     [pf_next], rax
        mov     [pf_next+8], rdx
        RESTORE rsi, rdx
        SB_BEGIN
        call    put_val
        cmp     dword [an_tail+4], 0
        je      .no_tail
        PUT     " (reply-space "
        lea     rcx, [an_tail]
        call    put_mark
        PUT     ")?"
.no_tail:
        SB_END
        ret

front_calls:                            ; calls can follow, so nothing before them may belong to an answer; rsi, rdx, rcx, r8 kept
        SAVE    rsi, rdx, rcx, r8
        mov     rax, V_STR
        mov     [pf_lead], rax
        mov     rdx, [an_next+8]        ; what comes between thoughts and an answer, without the marks of the answer
        mov     eax, [an_next+4]
        mov     ecx, [an_lead+4]
        sub     eax, ecx
        jb      .nothing
        lea     rsi, [rdx+rax]
        mov     rdi, [an_lead+8]
        cmp     ecx, ecx
        repe    cmpsb
        je      .set
.nothing:
        xor     eax, eax
.set:
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        mov     [pf_next], rax
        mov     [pf_next+8], rdx
        RESTORE rsi, rdx, rcx, r8
        ret

form_knows:                             ; does the grammar rsi, rdx have marks of thoughts in it? -> ZF clear: yes
        SAVE    r14
        lea     r14, [think_table]
.next:
        call    next_mark
        jz      .ret
        xor     edi, edi
        SAVE    rsi, rdx
        call    find_text
        RESTORE rsi, rdx
        test    rax, rax
        js      .next
        or      eax, 1
.ret:
        RESTORE r14
        ret

put_mark:                               ; [rcx] = a text: as a literal and with white space behind it, nothing when it is empty
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        mov     rax, rsi
        shr     rax, 32
        jz      .ret
        call    put_literal
        PUT     " reply-space "
.ret:
        ret

; What a model can write before its answer.  rbx = LS of the variables, r12, r13 = the prompt
put_front:
        SAVE    rbx, rbp, r12, r13, r14, r15
        cmp     dword [go_on], GO_ANSWER
        je      .ret                    ; the answer has begun
        mov     rcx, [go_close]
        mov     r8, [go_close+8]
        cmp     dword [go_on], GO_THOUGHTS
        je      .begun
        mov     rsi, r12
        mov     rdx, r13
        call    thoughts_open
        jz      .maybe
.begun:
        mov     r12, rcx                ; they have begun already
        mov     r13, r8
        call    .until
        jmp     .ret
.maybe:
        xor     ebp, ebp                ; which pairs of marks are possible
        cmp     dword [ct_think], 0     ; can they be switched off, and are they?
        je      .may
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "enable_thinking"
        cmp     eax, V_BOOL
        jne     .may
        test    edx, edx
        jz      .none
.may:
        mov     ebp, [ct_opens]
        xor     ebx, ebx
        cmp     dword [an_open+4], 0    ; as the template shows them
        je      .no_learned
        inc     ebx
        PUT     "(reply-space "
        lea     rcx, [an_open]
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        call    put_literal
        PUT     " "
        mov     r12, [an_close]
        mov     r13, [an_close+8]
        call    .until
.no_learned:
        lea     r14, [think_table]
.pair:
        call    next_mark
        jz      .end
        mov     r12, rcx
        mov     r13, r8
        call    next_mark
        mov     r15, r8
        xchg    r12, rcx                ; rcx, r8 = the first mark, r12, r13 = the second one
        mov     r8, r13
        mov     r13, r15
        shr     ebp, 1
        jnc     .pair
        mov     r15, rcx
        push    r8
        mov     rsi, [an_open]          ; has this been there already?
        mov     rdx, [an_open+8]
        xor     edi, edi
        call    find_text
        pop     r8
        test    rax, rax
        jns     .only_end
        push    r8
        call    .bar
        PUT     "reply-space "
        pop     rdx
        mov     rsi, r15
        call    put_literal
        PUT     " "
        call    .until
.only_end:
        call    .bar                    ; MiniMax M3 says so that it does not think
        PUT     "reply-space "
        mov     rsi, r12
        mov     rdx, r13
        call    put_literal
        PUT     " reply-space "
        lea     rcx, [pf_lead]
        call    put_mark
        jmp     .pair
.end:
        test    ebx, ebx
        jz      .none
        cmp     dword [pf_lead+4], 0
        je      .nothing
        PUT     "| reply-space "
        lea     rcx, [pf_lead]
        call    put_mark
        PUT     ") "
        jmp     .ret
.nothing:
        PUT     ")? "
        jmp     .ret
.none:
        cmp     dword [pf_lead+4], 0
        je      .ret
        PUT     "reply-space "
        lea     rcx, [pf_lead]
        call    put_mark
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bar:                                   ; one more possibility
        inc     ebx
        cmp     ebx, 1
        jne     .more
        PUT     "("
        ret
.more:
        PUT     "| "
        ret
.until:                                 ; thoughts that end with the mark r12, r13, and what comes before the answer then
        PUT     "~"
        mov     rsi, r12
        mov     rdx, r13
        call    put_literal
        PUT     " reply-space "
        mov     rsi, r12
        mov     rdx, r13
        mov     rcx, [an_close]
        mov     r8, [an_close+8]
        call    same_text
        lea     rcx, [pf_next]
        lea     rax, [pf_lead]
        cmovne  rcx, rax
        jmp     put_mark

; ---- what the template writes around an answer -------------------------

answer_learn:                           ; -> [an_lead], [an_tail] ...
        SAVE    rbx, r12, r13, r14, r15
        lea     rdi, [an_begin]
        mov     ecx, AN_TEXTS
        mov     eax, V_STR
.empty:
        mov     [rdi], rax
        add     rdi, VAL_size
        dec     ecx
        jnz     .empty
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"}],"add_generation_prompt":true}'
        call    thoughts_learn.render
        cmp     eax, V_STR
        jne     .ret
        mov     r12, rax
        shr     r12, 32
        mov     r13, rdx

        ; an answer
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","content":"@c@"}],"add_generation_prompt":false}'
        call    .reply
        jne     .thoughts
        LSTR    rdi, ecx, "@c@"
        call    .find
        js      .thoughts
        push    rax
.front:                                 ; thoughts that are empty, or that have an end only
        cmp     r14d, [rsp]
        jae     .front_end
        cmp     byte [rbx+r14], ' '
        ja      .front_marks
        inc     r14d
        jmp     .front
.front_marks:
        lea     rsi, [think_table]
        call    mark_at
        jnz     .front
.front_end:
        mov     esi, r14d
        mov     edx, [rsp]
        lea     rcx, [an_lead]
        call    .keep
        pop     r14
        add     r14d, 3
        push    r14
        call    end_token               ; the tail goes until a token that ends the reply
        pop     rsi
        mov     edx, r14d
        lea     rcx, [an_tail]
        call    .keep

        ; an answer after thoughts
.thoughts:
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","reasoning_content":"@r@","content":"@c@"}],', \
                '"add_generation_prompt":false}'
        call    .reply
        jne     .ret
        LSTR    rdi, ecx, "@r@"
        call    .find
        js      .ret
        push    rax
        push    r14
        lea     r14d, [rax+3]
        LSTR    rdi, ecx, "@c@"
        call    .find
        pop     rsi
        pop     rdx
        js      .ret
        push    rax
        push    rsi
        push    rdx
.middle:                                ; from r14d on: the mark that ends them
        cmp     r14d, eax
        jae     .no_close
        cmp     byte [rbx+r14], ' '
        ja      .close
        inc     r14d
        jmp     .middle
.no_close:
        add     rsp, 24
        jmp     .ret
.close:
        mov     r15d, eax               ; nothing behind the answer counts
        push    r14
        lea     rsi, [think_table]
        call    mark_at
        mov     edx, r14d
        pop     r14
        jnz     .close_known
        lea     rsi, [rbx+r14]
        lea     rdx, [rbx+r15]
        cmp     byte [rsi], '['
        je      .bracket
.atom:
        call    atom_next
        lea     edx, [r14+rcx]
        jmp     .close_known
.bracket:                               ; [BEGIN FINAL RESPONSE]
        mov     rax, rsi
.bracket_next:
        inc     rax
        cmp     rax, rdx
        jae     .atom
        cmp     byte [rax], ' '
        jb      .atom
        cmp     byte [rax], ']'
        jne     .bracket_next
        inc     rax
        sub     rax, rbx
        mov     edx, eax
.close_known:
        push    rdx
        mov     esi, r14d
        lea     rcx, [an_close]
        call    .keep
        pop     rsi
        mov     edx, r15d
        lea     rcx, [an_next]
        call    .keep
        pop     rdx
        pop     rsi
        pop     rax
        cmp     dword [an_close+4], 0
        je      .ret
        lea     rcx, [an_open]
        push    rsi
        call    .keep
        pop     rsi
        cmp     dword [an_open+4], 0
        jne     .ret
        ; They follow the prompt at once, and it goes on with words that stand only there: "Here are my reasoning steps:"
        mov     ecx, r12d
        sub     r12d, esi
        jle     .always
        mov     edi, r12d
        shl     rdi, 32
        or      rdi, V_STR
        lea     rdx, [r13+rsi]
        mov     rbx, rdx
        mov     rsi, rdi
        call    thoughts_open           ; (with a mark it is clear already)
        jnz     .ret
        mov     esi, r12d
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rbx
        mov     rcx, [an_close]
        mov     r8, [an_close+8]
        xor     edi, edi
        call    find_text
        test    rax, rax                ; it says that there will be none
        jns     .ret
        xor     esi, esi
        mov     edx, r12d
        lea     rcx, [an_direct]
        call    .keep
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret
.always:                                ; or an answer without thoughts has the mark at their end too: <ctrl1> <ctrl2>answer
        mov     r12d, ecx
        mov     r14d, [an_close+4]
        cmp     r14d, [an_lead+4]
        ja      .ret
        mov     ecx, r14d
        mov     rsi, [an_close+8]
        mov     rdi, [an_lead+8]
        repe    cmpsb
        jne     .ret
        shl     r14, 32                 ; that belongs to the thoughts
        sub     [an_lead], r14
        shr     r14, 32
        add     [an_lead+8], r14
        mov     rbx, r13
        mov     esi, r12d
.last_mark:
        dec     esi
        js      .ret
        cmp     byte [rbx+rsi], '<'
        jne     .last_mark
        mov     edx, r12d
        lea     rcx, [an_direct]
        call    .keep
        jmp     .ret

.reply:                                 ; rdi, esi = messages -> rbx, r15 = text, bytes, r14 = where it is no longer the prompt;
        call    json_read               ; ZF clear: that does not work
        mov     rdi, rdx
        call    prompt_text
        cmp     eax, V_STR
        jne     .reply_ret
        mov     rbx, rdx
        mov     r15, rax
        shr     r15, 32
        call    differs
        cmp     eax, eax
.reply_ret:
        ret
.find:                                  ; rdi, ecx = part of the text rbx, from r14 on -> eax, SF set: it is not there
        mov     r8, rdi
        shl     rcx, 32
        or      rcx, V_STR
        mov     rsi, r15
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rbx
        mov     rdi, r14
        call    find_text
        test    rax, rax
        ret
.keep:                                  ; esi, edx = from, to; without white space and not too long -> [rcx]
        push    rcx
        call    lr_slice
        mov     rsi, rax
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        mov     rcx, rax
        shr     rcx, 32
        cmp     ecx, AN_MAX
        ja      .keep_none
        call    lit_keep
        pop     rcx
        mov     [rcx], rax
        mov     [rcx+8], rdx
        ret
.keep_none:
        pop     rcx
        ret
