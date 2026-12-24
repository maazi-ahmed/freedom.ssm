; ======================================================================
; chat.asm - conversations: from the messages to the tokens the model
;            reads, and from what it writes to thoughts and answer
; ======================================================================
;
; A conversation is a list of objects, {"role": "user", "content": "Hello"}.
; The chat template of the model (jinja.asm) makes one text of it.  Marks such
; as <|im_end|> count as tokens only where the template has written them: in
; the texts of a message the byte FF is put into them, tok_encode takes it out.

section .bss
        alignb  8
opt_template    resq 1                  ; --chat-template-file
opt_render      resq 1                  ; --render
opt_template_text resq 1                ; --chat-template
opt_think       resq 1                  ; --reasoning on, off or auto
opt_effort      resq 1                  ; --reasoning-effort low, medium, high ...
opt_think_form  resq 1                  ; --reasoning-format none: thoughts stay in the answer
opt_kwargs      resq 1                  ; --chat-template-kwargs, a JSON object
arg_stops       resq 1                  ; LS with the text of --reverse-prompt, or 0
tpl_arena       resb AR_size            ; the tree of the template
run_arena       resb AR_size            ; what one rendering needs
talk_arena      resb AR_size            ; the conversation in this window
ct_text         resb VAL_size           ; the template
ct_typed        resd 1                  ; 1 = it wants content as [{"type": "text", "text": ...}]
ct_system       resd 1                  ; 1 = it knows system messages
ct_developer    resd 1                  ; 1 = and messages of a developer
ct_tools        resd 1                  ; 1 = it shows tools to the model
ct_think        resd 1                  ; 1 = thinking can be switched with enable_thinking
ct_marks        resd 1                  ; which of the think_marks can appear, a bit for each pair
fit_objects     resd 1                  ; arguments of tool calls: 1 = as objects, 0 = as texts
fit_calls_n     resd 1                  ; how many there were
fit_system      resb VAL_size           ; what the system said, for templates that do not know it
turn_count      resd 1                  ; tokens of the prompt in tokens[]
turn_begin      resd 1                  ; the reply begins here, before that the messages
turn_kept       resd 1                  ; tokens the cache had already
turn_since      resq 1                  ; when the prompt began to be read
rf_at           resq 1
rf_left         resd 1

section .text

; ---- errors that do not end the program ------------------------------

; Calls the function rax, with its arguments in rdi, rsi, rdx.  An error in it comes back here.
; -> rax, rdx = its result, ecx = 1; or ecx = 0 and the message in err_text
try:
        SAVE    rbx, rbp, r12, r13, r14, r15
        push    qword [fail_stack]
        push    qword [fail_to]
        lea     rcx, [.failed]
        mov     [fail_to], rcx
        mov     [fail_stack], rsp
        call    rax
        mov     ecx, 1
.back:
        pop     qword [fail_to]
        pop     qword [fail_stack]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.failed:
        call    log_off
        xor     ecx, ecx
        jmp     .back

; ---- the template ----------------------------------------------------

section .rdata
; for models without one: the format most of them know
plain_template: db "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}"
                db "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
plain_end:
section .text

use_arena:                              ; rdi = arena: empties it and takes it; rdi, rsi, rdx may be lost
        push    rdi
        call    ar_free
        pop     rax
        mov     [ar_now], rax
        ret

chat_load:                              ; when a model has been loaded: its template, and what it can do
        SAVE    rbx, r12
        mov     rdi, [opt_template]
        test    rdi, rdi
        jz      .text
        call    plat_map_file
        test    rax, rax
        jnz     .use
        DIE     "cannot read the file with the chat template"
.text:
        mov     rdi, [opt_template_text]
        test    rdi, rdi
        jz      .model
        call    str_len
        mov     edx, eax
        mov     rax, rdi
        mov     ecx, edx
.look:                                  ; a template has a { somewhere, everything else is a name
        jecxz   .name
        dec     ecx
        cmp     byte [rax+rcx], '{'
        jne     .look
        jmp     .use
.name:
        mov     rdi, rax
        mov     esi, edx
        LSTR    rdx, ecx, "chatml"
        call    str_eq
        je      .plain
        DIE     "--chat-template needs a template, or the name chatml; without it the one in the model file is used"
.model:
        LSTR    rdi, esi, "tokenizer.chat_template"
        call    kv_find
        test    rax, rax
        jz      .plain
        mov     rdi, rax
        call    kv_text
.use:
        mov     rdi, rax
        mov     esi, edx
        call    template_use
        test    ecx, ecx
        jnz     .ret
        call    log_on
        PRINT   "warning: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10, "         the usual format <|im_start|> is used instead", 10
        call    log_off
.plain:
        lea     rdi, [plain_template]
        mov     esi, plain_end - plain_template
        call    template_use
.ret:
        RESTORE rbx, r12
        ret

; PROBE "json"         fills the template with these variables -> rax, rdx = the text
%macro PROBE 1+
        LSTR    rdi, esi, %1
        call    probe
%endmacro
; HAS_TEXT "mark"      in the text rax, rdx?  -> ecx = 1 or 0; rax and rdx kept
%macro HAS_TEXT 1+
        LSTR    rdi, ecx, %1
        call    has_text
%endmacro

has_text:                               ; rax, rdx = text, rdi, ecx = part of it
        SAVE    rax, rdx
        cmp     eax, V_STR
        jne     .no
        mov     rsi, rax
        mov     r8, rdi
        shl     rcx, 32
        or      rcx, V_STR
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .no
        mov     ecx, 1
        jmp     .ret
.no:
        xor     ecx, ecx
.ret:
        RESTORE rax, rdx
        ret

probe:                                  ; rdi, esi = variables as JSON
        SAVE    rdi, rsi
        lea     rdi, [run_arena]
        call    use_arena
        RESTORE rdi, rsi
probe_more:                             ; the same without losing the text before
        call    json_read
        mov     rdi, rdx
        jmp     render

template_use:                           ; rdi, rsi = template -> ecx = 1; 0: it cannot be used, see err_text
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13, rsi
        lea     rdi, [tpl_arena]
        call    use_arena
        mov     rdi, r12
        mov     rsi, r13
        lea     rax, [jinja_parse]
        call    try
        test    ecx, ecx
        jz      .ret
        mov     rax, [jx_size]
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, [jx_text]
        mov     [ct_text], rax
        mov     [ct_text+8], rdx
        HAS_TEXT "developer"
        mov     [ct_developer], ecx

        ; is a message of the user written at all, and in which form?
        mov     dword [ct_typed], 0
        PROBE   '{"messages":[{"role":"user","content":"@u@"}],"add_generation_prompt":true}'
        HAS_TEXT "@u@"
        test    ecx, ecx
        jnz     .user_ok
        PROBE   '{"messages":[{"role":"user","content":[{"type":"text","text":"@u@"}]}],"add_generation_prompt":true}'
        HAS_TEXT "@u@"
        test    ecx, ecx
        jz      .useless
        inc     dword [ct_typed]
.user_ok:
        cmp     dword [ct_typed], 0
        jne     .system_parts
        PROBE   '{"messages":[{"role":"system","content":"@s@"},{"role":"user","content":"@u@"}],"add_generation_prompt":true}'
        jmp     .system
.system_parts:
        PROBE   '{"messages":[{"role":"system","content":[{"type":"text","text":"@s@"}]},', \
                '{"role":"user","content":[{"type":"text","text":"@u@"}]}],"add_generation_prompt":true}'
.system:
        HAS_TEXT "@s@"
        mov     [ct_system], ecx
        PROBE   '{"messages":[{"role":"user","content":"@u@"}],"add_generation_prompt":true,"tools":[{"type":"function",', \
                '"function":{"name":"at_tool","description":"d","parameters":{"type":"object","properties":{}}}}]}'
        HAS_TEXT "at_tool"
        mov     [ct_tools], ecx
        PROBE   '{"messages":[{"role":"user","content":"@u@"}],"add_generation_prompt":true,"enable_thinking":true}'
        mov     rbx, rax
        mov     r12, rdx
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"}],"add_generation_prompt":true,"enable_thinking":false}'
        call    probe_more
        mov     rsi, rax
        mov     rcx, rbx
        mov     r8, r12
        xor     ebx, ebx
        cmp     esi, V_STR
        jne     .no_switch
        cmp     ecx, V_STR
        jne     .no_switch
        call    same_text
        setne   bl
.no_switch:
        mov     [ct_think], ebx
        call    marks_choose
        mov     ecx, 1
.ret:
        RESTORE rbx, r12, r13
        ret
.useless:
        cmp     eax, V_STR              ; not an error, but nothing of the message is in it
        jne     .ret
        call    fail_begin
        PRINT   "the chat template of the model leaves the message out"
        call    out_flush
        call    log_off
        xor     ecx, ecx
        jmp     .ret

token_text:                             ; edi = token -> rax, rdx = how it is written, "" for none
        mov     eax, V_STR
        xor     edx, edx
        cmp     edi, [vt_n]
        jae     .ret
        mov     rcx, [vt_len]
        mov     eax, [rcx+rdi*4]
        shl     rax, 32
        or      rax, V_STR
        mov     rcx, [vt_ptr]
        mov     rdx, [rcx+rdi*8]
.ret:
        ret

render:                                 ; rdi = LS of the variables -> rax, rdx = the text, V_BAD: an error, see err_text
        SAVE    rbx
        mov     rbx, rdi
        mov     edi, [tok_bos]
        call    token_text
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET rbx, "bos_token"
        mov     edi, [tok_eos]
        call    token_text
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET rbx, "eos_token"
        mov     rdi, rbx
        lea     rax, [jinja_run]
        call    try
        test    ecx, ecx
        jnz     .ret
        mov     eax, V_BAD
.ret:
        RESTORE rbx
        ret

; ---- marks in the texts of others ------------------------------------

special_at:                             ; rdi = text, rsi = its end -> eax = the control token that begins here, -1 = none
        SAVE    rbx, r12, r13
        lea     rbx, [sp_lens]
        mov     r12, rdi
        mov     r13, rsi
        sub     r13, rdi
.next:
        mov     esi, [rbx]
        add     rbx, 4
        test    esi, esi
        jz      .none
        cmp     rsi, r13
        ja      .next
        cmp     esi, 1
        je      .next
        mov     rdi, r12
        call    vocab_find
        test    eax, eax
        js      .next
        mov     rdx, [vt_type]
        mov     ecx, [rdx+rax*4]
        cmp     ecx, TT_CONTROL
        je      .ret
        cmp     ecx, TT_UNKNOWN
        jne     .next
.ret:
        RESTORE rbx, r12, r13
        ret
.none:
        mov     eax, -1
        jmp     .ret

guard_text:                             ; rsi, rdx = text -> rax, rdx = the same, with FF after the first byte of every mark
        SAVE    rbx, r12, r13, r14, r15
        mov     r13, rsi
        mov     r14, rdx
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
        lea     r15, [sp_first]
.look:
        cmp     rbx, r12
        jae     .clean
        call    .mark
        jns     .copy
        inc     rbx
        jmp     .look
.clean:
        mov     rax, r13
        mov     rdx, r14
        jmp     .ret
.copy:
        mov     rbx, r14
        SB_BEGIN
.next:
        cmp     rbx, r12
        jae     .copied
        mov     dil, [rbx]
        call    put_char
        call    .mark
        js      .no_mark
        mov     dil, 0xFF
        call    put_char
.no_mark:
        inc     rbx
        jmp     .next
.copied:
        SB_END
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret
.mark:                                  ; does one begin at rbx? -> SF clear
        movzx   eax, byte [rbx]
        cmp     byte [r15+rax], 0
        je      .no
        mov     rdi, rbx
        mov     rsi, r12
        call    special_at
        test    eax, eax
        ret
.no:
        or      eax, -1
        ret

guard_value:                            ; rsi, rdx = value -> rax, rdx = a copy with all texts in it guarded
        cmp     esi, V_STR
        je      guard_text
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_DICT
        je      .dict
        mov     rax, rsi
        ret
.list:
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        call    list_new
        mov     r13, rdx
.item:
        dec     r12d
        js      .list_done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    guard_value
        mov     rsi, rax
        mov     rdi, r13
        call    list_add
        jmp     .item
.list_done:
        mov     eax, V_LIST
        jmp     .done
.dict:
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        call    dict_new
        mov     r13, rdx
.pair:
        dec     r12d
        js      .dict_done
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        call    guard_value
        SAVE    rax, rdx
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    guard_text
        mov     rsi, rax
        RESTORE rcx, r8
        mov     rdi, r13
        call    dict_set
        add     rbx, 32
        jmp     .pair
.dict_done:
        mov     eax, V_DICT
.done:
        mov     rdx, r13
        RESTORE rbx, r12, r13
        ret

; ---- messages in the form the template wants -------------------------

; rdi = LS of the variables: "messages" and "tools" become new lists, the old ones stay as they are
fit_messages:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     dword [fit_calls_n], 0
        mov     dword [fit_system], V_UNDEF
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "messages"
        cmp     eax, V_LIST
        jne     .no_messages
        mov     r12, rdx
        call    list_new
        mov     r13, rdx
        xor     ebp, ebp
.next:
        cmp     ebp, [r12+LS.n]
        jae     .done
        mov     eax, ebp
        inc     ebp
        shl     rax, 4
        add     rax, [r12+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        cmp     esi, V_DICT
        jne     .no_messages
        call    guard_value
        mov     r14, rdx
        call    fit_content
        call    fit_calls
        call    fit_role
        jz      .next                   ; it goes in front of the next message
        mov     esi, V_DICT
        mov     rdx, r14
        mov     rdi, r13
        call    list_add
        jmp     .next
.done:
        mov     ecx, V_LIST
        mov     r8, r13
        DICT_SET rbx, "messages"
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "tools"
        cmp     eax, V_LIST
        jne     .ret
        cmp     dword [rdx+LS.n], 0     ; an empty list is like none
        mov     ecx, V_NONE
        je      .tools
        mov     rsi, rax
        call    guard_value
        mov     rcx, rax
        mov     r8, rdx
.tools:
        DICT_SET rbx, "tools"
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.no_messages:
        DIE     "messages must be a list of objects with role and content"

fit_role:                               ; r14 = LS of a message -> ZF set: a system message that is kept for the next one
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "role"
        cmp     eax, V_STR
        jne     fit_messages.no_messages
        HAS_TEXT "developer"
        test    ecx, ecx
        jz      .known
        cmp     dword [ct_developer], 0
        jne     .keep
        VTEXT   "system"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r14, "role"
        jmp     .system
.known:
        HAS_TEXT "system"
        test    ecx, ecx
        jnz     .system
        HAS_TEXT "user"
        test    ecx, ecx
        jz      .keep
        cmp     dword [fit_system], V_STR
        jne     .keep
        SB_BEGIN                        ; what the system said, an empty line, the message
        mov     rsi, [fit_system]
        mov     rdx, [fit_system+8]
        call    put_val
        PUT     10, 10
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        mov     rsi, rax
        call    .put_content
        SB_END
        mov     dword [fit_system], V_UNDEF
        call    set_content
.keep:
        or      eax, 1
        ret
.system:
        cmp     dword [ct_system], 0
        jne     .keep
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        SB_BEGIN
        mov     rsi, rax
        call    .put_content
        SB_END
        mov     [fit_system], rax
        mov     [fit_system+8], rdx
        cmp     eax, eax
        ret
.put_content:                           ; rsi, rdx = content as fit_content has made it
        cmp     esi, V_STR
        je      put_val
        mov     rdx, [rdx+LS.at]        ; [{"type": "text", "text": ...}]
        mov     rsi, [rdx]
        mov     rdx, [rdx+8]
        FIELD   "text"
        mov     rsi, rax
        jmp     put_val

fit_content:                            ; r14 = LS of a message: its content becomes one text
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        cmp     eax, V_STR
        je      set_content
        cmp     eax, V_LIST
        je      .parts
        mov     eax, V_STR              ; none is ""
        jmp     set_content
.parts:
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        xor     r13d, r13d
        SB_BEGIN
.part:
        dec     r12d
        js      .parts_done
        mov     rax, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        cmp     eax, V_STR
        je      .text
        mov     rsi, rax
        FIELD   "text"
        cmp     eax, V_STR
        jne     .no_text
.text:
        test    r13d, r13d
        jz      .first
        SAVE    rax, rdx
        mov     dil, 10
        call    put_char
        RESTORE rax, rdx
.first:
        inc     r13d
        mov     rsi, rax
        call    put_val
        jmp     .part
.parts_done:
        SB_END
        RESTORE rbx, r12, r13
        jmp     set_content
.no_text:
        DIE     "this program reads only text, no pictures and no sound"

set_content:                            ; rax, rdx = text: the content of the message r14
        cmp     dword [ct_typed], 0
        je      .set
        SAVE    rax, rdx
        call    dict_new
        push    rdx
        VTEXT   "text"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "type"
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        DICT_SET [rsp], "text"
        call    list_new
        mov     rdi, rdx
        pop     rdx
        add     rsp, 16
        push    rdi
        mov     esi, V_DICT
        call    list_add
        pop     rdx
        mov     eax, V_LIST
.set:
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r14, "content"
        ret

fit_calls:                              ; r14 = LS of a message: arguments of its tool calls that are a text with JSON
        mov     esi, V_DICT             ; become objects
        mov     rdx, r14
        FIELD   "tool_calls"
        cmp     eax, V_LIST
        jne     .ret
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
.next:
        dec     r12d
        js      .done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        FIELD   "function"
        cmp     eax, V_DICT
        jne     .next
        mov     r13, rdx
        mov     rsi, rax
        FIELD   "arguments"
        inc     dword [fit_calls_n]
        cmp     dword [fit_objects], 0
        je      .as_text
        cmp     eax, V_STR
        jne     .next
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    json_read
        cmp     eax, V_DICT
        jne     .next
        jmp     .set
.as_text:
        cmp     eax, V_STR
        je      .next
        cmp     eax, V_UNDEF
        je      .next
        mov     rsi, rax
        call    json_plain
        SB_BEGIN
        call    json_put
        SB_END
.set:
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "arguments"
        jmp     .next
.done:
        RESTORE rbx, r12, r13
.ret:
        ret

; ---- the prompt ------------------------------------------------------

; The conversation as one text.  rdi = LS of the variables for the template
; -> rax, rdx = the text; V_BAD: an error, see err_text
prompt_text:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "messages"
        mov     r12, rax
        mov     r13, rdx
        mov     dword [fit_objects], 1
        call    .try
        cmp     eax, V_BAD
        jne     .ret
        cmp     dword [fit_calls_n], 0  ; perhaps it wants to write the arguments as they are
        je      .ret
        mov     rcx, r12
        mov     r8, r13
        DICT_SET rbx, "messages"
        mov     dword [fit_objects], 0
        call    .try
.ret:
        RESTORE rbx, r12, r13
        ret
.try:
        mov     rdi, rbx
        lea     rax, [fit_messages]
        call    try
        mov     eax, V_BAD
        test    ecx, ecx
        jz      .try_ret
        mov     rdi, rbx
        jmp     render
.try_ret:
        ret

; ... and as tokens in tokens[], [turn_count] of them.
; -> rax, rdx = the text as above, V_BAD: an error, see err_text
prompt_tokens:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        call    prompt_text
        cmp     eax, V_BAD
        je      .ret
        mov     r12, rax
        mov     r13, rdx
        mov     dword [turn_begin], 0
        cmp     qword [state_total], 0
        je      .tokens
        ; Layers with a state can go back only to certain places.  The next prompt will have
        ; the same messages, but perhaps not the thoughts of the reply: a good place is where
        ; the reply begins
        mov     ecx, V_BOOL
        xor     r8d, r8d
        DICT_SET rbx, "add_generation_prompt"
        mov     rdi, rbx
        call    render
        mov     ecx, V_BOOL
        mov     r8d, 1
        SAVE    rax, rdx
        DICT_SET rbx, "add_generation_prompt"
        RESTORE rax, rdx
        cmp     eax, V_STR
        jne     .tokens
        mov     r8, rdx                 ; as far as both texts are the same
        shr     rax, 32
        mov     rcx, r12
        shr     rcx, 32
        cmp     rcx, rax
        cmova   rcx, rax
        xor     eax, eax
.same:
        cmp     rax, rcx
        jae     .same_end
        mov     dl, [r8+rax]
        cmp     dl, [r13+rax]
        jne     .same_end
        inc     rax
        jmp     .same
.same_end:
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, r13
        call    text_tokens
        jz      .tokens
        mov     eax, [turn_count]
        mov     [turn_begin], eax
.tokens:
        mov     rax, r12
        mov     rdx, r13
        call    text_tokens
        mov     rax, r12
        mov     rdx, r13
.ret:
        RESTORE rbx, r12, r13
        ret

text_tokens:                            ; rax, rdx = a finished prompt -> tokens[], [turn_count]; ZF set: it is too long
        SAVE    rbx, r12
        mov     rbx, rax
        mov     r12, rdx
        mov     dword [turn_count], 0
        cmp     dword [add_bos], 0
        je      .text
        mov     edi, [tok_bos]          ; the template may have written it already
        call    token_text
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, rbx
        mov     rdx, r12
        push    rbx
        xor     ebx, ebx
        call    at_end
        pop     rbx
        je      .text
        mov     eax, [tok_bos]
        mov     [tokens], eax
        inc     dword [turn_count]
.text:
        mov     rdi, r12
        mov     rsi, rbx
        shr     rsi, 32
        mov     edx, 1 | 2
        call    turn_add
        cmp     dword [turn_count], TOKENS_MAX
        RESTORE rbx, r12
        ret

; Adds the tokens of a text: rdi = text, esi = bytes, edx = flags as for tok_encode
turn_add:
        mov     r8d, edx
        mov     eax, [turn_count]
        lea     rdx, [tokens]
        lea     rdx, [rdx+rax*4]
        mov     ecx, TOKENS_MAX
        sub     ecx, eax
        call    tok_encode
        test    eax, eax
        js      .too_long
        add     [turn_count], eax
        ret
.too_long:
        mov     dword [turn_count], TOKENS_MAX  ; more than any context has
        ret

; ---- what the cache knows already ------------------------------------

section .bss
rc_piece        resb 2048
section .text

; The tokens in the cache with which the prompt begins do not have to be read again.
; The model may have written a text with other tokens than those it is cut into now: as long
; as they spell the same, those in the cache are taken.  -> eax = [turn_kept]
reuse_cache:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     r12d, r12d              ; tokens of the cache, tokens of the prompt
        xor     r13d, r13d
        xor     r14d, r14d              ; and how many of both say the same for sure
        xor     r15d, r15d
.same:
        cmp     r12d, [n_past]
        jae     .end
        cmp     r13d, [turn_count]
        jae     .end
        lea     rax, [cache_ids]
        mov     eax, [rax+r12*4]
        lea     rdx, [tokens]
        cmp     eax, [rdx+r13*4]
        jne     .spell
        inc     r12d
        inc     r13d
.sure:
        mov     r14d, r12d
        mov     r15d, r13d
        jmp     .same
.spell:
        xor     ebx, ebx                ; bytes that the cache is ahead in rc_piece
.cached:
        cmp     r12d, [n_past]
        jae     .end
        lea     rax, [cache_ids]
        mov     edi, [rax+r12*4]
        inc     r12d
        call    tok_piece
        test    edx, edx
        jz      .end
        lea     ecx, [rbx+rdx]
        cmp     ecx, 2048
        ja      .end
        lea     rdi, [rc_piece]
        add     rdi, rbx
        mov     ebx, ecx
        mov     rsi, rax
        mov     ecx, edx
        rep     movsb
.prompt:                                ; tokens of the prompt that spell the beginning of it
        cmp     r13d, [turn_count]
        jae     .end
        lea     rax, [tokens]
        mov     edi, [rax+r13*4]
        call    tok_piece
        test    edx, edx
        jz      .end
        cmp     edx, ebx
        ja      .cached                 ; this one needs more from the cache
        inc     r13d
        mov     rsi, rax
        lea     rdi, [rc_piece]
        mov     ecx, edx
        repe    cmpsb
        jne     .end
        sub     ebx, edx                ; the rest moves to the front
        jz      .sure
        mov     rsi, rdi
        lea     rdi, [rc_piece]
        mov     ecx, ebx
        rep     movsb
        jmp     .prompt
.end:
        ; new prompt: r14d tokens of the cache, then the prompt from r15d on
        mov     ebx, [turn_count]
        sub     ebx, r15d               ; so many
        lea     rax, [tokens]
        lea     rsi, [rax+r15*4]
        lea     rdi, [rax+r14*4]
        mov     ecx, ebx
        cmp     r14d, r15d
        je      .moved
        jb      .forward
        lea     eax, [r14+rbx]
        cmp     eax, TOKENS_MAX
        ja      .as_it_was
        lea     rsi, [rsi+rcx*4-4]
        lea     rdi, [rdi+rcx*4-4]
        std
        rep     movsd
        cld
        jmp     .moved
.as_it_was:
        xor     r14d, r14d
        xor     r15d, r15d
        jmp     .kept
.forward:
        rep     movsd
.moved:
        lea     rsi, [cache_ids]
        lea     rdi, [tokens]
        mov     ecx, r14d
        rep     movsd
        lea     eax, [r14+rbx]
        mov     [turn_count], eax
        mov     eax, r14d
        sub     eax, r15d
        cmp     dword [turn_begin], 0
        je      .kept
        add     [turn_begin], eax
.kept:
        mov     edi, r14d
        mov     eax, [turn_count]
        dec     eax                     ; one must be read, for the scores after it
        cmp     edi, eax
        cmova   edi, eax
        call    cache_rewind
        cmp     edi, eax
        cmovb   eax, edi
        mov     [turn_kept], eax
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- a reply ---------------------------------------------------------

; Reads the prompt in tokens[] and writes the reply, piece by piece to piece_tell.
; rax, rdx = the text of the prompt (it can end inside the thoughts), V_UNDEF: no chat, no thoughts
; -> eax = GEN_*, or -1 when the prompt does not fit into the context
turn_run:
        SAVE    rbx, r12, r13
        mov     r12, rax
        mov     r13, rdx
        mov     dword [stop_flag], 0
        mov     dword [stop_found], 0
        mov     qword [time_prompt], 0
        mov     qword [time_reply], 0
        mov     dword [count_reply], 0
        cmp     dword [turn_count], 0   ; nothing at all: there must be scores to begin with
        jne     .some
        mov     dword [tokens], 0
        inc     dword [turn_count]
.some:
        call    reuse_cache
        mov     ecx, [turn_count]
        sub     ecx, eax
        mov     [count_prompt], ecx
        mov     ecx, [turn_count]
        cmp     ecx, [n_ctx]
        mov     eax, -1
        jae     .ret
        mov     rax, r12
        mov     rdx, r13
        call    reply_begin
        mov     eax, [serving]          ; there Ctrl+C is for the program, not for a reply
        xor     eax, 1
        mov     [busy_flag], eax
        call    plat_time_us
        mov     rbx, rax
        mov     [turn_since], rax
        mov     eax, [turn_kept]
        lea     rdi, [tokens]
        lea     rdi, [rdi+rax*4]
        mov     esi, [turn_begin]
        sub     esi, eax
        jle     .rest
        xor     edx, edx
        call    eval_tokens
        cmp     dword [stop_flag], 0
        jne     .stopped
        mov     eax, [turn_begin]
.rest:
        lea     rdi, [tokens]
        lea     rdi, [rdi+rax*4]
        mov     esi, [turn_count]
        sub     esi, eax
        mov     edx, 1
        call    eval_tokens
.stopped:
        call    plat_time_us
        sub     rax, rbx
        mov     [time_prompt], rax
        mov     eax, GEN_STOP
        cmp     dword [stop_flag], 0
        jne     .over
        call    generate
.over:
        mov     ebx, eax
        call    reply_end
        mov     dword [busy_flag], 0
        mov     eax, ebx
        cmp     dword [stop_found], 0
        je      .ret
        mov     eax, GEN_END
.ret:
        RESTORE rbx, r12, r13
        ret

; ---- thoughts and answer ---------------------------------------------
;
; Many models think before they answer, between marks that differ from family to family.

section .rdata
; pairs: where thoughts begin, where they end
think_marks:    NAMES   "<think>", "</think>", \
                        "<|channel>thought", "<channel|>", \
                        "<|channel|>analysis<|message|>", "<|end|>", \
                        "[THINK]", "[/THINK]", \
                        "<|START_THINKING|>", "<|END_THINKING|>", \
                        "<seed:think>", "</seed:think>", \
                        "<mm:think>", "</mm:think>", \
                        "<thinking>", "</thinking>", \
                        "<thought>", "</thought>", \
                        "<|inner_prefix|>", "<|inner_suffix|>", \
                        "<ifm|think>", "</ifm|think>", \
                        "<ifm|think_fast>", "</ifm|think_fast>", \
                        "<ifm|think_faster>", "</ifm|think_faster>", \
                        `\xE2\x97\x81think\xE2\x96\xB7`, `\xE2\x97\x81/think\xE2\x96\xB7`, \
                        "<|content_thinking|>", "<|end_message|>"
; what can stand in front of an answer and does not belong to it
skip_marks:     NAMES   "<|start|>assistant", "<|channel|>final<|message|>", "<|channel|>commentary<|message|>", \
                        "<|START_RESPONSE|>", "<|END_RESPONSE|>", "<|message_model|>", "<|content_text|>"
MARKS_HARMONY   equ 1 << 2              ; pairs whose second mark ends a part of the answer too: then something
MARKS_BLOCKS    equ 1 << 14             ;   new begins

section .bss
        alignb  8
piece_tell      resq 1                  ; called with every piece of a reply: rdi = text, esi = bytes, edx = 1: thoughts
rp_close        resb VAL_size           ; the mark that ends the thoughts
rp_answer       resq 3                  ; all of the answer: a text that grows (address, bytes, room)
rp_thoughts     resq 3
rp_arena        resq 1                  ; where both are kept
rp_stops        resq 1                  ; LS of texts that end the reply, or 0
rp_state        resd 1
rp_budget       resd 1                  ; tokens for thoughts, -1 = no limit
rp_thought_n    resd 1                  ;   and how many there were
close_n         resd 1                  ; tokens that end them, when the model does not do it
close_at        resd 1
close_ids       resd 32
rp_len          resd 1
rp_trim         resd 1                  ; 1 = white space is left out until something else comes
RP_ROOM         equ 65536
rp_buf          resb RP_ROOM + 4096
section .text

; When the model may not think any longer, the mark that ends its thoughts is written in its place.
; -> eax = the next token of that mark, -1: the model has the choice
thoughts_limit:
        mov     ecx, [close_at]
        cmp     ecx, [close_n]
        jb      .give
        cmp     dword [rp_state], RP_THINK
        jne     .none
        mov     ecx, [rp_budget]
        test    ecx, ecx
        js      .none
        cmp     [rp_thought_n], ecx
        jae     .close
        inc     dword [rp_thought_n]
.none:
        mov     eax, -1
        ret
.close:
        mov     rdi, [rp_arena]
        call    desk_take
        mov     rdi, [rp_close+8]
        mov     esi, [rp_close+4]
        lea     rdx, [close_ids]
        mov     ecx, 32
        mov     r8d, 1
        call    tok_encode
        call    desk_leave
        test    eax, eax
        jle     .none
        mov     [close_n], eax
        xor     ecx, ecx
.give:
        lea     rax, [close_ids]
        mov     eax, [rax+rcx*4]
        inc     ecx
        mov     [close_at], ecx
        ret

RP_PLAIN        equ 0                   ; no thoughts are looked for
RP_BEGIN        equ 1                   ; nothing but white space until now
RP_THINK        equ 2
RP_ANSWER       equ 3

marks_choose:                           ; [ct_marks]: the pairs of which the template knows one mark
        SAVE    rbx, r12, r13
        lea     r12, [think_marks]
        xor     ebx, ebx
        xor     r13d, r13d
.next:
        movzx   ecx, byte [r12]
        test    ecx, ecx
        jz      .done
        lea     rdi, [r12+1]
        lea     r12, [rdi+rcx]
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        call    has_text
        mov     eax, ecx
        mov     ecx, r13d
        shr     ecx, 1
        shl     eax, cl
        or      ebx, eax
        inc     r13d
        jmp     .next
.done:
        test    ebx, ebx
        jnz     .set
        mov     ebx, 1                  ; <think> is always possible
.set:
        mov     [ct_marks], ebx
        RESTORE rbx, r12, r13
        ret

mark_of:                                ; edi = control token -> rax, edx = its text when it belongs to a mark, edx = 0: no
        SAVE    rbx, r12, r13
        call    token_text
        mov     r12, rax
        mov     r13, rdx
        lea     rbx, [think_marks]
        call    .look
        jnz     .yes
        lea     rbx, [skip_marks]
        call    .look
        jnz     .yes
        xor     edx, edx
        jmp     .ret
.yes:
        mov     rax, r13
        mov     rdx, r12
        shr     rdx, 32
.ret:
        RESTORE rbx, r12, r13
        ret
.look:                                  ; rbx = names -> ZF clear when the text is a part of one of them
        movzx   ecx, byte [rbx]
        test    ecx, ecx
        jz      .look_ret
        lea     rdx, [rbx+1]
        lea     rbx, [rdx+rcx]
        shl     rcx, 32
        lea     rsi, [rcx+V_STR]
        mov     rcx, r12
        mov     r8, r13
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .look
        or      ecx, 1
.look_ret:
        ret

reply_begin:                            ; rax, rdx = the text of the prompt, V_UNDEF: only text, no chat
        SAVE    rbx, r12, r13, r14
        mov     dword [rp_len], 0
        mov     dword [rp_trim], 0
        mov     dword [rp_state], RP_PLAIN
        mov     r12, rax
        mov     r13, rdx
        xor     eax, eax
        mov     [rp_thought_n], eax
        mov     [close_n], eax
        mov     [close_at], eax
        lea     rdi, [rp_answer]
        mov     ecx, 6
        rep     stosq
        cmp     r12d, V_STR
        jne     .ret
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
        mov     rsi, r12                ; does the prompt end where thoughts have just begun?
        mov     rdx, r13
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        mov     r12, rax
        mov     r13, rdx
        lea     r14, [think_marks]
.pair:
        call    next_mark
        jz      .ret
        mov     rsi, r12
        mov     rdx, r13
        mov     ebx, 1
        call    at_end
        pushf
        call    next_mark               ; the end of the pair
        popf
        jne     .pair
        mov     [rp_close], rcx
        mov     [rp_close+8], r8
        mov     dword [rp_state], RP_THINK
.ret:
        RESTORE rbx, r12, r13, r14
        ret

next_mark:                              ; r14 = names -> rcx, r8 = the next one as a text, ZF set: that was all
        movzx   ecx, byte [r14]
        test    ecx, ecx
        jz      .ret
        lea     r8, [r14+1]
        lea     r14, [r8+rcx]
        shl     rcx, 32
        or      rcx, V_STR
.ret:
        ret

text_add:                               ; rdi = text, rsi = bytes, rdx = a text that grows
        SAVE    rbx, r12, r13
        mov     rbx, rdx
        mov     r12, rdi
        mov     r13, rsi
        cmp     qword [rbx], 0
        jne     .begun
        call    sb_new
        jmp     .put
.begun:
        mov     rax, [rbx]
        mov     [sb_ptr], rax
        mov     rax, [rbx+8]
        mov     [sb_n], rax
        mov     rax, [rbx+16]
        mov     [sb_room], rax
.put:
        mov     rdi, r12
        mov     rsi, r13
        call    put
        mov     rax, [sb_ptr]
        mov     [rbx], rax
        mov     rax, [sb_n]
        mov     [rbx+8], rax
        mov     rax, [sb_room]
        mov     [rbx+16], rax
        RESTORE rbx, r12, r13
        ret

text_value:                             ; rdx = a text that grows -> rax, rdx = it as a value
        mov     rax, [rdx+8]
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, [rdx]
        ret

reply_tell:                             ; esi = bytes at the beginning of rp_buf, edx = 1: thoughts; the buffer stays
        test    esi, esi
        jz      .ret
        SAVE    rbx, r12
        mov     ebx, esi
        mov     r12d, edx
        lea     rdx, [rp_answer]
        lea     rax, [rp_thoughts]
        test    r12d, r12d
        cmovnz  rdx, rax
        push    rdx
        mov     rdi, [rp_arena]
        call    desk_take
        pop     rdx
        lea     rdi, [rp_buf]
        mov     esi, ebx
        call    text_add
        call    desk_leave
        lea     rdi, [rp_buf]
        mov     esi, ebx
        mov     edx, r12d
        call    [piece_tell]
        RESTORE rbx, r12
.ret:
        ret

reply_cut:                              ; eax = bytes: takes them away from the beginning of rp_buf
        lea     rdi, [rp_buf]
        mov     esi, eax
        add     rsi, rdi
        mov     ecx, [rp_len]
        sub     ecx, eax
        mov     [rp_len], ecx
        rep     movsb
        ret

buf_value:                              ; -> rsi, rdx = rp_buf as a text
        mov     esi, [rp_len]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [rp_buf]
        ret

half_mark:                              ; rcx, r8 = mark -> eax = bytes at the end of rp_buf that can be its beginning
        SAVE    rbx, r12
        shr     rcx, 32
        mov     r12d, [rp_len]
        lea     eax, [rcx-1]
        cmp     eax, r12d
        cmova   eax, r12d
.try:
        test    eax, eax
        jz      .ret
        lea     rdx, [rp_buf]
        add     rdx, r12
        sub     rdx, rax
        mov     ecx, eax
.byte:
        mov     bl, [rdx+rcx-1]
        cmp     bl, [r8+rcx-1]
        jne     .shorter
        dec     ecx
        jnz     .byte
        jmp     .ret
.shorter:
        dec     eax
        jmp     .try
.ret:
        RESTORE rbx, r12
        ret

; The next text of the model: rdi, esi.  It goes on to piece_tell as soon as it is clear what it is
reply_feed:
        SAVE    rbx, r12, r13, r14, r15
        mov     ecx, esi
        mov     eax, [rp_len]
        add     [rp_len], esi
        mov     rsi, rdi
        lea     rdi, [rp_buf]
        add     rdi, rax
        rep     movsb
.again:
        cmp     dword [rp_len], 0
        je      .ret
        mov     eax, [rp_state]
        cmp     eax, RP_BEGIN
        je      .begin
        cmp     eax, RP_THINK
        je      .think

        ; the answer
        call    reply_stops
        xor     ebx, ebx                ; bytes that have to wait
        test    dword [ct_marks], MARKS_HARMONY | MARKS_BLOCKS
        jz      .answer_all
        cmp     dword [rp_state], RP_PLAIN
        je      .answer_all
        VTEXT   "<|end|>"
        test    dword [ct_marks], MARKS_HARMONY
        jnz     .part_end
        VTEXT   "<|end_message|>"
.part_end:
        mov     r13, rax
        shr     r13, 32
        mov     rcx, rax
        mov     r8, rdx
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .answer_half
        mov     r12d, eax
        mov     esi, eax
        xor     edx, edx
        call    reply_tell
        lea     eax, [r12+r13]
        call    reply_cut
        mov     dword [rp_state], RP_BEGIN
        jmp     .again
.answer_half:
        call    half_mark
        mov     ebx, eax
.answer_all:
        cmp     ebx, [stop_hold]
        cmovb   ebx, [stop_hold]
        mov     esi, [rp_len]
        cmp     esi, RP_ROOM / 2        ; that much must not wait any longer
        ja      .answer_tell
        sub     esi, ebx
        jle     .ret
.answer_tell:
        push    rsi
        xor     edx, edx
        call    reply_tell
        pop     rax
        call    reply_cut
        jmp     .ret

.think:
        mov     dword [stop_hold], 0
        cmp     dword [rp_trim], 0
        je      .think_find
        call    .skip_white
        jz      .ret
        mov     dword [rp_trim], 0
.think_find:
        call    buf_value
        mov     rcx, [rp_close]
        mov     r8, [rp_close+8]
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .think_half
        mov     r12d, eax               ; the thoughts end here
        mov     esi, eax
        call    .without_white
        mov     edx, 1
        call    reply_tell
        mov     eax, [rp_close+4]
        add     eax, r12d
        call    reply_cut
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
        jmp     .again
.think_half:
        call    half_mark
        mov     esi, [rp_len]
        sub     esi, eax
        call    .without_white
        cmp     dword [rp_len], RP_ROOM / 2
        jb      .think_tell
        mov     esi, [rp_len]           ; that much white space must not wait any longer
.think_tell:
        push    rsi
        mov     edx, 1
        call    reply_tell
        pop     rax
        call    reply_cut
        jmp     .ret

.begin:                                 ; a mark, or already the answer?
        call    .skip_white
        jz      .ret
        xor     ebx, ebx                ; 1 = it can still become a mark
        lea     r14, [think_marks]
        xor     r15d, r15d
.pair:
        call    next_mark
        jz      .pairs_done
        bt      [ct_marks], r15d
        jnc     .pair_next
        call    .begins
        jc      .open
.pair_next:
        call    next_mark
        inc     r15d
        jmp     .pair
.pairs_done:
        lea     r14, [skip_marks]
.skip:
        call    next_mark
        jz      .skips_done
        call    .begins
        jnc     .skip
        mov     rax, rcx                ; over it, and look again
        shr     rax, 32
        call    reply_cut
        jmp     .again
.skips_done:
        test    ebx, ebx
        jnz     .ret
        mov     dword [rp_state], RP_ANSWER
        jmp     .again
.open:
        mov     rax, rcx
        shr     rax, 32
        call    reply_cut
        call    next_mark
        mov     [rp_close], rcx
        mov     [rp_close+8], r8
        mov     dword [rp_state], RP_THINK
        mov     dword [rp_trim], 1
        jmp     .again
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret

.skip_white:                            ; at the beginning of rp_buf -> ZF set: there is nothing else
        lea     rdx, [rp_buf]
        xor     eax, eax
.white:
        cmp     eax, [rp_len]
        jae     .white_end
        cmp     byte [rdx+rax], ' '
        ja      .white_end
        inc     eax
        jmp     .white
.white_end:
        call    reply_cut
        cmp     dword [rp_len], 0
        ret
.without_white:                         ; esi = bytes of rp_buf -> esi without the white space at their end
        lea     rdx, [rp_buf]
.without_next:
        test    esi, esi
        jz      .without_ret
        cmp     byte [rdx+rsi-1], ' '
        ja      .without_ret
        dec     esi
        jmp     .without_next
.without_ret:
        ret
.begins:                                ; rcx, r8 = mark -> CF set: rp_buf begins with it; ebx = 1: it can become it
        mov     r9, rcx
        shr     r9, 32
        lea     rdx, [rp_buf]
        xor     eax, eax
.begins_next:
        cmp     eax, r9d
        jae     .begins_yes
        cmp     eax, [rp_len]
        jae     .begins_half
        mov     r10b, [rdx+rax]
        cmp     r10b, [r8+rax]
        jne     .begins_no
        inc     eax
        jmp     .begins_next
.begins_half:
        mov     ebx, 1
.begins_no:
        clc
        ret
.begins_yes:
        stc
        ret

; Texts that end a reply ("stop" in a request)
section .bss
        alignb  8
stop_word       resb VAL_size           ; the one that was found
stop_hold       resd 1                  ; bytes at the end of rp_buf that can be the beginning of one
stop_found      resd 1
section .text
reply_stops:
        mov     dword [stop_hold], 0
        mov     rax, [rp_stops]
        test    rax, rax
        jz      .ret
        SAVE    rbx, r12, r13
        mov     rbx, [rax+LS.at]
        mov     r12d, [rax+LS.n]
        mov     r13d, [rp_len]          ; the first one there is
.next:
        dec     r12d
        js      .done
        mov     rcx, [rbx]
        mov     r8, [rbx+8]
        add     rbx, 16
        cmp     ecx, V_STR
        jne     .next
        mov     rax, rcx
        shr     rax, 32
        jz      .next
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .half
        cmp     eax, r13d
        jae     .found
        mov     r13d, eax
        mov     rax, [rbx-16]
        mov     [stop_word], rax
        mov     rax, [rbx-8]
        mov     [stop_word+8], rax
.found:
        mov     dword [stop_found], 1
        mov     dword [stop_flag], 1
        jmp     .next
.half:
        call    half_mark
        cmp     eax, [stop_hold]
        jbe     .next
        mov     [stop_hold], eax
        jmp     .next
.done:
        cmp     dword [stop_found], 0
        je      .none
        mov     [rp_len], r13d
        mov     dword [stop_hold], 0
.none:
        RESTORE rbx, r12, r13
.ret:
        ret

reply_end:                              ; nothing follows: what has waited goes out
        mov     esi, [rp_len]
        xor     edx, edx
        mov     eax, [rp_state]
        cmp     eax, RP_THINK
        jne     .answer
        call    reply_feed.without_white
        mov     edx, 1
.answer:
        call    reply_tell
        mov     dword [rp_len], 0
        ret

; ---- in this window --------------------------------------------------

section .bss
        alignb  8
talk_list       resq 1                  ; LS of the messages
shown_kind      resd 1                  ; 1 = thoughts are being shown
section .text

talk_new:                               ; an empty conversation, with the instructions of --system-prompt
        lea     rdi, [talk_arena]
        call    use_arena
        call    list_new
        mov     [talk_list], rdx
        mov     rdi, [opt_system]
        test    rdi, rdi
        jz      .ret
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        LSTR    rdi, ecx, "system"
        call    talk_add
.ret:
        ret

talk_add:                               ; rdi, ecx = role, rsi, rdx = text: one message more -> rdx = LS of it
        SAVE    rbx, r12, r13, r14
        mov     r12, rsi
        mov     r13, rdx
        mov     r14, rdi
        mov     ebx, ecx
        lea     rax, [talk_arena]
        mov     [ar_now], rax
        call    dict_new
        push    rdx
        mov     rcx, rbx
        shl     rcx, 32
        or      rcx, V_STR
        mov     r8, r14
        DICT_SET [rsp], "role"
        mov     rsi, r12                ; a copy: the text belongs to somebody else
        mov     rdx, r13
        call    text_copy
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "content"
        mov     esi, V_DICT
        mov     rdx, [rsp]
        mov     rdi, [talk_list]
        call    list_add
        pop     rdx
        RESTORE rbx, r12, r13, r14
        ret

; rdi = LS of variables: how much the model may think, unless they say it already
think_setting:
        SAVE    rbx
        mov     rbx, rdi
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "enable_thinking"
        cmp     eax, V_BOOL
        je      .effort
        mov     r8d, [ct_think]         ; like llama.cpp: yes, when the template can switch it
        mov     rax, [opt_think]
        test    rax, rax
        jz      .set
        cmp     word [rax], 'of'
        jne     .set
        xor     r8d, r8d
.set:
        mov     ecx, V_BOOL
        DICT_SET rbx, "enable_thinking"
.effort:
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "reasoning_effort"
        cmp     eax, V_STR
        je      .strength
        mov     rdi, [opt_effort]
        test    rdi, rdi
        jz      .ret
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     rcx, rax
        mov     r8, rdx
        SAVE    rax, rdx
        DICT_SET rbx, "reasoning_effort"
        RESTORE rax, rdx
.strength:                              ; another name for it
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET rbx, "reasoning_strength"
.ret:
        RESTORE rbx
        ret

; Answers the conversation in this window. -> eax = 0: there was an error, and it was shown
talk_run:
        SAVE    rbx, r12
        lea     rdi, [run_arena]
        call    use_arena
        call    dict_new
        mov     rbx, rdx
        mov     rdi, [opt_kwargs]
        test    rdi, rdi
        jz      .no_kwargs
        call    str_len
        mov     esi, eax
        call    json_read
        cmp     eax, V_DICT
        jne     .bad_kwargs
        mov     rbx, rdx
.no_kwargs:
        mov     ecx, V_LIST
        mov     r8, [talk_list]
        DICT_SET rbx, "messages"
        mov     ecx, V_BOOL
        mov     r8d, 1
        DICT_SET rbx, "add_generation_prompt"
        mov     rdi, rbx
        call    think_setting
        mov     rdi, rbx
        call    prompt_tokens
        cmp     eax, V_BAD
        je      .error
        lea     rcx, [talk_arena]
        mov     [rp_arena], rcx
        lea     rcx, [show_piece]
        mov     [piece_tell], rcx
        mov     dword [shown_kind], 0
        mov     ecx, [opt_budget]
        mov     [rp_budget], ecx
        mov     rcx, [arg_stops]
        mov     [rp_stops], rcx
        mov     r8, [opt_think_form]    ; none: thoughts are shown as a part of the answer
        test    r8, r8
        jz      .run
        cmp     dword [r8], 'none'
        jne     .run
        xor     eax, eax
.run:
        call    turn_run
        mov     ebx, eax
        test    eax, eax
        js      .too_long
        call    show_answer
        ; the reply belongs to the conversation
        lea     rdx, [rp_answer]
        call    text_value
        mov     rsi, rax
        LSTR    rdi, ecx, "assistant"
        call    talk_add
        mov     r12, rdx
        cmp     qword [rp_thoughts], 0
        je      .no_thoughts
        lea     rdx, [rp_thoughts]
        call    text_value
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r12, "reasoning_content"
.no_thoughts:
        PRINT   10
        cmp     ebx, GEN_FULL
        jne     .good
        call    log_on
        PRINT   "[the context is full: /new starts over, --ctx-size N makes it larger]", 10
        call    log_off
.good:
        mov     eax, 1
.ret:
        RESTORE rbx, r12
        ret
.too_long:
        call    log_on
        PRINT   "error: the conversation has "
        mov     edi, [turn_count]
        call    out_dec
        PRINT   " tokens and the context only "
        mov     edi, [n_ctx]
        call    out_dec
        PRINT   ": /new starts over, --ctx-size N makes it larger", 10
        jmp     .failed
.error:
        call    log_on
        PRINT   "error: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
.failed:
        call    log_off
        xor     eax, eax
        jmp     .ret
.bad_kwargs:
        DIE     "--chat-template-kwargs needs a JSON object"

show_piece:                             ; rdi = text, esi = bytes, edx = 1: thoughts, they go to the other output
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, esi
        test    edx, edx
        jz      .answer
        call    log_on
        cmp     dword [shown_kind], 0
        jne     .show
        mov     dword [shown_kind], 1
        PRINT   "[thinking]", 10
        jmp     .show
.answer:
        call    show_answer
.show:
        mov     rdi, rbx
        mov     esi, r12d
        call    out_str
        RESTORE rbx, r12
        jmp     out_flush
show_answer:                            ; the thoughts are over
        cmp     dword [shown_kind], 0
        je      .ret
        mov     dword [shown_kind], 0
        call    log_on
        PRINT   10, "[end of thinking]", 10, 10
.ret:
        jmp     log_off

one_answer:                             ; --prompt
        cmp     dword [opt_raw], 0
        jne     .raw
        call    talk_new
        mov     rdi, [opt_prompt]
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        LSTR    rdi, ecx, "user"
        call    talk_add
        call    talk_run
        test    eax, eax
        jnz     .shown
        mov     edi, 1
        jmp     plat_exit
.raw:                                   ; the model goes on with the text
        mov     dword [turn_count], 0
        mov     dword [turn_begin], 0
        cmp     dword [add_bos], 0
        je      .no_bos
        mov     eax, [tok_bos]
        mov     [tokens], eax
        inc     dword [turn_count]
.no_bos:
        mov     rdi, [opt_prompt]
        call    str_len
        mov     esi, eax
        mov     edx, [opt_special]
        call    turn_add
        cmp     dword [turn_count], 0
        je      .end
        lea     rax, [talk_arena]
        mov     [rp_arena], rax
        lea     rax, [show_piece]
        mov     [piece_tell], rax
        mov     rax, [arg_stops]
        mov     [rp_stops], rax
        mov     eax, V_UNDEF
        call    turn_run
        test    eax, eax
        jns     .newline
        DIE     "the text is longer than the context: --ctx-size N makes it larger"
.newline:
        mov     ebx, eax
        PRINT   10
        cmp     ebx, GEN_FULL
        jne     .shown
        call    log_on
        PRINT   "[the context is full: --ctx-size N makes it larger]", 10
        call    log_off
.shown:
        call    show_speed
.end:
        xor     edi, edi
        jmp     plat_exit

chat:
        call    log_on
        PRINT   10, "Write a message and press Enter.  /new starts over, /exit ends, Ctrl+C stops a reply.", 10
        call    talk_new
.next:
        call    log_on
        PRINT   10, "> "
        call    log_off
        lea     rdi, [line_buf]
        mov     esi, 65535
        call    plat_read_line
        test    eax, eax
        js      .end
        jz      .next
        mov     esi, eax
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [line_buf]
        mov     edi, 3
        xor     ecx, ecx
        call    strip                   ; white space at both ends does not count
        mov     rbx, rax
        mov     r12, rdx
        shr     rax, 32
        jz      .next
        mov     r13d, eax
        LSTR    rdx, ecx, "/new"
        call    .is
        je      .new
        LSTR    rdx, ecx, "/clear"
        call    .is
        je      .new
        LSTR    rdx, ecx, "/exit"
        call    .is
        je      .end
        LSTR    rdx, ecx, "/quit"
        call    .is
        je      .end
        LSTR    rdx, ecx, "/bye"
        call    .is
        je      .end
        mov     rsi, rbx
        mov     rdx, r12
        LSTR    rdi, ecx, "user"
        call    talk_add
        call    talk_run
        test    eax, eax
        jz      .forget
        call    show_speed
        jmp     .next
.forget:                                ; the message was not answered
        mov     rax, [talk_list]
        dec     dword [rax+LS.n]
        jmp     .next
.new:
        call    talk_new
        call    log_on
        PRINT   "A new conversation.", 10
        jmp     .next
.end:
        call    log_on
        PRINT   10
        xor     edi, edi
        jmp     plat_exit
.is:                                    ; the line is rdx, ecx? -> ZF
        mov     rdi, r12
        mov     esi, r13d
        jmp     str_eq

; ---- a test ----------------------------------------------------------

; --render FILE: a JSON list of objects; each of them goes through the template as its
; variables.  Every text is followed by a zero; an error begins with the byte 1
render_file:
        lea     rdi, [talk_arena]
        call    use_arena
        mov     rdi, [opt_render]
        call    plat_map_file
        test    rax, rax
        jz      .no_file
        mov     rdi, rax
        mov     rsi, rdx
        call    json_read
        cmp     eax, V_LIST
        jne     .no_file
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        lea     rdi, [tpl_arena]
        call    use_arena
        mov     rdi, [opt_template]
        test    rdi, rdi
        jz      .no_file
        call    plat_map_file
        test    rax, rax
        jz      .no_file
        mov     rdi, rax
        mov     rsi, rdx
        lea     rax, [jinja_parse]
        call    try
        test    ecx, ecx
        jnz     .next
        mov     r12d, 1                 ; the only answer: this is no template
        jmp     .error
.next:
        dec     r12d
        js      .done
        lea     rdi, [run_arena]
        call    use_arena
        mov     rdi, [rbx+8]
        add     rbx, 16
        lea     rax, [jinja_run]
        call    try
        test    ecx, ecx
        jz      .error
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        call    out_str
.zero:
        xor     edi, edi
        call    out_char
        jmp     .next
.error:
        mov     dil, 1
        call    out_char
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        jmp     .zero
.no_file:
        DIE     "--render needs a JSON file with a list, and --chat-template-file"
.done:
        xor     edi, edi
        jmp     plat_exit
