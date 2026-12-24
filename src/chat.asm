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
opt_hints       resq 1                  ; --prompt-hints off: the model is not told about tool_choice
arg_stops       resq 1                  ; LS with the text of --reverse-prompt, or 0
tpl_arena       resb AR_size            ; the tree of the template
run_arena       resb AR_size            ; what one rendering needs
talk_arena      resb AR_size            ; the conversation in this window
ct_text         resb VAL_size           ; the template
thoughts_text   resb VAL_size           ; what thoughts_learn has got from it
ct_typed        resd 1                  ; 1 = it wants content as [{"type": "text", "text": ...}]
ct_refs         resd 1                  ; 1 = it knows {"type": "tool_reference", "name": ...} in the content: a tool that another tool has found
ct_system       resd 1                  ; 1 = it knows system messages
ct_developer    resd 1                  ; 1 = and messages of a developer
ct_tools        resd 1                  ; 1 = it shows tools to the model
ct_think        resd 1                  ; 1 = thinking can be switched with enable_thinking
ct_marks        resd 1                  ; which of the think_marks can appear, a bit for each pair
ct_opens        resd 1                  ;   and of which ones it knows both marks
ct_objects      resd 1                  ; 1 = it wants the arguments of calls as objects, 0 = as texts
ct_null         resd 1                  ; 1 = a message with calls must have no content, "" is not enough
ct_langs        resd 1                  ; 1 = it translates: every message says from which language into which
ct_thoughts     resd 1                  ; TF_*: how it wants the thoughts of earlier replies
ct_empty        resd 1                  ; 1 = every reply must have thoughts, "" when there are none
ct_shows        resd 1                  ; 1 = it shows the thoughts of earlier replies to the model
fit_objects     resd 1                  ; arguments of tool calls: 1 = as objects, 0 = as texts
fit_calls_n     resd 1                  ; how many there were
fit_begin       resd 1                  ; 1 = a reply shall begin at the end of the prompt
fit_system      resb VAL_size           ; what the system said, for templates that do not know it
fit_hint        resb VAL_size           ; is added to the last message of the user; for the next prompt only
fit_last        resd 1                  ; number of that message
turn_count      resd 1                  ; tokens of the prompt in tokens[]
turn_begin      resd 1                  ; the reply begins here, before that the messages
turn_kept       resd 1                  ; tokens the cache had already
turn_since      resq 1                  ; when the prompt began to be read
turn_vars_end:
rf_at           resq 1
rf_left         resd 1

section CODE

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
; and for those that take a task and nothing else
task_template:  db "{{- messages[-1].content -}}"
task_end:
section CODE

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
        cmp     dword [rc_seq], 0
        je      .plain_use
        lea     rdi, [task_template]
        mov     esi, task_end - task_template
.plain_use:
        call    template_use
.ret:
        RESTORE rbx, r12
        jmp     form_check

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
        mov     dword [go_want], 0      ; a request that failed may have left them
        mov     dword [fit_hint], V_UNDEF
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
        HAS_TEXT "[source_lang_code]"
        mov     [ct_langs], ecx
        HAS_TEXT "tool_reference"
        mov     [ct_refs], ecx

        ; is a message of the user written at all, and in which form?
        mov     dword [ct_typed], 0
        mov     dword [ct_null], 0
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
        cmp     ecx, V_STR
        jne     .no_switch
        inc     ebx                     ; (it can also be an error to switch it off)
        cmp     esi, V_STR
        jne     .no_switch
        call    same_text
        setne   bl
.no_switch:
        mov     [ct_think], ebx
        mov     dword [ct_objects], 1
        call    thoughts_learn
        PROBE   '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","reasoning_content":"@r@","content":"@c@"},', \
                '{"role":"user","content":"@v@"}],"add_generation_prompt":true}'
        call    marks_choose
        call    answer_learn
        call    calls_learn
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

TF_FIELD        equ 0                   ; thoughts of earlier replies: as they come, in "reasoning_content",
TF_THINKING     equ 1                   ;   in "thinking",
TF_EITHER       equ 2                   ;   the same, but then a message with calls must have no content,
TF_PART         equ 3                   ;   as a part of the content, {"type": "thinking", "thinking": ...},
TF_BLOCKS       equ 4                   ;   all is a list of blocks: thoughts, answer and calls

; Tries out how the template shows the thoughts of an earlier reply -> [ct_thoughts], [ct_empty]
thoughts_learn:
        SAVE    rbx
        mov     dword [ct_empty], 0
        mov     dword [ct_shows], 1
        xor     ebx, ebx
.form:
        mov     [ct_thoughts], ebx
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","reasoning_content":"@r@",', \
                '"content":"@c@","tool_calls":[{"id":"call00001","type":"function","function":{"name":"at_tool","arguments":{"a":"@a@"}}}]},', \
                '{"role":"tool","tool_call_id":"call00001","name":"at_tool","content":"@t@"}],"add_generation_prompt":true}'
        call    .look
        jnz     .no_calls
        cmp     ebx, TF_BLOCKS
        jne     .found
        mov     rax, [thoughts_text]    ; it must know this form of calls too
        mov     rdx, [thoughts_text+8]
        HAS_TEXT "@a@"
        test    ecx, ecx
        jnz     .found
        jmp     .next
.no_calls:
        cmp     ebx, TF_BLOCKS
        je      .next
        cmp     eax, V_BAD
        jne     .look_on
        cmp     ebx, TF_THINKING        ; perhaps it wants only one of both
        je      .next
.look_on:
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","reasoning_content":"@r@",', \
                '"content":"@c@"},{"role":"user","content":"@v@"}],"add_generation_prompt":true}'
        call    .look
        jz      .found
.next:
        inc     ebx
        cmp     ebx, TF_BLOCKS
        jbe     .form
        mov     dword [ct_thoughts], TF_FIELD
        mov     dword [ct_shows], 0
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        HAS_TEXT "<|channel|>"          ; gpt-oss shows them only sometimes, but asks whether there are some
        test    ecx, ecx
        jz      .found
        mov     dword [ct_thoughts], TF_EITHER
.found:
        call    own_marks
        call    .without                ; does it work without thoughts?
        jne     .ret
        inc     dword [ct_empty]
        call    .without
        jne     .ret
        mov     dword [ct_empty], 0     ; that is not the reason
.ret:
        RESTORE rbx
        ret
.without:                               ; -> ZF set: no
        LSTR    rdi, esi, '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","content":"@c@"},', \
                '{"role":"user","content":"@v@"}],"add_generation_prompt":true}'
        call    .render
        cmp     eax, V_BAD
        ret
.render:
        SAVE    rdi, rsi
        lea     rdi, [run_arena]
        call    use_arena
        RESTORE rdi, rsi
        call    json_read
        mov     rdi, rdx
        jmp     prompt_text
.look:                                  ; -> ZF set: here they are; eax = V_BAD: that was an error
        call    .render
        mov     [thoughts_text], rax
        mov     [thoughts_text+8], rdx
        cmp     eax, V_STR
        jne     .look_ret
        mov     rsi, rax
        VTEXT_IN rcx, r8, "@r@"
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .look_ret
        jz      .look_yes
        cmp     ebx, TF_PART
        jb      .look_yes
        cmp     byte [rdx+rax-1], "'"   ; [{'type': 'thinking', 'thinking': '@r@'}]: the template expects a text
        je      .look_no
        cmp     byte [rdx+rax-1], '"'
        je      .look_no
.look_yes:
        cmp     eax, eax
        ret
.look_no:
        xor     eax, eax
        cmp     eax, 1
.look_ret:
        ret

; The marks around the thoughts in [thoughts_text], when they are none of think_marks: <think:6124c78e> and
; </think:6124c78e>, only a / is the difference -> think_table, [ct_own]
own_marks:
        SAVE    rbx, r12, r13, r14, r15
        mov     dword [ct_own], 0
        lea     rsi, [think_marks]
        lea     rdi, [think_table]
        mov     ecx, think_marks_end - think_marks
        rep     movsb
        lea     r15, [rdi-1]            ; instead of the 0 at its end
        mov     rsi, [thoughts_text]
        mov     rdx, [thoughts_text+8]
        cmp     esi, V_STR
        jne     .ret
        VTEXT_IN rcx, r8, "@r@"
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .ret
        mov     rbx, rdx
        mov     r12, rsi
        shr     r12, 32
        lea     r14d, [rax+3]
        mov     r13d, eax
.back:                                  ; the mark before them
        dec     r13d
        js      .ret
        cmp     byte [rbx+r13], ' '
        jbe     .back
        cmp     byte [rbx+r13], '>'
        jne     .ret
        lea     r9d, [r13+1]            ; its end
.begin:
        dec     r13d
        js      .ret
        cmp     byte [rbx+r13], '<'
        jne     .begin
        sub     r9d, r13d               ; its bytes
        cmp     r9d, 3
        jb      .ret
        cmp     r9d, OWN_MAX - 1
        ja      .ret
.white:                                 ; and the one after them
        cmp     r14d, r12d
        jae     .ret
        cmp     byte [rbx+r14], ' '
        ja      .compare
        inc     r14d
        jmp     .white
.compare:
        lea     r8d, [r14+r9+1]
        cmp     r8d, r12d
        ja      .ret
        lea     rsi, [rbx+r13]
        lea     rdi, [rbx+r14]
        xor     ecx, ecx
        xor     edx, edx                ; 1 = the / was there
.char:
        cmp     ecx, r9d
        jae     .same
        mov     al, [rdi]
        inc     rdi
        cmp     al, [rsi+rcx]
        je      .char_next
        cmp     al, '/'
        jne     .ret
        test    edx, edx
        jnz     .ret
        inc     edx
        jmp     .char
.char_next:
        inc     ecx
        jmp     .char
.same:
        test    edx, edx
        jz      .ret
        mov     r12d, r9d
        ; does everybody know them?
        mov     r8, r14
        lea     r14, [think_marks]
.known:
        SAVE    r8
        call    next_mark
        mov     r9, r8
        RESTORE r8
        jz      .new
        shr     rcx, 32
        cmp     ecx, r12d
        jne     .known
        lea     rsi, [rbx+r13]
        mov     rdi, r9
        repe    cmpsb
        jne     .known
        jmp     .ret
.new:
        mov     [r15], r12b
        lea     rdi, [r15+1]
        lea     rsi, [rbx+r13]
        mov     ecx, r12d
        rep     movsb
        lea     ecx, [r12+1]
        mov     [rdi], cl
        inc     rdi
        lea     rsi, [rbx+r8]
        rep     movsb
        mov     [rdi], cl               ; 0: the end
        inc     dword [ct_own]
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret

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

; TODAY "name", "format"    the date as a variable in the LS rbx, unless it has this name already
%macro TODAY 2
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   %1
        cmp     eax, V_UNDEF
        jne     %%set
        LSTR    rdi, esi, %2
        call    today
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET rbx, %1
  %%set:
%endmacro

today:                                  ; rdi, esi = format -> rax, rdx = the date
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdi
        mov     esi, esi
        lea     r12, [rdi+rsi]
        lea     rdi, [local_time]
        call    plat_local_time
        SB_BEGIN
        call    time_text
        SB_END
        RESTORE rbx, r12, r13, r14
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
        TODAY   "date_string", "%d %b %Y" ; llama.cpp gives these two names to templates
        TODAY   "datetime", "%b %d %Y"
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
        or      ebp, -1
        cmp     dword [fit_hint], V_STR
        jne     .last_known
        mov     ebp, [r12+LS.n]
.last:                                  ; the last message of the user
        dec     ebp
        js      .last_known
        mov     eax, ebp
        shl     rax, 4
        add     rax, [r12+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        FIELD   "role"
        mov     rsi, rax
        VTEXT_IN rcx, r8, "user"
        call    same_text
        jne     .last
.last_known:
        mov     [fit_last], ebp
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
        call    fit_null
        call    fit_thoughts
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
        push    rdx
        call    fit_tools
        pop     r8
        mov     ecx, V_LIST
.tools:
        DICT_SET rbx, "tools"
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.no_messages:
        DIE     "messages must be a list of objects with role and content"

; rdx = LS of the tools: every one gets the members type and function (name, description, parameters) in this order
fit_tools:
        SAVE    rbx, r12, r13, r14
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
        call    dict_new
        mov     r14, rdx
        lea     rdi, [.name]
        xor     r8d, r8d                ; (V_UNDEF: not without one)
        call    .member
        lea     rdi, [.description]
        mov     r8d, V_STR
        call    .member
        call    dict_new
        mov     r9, rdx
        lea     rdi, [.parameters]
        mov     r8d, V_DICT
        call    .member
        mov     esi, V_DICT             ; a tool that the model has to look for
        mov     rdx, r13
        FIELD   "defer_loading"
        cmp     eax, V_BOOL
        je      .defer
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        FIELD   "defer_loading"
        cmp     eax, V_BOOL
        jne     .no_defer
.defer:
        test    edx, edx
        jz      .no_defer
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r14, "defer_loading"
.no_defer:
        call    dict_new
        push    rdx
        VTEXT   "function"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "type"
        mov     ecx, V_DICT
        mov     r8, r14
        DICT_SET [rsp], "function"
        pop     rdx
        mov     [rbx-8], rdx
        jmp     .next
.done:
        RESTORE rbx, r12, r13, r14
        ret
.member:                                ; rdi = its name with a length in front, r8, r9 = its value when it has none
        SAVE    rdi, r8, r9
        movzx   ecx, byte [rdi]
        inc     rdi
        mov     esi, V_DICT
        mov     rdx, r13
        call    member
        RESTORE rdi, r8, r9
        cmp     eax, V_NONE
        ja      .known
        mov     rax, r8
        mov     rdx, r9
        test    eax, eax
        jz      .member_ret
.known:
        mov     rcx, rax
        mov     r8, rdx
        movzx   esi, byte [rdi]
        lea     rdx, [rdi+1]
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, r14
        jmp     dict_set
.member_ret:
        ret
section .rdata
.name:          db 4, "name"
.description:   db 11, "description"
.parameters:    db 10, "parameters"
section CODE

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
        SB_BEGIN                        ; what the system said, a new line, the message
        mov     rsi, [fit_system]
        mov     rdx, [fit_system+8]
        call    put_val
        PUT     10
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
        mov     rsi, rax
        SB_BEGIN                        ; (this changes rax)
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
        je      .text_known
        cmp     eax, V_LIST
        jne     .no_list
        cmp     dword [ct_refs], 0
        jne     refs_kept
.list:
        call    parts_text
        jmp     .text_known
.no_list:
        mov     eax, V_STR              ; none is ""
.text_known:
        mov     ecx, ebp                ; (the number of the next message)
        dec     ecx
        cmp     ecx, [fit_last]
        jne     set_content
        mov     rsi, rax
        SB_BEGIN
        call    put_val
        cmp     qword [sb_n], 0
        je      .hint
        PUT     10, 10
.hint:
        mov     rsi, [fit_hint]
        mov     rdx, [fit_hint+8]
        call    put_val
        SB_END
        jmp     set_content

parts_text:                             ; rdx = LS of texts and of objects with a "text" -> rax, rdx = one text, a line for each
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
        je      .text
        call    part_named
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
        ret
.no_text:
        DIE     "this program reads only text, no pictures and no sound"

part_named:                             ; rbx = place behind a part -> ZF set: it is the name of a tool, rax, rdx
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "tool_reference"
        jne     .ret
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        TEXT_FIELD "name"
        cmp     eax, eax
.ret:
        ret

refs_kept:                              ; rdx = LS of the parts of the message r14: with a name among them they stay a list
        push    rdx
        SAVE    rbx, rbp, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        xor     ebp, ebp
        call    list_new
        mov     r13, rdx
.part:
        dec     r12d
        js      .end
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    part_named
        je      .name
        mov     rax, [rbx-16]
        mov     rdx, [rbx-8]
        cmp     eax, V_STR
        je      .text
        mov     rsi, rax
        FIELD   "text"
        cmp     eax, V_STR
        jne     parts_text.no_text
.text:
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
        mov     esi, V_DICT
        pop     rdx
        add     rsp, 16
        jmp     .add
.name:
        inc     ebp
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
.add:
        mov     rdi, r13
        call    list_add
        jmp     .part
.end:
        mov     eax, ebp
        mov     r8, r13
        RESTORE rbx, rbp, r12, r13
        pop     rdx
        test    eax, eax
        jz      fit_content.list
        mov     ecx, V_LIST
        DICT_SET r14, "content"
        ret

; LANGUAGE "name"      from the variables rbx (--chat-template-kwargs) to the content on the stack
%macro LANGUAGE 1
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   %1
        cmp     eax, V_STR
        je      %%set
        VTEXT   "en-GB"
  %%set:
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], %1
%endmacro

set_content:                            ; rax, rdx = text: the content of the message r14; rbx = LS of the variables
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
        cmp     dword [ct_langs], 0
        je      .no_langs
        LANGUAGE "source_lang_code"
        LANGUAGE "target_lang_code"
.no_langs:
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

; r14 = LS of a message: arguments of its tool calls that are a text with JSON become objects.  Every call has the
; members type, function (name, arguments) and id in this order: some templates write them as they are
fit_calls:
        mov     esi, V_DICT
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
        jne     .set
        SAVE    rax, rdx
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    json_read
        RESTORE rcx, r8
        cmp     eax, V_DICT
        je      .set
        mov     rax, rcx                ; no JSON: it stays a text
        mov     rdx, r8
        jmp     .set
.as_text:
        cmp     eax, V_STR
        je      .set
        cmp     eax, V_UNDEF
        je      .set
        mov     rsi, rax
        call    json_plain
        SB_BEGIN
        call    json_put
        SB_END
.set:
        SAVE    rax, rdx
        call    dict_new
        push    rdx
        mov     esi, V_DICT
        mov     rdx, r13
        FIELD   "name"
        mov     rcx, rax
        mov     r8, rdx
        cmp     eax, V_UNDEF
        je      .no_name
        DICT_SET [rsp], "name"
.no_name:
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        cmp     ecx, V_UNDEF
        je      .no_arguments
        DICT_SET [rsp], "arguments"
.no_arguments:
        pop     r13
        add     rsp, 16
        call    dict_new
        push    rdx
        VTEXT   "function"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "type"
        mov     ecx, V_DICT
        mov     r8, r13
        DICT_SET [rsp], "function"
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        FIELD   "id"
        mov     rcx, rax
        mov     r8, rdx
        cmp     eax, V_NONE
        jbe     .no_id
        DICT_SET [rsp], "id"
.no_id:
        pop     rdx
        mov     [rbx-8], rdx            ; (the list is a copy)
        jmp     .next
.done:
        RESTORE rbx, r12, r13
.ret:
        ret

fit_null:                               ; r14 = LS of a message with calls: an empty content becomes none
        cmp     dword [ct_null], 0
        je      .ret
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "tool_calls"
        cmp     eax, V_LIST
        jne     .ret
        cmp     dword [rdx+LS.n], 0
        je      .ret
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        cmp     eax, V_STR
        jne     .ret
        shr     rax, 32
        jnz     .ret
        mov     ecx, V_NONE
        DICT_SET r14, "content"
.ret:
        ret

; PART "type", "name", type and address of a value: {"type": "type", "name": value} at the end of the list rbx
%macro PART 4
        call    dict_new
        push    rdx
        VTEXT   %1
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "type"
        mov     rcx, %3
        mov     r8, %4
        DICT_SET [rsp], %2
        pop     rdx
        mov     esi, V_DICT
        mov     rdi, rbx
        call    list_add
%endmacro

fit_thoughts:                           ; r14 = LS of a message: the thoughts of a reply as [ct_thoughts] says
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "role"
        mov     rsi, rax
        VTEXT_IN rcx, r8, "assistant"
        call    same_text
        jne     .no_reply
        SAVE    rbx, r12, r13
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "reasoning_content"
        mov     r12, rax
        mov     r13, rdx
        mov     ebx, [ct_thoughts]
        cmp     ebx, TF_BLOCKS
        je      .blocks
        cmp     r12d, V_STR
        je      .have
        cmp     dword [ct_empty], 0
        je      .ret
        mov     ecx, V_STR
        xor     r8d, r8d
        DICT_SET r14, "reasoning_content"
.ret:
        RESTORE rbx, r12, r13
.no_reply:
        ret
.have:
        cmp     ebx, TF_FIELD
        je      .ret
        cmp     ebx, TF_PART
        je      .part
        mov     rcx, r12
        mov     r8, r13
        DICT_SET r14, "thinking"
        cmp     ebx, TF_EITHER
        jne     .ret
        call    .calls
        jz      .ret
        DICT_DROP r14, "content"
        jmp     .ret
.part:
        call    list_new
        mov     rbx, rdx
        PART    "thinking", "thinking", r12, r13
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        mov     r12, rax
        mov     r13, rdx
        cmp     r12d, V_LIST
        je      .parts
        PART    "text", "text", r12, r13
        jmp     .set
.parts:                                 ; there are some already
        mov     r12d, [r13+LS.n]
        mov     r13, [r13+LS.at]
.next_part:
        dec     r12d
        js      .set
        mov     rsi, [r13]
        mov     rdx, [r13+8]
        add     r13, 16
        mov     rdi, rbx
        call    list_add
        jmp     .next_part
.set:
        mov     ecx, V_LIST
        mov     r8, rbx
        DICT_SET r14, "content"
        DICT_DROP r14, "reasoning_content"
        jmp     .ret
.calls:                                 ; -> rax, rdx = the calls, ZF set: there are none
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "tool_calls"
        cmp     eax, V_LIST
        jne     .calls_none
        cmp     dword [rdx+LS.n], 0
        ret
.calls_none:
        cmp     eax, eax
        ret

.blocks:
        call    list_new
        mov     rbx, rdx
        cmp     r12d, V_STR
        jne     .no_thoughts
        mov     rax, r12
        shr     rax, 32
        jz      .no_thoughts
        PART    "thoughts", "text", r12, r13
.no_thoughts:
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "content"
        cmp     eax, V_STR
        jne     .no_answer
        mov     r12, rax
        mov     r13, rdx
        shr     rax, 32
        jz      .no_answer
        PART    "response", "text", r12, r13
.no_answer:
        call    .calls
        jz      .no_calls
        mov     r12, rax
        mov     r13, rdx
        PART    "tool_calls", "calls", r12, r13
.no_calls:
        call    dict_new
        push    rdx
        mov     ecx, V_LIST
        mov     r8, rbx
        DICT_SET [rsp], "blocks"
        pop     r8
        mov     ecx, V_DICT
        DICT_SET r14, "content"
        DICT_DROP r14, "reasoning_content"
        DICT_DROP r14, "tool_calls"
        jmp     .ret

; ---- the prompt ------------------------------------------------------

; The conversation as one text.  rdi = LS of the variables for the template
; -> rax, rdx = the text; V_BAD: an error, see err_text
prompt_text:
        mov     dword [go_on], GO_NONE
        cmp     dword [go_want], 0
        jne     prefill_text
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "add_generation_prompt"
        mov     [fit_begin], edx
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "messages"
        mov     r12, rax
        mov     r13, rdx
        mov     eax, [ct_objects]
        mov     [fit_objects], eax
        call    .try
        cmp     eax, V_BAD
        jne     .ret
        cmp     dword [fit_calls_n], 0  ; perhaps it wants the arguments in the other form
        je      .ret
        mov     rcx, r12
        mov     r8, r13
        DICT_SET rbx, "messages"
        xor     dword [fit_objects], 1
        call    .try
.ret:
        cmp     eax, V_STR
        jne     .done
        ; Gemma 4 writes no beginning of a reply after calls, but one with an answer needs it
        mov     rsi, rax
        VTEXT_IN rcx, r8, "<turn|>", 10
        mov     ebx, 1
        SAVE    rax, rdx
        call    at_end
        RESTORE rax, rdx
        jne     .done
        cmp     dword [fit_begin], 0
        je      .done
        mov     rsi, rax
        SB_BEGIN
        call    put_val
        PUT     "<|turn>model", 10
        SB_END
.done:
        mov     dword [fit_hint], V_UNDEF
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
        cmp     dword [vq_n], 0
        jne     vis_turn                ; marks in the text stand for pictures
turn_add_text:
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
turn_fresh      resd 1                  ; 1 = all of the prompt is read, whatever the cache has
turn_reusable   resd 1                  ; 1 = what is in the cache may be used
section CODE

; The tokens in the cache with which the prompt begins do not have to be read again.
; The model may have written a text with other tokens than those it is cut into now: as long
; as they spell the same, those in the cache are taken.  -> eax = [turn_kept]
reuse_cache:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     r14d, r14d
        xor     r15d, r15d
        mov     dword [turn_reusable], 0
        call    keep_choose             ; perhaps an earlier text has more of it than the one in the cache
        cmp     dword [turn_fresh], 0
        jne     .end
        xor     r12d, r12d              ; tokens of the cache, tokens of the prompt
        xor     r13d, r13d
        xor     r14d, r14d              ; and how many of both say the same for sure
        xor     r15d, r15d
        call    lora_change             ; with other adapters all tokens must be read again,
        setne   bl
        mov     eax, [steer_wish]       ;   and with another vector
        xchg    eax, [steer_now]
        cmp     eax, [steer_now]
        jne     .end
        test    bl, bl
        jnz     .end
        mov     dword [turn_reusable], 1
.same:
        cmp     r12d, [n_past]
        jae     .end
        cmp     r13d, [turn_count]
        jae     .end
        mov     rax, [cache_ids]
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
        mov     rax, [cache_ids]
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
        mov     rsi, [cache_ids]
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
        mov     r12d, [n_past]          ; what was there
        call    cache_rewind
        cmp     edi, eax
        cmovb   eax, edi
        cmp     dword [turn_reusable], 0
        je      .counted
        mov     edi, eax                ; --cache-reuse: what follows may still be there, further back
        mov     esi, r12d
        call    cache_reuse             ; -> eax = kept
.counted:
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
        cmp     dword [serving], 0
        jne     .choose
        call    lora_reset
        call    spec_begin
.choose:
        cmp     dword [serving], 0      ; here the conversation is kept: with --context-shift it loses its oldest tokens
        jne     .history
.shorten:
        mov     eax, [turn_count]
        cmp     eax, [n_ctx]
        jb      .history
        lea     rdi, [tokens]
        mov     esi, eax
        call    shift_cut
        test    eax, eax
        jz      .history
        mov     [turn_count], eax
        jmp     .shorten
.history:
        call    region_choose
        call    many_load
        call    seq_forget
        call    reuse_cache
        mov     ecx, [turn_count]
        sub     ecx, eax
        mov     [count_prompt], ecx
        mov     ecx, [turn_count]
        cmp     ecx, [n_ctx]
        mov     eax, -1
        jae     .ret
        lea     rsi, [tokens]           ; another reply can need that place
        mov     rdi, [cache_ids]
        mov     ecx, [turn_count]
        rep     movsd
        mov     rax, r12
        mov     rdx, r13
        call    reply_begin
        mov     eax, [serving]          ; there Ctrl+C is for the program, not for a reply
        xor     eax, 1
        mov     [busy_flag], eax
        call    plat_time_us
        mov     rbx, rax
        mov     [turn_since], rax
        call    seq_turn
        mov     eax, [turn_kept]
        mov     rdi, [cache_ids]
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
        call    many_read               ; (when other replies wait for this prompt)
        cmp     dword [stop_flag], 0
        jne     .stopped
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+rax*4]
        mov     esi, [turn_count]
        sub     esi, eax
        mov     edx, 1
        call    eval_tokens
.stopped:
        call    seq_told
        call    plat_time_us
        sub     rax, rbx
        mov     [time_prompt], rax
        mov     eax, GEN_STOP
        cmp     dword [stop_flag], 0
        jne     .over
        call    reply_grammar
        call    prefill_reply
        call    generate
.over:
        mov     ebx, eax
        mov     edi, 1
        cmp     eax, GEN_END
        je      .complete
        cmp     dword [stop_found], 0
        jne     .complete
        inc     edi                     ; the model wanted to write more
.complete:
        call    reply_end
        mov     dword [busy_flag], 0
        mov     eax, ebx
        cmp     dword [stop_found], 0
        je      .ret
        mov     eax, GEN_END
.ret:
        RESTORE rbx, r12, r13
        ret

; ---- thoughts, answer and calls --------------------------------------
;
; Many models think before they answer, between marks that differ from family to family.
; Tool calls (calls.asm) are looked for only when a request has tools.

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
                        "<|content_thinking|>", "<|end_message|>", \
                        "<|open|>think<|sep|>", "<|close|>think<|sep|>", \
                        "<|channel_start|>analysis<|content|>", "<|channel_end|>", \
                        "<|think|>", "<|end|>"
think_marks_end:
; what can stand in front of an answer and does not belong to it
skip_marks:     NAMES   "<|start|>assistant", "<|channel|>final<|message|>", "<|channel|>commentary<|message|>", \
                        "<|START_RESPONSE|>", "<|END_RESPONSE|>", "<|message_model|>", "<|content_text|>", \
                        "<|open|>response<|sep|>", "<|close|>message<|sep|>", "<|channel_start|>final<|content|>", \
                        "<|START_TEXT|>", "<|END_TEXT|>", "<|begin|>assistant", "<|content|>", "<|python_tag|>", ">>>all"
; pairs: when a template has the first text, the second one ends a part of a reply, and something new begins
part_marks:     NAMES   "<|channel|>", "<|end|>", \
                        "to=self", "<|eom|>", \
                        "<|content_text|>", "<|end_message|>", \
                        "<|open|>", "<|close|>response<|sep|>", \
                        "<|channel_start|>", "<|channel_end|>", \
                        "<|START_RESPONSE|>", "<|END_RESPONSE|>", \
                        "<|START_TEXT|>", "<|END_TEXT|>", \
                        "<|role_sep|>", "<|message_sep|>", \
                        "<|think|>", "<|end|>"
; parts with a header, <|channel|>final<|message|> or to=user<|message|>: how it can begin,
head_marks:     NAMES   "<|start|>assistant", "<|channel|>", "to=", "<|message|>"
; and for whom a part can be when it is no call
head_users:     NAMES   "self", "user", "commentary", "assistant", "all"
; marks that can stand in the arguments of calls
call_marks:     NAMES   '<|"|>', "<|constrain|>", "<|message|>", "<|call|>", "<|content_"

section .bss
        alignb  8
piece_tell      resq 1                  ; called with every piece of a reply: rdi = text, esi = bytes, edx = 1: thoughts
call_tell       resq 1                  ;   and with every call: edi = its number, from 0; or 0
ct_part         resb VAL_size           ; the mark that ends a part, V_UNDEF = there is none
think_table     resb think_marks_end - think_marks + 2 * (OWN_MAX + 1) ; think_marks, and those that only this template has
OWN_MAX         equ 64
        alignb  4
ct_own          resd 1                  ; 1 = there are such marks, they are the last pair
ct_heads        resd 1                  ; 1 = parts have headers
rp_half         resd 1
rp_close        resb VAL_size           ; the mark that ends the thoughts
rp_answer       resq 3                  ; all of the answer: a text that grows (address, bytes, room)
rp_thoughts     resq 3
rp_call         resq 3                  ; the calls, as the model has written them
rp_arena        resq 1                  ; where these are kept
rp_calls        resq 1                  ; LS: name, arguments and id of every call
rp_stops        resq 1                  ; LS of texts that end the reply, or 0
rp_head         resb VAL_size           ; the tool that a header has named
rp_head_buf     resb 256
rp_state        resd 1
rp_plain        resd 1                  ; 1 = marks of thoughts are not looked for
rp_budget       resd 1                  ; tokens for thoughts, -1 = no limit
rp_thought_n    resd 1                  ;   and how many there were
rp_call_n       resd 1                  ; calls that have been read
rp_call_old     resd 1                  ;   and how many of them before these marks
rp_call_from    resd 1                  ; bytes of rp_call that are done with
rp_call_bare    resd 1                  ; 1 = it may be a call, but it has no marks
rp_call_back    resd 1                  ; what the text is when there is no call: RP_ANSWER or RP_THINK
close_n         resd 1                  ; tokens that end them, when the model does not do it
close_at        resd 1
close_ids       resd 32
rp_len          resd 1
rp_trim         resd 1                  ; 1 = white space is left out until something else comes
RP_ROOM         equ 65536
rp_buf          resb RP_ROOM + 4096
rp_vars_end:
section CODE

; When the model may not think any longer, the mark that ends its thoughts is written in its place.
; -> eax = the next token of that mark, -1: the model has the choice
thoughts_limit:
        mov     ecx, [close_at]
        cmp     ecx, [close_n]
        jb      .give
        cmp     dword [rp_state], RP_THINK
        jne     .none
        mov     rcx, [seat_now]
        test    rcx, rcx
        jz      .budget
        cmp     dword [rcx+SEAT.force], 0
        jne     .close
.budget:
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
RP_CALL         equ 4                   ; marks of calls were there: all is collected in rp_call
; A variable of prefill.asm as it was for this reply; the variable itself belongs to whoever has the desk
%define OF_REPLY(x) (rg_vars + (x - go_vars))

; rax, rdx = what the template writes for a reply (or V_BAD) -> [ct_marks]: the pairs of which it knows one mark,
; [ct_part], [ct_heads]
marks_choose:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbp, rax
        mov     r15, rdx
        lea     r14, [think_table]
        xor     ebx, ebx
        xor     r13d, r13d
        xor     r12d, r12d
.next:
        call    next_mark
        jz      .done
        call    .known
        mov     eax, ecx
        mov     ecx, r13d
        shr     ecx, 1
        shl     eax, cl
        mov     ecx, ebx                ; both of them, or only </think>
        and     ecx, eax
        test    r13d, 1
        cmovz   ecx, r12d               ; (nothing new)
        cmp     r13d, 1
        cmove   ecx, eax
        or      r12d, ecx
        or      ebx, eax
        inc     r13d
        jmp     .next
.done:
        cmp     dword [ct_own], 0       ; r13d = number after the last one
        je      .chosen
        shr     r13d, 1
        dec     r13d
        bts     ebx, r13d
        bts     r12d, r13d
.chosen:
        mov     [ct_opens], r12d
        test    ebx, ebx
        jnz     .set
        mov     ebx, 1                  ; <think> is always possible
.set:
        mov     [ct_marks], ebx
        mov     dword [ct_part], V_UNDEF
        lea     r14, [part_marks]
.part:
        call    next_mark
        jz      .heads
        call    .known
        mov     ebx, ecx
        call    next_mark
        test    ebx, ebx
        jz      .part
        mov     [ct_part], rcx
        mov     [ct_part+8], r8
.heads:
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        HAS_TEXT "<|message|>"
        mov     ebx, ecx
        HAS_TEXT "<|channel|>"
        mov     r12d, ecx
        HAS_TEXT "to=self"
        or      ecx, r12d
        and     ecx, ebx
        mov     [ct_heads], ecx
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.known:                                 ; rcx, r8 = mark -> ecx = 1: the template has it
        mov     rdi, r8
        shr     rcx, 32
        SAVE    rdi, rcx
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        call    has_text
        mov     eax, ecx
        RESTORE rdi, rcx
        test    eax, eax
        jnz     .yes
        mov     rax, rbp
        mov     rdx, r15
        jmp     has_text
.yes:
        mov     ecx, 1
        ret

mark_of:                                ; edi = control token -> rax, edx = its text when it belongs to a mark, edx = 0: no
        SAVE    rbx, r12, r13
        call    token_text
        mov     r12, rax
        mov     r13, rdx
        lea     rbx, [think_table]
        call    .look
        jnz     .yes
        lea     rbx, [skip_marks]
        call    .look
        jnz     .yes
        lea     rbx, [part_marks]
        call    .look
        jnz     .yes
        cmp     qword [call_tools], 0
        je      .no
        lea     rbx, [call_marks]
        call    .look
        jnz     .yes
        lea     rbx, [fm_begin]         ; all marks around calls that the template has
.literal:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, VAL_size
        mov     rcx, r12
        mov     r8, r13
        xor     edi, edi
        call    find_text
        test    rax, rax
        jns     .yes
        lea     rax, [fm_starts]
        cmp     rbx, rax
        jb      .literal
.no:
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
        SAVE    rbx, r12, r13
        mov     dword [rp_len], 0
        mov     dword [rp_trim], 0
        mov     dword [rp_state], RP_PLAIN
        mov     dword [rp_head], V_UNDEF
        mov     r12, rax
        mov     r13, rdx
        xor     eax, eax
        mov     [rp_thought_n], eax
        mov     [close_n], eax
        mov     [close_at], eax
        mov     [rp_call_n], eax
        mov     [rp_call_from], eax
        mov     [rp_calls], rax
        lea     rdi, [rp_answer]
        mov     ecx, 9
        rep     stosq
        mov     dword [rp_plain], 0
        cmp     r12d, V_STR
        je      .chat
        cmp     qword [call_tools], 0
        je      .ret
        mov     dword [rp_plain], 1     ; thoughts stay in the answer, but there can be calls
        mov     dword [rp_state], RP_BEGIN
        jmp     .ret
.chat:
        cmp     dword [OF_REPLY(go_on)], GO_NONE
        jne     .goes_on
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
        mov     rsi, r12
        mov     rdx, r13
        VTEXT_IN rcx, r8, ">>>"         ; Functionary: a name follows, "all" is an answer
        mov     ebx, 1
        call    at_end
        jne     .no_name
        mov     dword [rp_buf], '>>>'
        mov     dword [rp_len], 3
.no_name:
        mov     rsi, r12
        mov     rdx, r13
        call    thoughts_open
        jz      .ret
.thinks:
        mov     [rp_close], rcx
        mov     [rp_close+8], r8
        mov     dword [rp_state], RP_THINK
.ret:
        RESTORE rbx, r12, r13
        ret
.goes_on:                               ; inside of a message
        mov     dword [rp_state], RP_ANSWER
        mov     rcx, [OF_REPLY(go_close)]
        mov     r8, [OF_REPLY(go_close)+8]
        cmp     dword [OF_REPLY(go_on)], GO_THOUGHTS
        je      .thinks
        jmp     .ret

; Does the text rsi, rdx end where thoughts have just begun?  -> ZF clear: yes, rcx, r8 = the mark that ends them
thoughts_open:
        SAVE    rbx, r12, r13, r14
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        mov     r12, rax
        mov     r13, rdx
        lea     r14, [think_table]
.pair:
        call    next_mark
        jz      .own
        mov     rsi, r12
        mov     rdx, r13
        mov     ebx, 1
        call    at_end
        pushf
        call    next_mark               ; the end of the pair
        popf
        jne     .pair
        or      eax, 1
.ret:
        RESTORE rbx, r12, r13, r14
        ret
.own:                                   ; without a mark of the usual kind, but the template shows it
        cmp     dword [an_direct+4], 0
        je      .ret
        mov     rsi, r12
        mov     rdx, r13
        mov     rcx, [an_direct]
        mov     r8, [an_direct+8]
        mov     ebx, 1
        call    at_end
        mov     rcx, [an_close]
        mov     r8, [an_close+8]
        jne     .no
        or      eax, 1
        jmp     .ret
.no:
        xor     eax, eax
        jmp     .ret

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

buf_tell:                               ; esi = bytes at the beginning of rp_buf, edx = 1: thoughts; the buffer stays
        lea     rdi, [rp_buf]
reply_tell:                             ; rdi = text, esi = bytes, edx = 1: thoughts
        test    esi, esi
        jz      .ret
        SAVE    rbx, r12, r13
        mov     ebx, esi
        mov     r12d, edx
        mov     r13, rdi
        lea     rdx, [rp_answer]
        lea     rax, [rp_thoughts]
        test    r12d, r12d
        cmovnz  rdx, rax
        push    rdx
        mov     rdi, [rp_arena]
        call    desk_take
        pop     rdx
        mov     rdi, r13
        mov     esi, ebx
        call    text_add
        call    desk_leave
        mov     rdi, r13
        mov     esi, ebx
        mov     edx, r12d
        call    [piece_tell]
        RESTORE rbx, r12, r13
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

; Marks of calls in rp_buf -> eax = where the first one begins, -1 = nowhere; [rp_half] = at least so many bytes
; at the end can become one
starts_find:
        SAVE    rbx, r12
        or      r12d, -1
        cmp     qword [call_tools], 0
        je      .done
        xor     ebx, ebx
.next:
        cmp     ebx, [fm_starts_n]
        jae     .done
        mov     ecx, ebx
        shl     ecx, 4
        lea     rax, [fm_starts]
        mov     r8, [rax+rcx+8]
        mov     rcx, [rax+rcx]
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .half
        cmp     eax, r12d
        cmovb   r12d, eax
        jmp     .step
.half:
        call    half_mark
        cmp     eax, [rp_half]
        jbe     .step
        mov     [rp_half], eax
.step:
        inc     ebx
        jmp     .next
.done:
        mov     eax, r12d
        RESTORE rbx, r12
        ret

; Harmony and Muse: every part of a reply has a header, such as <|channel|>analysis<|message|>, to=user<|message|>
; or <|channel|>commentary to=functions.f <|constrain|>json<|message|>.  Is one at the beginning of rp_buf?
; -> eax = 0: no; 1: yes, it is gone now, and [rp_state] is what it says; 2: it is not complete
head_here:
        SAVE    rbx, rbp, r12, r13, r14
        lea     r14, [head_marks]
        xor     ebx, ebx
.look:
        call    next_mark
        jz      .no_mark
        call    reply_feed.begins
        jnc     .look
        cmp     dword [rp_len], 1000
        ja      .none
        VTEXT_IN rcx, r8, "<|message|>"
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .wait
        mov     r12d, eax               ; the header has so many bytes
        mov     esi, eax
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [rp_buf]
        VTEXT_IN rcx, r8, "to="
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .channel
        lea     ebx, [rax+3]            ; for whom it is
        mov     ebp, ebx
.user:
        cmp     ebp, r12d
        jae     .user_end
        cmp     byte [rdx+rbp], ' '
        jbe     .user_end
        cmp     byte [rdx+rbp], '<'
        je      .user_end
        inc     ebp
        jmp     .user
.user_end:
        sub     ebp, ebx
        lea     rdx, [rdx+rbx]
        mov     r13, rdx
        mov     esi, ebp
        shl     rsi, 32
        or      rsi, V_STR
        lea     r14, [head_users]
        call    next_mark
        call    same_text
        je      .thoughts
.user_next:
        call    next_mark
        jz      .call
        call    same_text
        jne     .user_next
        jmp     .answer
.channel:
        VTEXT_IN rcx, r8, "<|channel|>analysis"
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .answer
.thoughts:
        mov     dword [rp_state], RP_THINK
        mov     dword [rp_trim], 1
        mov     rax, [ct_part]
        mov     rdx, [ct_part+8]
        mov     [rp_close], rax
        mov     [rp_close+8], rdx
        jmp     .cut
.call:                                  ; for a tool
        cmp     qword [call_tools], 0
        je      .answer
        cmp     dword [fm_kind], FK_HEAD
        jne     .answer                 ; the call has marks of its own
        cmp     ebp, 255
        ja      .answer
        cmp     ebp, 10
        jbe     .name
        mov     rax, 'function'
        cmp     [r13], rax
        jne     .name
        cmp     word [r13+8], 's.'
        jne     .name
        add     r13, 10
        sub     ebp, 10
.name:
        lea     rdi, [rp_head_buf]
        mov     [rp_head+8], rdi
        mov     [rp_head+4], ebp
        mov     dword [rp_head], V_STR
        mov     rsi, r13
        mov     ecx, ebp
        rep     movsb
        call    calls_begin
        jmp     .cut
.answer:
        mov     dword [rp_state], RP_ANSWER
.cut:
        lea     eax, [r12+11]
        call    reply_cut
        mov     eax, 1
        jmp     .ret
.no_mark:
        test    ebx, ebx
        jnz     .wait
.none:
        xor     eax, eax
        jmp     .ret
.wait:
        mov     eax, 2
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

calls_begin:                            ; from here on everything belongs to calls
        mov     dword [rp_state], RP_CALL
        mov     eax, [rp_call_n]
        mov     [rp_call_old], eax
        mov     dword [rp_call_bare], 0
        mov     dword [rp_call_back], RP_ANSWER
        mov     rax, [rp_call+8]
        mov     [rp_call_from], eax
        ret

; A reply that begins with a call without any mark, such as {"name": "f", "parameters": {}}?
; -> eax = 0: no, 1: probably, 2: more of the text is needed
bare_here:
        SAVE    rbx, r12, r13, r14
        xor     eax, eax
        cmp     qword [call_tools], 0
        je      .ret
        cmp     dword [fm_bare], 0
        je      .ret
        lea     r12, [rp_buf]
        mov     r13d, [rp_len]
        add     r13, r12
        mov     dword [cl_final], 1
        cmp     dword [fm_loose], 0
        jne     .python
        cmp     byte [r12], '{'
        jne     .no
        inc     r12
        call    white
        cmp     r12, r13
        jae     .wait
        cmp     al, '"'
        jne     .no
        lea     rcx, [r12+1]
.key:
        cmp     rcx, r13
        jae     .wait
        cmp     byte [rcx], '"'
        je      .key_end
        inc     rcx
        jmp     .key
.key_end:
        lea     rdx, [r12+1]
        mov     rsi, rcx
        sub     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        lea     r14, [bare_keys]
.key_next:
        call    next_mark
        jz      .no
        call    same_text
        jne     .key_next
        jmp     .yes
.python:                                ; [f(a=1)]
        cmp     byte [r12], '['
        jne     .no
        inc     r12
        call    white
        mov     rbx, r12
.name:
        cmp     r12, r13
        jae     .wait
        mov     al, [r12]
        call    name_char
        jne     .name_end
        inc     r12
        jmp     .name
.name_end:
        cmp     r12, rbx
        je      .no
        cmp     al, '('
        jne     .no
.yes:
        mov     eax, 1
        jmp     .ret
.no:
        xor     eax, eax
        jmp     .ret
.wait:
        mov     eax, 2
.ret:
        RESTORE rbx, r12, r13, r14
        ret
section .rdata
bare_keys:      NAMES   "name", "type", "function", "tool_name", "arguments", "parameters", "id"
section CODE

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
        cmp     eax, RP_CALL
        je      .call

        ; the answer
        call    reply_stops
        mov     dword [rp_half], 0
        cmp     dword [rp_state], RP_PLAIN
        je      .answer_all
        or      r12d, -1                ; where it is interrupted
        cmp     dword [ct_part], V_STR
        jne     .no_part
        mov     rcx, [ct_part]
        mov     r8, [ct_part+8]
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .half_part
        mov     r12d, eax
        jmp     .no_part
.half_part:
        call    half_mark
        mov     [rp_half], eax
.no_part:
        call    starts_find
        cmp     eax, r12d
        jb      .answer_call
        cmp     r12d, -1
        je      .answer_all
        mov     esi, r12d               ; the end of this part
        xor     edx, edx
        call    buf_tell
        mov     eax, [ct_part+4]
        add     eax, r12d
        call    reply_cut
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
        jmp     .again
.answer_call:                           ; now come calls; the white space before them belongs to nothing
        mov     r12d, eax
        mov     esi, eax
        call    .without_white
        xor     edx, edx
        call    buf_tell
        mov     eax, r12d
        call    reply_cut
        call    calls_begin
        jmp     .again
.answer_all:
        mov     ebx, [rp_half]
        cmp     ebx, [stop_hold]
        cmovb   ebx, [stop_hold]
        mov     esi, [rp_len]
        cmp     esi, RP_ROOM / 2        ; that much must not wait any longer
        ja      .answer_tell
        sub     esi, ebx
        jle     .ret
        cmp     qword [call_tools], 0
        je      .answer_tell
        call    .without_white          ; perhaps there are calls after it
.answer_tell:
        push    rsi
        xor     edx, edx
        call    buf_tell
        pop     rax
        call    reply_cut
        jmp     .ret

.call:                                  ; all of it goes to the text of the calls
        mov     rdi, [rp_arena]
        call    desk_take
        lea     rdi, [rp_buf]
        mov     esi, [rp_len]
        lea     rdx, [rp_call]
        call    text_add
        call    desk_leave
        mov     dword [rp_len], 0
        call    grammar_late
        xor     edi, edi
        call    calls_step
        jmp     .again

.think:
        mov     dword [stop_hold], 0
        cmp     dword [rp_trim], 0
        je      .think_find
        call    .skip_white
        jz      .ret
        mov     dword [rp_trim], 0
.think_find:
        mov     dword [rp_half], 0
        mov     rcx, [rp_close]
        mov     r8, [rp_close+8]
        call    .think_mark
        mov     r12, rax
        mov     r13d, [rp_close+4]
        mov     rcx, [an_lead]          ; the mark before an answer: perhaps the other one was left out
        mov     r8, [an_lead+8]
        mov     rax, rcx
        shr     rax, 32
        cmp     eax, 4
        jb      .think_found
        cmp     byte [r8], '<'
        jne     .think_found
        call    .think_mark
        test    rax, rax
        js      .think_found
        test    r12, r12
        js      .think_lead
        cmp     rax, r12
        jae     .think_found
.think_lead:
        mov     r12, rax
        mov     r13d, [an_lead+4]
.think_found:
        test    r12, r12
        js      .think_half
        mov     esi, r12d               ; the thoughts end here
        call    .without_white
        mov     edx, 1
        call    buf_tell
        lea     eax, [r12+r13]
        call    reply_cut
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
        jmp     .again
.think_half:
        ; Some models forget to end their thoughts before a call, others only think about one.
        ; So nothing goes on from here until the thoughts end, or the reply
        call    starts_find
        cmp     eax, -1
        jne     .think_call
        mov     esi, [rp_len]
        sub     esi, [rp_half]
        call    .without_white
        cmp     dword [rp_len], RP_ROOM / 2
        jb      .think_tell
        mov     esi, [rp_len]           ; that much white space must not wait any longer
        jmp     .think_tell
.think_call:
        mov     esi, eax
        cmp     dword [rp_len], RP_ROOM / 2
        jae     .think_long
        call    .without_white
        jmp     .think_tell
.think_long:
        push    rsi
        mov     edx, 1
        call    buf_tell
        pop     rax
        call    reply_cut
        call    calls_begin
        mov     dword [rp_call_back], RP_THINK
        jmp     .again
.think_tell:
        push    rsi
        mov     edx, 1
        call    buf_tell
        pop     rax
        call    reply_cut
        jmp     .ret

.begin:                                 ; a mark, or already the answer?
        mov     dword [rp_half], 0
        call    .skip_white
        jz      .ret
        cmp     dword [rp_plain], 0
        jne     .no_marks
        cmp     dword [ct_heads], 0
        je      .no_head
        call    head_here
        cmp     eax, 1
        je      .again
        ja      .half
.no_head:
        xor     ebx, ebx                ; 1 = it can still become a mark
        lea     r14, [think_table]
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
        bt      [ct_marks], r15d
        inc     r15d
        jnc     .pair
        call    .begins                 ; thoughts end that did not begin: the template has skipped them
        jnc     .pair
        jmp     .over
.pairs_done:
        lea     r14, [skip_marks]
.skip:
        call    next_mark
        jz      .skips_done
        call    .begins
        jnc     .skip
.over:
        mov     rax, rcx                ; over it, and look again
        shr     rax, 32
        call    reply_cut
        jmp     .again
.skips_done:
        test    ebx, ebx
        jz      .no_marks
.half:
        mov     eax, [rp_len]
        mov     [rp_half], eax
        jmp     .ret
.no_marks:
        call    tool_header
        cmp     eax, 1
        je      .again
        ja      .ret
        call    bare_here
        cmp     eax, 1
        je      .bare
        ja      .ret
        mov     dword [rp_state], RP_ANSWER
        jmp     .again
.bare:
        call    calls_begin
        mov     dword [rp_call_bare], 1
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

.think_mark:                            ; rcx, r8 = mark -> rax = where it is, or < 0 and [rp_half]
        call    buf_value
        xor     edi, edi
        call    find_text
        test    rax, rax
        jns     .think_ret
        push    rax
        call    half_mark
        cmp     eax, [rp_half]
        jbe     .think_less
        mov     [rp_half], eax
.think_less:
        pop     rax
.think_ret:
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

; Inkling names the tool before it says what follows: f<|content_invoke_tool_json|>{"name":"f", ...
; -> eax = 1: this was so, the name is gone; 0: no; 2: it is not clear yet
tool_header:
        xor     eax, eax
        cmp     qword [call_tools], 0
        je      .ret
        test    dword [ct_marks], MARKS_BLOCKS
        jz      .ret
        lea     rdx, [rp_buf]
        xor     r8d, r8d
.next:
        cmp     r8d, [rp_len]
        jae     .wait
        mov     al, [rdx+r8]
        call    name_char
        jne     .end
        inc     r8d
        jmp     .next
.end:
        test    r8d, r8d
        jz      .no
        mov     ecx, [rp_len]
        sub     ecx, r8d
        cmp     ecx, 10
        jb      .maybe
        mov     rax, '<|conten'
        cmp     [rdx+r8], rax
        jne     .no
        mov     eax, r8d
        call    reply_cut
        mov     eax, 1
.ret:
        ret
.maybe:
        cmp     byte [rdx+r8], '<'
        jne     .no
.wait:
        mov     eax, 2
        ret
.no:
        xor     eax, eax
        ret
MARKS_BLOCKS    equ 1 << 14

; Takes calls out of rp_call.  edi = 0: the text can go on, 1: it is complete, 2: it was cut off
calls_step:
        SAVE    rbx, r12, r13, r14
        mov     r12d, edi
.next:
        lea     rdi, [call_arena]
        call    desk_take
        lea     rdi, [call_arena]
        call    ar_reset
        mov     eax, [rp_call_from]
        mov     rdi, [rp_call]
        add     rdi, rax
        mov     rsi, [rp_call+8]
        sub     rsi, rax
        mov     edx, r12d
        cmp     dword [rp_head], V_STR
        je      .header
        call    calls_next
        jmp     .read
.header:                                ; the name is known already
        call    args_next
        cmp     eax, 1
        jne     .read
        mov     rcx, [rp_head]
        mov     [cl_name], rcx
        mov     rcx, [rp_head+8]
        mov     [cl_name+8], rcx
        mov     dword [rp_head], V_UNDEF
        jmp     .good
.read:
        cmp     eax, 1
        jb      .wait
        ja      .over
        cmp     dword [rp_call_bare], 0 ; without marks only a name that we know tells that it is a call
        je      .good
        push    rdx
        call    tool_find
        pop     rdx
        jz      .no_call
.good:
        add     [rp_call_from], edx
        mov     rax, [rp_arena]
        mov     [ar_now], rax
        cmp     qword [rp_calls], 0
        jne     .list
        call    list_new
        mov     [rp_calls], rdx
.list:
        mov     rsi, [cl_name]
        mov     rdx, [cl_name+8]
        call    .add
        mov     rsi, [cl_args]
        mov     rdx, [cl_args+8]
        call    .add
        mov     rsi, [cl_id]
        mov     rdx, [cl_id+8]
        cmp     esi, V_STR
        je      .id
        mov     edi, 9                  ; as long as Mistral's have to be
        call    ar_alloc
        mov     rbx, rax
        mov     rdi, rax
        mov     esi, 9
        call    id_new
        mov     rsi, (9 << 32) | V_STR
        mov     rdx, rbx
.id:
        call    .add
        call    desk_leave
        mov     edi, [rp_call_n]
        inc     dword [rp_call_n]
        mov     rax, [call_tell]
        test    rax, rax
        jz      .next
        call    rax
        jmp     .next
.wait:
        call    desk_leave
        RESTORE rbx, r12, r13, r14
        ret
.no_call:
        mov     dword [rp_call_bare], 0
        xor     edx, edx
.over:                                  ; the text goes on without calls
        cmp     eax, 3
        jne     .no_more
        cmp     dword [rp_call_bare], 0
        jne     .no_call
        call    desk_leave              ; half a call: nobody can use that
        mov     rax, [rp_call+8]
        mov     [rp_call_from], eax
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_len], 0
        RESTORE rbx, r12, r13, r14
        ret
.no_more:
        call    desk_leave
        mov     r13, [rp_call]
        mov     r14d, [rp_call+8]
        mov     ecx, [rp_call_n]
        cmp     ecx, [rp_call_old]
        jne     .rest
        xor     edx, edx                ; there was no call at all: then the marks were only text
.rest:
        mov     eax, [rp_call_from]
        add     eax, edx
        add     r13, rax
        sub     r14d, eax               ; what is left
        mov     [rp_call+8], rax        ; (and nothing of it stays here)
        mov     [rp_call_from], eax
        mov     dword [rp_call_bare], 0
        mov     ecx, [rp_call_n]
        cmp     ecx, [rp_call_old]
        jne     .new_part
        mov     eax, [rp_call_back]
        mov     [rp_state], eax
        mov     rdi, r13                ; the first character goes on, so that the same mark is not found again
        mov     esi, 1
        cmp     esi, r14d
        cmova   esi, r14d
        add     r13, rsi
        sub     r14d, esi
        xor     edx, edx
        cmp     eax, RP_THINK
        sete    dl
        call    reply_tell
        jmp     .back
.new_part:
        mov     dword [rp_state], RP_BEGIN
        mov     dword [rp_trim], 1
.back:
        cmp     r14d, RP_ROOM / 2
        jbe     .copy
        mov     rdi, r13                ; too much to look at it again
        mov     esi, r14d
        xor     edx, edx
        call    reply_tell
        xor     r14d, r14d
.copy:
        lea     rdi, [rp_buf]
        mov     rsi, r13
        mov     ecx, r14d
        mov     [rp_len], ecx
        rep     movsb
        RESTORE rbx, r12, r13, r14
        ret
.add:                                   ; rsi, rdx = text: a copy of it goes to the list
        call    text_copy
        mov     rdi, [rp_calls]
        mov     rsi, rax
        jmp     list_add

section .bss
        alignb  8
call_arena      resb AR_size
id_count        resd 1
section .rdata
id_letters:     db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789Aa"
section CODE

id_new:                                 ; rdi = where to, esi = how many letters: an id nobody else has
        SAVE    rdi, rsi
        inc     dword [id_count]
        call    plat_time_us
        mov     rcx, 0x9E3779B97F4A7C15
        imul    rax, rcx
        mov     ecx, [id_count]
        xor     rax, rcx
        RESTORE rdi, rsi
.next:
        mov     rcx, 0x5851F42D4C957F2D
        imul    rax, rcx
        inc     rax
        mov     rdx, rax
        shr     rdx, 58
        lea     rcx, [id_letters]
        mov     dl, [rcx+rdx]
        mov     [rdi], dl
        inc     rdi
        dec     esi
        jnz     .next
        ret

; Texts that end a reply ("stop" in a request)
section .bss
        alignb  8
stop_word       resb VAL_size           ; the one that was found
stop_hold       resd 1                  ; bytes at the end of rp_buf that can be the beginning of one
stop_found      resd 1
stop_cut        resd 1                  ; bytes that have been taken away with it
stop_vars_end:
section CODE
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
        mov     eax, [rp_len]
        sub     eax, r13d
        mov     [stop_cut], eax
        mov     [rp_len], r13d
        mov     dword [stop_hold], 0
.none:
        RESTORE rbx, r12, r13
.ret:
        ret

reply_end:                              ; nothing follows: what has waited goes out.  edi = 1, or 2: the reply was cut off
        SAVE    rbx
        mov     ebx, edi
        cmp     dword [rp_state], RP_THINK
        jne     .calls
        call    starts_find             ; thoughts that did not end before a call
        cmp     eax, -1
        je      .calls
        call    calls_begin
        mov     dword [rp_call_back], RP_THINK
        mov     rdi, [rp_arena]
        call    desk_take
        lea     rdi, [rp_buf]
        mov     esi, [rp_len]
        lea     rdx, [rp_call]
        call    text_add
        call    desk_leave
        mov     dword [rp_len], 0
.calls:
        cmp     dword [rp_state], RP_CALL
        jne     .rest
        mov     edi, ebx
        call    calls_step
        cmp     dword [rp_len], 0       ; an answer after them, or no calls at all
        je      .ret
        xor     esi, esi
        call    reply_feed
.rest:
        mov     esi, [rp_len]
        cmp     ebx, 2
        jne     .whole
        cmp     dword [rp_state], RP_PLAIN
        je      .whole
        sub     esi, [rp_half]          ; cut off in the middle of a mark: half of it is of no use
        jns     .whole
        xor     esi, esi
.whole:
        xor     edx, edx
        mov     eax, [rp_state]
        cmp     eax, RP_THINK
        jne     .answer
        call    reply_feed.without_white
        mov     edx, 1
.answer:
        call    buf_tell
        mov     dword [rp_len], 0
.ret:
        RESTORE rbx
        ret

; ---- in this window --------------------------------------------------

section .bss
        alignb  8
talk_list       resq 1                  ; LS of the messages
shown_kind      resd 1                  ; 1 = thoughts are being shown
section CODE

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
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "reasoning_effort"
        call    steer_choose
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
        SAVE    rax, rdx
        mov     rdi, rbx
        mov     rsi, rax
        call    chat_form
        RESTORE rax, rdx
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
        call    text_form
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
        call    vis_chat_begin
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
        mov     rdx, r12
        mov     esi, r13d
        call    vis_chat_command
        je      .next
        mov     rsi, rbx
        mov     rdx, r12
        call    vis_chat_say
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
        call    vis_chat_forget
        jmp     .next
.new:
        call    talk_new
        call    vis_chat_new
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
