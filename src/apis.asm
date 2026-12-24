; ======================================================================
; apis.asm - two more ways to ask for a reply
; ======================================================================
;
;   POST /v1/messages      the interface of Anthropic, which many tools for programmers speak
;   POST /v1/responses     the newer one of OpenAI
;
; A request of either kind is turned into one for /v1/chat/completions, and from there on
; everything goes as usual.  Only the answer has another form: it is a list of blocks
; (thoughts, texts, calls of tools), and in a stream every block has events for its
; beginning, its pieces and its end.

EV_NONE         equ 0                   ; the block that is being written: none,
EV_THOUGHTS     equ 1                   ;   thoughts,
EV_TEXT         equ 2                   ;   or an answer

section .bss
        alignb  8
in_role         resb VAL_size           ; the message that is being taken apart
in_reason       resb VAL_size
in_parts        resq 1                  ; LS of its texts,
in_calls        resq 1                  ;   and of its calls
ev_text         resb VAL_size           ; the text of the block that is written
ev_items        resq 1                  ; LS of the blocks that are complete, as JSON
ev_from         resq 1                  ; where the text of the open block begins in rp_answer or rp_thoughts
ev_open         resd 1                  ; EV_*
ev_index        resd 1                  ; the number of the open block, or of the next one
ev_number       resd 1                  ; the number of the next event
ev_id           resb 24                 ; of the open block

section CODE

; ---- reading requests --------------------------------------------------

; BLOCK register      the value at that place -> rsi, rdx
%macro BLOCK 1
        mov     rsi, [%1]
        mov     rdx, [%1+8]
%endmacro

; DICT_VALUE ls, "name"     sets a member to the value in rax, rdx
%macro DICT_VALUE 2+
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET %1, %2
%endmacro

say:                                    ; rsi, rdx = role, rcx, r8 = content: a new message in the list r14 -> rdx = its LS
        SAVE    rcx, r8, rsi, rdx
        call    dict_new
        RESTORE rcx, r8
        push    rdx
        DICT_SET [rsp], "role"
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        DICT_SET [rsp], "content"
        mov     rdi, r14
        mov     esi, V_DICT
        mov     rdx, [rsp]
        call    list_add
        pop     rdx
        add     rsp, 16
        ret

add_part:                               ; rax, rdx = text, rdi = LS: {"type": "text", "text": ...} for it
        SAVE    rdi, rax, rdx
        call    dict_new
        push    rdx
        VTEXT   "text"
        DICT_VALUE [rsp], "type"
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        DICT_SET [rsp], "text"
        mov     esi, V_DICT
        pop     rdx
        add     rsp, 16
        pop     rdi
        jmp     list_add

; {"id": ..., "type": "function", "function": {"name": ..., "arguments": ...}} for the list rdi
; rax, rdx = id, rsi, r9 = name, rcx, r8 = arguments (a text)
add_call:
        SAVE    rdi, rax, rdx, rsi, r9, rcx, r8
        call    dict_new
        push    rdx
        mov     rcx, [rsp+32]
        mov     r8, [rsp+24]
        DICT_SET [rsp], "name"
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        DICT_SET [rsp], "arguments"
        call    dict_new
        push    rdx
        VTEXT   "function"
        DICT_VALUE [rsp], "type"
        mov     ecx, V_DICT
        mov     r8, [rsp+8]
        DICT_SET [rsp], "function"
        mov     rcx, [rsp+56]
        mov     r8, [rsp+48]
        DICT_SET [rsp], "id"
        mov     esi, V_DICT
        pop     rdx
        add     rsp, 7 * 8
        pop     rdi
        jmp     list_add

value_text:                             ; rsi, rdx = value -> rax, rdx = it as JSON
        SB_BEGIN
        call    json_compact
        call    json_put
        SB_END
        ret

extra_fields:                           ; r12 = LS of the request, r13 = LS of the new one: what stands in "extra_params"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "extra_params"
        cmp     eax, V_DICT
        jne     .ret
        mov     rdi, r13
        mov     rsi, rdx
        jmp     dict_merge
.ret:
        ret

; rsi, rdx = {"type": "json_schema", "schema": ...}, in r13 = LS of the new request it becomes "response_format"
format_in:
        SAVE    rsi, rdx
        call    dict_new
        push    rdx
        VTEXT   "json_schema"
        DICT_VALUE [rsp], "type"
        mov     rcx, [rsp+16]
        mov     r8, [rsp+8]
        DICT_SET [rsp], "json_schema"
        mov     ecx, V_DICT
        pop     r8
        DICT_SET r13, "response_format"
        add     rsp, 16
        ret

; ---- requests of the Messages API --------------------------------------

section .rdata
kept_fields:    NAMES   "model", "temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"
section CODE

messages_in:                            ; rdi = LS of a request -> rdi = LS of the same for /v1/chat/completions
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        call    dict_new
        mov     r13, rdx
        call    list_new
        mov     r14, rdx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "system"
        cmp     eax, V_STR
        je      .system
        cmp     eax, V_LIST
        jne     .messages
.system:
        mov     rbx, rax
        mov     rbp, rdx
        SB_BEGIN
        cmp     ebx, V_STR
        jne     .system_list
        mov     rsi, rbx
        mov     rdx, rbp
        call    put_system
        jmp     .system_end
.system_list:
        mov     ebx, [rbp+LS.n]
        mov     rbp, [rbp+LS.at]
.system_part:
        dec     ebx
        js      .system_end
        BLOCK   rbp
        add     rbp, 16
        TEXT_FIELD "text"
        mov     rsi, rax
        call    put_system
        jmp     .system_part
.system_end:
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "system"
        call    say
.messages:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "messages"
        cmp     eax, V_LIST
        jne     .no_messages
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
.message:
        dec     ebp
        js      .messages_end
        BLOCK   rbx
        add     rbx, 16
        call    message_in
        jmp     .message
.messages_end:
        mov     ecx, V_LIST
        mov     r8, r14
        DICT_SET r13, "messages"

        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tools"
        cmp     eax, V_LIST
        jne     .no_tools
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
        call    list_new
        mov     r15, rdx
.tool:
        dec     ebp
        js      .tools_end
        call    .one_tool
        add     rbx, 16
        jmp     .tool
.tools_end:
        mov     ecx, V_LIST
        mov     r8, r15
        DICT_SET r13, "tools"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tool_choice"
        cmp     eax, V_DICT
        jne     .no_tools
        mov     r15, rdx
        call    .choice
.no_tools:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "stop_sequences"
        cmp     eax, V_LIST
        jne     .no_stops
        DICT_VALUE r13, "stop"
.no_stops:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "max_tokens"
        cmp     eax, V_INT
        je      .max
        mov     eax, V_INT
        mov     edx, 4096
.max:
        DICT_VALUE r13, "max_tokens"
        lea     r14, [kept_fields]
.kept:
        call    next_mark
        jz      .kept_end
        SAVE    rcx, r8
        mov     rdi, r12
        mov     rsi, rcx
        mov     rdx, r8
        call    dict_get
        RESTORE rcx, r8
        cmp     eax, V_NONE
        jbe     .kept
        mov     rdi, r13
        mov     rsi, rcx
        xchg    rdx, r8
        mov     rcx, rax
        call    dict_set
        jmp     .kept
.kept_end:

        mov     esi, V_DICT             ; {"type": "enabled", "budget_tokens": 1024}
        mov     rdx, r12
        FIELD   "thinking"
        mov     rbx, rdx
        mov     rsi, rax
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "disabled"
        je      .no_thoughts
        IS      "enabled"
        jne     .effort
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "budget_tokens"
        cmp     eax, V_INT
        je      .budget
        mov     eax, V_INT
        mov     edx, 10000
.budget:
        DICT_VALUE r13, "thinking_budget_tokens"
        jmp     .effort
.no_thoughts:
        mov     ecx, V_BOOL
        xor     r8d, r8d
        DICT_SET r13, "enable_thinking"
.effort:                                ; {"effort": "low", "format": {"type": "json_schema", "schema": ...}}
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "output_config"
        mov     rbx, rdx
        mov     ebp, eax
        mov     rsi, rax
        FIELD   "effort"
        cmp     eax, V_STR
        jne     .format
        DICT_VALUE r13, "reasoning_effort"
.format:
        mov     esi, ebp
        mov     rdx, rbx
        FIELD   "format"
        cmp     eax, V_DICT
        je      .format_known
        mov     esi, V_DICT             ; (its older name)
        mov     rdx, r12
        FIELD   "output_format"
        cmp     eax, V_DICT
        jne     .format_end
.format_known:
        mov     rsi, rax
        call    format_in
.format_end:
        call    extra_fields
        mov     rdi, r13
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.no_messages:
        DIE     "'messages' is required: a list of objects with role and content"

.one_tool:                              ; rbx = place of {"name", "description", "input_schema"}, r15 = LS of the tools
        call    dict_new
        push    rdx
        BLOCK   rbx
        TEXT_FIELD "name"
        DICT_VALUE [rsp], "name"
        BLOCK   rbx
        TEXT_FIELD "description"
        DICT_VALUE [rsp], "description"
        BLOCK   rbx
        FIELD   "input_schema"
        cmp     eax, V_DICT
        je      .schema
        call    dict_new
.schema:
        DICT_VALUE [rsp], "parameters"
        BLOCK   rbx
        FIELD   "defer_loading"
        cmp     eax, V_BOOL
        jne     .no_defer
        DICT_VALUE [rsp], "defer_loading"
.no_defer:
        call    dict_new
        push    rdx
        VTEXT   "function"
        DICT_VALUE [rsp], "type"
        mov     ecx, V_DICT
        mov     r8, [rsp+8]
        DICT_SET [rsp], "function"
        mov     esi, V_DICT
        pop     rdx
        pop     rcx
        mov     rdi, r15
        jmp     list_add

.choice:                                ; r15 = LS of {"type": "auto"}, "any", "none", or "tool" with "name"
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "disable_parallel_tool_use"
        cmp     eax, V_BOOL
        jne     .choice_type
        test    edx, edx
        jz      .choice_type
        mov     ecx, V_BOOL
        xor     r8d, r8d
        DICT_SET r13, "parallel_tool_calls"
.choice_type:
        mov     esi, V_DICT
        mov     rdx, r15
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "tool"
        je      .choice_tool
        IS      "any"
        jne     .choice_word
        VTEXT_IN rsi, rdx, "required"
.choice_word:                           ; auto and none are the same words there
        mov     rcx, rsi
        mov     r8, rdx
        DICT_SET r13, "tool_choice"
        ret
.choice_tool:
        mov     ecx, V_DICT             ; {"type": "function", "name": ...} is understood as well
        mov     r8, r15
        DICT_SET r13, "tool_choice"
        VTEXT   "function"
        DICT_VALUE r15, "type"
        ret

; Text of the system.  Some programs begin it with a line for their own server that is different in
; every request ("cch=a1b2c;"): then nothing after it could be kept from one request to the next
put_system:                             ; rsi, rdx = text
        SAVE    rbx
        mov     rbx, [sb_n]
        call    put_val
        mov     rdx, [sb_ptr]
        add     rdx, rbx
        mov     rsi, [sb_n]
        sub     rsi, rbx
        mov     rbx, rsi                ; its bytes
        shl     rsi, 32
        or      rsi, V_STR
        cmp     rbx, 40
        jb      .ret
        mov     rax, "x-anthro"
        cmp     [rdx], rax
        jne     .ret
        VTEXT_IN rcx, r8, "x-anthropic-billing-header:"
        xor     edi, edi
        call    find_text
        test    rax, rax
        jnz     .ret
        VTEXT_IN rcx, r8, "cch="
        mov     edi, 27
        call    find_text
        test    rax, rax
        js      .ret
        lea     rcx, [rax+10]
        cmp     rcx, rbx
        ja      .ret
        add     rdx, rax
        cmp     byte [rdx+9], ';'
        jne     .ret
        mov     dword [rdx+4], 'ffff'
        mov     byte [rdx+8], 'f'
.ret:
        RESTORE rbx
        ret

; A message with a list of blocks becomes one or several.  rsi, rdx = message, r14 = LS of the new messages
message_in:
        SAVE    rbx, rbp, r12, r13
        mov     r12, rsi
        mov     r13, rdx
        FIELD   "role"
        mov     [in_role], rax
        mov     [in_role+8], rdx
        mov     rsi, r12
        mov     rdx, r13
        FIELD   "content"
        cmp     eax, V_LIST
        je      .blocks
        cmp     eax, V_UNDEF
        jne     .as_it_is
        mov     rsi, [in_role]          ; a reply without anything in it
        mov     rdx, [in_role+8]
        IS      "assistant"
        je      .ret
.as_it_is:
        mov     rdi, r14
        mov     rsi, r12
        mov     rdx, r13
        call    list_add
        jmp     .ret
.blocks:
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
        call    .begin
.block:
        dec     ebp
        js      .end
        mov     r12, rbx
        add     rbx, 16
        BLOCK   r12
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "thinking"
        je      .thinking
        IS      "tool_use"
        je      .use
        IS      "tool_result"
        je      .result
        IS      "image"
        je      .picture
        mov     rdi, r12
        call    block_says
        test    ecx, ecx
        jz      .block
        mov     rdi, [in_parts]
        call    add_part
        jmp     .block
.picture:                               ; it stays as it is: see vis_request
        mov     rdi, [in_parts]
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    list_add
        jmp     .block
.thinking:
        SB_BEGIN
        mov     rsi, [in_reason]
        mov     rdx, [in_reason+8]
        call    put_val
        BLOCK   r12
        TEXT_FIELD "thinking"
        mov     rsi, rax
        call    put_val
        SB_END
        mov     [in_reason], rax
        mov     [in_reason+8], rdx
        jmp     .block
.use:
        BLOCK   r12
        FIELD   "input"
        mov     rsi, rax
        cmp     eax, V_NONE
        ja      .input
        call    dict_new
        mov     esi, eax
.input:
        call    value_text
        SAVE    rax, rdx
        BLOCK   r12
        TEXT_FIELD "name"
        SAVE    rax, rdx
        BLOCK   r12
        TEXT_FIELD "id"
        RESTORE rsi, r9
        RESTORE rcx, r8
        mov     rdi, [in_calls]
        call    add_call
        jmp     .block
.result:                                ; it stands where it comes: right after the call, before what the user says then
        call    .flush
        call    .begin
        BLOCK   r12
        FIELD   "content"
        mov     rcx, rax
        mov     r8, rdx
        cmp     eax, V_STR
        je      .result_text
        cmp     eax, V_LIST
        jne     .result_none
        call    result_parts
        mov     rcx, rax
        mov     r8, rdx
        jmp     .result_text
.result_none:
        mov     ecx, V_STR
.result_text:
        VTEXT_IN rsi, rdx, "tool"
        call    say
        push    rdx
        BLOCK   r12
        TEXT_FIELD "tool_use_id"
        DICT_VALUE [rsp], "tool_call_id"
        pop     rdx
        jmp     .block
.end:
        call    .flush
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.begin:
        call    list_new
        mov     [in_parts], rdx
        call    list_new
        mov     [in_calls], rdx
        mov     dword [in_reason], V_STR
        mov     dword [in_reason+4], 0
        ret
.flush:                                 ; what has come so far is a message
        mov     r8, [in_parts]
        mov     eax, [r8+LS.n]
        mov     rcx, [in_calls]
        or      eax, [rcx+LS.n]
        or      eax, [in_reason+4]
        jz      .flushed
        mov     ecx, V_LIST
        mov     rsi, [in_role]
        mov     rdx, [in_role+8]
        call    say
        push    rdx
        mov     r8, [in_calls]
        cmp     dword [r8+LS.n], 0
        je      .no_calls
        mov     ecx, V_LIST
        DICT_SET [rsp], "tool_calls"
.no_calls:
        mov     rcx, [in_reason]
        mov     r8, [in_reason+8]
        mov     rax, rcx
        shr     rax, 32
        jz      .no_reason
        DICT_SET [rsp], "reasoning_content"
.no_reason:
        pop     rdx
.flushed:
        ret

; rdi = place of a block -> ecx = 1: rax, rdx = its text; 0: it says nothing to a model
block_says:
%macro LINE 1                           ; a member of the block and the end of a line
        BLOCK   r12
        TEXT_FIELD %1
        call    .line
%endmacro
        SAVE    rbx, rbp, r12
        mov     r12, rdi
        BLOCK   r12
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "text"
        je      .text
        IS      "document"
        je      .document
        IS      "search_result"
        je      .found
        IS      "image"
        je      parts_text.no_text
        xor     ecx, ecx
        jmp     .ret
.text:
        BLOCK   r12
        TEXT_FIELD "text"
        jmp     .good
.found:
        SB_BEGIN
        LINE    "title"
        LINE    "source"
        BLOCK   r12
        FIELD   "content"
        call    .content
        jmp     .end
.document:                              ; "source" is {"type": "text", "data": ...} or {"type": "content", "content": ...}
        SB_BEGIN
        LINE    "title"
        LINE    "context"
        BLOCK   r12
        FIELD   "source"
        mov     rbx, rax
        mov     rbp, rdx
        mov     rsi, rax
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "text"
        je      .data
        IS      "content"
        jne     parts_text.no_text
        mov     rsi, rbx
        mov     rdx, rbp
        FIELD   "content"
        call    .content
        jmp     .end
.data:
        mov     rsi, rbx
        mov     rdx, rbp
        TEXT_FIELD "data"
        call    .content
.end:
        SB_END
.good:
        mov     ecx, 1
.ret:
        RESTORE rbx, rbp, r12
        ret
.line:                                  ; rax, rdx = text
        mov     rsi, rax
        shr     rax, 32
        jz      .no_line
        call    put_val
        mov     dil, 10
        jmp     put_char
.no_line:
        ret
.content:                               ; rax, rdx = a text, or a list of blocks with texts: all of them without anything between them
        cmp     eax, V_LIST
        je      .list
        mov     rsi, rax
        cmp     eax, V_STR
        je      put_val
        ret
.list:
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
.part:
        dec     ebp
        js      .no_line
        BLOCK   rbx
        add     rbx, 16
        TEXT_FIELD "text"
        mov     rsi, rax
        call    put_val
        jmp     .part

; What a tool has answered.  rdx = LS of blocks -> rax, rdx = one text, or a list when it names other tools
result_parts:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
        call    list_new
        mov     r12, rdx
        xor     r13d, r13d              ; 1 = there is a "tool_reference"
.block:
        dec     ebp
        js      .end
        BLOCK   rbx
        add     rbx, 16
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "image"
        je      .picture
        IS      "tool_reference"
        jne     .text
        inc     r13d
        call    dict_new
        push    rdx
        VTEXT   "tool_reference"
        DICT_VALUE [rsp], "type"
        BLOCK   rbx-16
        TEXT_FIELD "tool_name"
        DICT_VALUE [rsp], "name"
        mov     rdi, r12
        mov     esi, V_DICT
        pop     rdx
        call    list_add
        jmp     .block
.picture:                               ; it stays as it is: see vis_request
        mov     rdi, r12
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        call    list_add
        jmp     .block
.text:
        lea     rdi, [rbx-16]
        call    block_says
        test    ecx, ecx
        jz      .block
        mov     rdi, r12
        call    add_part
        jmp     .block
.end:
        mov     eax, V_LIST
        mov     rdx, r12
        test    r13d, r13d
        jnz     .ret
        SB_BEGIN
        mov     eax, V_LIST
        call    block_says.content
        SB_END
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

; ---- requests of the Responses API -------------------------------------

section .rdata
other_fields:   NAMES   "input", "instructions", "tools", "tool_choice", "max_output_tokens", "reasoning", "text", \
                        "extra_params", "include", "top_logprobs"
section CODE

responses_in:                           ; rdi = LS of a request -> rdi = LS of the same for /v1/chat/completions
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     esi, V_DICT
        mov     rdx, r12
        TEXT_FIELD "previous_response_id"
        shr     rax, 32
        jnz     .previous
        call    dict_new
        mov     r13, rdx
        mov     rdi, rdx
        mov     rsi, r12
        call    dict_merge
        lea     r14, [other_fields]
.drop:
        call    next_mark
        jz      .dropped
        mov     rdi, r13
        mov     rsi, rcx
        mov     rdx, r8
        call    dict_drop
        jmp     .drop
.dropped:
        call    list_new
        mov     r14, rdx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "instructions"
        cmp     eax, V_STR
        jne     .input
        mov     rcx, rax
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "system"
        call    say
.input:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "input"
        cmp     eax, V_LIST
        je      .items
        cmp     eax, V_STR
        jne     .no_input
        mov     rcx, rax
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "user"
        call    say
        jmp     .input_end
.items:
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
.item:
        dec     ebp
        js      .input_end
        mov     rdi, rbx
        add     rbx, 16
        call    item_in
        jmp     .item
.input_end:
        mov     ecx, V_LIST
        mov     r8, r14
        DICT_SET r13, "messages"

        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tools"
        cmp     eax, V_NONE
        jbe     .no_tools
        cmp     eax, V_LIST
        jne     .tools_wrong
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
        call    list_new
        mov     r15, rdx
.tool:
        dec     ebp
        js      .tools_end
        BLOCK   rbx
        add     rbx, 16
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "function"              ; the others are for servers that carry them out themselves
        jne     .tool
        call    dict_new
        push    rdx
        VTEXT   "function"
        DICT_VALUE [rsp], "type"
        mov     rcx, [rbx-16]
        mov     r8, [rbx-8]
        DICT_SET [rsp], "function"
        mov     rdi, r15
        mov     esi, V_DICT
        pop     rdx
        call    list_add
        jmp     .tool
.tools_end:
        cmp     dword [r15+LS.n], 0
        je      .no_tools
        mov     ecx, V_LIST
        mov     r8, r15
        DICT_SET r13, "tools"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tool_choice"
        cmp     eax, V_NONE
        jbe     .no_tools
        mov     ebp, eax
        mov     rbx, rdx
        DICT_VALUE r13, "tool_choice"
        mov     esi, ebp
        mov     rdx, rbx
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "allowed_tools"         ; {"type": "allowed_tools", "mode": ..., "tools": ...}: the older interface has
        jne     .no_tools               ; an object of that name for the rest
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "allowed_tools"
        cmp     eax, V_DICT
        je      .no_tools
        call    dict_new
        push    rdx
        mov     rdi, rdx
        mov     rsi, rbx
        call    dict_merge
        mov     ecx, V_DICT
        pop     r8
        DICT_SET rbx, "allowed_tools"
.no_tools:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "max_output_tokens"
        cmp     eax, V_INT
        jne     .no_max
        DICT_VALUE r13, "max_tokens"
.no_max:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "reasoning"
        mov     rsi, rax
        FIELD   "effort"
        cmp     eax, V_STR
        jne     .no_effort
        DICT_VALUE r13, "reasoning_effort"
.no_effort:
        call    .probs
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "text"
        cmp     eax, V_NONE
        jbe     .no_format
        cmp     eax, V_DICT
        jne     .text_wrong
        mov     rsi, rax
        FIELD   "format"
        cmp     eax, V_NONE
        jbe     .no_format
        cmp     eax, V_DICT
        jne     .format_wrong
        mov     rbx, rdx
        mov     rsi, rax
        FIELD   "type"
        cmp     eax, V_NONE
        jbe     .no_format
        mov     rsi, rax
        IS      "json_schema"
        je      .schema
        IS      "json_object"
        je      .format
        IS      "text"
        jne     .type_wrong
.format:
        mov     ecx, V_DICT
        mov     r8, rbx
        DICT_SET r13, "response_format"
        jmp     .no_format
.schema:
        mov     esi, V_DICT
        mov     rdx, rbx
        call    format_in
.no_format:
        call    extra_fields
        mov     rdi, r13
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.probs:                                 ; "include": ["message.output_text.logprobs"], perhaps with "top_logprobs"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "include"
        cmp     eax, V_LIST
        jne     .probs_ret
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
.included:
        dec     ebp
        js      .probs_ret
        BLOCK   rbx
        add     rbx, 16
        IS      "message.output_text.logprobs"
        jne     .included
        mov     ecx, V_BOOL
        mov     r8d, 1
        DICT_SET r13, "logprobs"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "top_logprobs"
        cmp     eax, V_INT
        je      .top
        mov     eax, V_INT
        xor     edx, edx
.top:
        DICT_VALUE r13, "top_logprobs"
.probs_ret:
        ret
.previous:
        DIE     "previous_response_id is not supported: a request needs the whole conversation"
.no_input:
        DIE     "'input' is required: a text, or a list of items"
.tools_wrong:
        DIE     "'tools' must be an array of objects"
.text_wrong:
        DIE     "'text' must be an object"
.format_wrong:
        DIE     "'text.format' must be an object"
.type_wrong:
        DIE     "'text.format.type' must be one of 'text', 'json_object', or 'json_schema'"

; One item of the input.  rdi = its place, r14 = LS of the messages
item_in:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        BLOCK   r12
        cmp     esi, V_DICT
        jne     .unknown
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "message"
        je      .message
        IS      ""
        je      .message
        IS      "function_call"
        je      .call
        IS      "function_call_output"
        je      .output
        IS      "reasoning"
        jne     .unknown

        BLOCK   r12                     ; thoughts: they belong to the reply after them
        FIELD   "content"
        call    texts_of
        jnz     .thoughts
        BLOCK   r12
        FIELD   "summary"
        call    texts_of
        jz      .ret                    ; nobody but the server that wrote them can read them
.thoughts:
        mov     rbx, rax
        mov     r13, rdx
        call    .reply
        mov     rcx, rbx
        mov     r8, r13
        DICT_SET rdx, "reasoning_content"
.ret:
        RESTORE rbx, r12, r13
        ret

.message:
        BLOCK   r12
        FIELD   "content"
        call    content_parts
        mov     r13, rdx
        BLOCK   r12
        TEXT_FIELD "role"
        mov     rsi, rax
        IS      "assistant"
        je      .answer
        IS      "user"
        je      .say
        IS      "system"
        je      .say
        IS      "developer"
        jne     .unknown
.say:
        mov     ecx, V_LIST
        mov     r8, r13
        call    say
        jmp     .ret
.answer:                                ; perhaps the thoughts before it have come already
        call    .reply
        mov     esi, V_DICT
        FIELD   "content"
        mov     rbx, rdx
        mov     r12, [r13+LS.at]
        mov     r13d, [r13+LS.n]
.answer_part:
        dec     r13d
        js      .ret
        BLOCK   r12
        add     r12, 16
        mov     rdi, rbx
        call    list_add
        jmp     .answer_part

.call:
        call    .reply
        mov     rbx, rdx
        mov     esi, V_DICT
        FIELD   "tool_calls"
        cmp     eax, V_LIST
        je      .calls
        call    list_new
        push    rdx
        DICT_VALUE rbx, "tool_calls"
        pop     rdx
.calls:
        push    rdx
        BLOCK   r12
        TEXT_FIELD "name"
        SAVE    rax, rdx
        BLOCK   r12
        TEXT_FIELD "arguments"
        SAVE    rax, rdx
        BLOCK   r12
        TEXT_FIELD "call_id"
        RESTORE rcx, r8
        RESTORE rsi, r9
        pop     rdi
        call    add_call
        jmp     .ret

.output:
        BLOCK   r12
        FIELD   "output"
        call    content_parts
        mov     ecx, V_LIST
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "tool"
        call    say
        push    rdx
        BLOCK   r12
        TEXT_FIELD "call_id"
        DICT_VALUE [rsp], "tool_call_id"
        pop     rdx
        jmp     .ret

.reply:                                 ; -> rdx = LS of the last message, a new one when that is none of the assistant
        mov     ecx, [r14+LS.n]
        test    ecx, ecx
        jz      .new
        shl     rcx, 4
        add     rcx, [r14+LS.at]
        BLOCK   rcx-16
        push    rdx
        TEXT_FIELD "role"
        mov     rsi, rax
        IS      "assistant"
        pop     rdx
        je      .is_reply
.new:
        call    list_new
        mov     ecx, V_LIST
        mov     r8, rdx
        VTEXT_IN rsi, rdx, "assistant"
        jmp     say
.is_reply:
        ret
.unknown:
        DIE     "cannot use an item of the input: it must be a message, a reasoning, a function_call or a function_call_output"

texts_of:                               ; rax, rdx = list of objects with "text" -> rax, rdx = their texts, ZF set: there is none
        cmp     eax, V_LIST
        jne     .none
        SAVE    rbx, r12
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        SB_BEGIN
.next:
        dec     r12d
        js      .end
        BLOCK   rbx
        add     rbx, 16
        TEXT_FIELD "text"
        mov     rsi, rax
        call    put_val
        jmp     .next
.end:
        SB_END
        RESTORE rbx, r12
        mov     rcx, rax
        shr     rcx, 32
        ret
.none:
        cmp     eax, eax
        ret

content_parts:                          ; rax, rdx = text, or list of parts -> rdx = LS of texts
        SAVE    rbx, r12, r13
        mov     r12, rax
        mov     rbx, rdx
        call    list_new
        mov     r13, rdx
        cmp     r12d, V_STR
        je      .one
        cmp     r12d, V_LIST
        jne     item_in.unknown
        mov     r12d, [rbx+LS.n]
        mov     rbx, [rbx+LS.at]
.next:
        dec     r12d
        js      .ret
        BLOCK   rbx
        add     rbx, 16
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "refusal"
        je      .refusal
        IS      "input_image"
        je      .picture
        IS      "input_file"
        je      .file
        IS      "input_text"
        je      .text
        IS      "output_text"
        je      .text
        IS      "text"
        jne     .wrong
.text:
        BLOCK   rbx-16
        FIELD   "text"
        cmp     eax, V_STR
        jne     .no_text
.add:
        mov     rdi, r13
        call    add_part
        jmp     .next
.picture:                               ; it stays as it is: see vis_request
        mov     rdi, r13
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        call    list_add
        jmp     .next
.refusal:
        BLOCK   rbx-16
        TEXT_FIELD "refusal"
        jmp     .add
.one:
        mov     rax, r12
        mov     rdx, rbx
        mov     rdi, r13
        call    add_part
.ret:
        mov     rdx, r13
        RESTORE rbx, r12, r13
        ret
.no_text:
        DIE     "a part of the type 'input_text' or 'output_text' needs a 'text'"
.file:
        DIE     "'input_file' is not supported: this program reads only text"
.wrong:
        DIE     "'type' must be one of 'input_text', 'output_text', 'refusal', 'input_image' or 'input_file'"

; ---- the handlers ------------------------------------------------------

h_messages:                             ; POST /v1/messages
        mov     esi, RK_MESSAGES
        lea     rax, [messages_prepare]
        jmp     reply_request
h_responses:                            ; POST /v1/responses
        mov     esi, RK_RESPONSES
        lea     rax, [responses_prepare]
        jmp     reply_request

messages_prepare:
        call    messages_in
        jmp     blocks_prepare
responses_prepare:
        call    responses_in
blocks_prepare:
        mov     qword [ev_items], 0
        mov     dword [ev_open], EV_NONE
        mov     dword [ev_index], 0
        mov     dword [ev_number], 0
        jmp     chat_prepare

h_messages_count:                       ; POST /v1/messages/count_tokens
        call    need_model
        call    messages_in
        jmp     h_count.request
h_responses_count:                      ; POST /v1/responses/input_tokens
        call    need_model
        call    responses_in
        jmp     h_count.request

; ---- streams -----------------------------------------------------------

; EVENT "name"      begins an event: its name stands in a line before its data, and in them
%macro EVENT 1
        PUT     "event: ", %1, 10, 'data: {"type":"', %1, '"'
%endmacro
%macro EVENT_END 0
        PUT     "}", 10, 10
%endmacro
; ITEM_EVENT "name"      the same for /v1/responses, where every event has a number
%macro ITEM_EVENT 1
        EVENT   %1
        call    put_number
%endmacro

; Several events are made with the desk, and sent without it
%macro EVENTS_BEGIN 0
        call    piece_begin
        SB_BEGIN
%endmacro
%macro EVENTS_END 0
        SB_END
        call    desk_leave
        call    events_send
%endmacro

put_number:
        PUT     ',"sequence_number":'
        mov     edi, [ev_number]
        inc     dword [ev_number]
        jmp     put_int
put_index:
        PUT     ',"index":'
        mov     edi, [ev_index]
        jmp     put_int
put_rq_id:
        lea     rdi, [rq_id]
        mov     esi, 24
        jmp     put
put_rq_model:
        mov     rsi, [rq_model]
        mov     rdx, [rq_model+8]
        jmp     put_text
put_live_timings:                       ; after a piece of a reply, when the request wants them
        cmp     dword [rq_timings], 0
        je      .ret
        call    plat_time_us
        sub     rax, [reply_since]
        mov     [time_reply], rax
        jmp     put_timings
.ret:
        ret
call_at:                                ; edi = number of a call -> rax = its name, arguments and id (three VAL)
        mov     eax, edi
        imul    eax, 3 * VAL_size
        mov     rcx, [rp_calls]
        add     rax, [rcx+LS.at]
        ret

blocks_first:                           ; before the first piece
        cmp     dword [rq_begun], 0
        jne     .ret
        inc     dword [rq_begun]
        EVENTS_BEGIN
        cmp     dword [rq_kind], RK_RESPONSES
        je      .responses
        EVENT   "message_start"
        PUT     ',"message":'
        call    put_message_head
        PUT     ',"content":[],"stop_reason":null,"stop_sequence":null'
        xor     edi, edi
        call    put_message_usage
        PUT     '}'
        jmp     .end
.responses:
        ITEM_EVENT "response.created"
        call    .now
        EVENT_END
        ITEM_EVENT "response.in_progress"
        call    .now
.end:
        EVENT_END
        EVENTS_END
.ret:
        ret
.now:
        PUT     ',"response":'
        xor     edi, edi
        jmp     put_response

blocks_progress:                        ; for /v1/responses with "return_progress"
        EVENTS_BEGIN
        ITEM_EVENT "response.in_progress"
        call    blocks_first.now
        call    put_progress
        EVENT_END
        EVENTS_END
        ret

blocks_piece:                           ; r12 = text, r13 = its value, r14d = 1: thoughts
        call    blocks_first
        EVENTS_BEGIN
        mov     edi, EV_TEXT
        sub     edi, r14d
        cmp     dword [rq_kind], RK_RESPONSES
        je      .responses
        call    block_open
        EVENT   "content_block_delta"
        call    put_index
        test    r14d, r14d
        jz      .text
        PUT     ',"delta":{"type":"thinking_delta","thinking":'
        jmp     .delta
.text:
        PUT     ',"delta":{"type":"text_delta","text":'
.delta:
        mov     rsi, r13
        mov     rdx, r12
        call    put_text
        PUT     "}"
        jmp     .end
.responses:
        mov     rsi, r13
        shr     rsi, 32
        call    item_open
        test    r14d, r14d
        jz      .answer
        ITEM_EVENT "response.reasoning_text.delta"
        jmp     .item_delta
.answer:
        ITEM_EVENT "response.output_text.delta"
.item_delta:
        call    put_item_place
        PUT     ',"delta":'
        mov     rsi, r13
        mov     rdx, r12
        call    put_text
        test    r14d, r14d
        jnz     .end
        mov     rdi, r13                ; thoughts and marks are not in this text
        shr     rdi, 32
        call    probs_skip
        PUT     ',"logprobs":'
        call    put_probs_list
.end:
        call    put_live_timings
        EVENT_END
        EVENTS_END
        ret

blocks_call:                            ; r12d = number of a call that is complete
        call    blocks_first
        EVENTS_BEGIN
        cmp     dword [rq_kind], RK_RESPONSES
        je      .responses
        call    block_close
        EVENT   "content_block_start"
        call    put_index
        PUT     ',"content_block":{"type":"tool_use","id":'
        mov     edi, r12d
        call    call_at
        push    rax
        mov     rsi, [rax+VAL_size*2]
        mov     rdx, [rax+VAL_size*2+8]
        call    put_text
        PUT     ',"name":'
        mov     rax, [rsp]
        BLOCK   rax
        call    put_text
        PUT     ',"input":{}}'
        EVENT_END
        EVENT   "content_block_delta"
        call    put_index
        PUT     ',"delta":{"type":"input_json_delta","partial_json":'
        pop     rax
        BLOCK   rax+VAL_size
        call    put_text
        PUT     "}"
        call    put_live_timings
        EVENT_END
        EVENT   "content_block_stop"
        call    put_index
        EVENT_END
        inc     dword [ev_index]
        jmp     .end
.responses:
        xor     edi, edi
        call    item_close
        ITEM_EVENT "response.output_item.added"
        call    put_item_index
        PUT     ',"item":'
        mov     edi, r12d
        xor     esi, esi
        call    put_call_item
        EVENT_END
        ITEM_EVENT "response.function_call_arguments.delta"
        call    .place
        PUT     ',"delta":'
        call    .arguments
        call    put_live_timings
        EVENT_END
        ITEM_EVENT "response.function_call_arguments.done"
        call    .place
        PUT     ',"arguments":'
        call    .arguments
        EVENT_END
        ITEM_EVENT "response.output_item.done"
        call    put_item_index
        PUT     ',"item":'
        mov     edi, r12d
        call    note_call
        mov     rsi, rax
        call    put_val
        EVENT_END
        inc     dword [ev_index]
.end:
        EVENTS_END
        ret
.place:
        call    put_item_index
        PUT     ',"item_id":'
        mov     edi, r12d
        jmp     put_call_id
.arguments:
        mov     edi, r12d
        call    call_at
        BLOCK   rax+VAL_size
        jmp     put_text

; ---- blocks of /v1/messages --------------------------------------------

block_open:                             ; edi = EV_*: a block of this kind begins, unless one is open
        cmp     [ev_open], edi
        je      .ret
        push    rdi
        call    block_close
        pop     rdi
        mov     [ev_open], edi
        EVENT   "content_block_start"
        call    put_index
        cmp     dword [ev_open], EV_THOUGHTS
        jne     .text
        PUT     ',"content_block":{"type":"thinking","thinking":"","signature":""}'
        jmp     .end
.text:
        PUT     ',"content_block":{"type":"text","text":""}'
.end:
        EVENT_END
.ret:
        ret

block_close:
        cmp     dword [ev_open], EV_NONE
        je      .ret
        cmp     dword [ev_open], EV_THOUGHTS
        jne     .stop
        EVENT   "content_block_delta"   ; (nobody has signed these thoughts)
        call    put_index
        PUT     ',"delta":{"type":"signature_delta","signature":""}'
        EVENT_END
.stop:
        EVENT   "content_block_stop"
        call    put_index
        EVENT_END
        inc     dword [ev_index]
        mov     dword [ev_open], EV_NONE
.ret:
        ret

put_message_head:                       ; {"id":...,"type":"message","role":"assistant","model":...
        PUT     '{"id":"msg_'
        call    put_rq_id
        PUT     '","type":"message","role":"assistant","model":'
        jmp     put_rq_model

put_message_usage:                      ; edi = tokens of the reply so far
        push    rdi
        PUT     ',"usage":{"cache_creation_input_tokens":0,"cache_read_input_tokens":'
        mov     edi, [turn_kept]
        call    put_int
        PUT     ',"input_tokens":'
        mov     edi, [turn_count]
        sub     edi, [turn_kept]
        call    put_int
        PUT     ',"output_tokens":'
        pop     rdi
        call    put_int
        PUT     "}"
        ret

put_message_reason:                     ; why the reply is over
        PUT     '"stop_reason":"'
        cmp     dword [rq_end], GEN_END
        jne     .limit
        cmp     dword [stop_found], 0
        jne     .word
        cmp     dword [rp_call_n], 0
        jne     .calls
        PUT     'end_turn'
        jmp     .no_word
.calls:
        PUT     'tool_use'
        jmp     .no_word
.limit:
        cmp     dword [rq_end], GEN_FULL
        je      .full
        PUT     'max_tokens'
        jmp     .no_word
.full:
        PUT     'model_context_window_exceeded'
.no_word:
        PUT     '","stop_sequence":null'
        ret
.word:
        PUT     'stop_sequence","stop_sequence":'
        mov     rsi, [stop_word]
        mov     rdx, [stop_word+8]
        jmp     put_text

; ---- items of /v1/responses --------------------------------------------

item_open:                              ; edi = EV_*, rsi = bytes of its first piece: an item of this kind begins, unless one is open
        cmp     [ev_open], edi
        je      .ret
        SAVE    rdi, rsi
        xor     edi, edi
        call    item_close
        RESTORE rdi, rsi
        mov     [ev_open], edi
        lea     rax, [rp_answer]
        lea     rcx, [rp_thoughts]
        cmp     edi, EV_THOUGHTS
        cmove   rax, rcx
        mov     rax, [rax+8]            ; the piece is in it already
        sub     rax, rsi
        mov     [ev_from], rax
        lea     rdi, [ev_id]
        mov     esi, 24
        call    id_new
        ITEM_EVENT "response.output_item.added"
        call    put_item_index
        PUT     ',"item":'
        mov     edi, [ev_open]
        mov     esi, ITEM_BEGUN
        call    put_item
        EVENT_END
        cmp     dword [ev_open], EV_TEXT
        jne     .ret
        ITEM_EVENT "response.content_part.added"
        call    put_item_place
        PUT     ',"part":{"type":"output_text","annotations":[],"logprobs":[],"text":""}'
        EVENT_END
.ret:
        ret

item_close:                             ; edi = 1: the reply was cut off in it
        cmp     dword [ev_open], EV_NONE
        je      .ret
        SAVE    r12, r13, r14
        mov     r14d, edi
        lea     rax, [rp_answer]        ; its text
        lea     rcx, [rp_thoughts]
        cmp     dword [ev_open], EV_THOUGHTS
        cmove   rax, rcx
        mov     r13, [rax]
        mov     r12, [rax+8]
        add     r13, [ev_from]
        sub     r12, [ev_from]
        shl     r12, 32
        or      r12, V_STR
        cmp     dword [ev_open], EV_THOUGHTS
        jne     .text
        ITEM_EVENT "response.reasoning_text.done"
        call    .whole
        jmp     .item
.text:
        ITEM_EVENT "response.output_text.done"
        call    .whole
        ITEM_EVENT "response.content_part.done"
        call    put_item_place
        PUT     ',"part":'
        mov     rsi, r12
        mov     rdx, r13
        call    put_text_part
        EVENT_END
.item:
        ITEM_EVENT "response.output_item.done"
        call    put_item_index
        PUT     ',"item":'
        mov     edi, [ev_open]
        mov     esi, r14d
        mov     rcx, r12
        mov     r8, r13
        call    note_item
        mov     rsi, rax
        call    put_val
        EVENT_END
        inc     dword [ev_index]
        mov     dword [ev_open], EV_NONE
        RESTORE r12, r13, r14
.ret:
        ret
.whole:
        call    put_item_place
        PUT     ',"text":'
        mov     rsi, r12
        mov     rdx, r13
        call    put_text
        EVENT_END
        ret

put_item_index:
        PUT     ',"output_index":'
        mov     edi, [ev_index]
        jmp     put_int
put_item_place:                         ; where a piece of the open item belongs
        call    put_item_index
        PUT     ',"content_index":0,"item_id":"'
        mov     edi, [ev_open]
        call    put_item_id
        PUT     '"'
        ret
put_item_id:                            ; edi = EV_*
        cmp     edi, EV_THOUGHTS
        je      .thoughts
        PUT     'msg_'
        jmp     .id
.thoughts:
        PUT     'rs_'
.id:
        lea     rdi, [ev_id]
        mov     esi, 24
        jmp     put
put_call_id:                            ; edi = number of a call: the id of its item
        call    call_at
        push    rax
        SB_BEGIN
        PUT     'fc_'
        mov     rax, [rsp+24]
        BLOCK   rax+VAL_size*2
        call    put_val
        SB_END
        pop     rcx
        mov     rsi, rax
        jmp     put_text
put_text_part:                          ; rsi, rdx = text
        SAVE    rsi, rdx
        PUT     '{"type":"output_text","annotations":[],"logprobs":[],"text":'
        RESTORE rsi, rdx
        call    put_text
        PUT     '}'
        ret
put_probs_list:                         ; the probabilities of the tokens that are new, or nothing
        call    probs_new
        jnz     put_probs
        PUT     '[]'
        ret

ITEM_DONE       equ 0
ITEM_CUT        equ 1                   ; the reply ended in it
ITEM_BEGUN      equ 2
put_item_state:                         ; esi = ITEM_*
        cmp     esi, ITEM_CUT
        je      .cut
        ja      .begun
        PUT     ',"status":"completed"'
        ret
.cut:
        PUT     ',"status":"incomplete"'
        ret
.begun:
        PUT     ',"status":"in_progress"'
        ret

put_item:                               ; edi = EV_*, esi = ITEM_*, with the text in ev_text
        SAVE    r12, r13
        mov     r12d, edi
        mov     r13d, esi
        PUT     '{"id":"'
        mov     edi, r12d
        call    put_item_id
        PUT     '"'
        mov     esi, r13d
        call    put_item_state
        cmp     r12d, EV_THOUGHTS
        jne     .text
        PUT     ',"type":"reasoning","summary":[],"encrypted_content":"","content":['
        cmp     r13d, ITEM_BEGUN
        je      .end
        PUT     '{"type":"reasoning_text","text":'
        mov     rsi, [ev_text]
        mov     rdx, [ev_text+8]
        call    put_text
        PUT     '}'
        jmp     .end
.text:
        PUT     ',"type":"message","role":"assistant","content":['
        cmp     r13d, ITEM_BEGUN
        je      .end
        mov     rsi, [ev_text]
        mov     rdx, [ev_text+8]
        call    put_text_part
.end:
        PUT     ']}'
        RESTORE r12, r13
        ret

put_call_item:                          ; edi = number of a call, esi = 1: with its arguments
        SAVE    r12, r13
        mov     r12d, edi
        mov     r13d, esi
        PUT     '{"id":'
        mov     edi, r12d
        call    put_call_id
        mov     esi, ITEM_BEGUN
        test    r13d, r13d
        jz      .state
        xor     esi, esi
.state:
        call    put_item_state
        PUT     ',"type":"function_call","call_id":'
        mov     edi, r12d
        call    call_at
        BLOCK   rax+VAL_size*2
        call    put_text
        PUT     ',"name":'
        mov     edi, r12d
        call    call_at
        BLOCK   rax
        call    put_text
        PUT     ',"arguments":'
        test    r13d, r13d
        jz      .none
        mov     edi, r12d
        call    call_at
        BLOCK   rax+VAL_size
        call    put_text
        jmp     .end
.none:
        PUT     '""'
.end:
        PUT     '}'
        RESTORE r12, r13
        ret

; The same as JSON that is kept until the end of the reply -> rax, rdx = text
note_item:                              ; edi = EV_*, esi = ITEM_*, rcx, r8 = text
        mov     [ev_text], rcx
        mov     [ev_text+8], r8
        push    qword [ar_now]
        lea     rax, [rbx+CN.arena]
        mov     [ar_now], rax
        SB_BEGIN
        call    put_item
        jmp     note_end
note_call:                              ; edi = number of a call
        push    qword [ar_now]
        lea     rax, [rbx+CN.arena]
        mov     [ar_now], rax
        SB_BEGIN
        mov     esi, 1
        call    put_call_item
note_end:
        SB_END
        SAVE    rax, rdx
        mov     rdi, [ev_items]
        test    rdi, rdi
        jnz     .add
        call    list_new
        mov     [ev_items], rdx
        mov     rdi, rdx
.add:
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        call    list_add
        RESTORE rax, rdx
        pop     qword [ar_now]
        ret

put_response:                           ; edi = 0: the object as long as the reply is not over; 1: with everything in it
        SAVE    rbx, rbp, r12
        mov     ebp, edi
        PUT     '{"id":"resp_'
        call    put_rq_id
        PUT     '","object":"response","created_at":'
        mov     rdi, [rq_time]
        call    put_int
        PUT     ',"model":'
        call    put_rq_model
        PUT     ',"error":null'
        test    ebp, ebp
        jnz     .over
        PUT     ',"status":"in_progress","completed_at":null,"incomplete_details":null,"output":[],"usage":null}'
        jmp     .ret
.over:
        cmp     dword [rq_end], GEN_END
        jne     .cut
        PUT     ',"status":"completed","incomplete_details":null,"completed_at":'
        call    plat_unix_time
        mov     rdi, rax
        call    put_int
        jmp     .output
.cut:
        PUT     ',"status":"incomplete","completed_at":null,"incomplete_details":{"reason":"'
        cmp     dword [rq_end], GEN_LIMIT
        jne     .full
        PUT     'max_output_tokens"}'
        jmp     .output
.full:
        PUT     'context_limit"}'
.output:
        PUT     ',"output":['
        mov     rbx, [ev_items]
        test    rbx, rbx
        jz      .items_end
        mov     r12d, [rbx+LS.n]
        mov     rbx, [rbx+LS.at]
.item:
        BLOCK   rbx
        add     rbx, 16
        call    put_val
        dec     r12d
        jz      .items_end
        PUT     ','
        jmp     .item
.items_end:
        PUT     '],"usage":{"input_tokens":'
        mov     edi, [turn_count]
        call    put_int
        PUT     ',"input_tokens_details":{"cached_tokens":'
        mov     edi, [turn_kept]
        call    put_int
        PUT     '},"output_tokens":'
        mov     edi, [count_reply]
        call    put_int
        PUT     ',"output_tokens_details":{"reasoning_tokens":'
        mov     edi, [count_thoughts]
        call    put_int
        PUT     '},"total_tokens":'
        mov     edi, [turn_count]
        add     edi, [count_reply]
        call    put_int
        PUT     '}}'
.ret:
        RESTORE rbx, rbp, r12
        ret

; ---- the end -----------------------------------------------------------

blocks_finish:                          ; the end of a stream, or the whole answer
        cmp     dword [rq_stream], 0
        je      .whole
        call    blocks_first
        EVENTS_BEGIN
        cmp     dword [rq_kind], RK_RESPONSES
        je      .responses
        call    block_close
        EVENT   "message_delta"
        PUT     ',"delta":{'
        call    put_message_reason
        PUT     '}'
        mov     edi, [count_reply]
        call    put_message_usage
        call    put_timings
        EVENT_END
        EVENT   "message_stop"
        jmp     .end
.responses:
        call    .cut
        call    item_close
        cmp     dword [rq_end], GEN_END
        jne     .incomplete
        ITEM_EVENT "response.completed"
        jmp     .response
.incomplete:
        ITEM_EVENT "response.incomplete"
.response:
        PUT     ',"response":'
        mov     edi, 1
        call    put_response
        call    put_timings
.end:
        EVENT_END
        EVENTS_END
        ret
.cut:                                   ; -> edi = 1: the last block is not complete
        xor     edi, edi
        cmp     dword [rq_end], GEN_END
        setne   dil
        ret

.whole:
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        SB_BEGIN
        cmp     dword [rq_kind], RK_RESPONSES
        je      .whole_response
        call    put_message_head
        PUT     ',"content":['
        call    put_blocks
        PUT     '],'
        call    put_message_reason
        mov     edi, [count_reply]
        call    put_message_usage
        call    put_timings
        PUT     '}'
        jmp     .send
.whole_response:
        call    note_all
        mov     edi, 1
        call    put_response
        dec     qword [sb_n]            ; (the times come before the last bracket)
        call    put_timings
        PUT     '}'
.send:
        SB_END
        call    desk_leave
        mov     rsi, rax
        mov     edi, 200
        jmp     answer_json

put_blocks:                             ; all blocks of a reply for /v1/messages
        SAVE    r12, r13
        xor     r13d, r13d              ; 1 = one is there
        cmp     qword [rp_thoughts+8], 0
        je      .text
        PUT     '{"type":"thinking","signature":"","thinking":'
        lea     rdx, [rp_thoughts]
        call    put_grown
        PUT     '}'
        inc     r13d
.text:
        cmp     qword [rp_answer+8], 0
        je      .calls
        call    .comma
        PUT     '{"type":"text","text":'
        lea     rdx, [rp_answer]
        call    put_grown
        PUT     '}'
.calls:
        xor     r12d, r12d
.call:
        cmp     r12d, [rp_call_n]
        jae     .ret
        call    .comma
        PUT     '{"type":"tool_use","id":'
        mov     edi, r12d
        call    call_at
        push    rax
        BLOCK   rax+VAL_size*2
        call    put_text
        PUT     ',"name":'
        mov     rax, [rsp]
        BLOCK   rax
        call    put_text
        PUT     ',"input":'
        pop     rax
        mov     rdi, [rax+VAL_size+8]
        mov     esi, [rax+VAL_size+4]
        call    json_read
        cmp     eax, V_DICT
        je      .input
        call    dict_new
.input:
        mov     rsi, rax
        call    json_compact
        call    json_put
        PUT     '}'
        inc     r12d
        jmp     .call
.comma:
        test    r13d, r13d
        jz      .comma_ret
        PUT     ','
.comma_ret:
        mov     r13d, 1
        ret
.ret:
        RESTORE r12, r13
        ret

note_all:                               ; all items of a reply for /v1/responses
        SAVE    r12
        call    blocks_finish.cut
        mov     r12d, edi
        cmp     dword [rp_call_n], 0    ; then what was cut off is a call that nobody gets to see
        je      .thoughts
        xor     r12d, r12d
.thoughts:
        mov     edi, EV_THOUGHTS
        lea     rdx, [rp_thoughts]
        xor     esi, esi
        cmp     qword [rp_answer+8], 0
        cmove   esi, r12d
        call    .one
        mov     edi, EV_TEXT
        lea     rdx, [rp_answer]
        mov     esi, r12d
        call    .one
        xor     r12d, r12d
.call:
        cmp     r12d, [rp_call_n]
        jae     .ret
        mov     edi, r12d
        call    note_call
        inc     r12d
        jmp     .call
.ret:
        RESTORE r12
        ret
.one:                                   ; edi = EV_*, esi = ITEM_*, rdx = the text that has grown
        cmp     qword [rdx+8], 0
        je      .one_ret
        SAVE    rdi, rsi, rdx
        lea     rdi, [ev_id]
        mov     esi, 24
        call    id_new
        RESTORE rdi, rsi, rdx
        call    text_value
        mov     rcx, rax
        mov     r8, rdx
        jmp     note_item
.one_ret:
        ret
