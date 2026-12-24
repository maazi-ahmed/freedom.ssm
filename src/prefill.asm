; ======================================================================
; prefill.asm - a reply that goes on with the last message
; ======================================================================
;
; When a conversation ends with a message of the assistant, the model goes on with it.  So
; the prompt has to end inside of that message.  The template is rendered with the words @r@
; and @c@ for its thoughts and its text: that shows what stands around them.

GO_NONE         equ 0
GO_ANSWER       equ 1                   ; the reply goes on with the text of the message,
GO_THOUGHTS     equ 2                   ;   or with its thoughts

section .bss
        alignb  8
opt_no_prefill  resd 1                  ; --no-prefill-assistant: the last message is a finished reply too
                resd 1
go_vars:                                ; what is found out while a prompt is made, with the desk:
go_want         resd 1                  ; for the next prompt: 1 = go on with the last message, 2 = with its text, 3 = with its thoughts
go_on           resd 1                  ; GO_*: where the prompt that was made last ends
go_echo         resd 1                  ; 1 = the beginning shall be told like the rest of the reply
go_text         resb VAL_size           ; the text of the message
go_thoughts     resb VAL_size           ;   and its thoughts
go_open         resb VAL_size           ; the marks before
go_close        resb VAL_size           ;   and after thoughts
go_shut         resb VAL_size           ; the one that the prompt needs
go_place        resd 2                  ; where @r@ and @c@ stand
go_bytes        resd 1                  ; the prompt without marks of thoughts at its end
go_vars_end:
; and the same for the reply that is being made, because other prompts are made meanwhile
rg_vars         resb go_vars_end - go_vars
rg_must         resd 1                  ; (rq_must)

section CODE

whole_text:                             ; rax, rdx = content of a message -> rax, rdx = one text
        cmp     eax, V_STR
        je      .ret
        cmp     eax, V_LIST
        je      parts_text
        mov     eax, V_STR
.ret:
        ret

; The prompt of a conversation whose last message goes on.  rdi = LS of the variables -> rax, rdx as for prompt_text
prefill_text:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     ebp, [go_want]
        mov     dword [go_want], 0
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "messages"
        mov     r12, rdx
        mov     r13d, [r12+LS.n]
        dec     r13d
        mov     edi, LS_size            ; all messages without the last one
        call    ar_alloc
        mov     r14, rax
        mov     [r14+LS.n], r13d
        mov     [r14+LS.room], r13d
        mov     rax, [r12+LS.at]
        mov     [r14+LS.at], rax
        shl     r13, 4
        add     r13, rax
        mov     rsi, [r13]
        mov     rdx, [r13+8]
        FIELD   "content"
        call    whole_text
        mov     [go_text], rax
        mov     [go_text+8], rdx
        mov     rsi, [r13]
        mov     rdx, [r13+8]
        FIELD   "reasoning_content"
        call    whole_text
        mov     [go_thoughts], rax
        mov     [go_thoughts+8], rdx
        cmp     ebp, 2
        je      .answer
        ja      .thoughts
        cmp     dword [go_thoughts+4], 0
        je      .answer
        cmp     dword [go_text+4], 0
        jne     .answer
.thoughts:
        mov     ebp, GO_THOUGHTS
        jmp     .words
.answer:
        mov     ebp, GO_ANSWER

        ; the same conversation, with the two words in place of what it says last
.words:
        push    qword [fit_hint+8]      ; (this is for one prompt only, and here there are two)
        push    qword [fit_hint]
        call    list_new
        mov     r15, rdx
        xor     r13d, r13d
.copy:
        cmp     r13d, [r14+LS.n]
        jae     .copied
        mov     eax, r13d
        inc     r13d
        shl     rax, 4
        add     rax, [r14+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     rdi, r15
        call    list_add
        jmp     .copy
.copied:
        call    dict_new
        mov     r13, rdx
        VTEXT   "assistant"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "role"
        VTEXT   "@c@"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "content"
        cmp     ebp, GO_THOUGHTS
        je      .both
        cmp     dword [go_thoughts+4], 0
        je      .no_thoughts
.both:
        VTEXT   "@r@"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "reasoning_content"
.no_thoughts:
        mov     rdi, r15
        mov     esi, V_DICT
        mov     rdx, r13
        call    list_add
        mov     rdi, r15
        xor     esi, esi
        call    .render
        mov     r12, rax
        mov     r13, rdx
        pop     qword [fit_hint]
        pop     qword [fit_hint+8]
        mov     rdi, r14                ; and the prompt as if a new reply began; this one must be the last,
        mov     esi, 1                  ; see prompt_tokens
        call    .render
        cmp     eax, V_STR
        jne     .ret
        mov     r14, rax
        mov     r15, rdx

        ; Does the first text show how such a message is written?  Then it begins like the prompt, perhaps without the marks
        ; of thoughts at the end of that
        mov     rsi, r14
        call    marks_end
        mov     ebx, eax                ; 0 = there are none, 1 = thoughts have begun, 2 = and ended
        mov     [go_bytes], ecx
        mov     rax, [go_close]
        mov     rdx, [go_close+8]
        mov     [go_shut], rax
        mov     [go_shut+8], rdx
        cmp     r12d, V_STR
        jne     .by_hand
        mov     rax, r12
        shr     rax, 32
        mov     ecx, [go_bytes]
        cmp     eax, ecx
        jb      .by_hand
        mov     rsi, r13
        mov     rdi, r15
        cmp     ecx, ecx
        repe    cmpsb
        jne     .by_hand
        VTEXT_IN rcx, r8, "@r@"
        call    .last
        mov     [go_place], eax
        VTEXT_IN rcx, r8, "@c@"
        call    .last
        cmp     ebp, GO_THOUGHTS
        je      .shown_thoughts
        test    eax, eax
        js      .by_hand
        mov     [go_place+4], eax
        cmp     dword [go_thoughts+4], 0
        je      .no_thoughts_there
        cmp     dword [go_place], 0
        jge     .shown
        test    ebx, ebx                ; it leaves them out.  They are written if anybody knows how
        jnz     .by_hand
        call    .usual_marks
        jnz     .by_hand
        jmp     .shown
.no_thoughts_there:
        test    ebx, ebx                ; what the prompt has begun must have ended before the answer
        jz      .still_open
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        mov     rcx, [go_shut]
        mov     r8, [go_shut+8]
        mov     edi, [go_bytes]
        call    find_text
        test    rax, rax
        js      .by_hand
.still_open:
        mov     esi, [go_place+4]
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    marks_end
        cmp     eax, 1
        je      .by_hand
.shown:
        SB_BEGIN
        xor     edi, edi
        mov     esi, [go_place]
        test    esi, esi
        js      .to_answer
        call    .slice
        call    .put_thoughts
        mov     edi, [go_place]
        add     edi, 3
.to_answer:
        mov     esi, [go_place+4]
        call    .slice
        call    .put_answer
        SB_END
        jmp     .done
.shown_thoughts:
        mov     esi, [go_place]
        test    esi, esi
        js      .by_hand
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    marks_end
        cmp     eax, 1
        je      .close_known
        mov     rcx, [an_close]
        mov     r8, [an_close+8]
        mov     rax, rcx
        shr     rax, 32
        jz      .by_hand
        mov     [go_close], rcx
        mov     [go_close+8], r8
.close_known:
        SB_BEGIN
        xor     edi, edi
        mov     esi, [go_place]
        call    .slice
        call    .put_thoughts
        SB_END
        jmp     .done

        ; The template does not show it
.by_hand:
        mov     rsi, r14
        mov     rdx, r15
        call    marks_end               ; (the marks are needed again)
        mov     ebx, eax
        mov     r12d, ecx
        xor     r13d, r13d              ; 1 = the marks of thoughts have lines of their own
        cmp     dword [go_thoughts+4], 0
        jne     .thoughts_too
        cmp     ebp, GO_THOUGHTS
        je      .thoughts_too
.only_answer:
        SB_BEGIN
        call    .put_prompt
        cmp     ebx, 1
        ja      .after_thoughts
        je      .close_them
        mov     rsi, r14                ; the marks before an answer, when the prompt does not end with them
        mov     rdx, r15
        mov     rcx, [an_lead]
        mov     r8, [an_lead+8]
        mov     ebx, 1
        call    at_end
        je      .answer_now
        mov     rsi, [an_lead]
        mov     rdx, [an_lead+8]
        call    put_val
        jmp     .answer_now
.close_them:
        call    .own_lines
        call    .put_close
.after_thoughts:
        mov     rsi, [an_next]
        mov     rdx, [an_next+8]
        call    put_val
.answer_now:
        call    .put_answer
        SB_END
        jmp     .done
.thoughts_too:
        cmp     ebx, 1
        je      .opened
        ja      .open
        call    .usual_marks
        jz      .no_marks
        mov     r12, r14
        shr     r12, 32
.open:
        SB_BEGIN
        mov     rsi, r12
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r15
        call    put_val
        mov     rsi, [go_open]
        mov     rdx, [go_open+8]
        call    put_val
        mov     rax, [go_open+8]
        cmp     word [rax], '<|'        ; <|channel>thought
        jne     .now_thoughts
        mov     ecx, [go_open+4]
        cmp     byte [rax+rcx-1], 't'
        jne     .now_thoughts
        PUT     10
        inc     r13d
        jmp     .now_thoughts
.opened:
        SB_BEGIN
        call    .put_prompt
        call    .own_lines
.now_thoughts:
        call    .put_thoughts
        cmp     ebp, GO_THOUGHTS
        je      .hand_done
        call    .put_close
        mov     rsi, [an_next]
        mov     rdx, [an_next+8]
        call    put_val
        call    .put_answer
.hand_done:
        SB_END
        jmp     .done
.no_marks:                              ; this model does not think
        cmp     ebp, GO_ANSWER
        je      .only_answer
        mov     rax, r14                ; a new reply
        mov     rdx, r15
        jmp     .ret
.done:
        mov     [go_on], ebp
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.render:                                ; rdi = LS of messages, esi = 1: with the beginning of a reply
        push    rsi
        mov     ecx, V_LIST
        mov     r8, rdi
        DICT_SET rbx, "messages"
        pop     r8
        mov     ecx, V_BOOL
        DICT_SET rbx, "add_generation_prompt"
        mov     rdi, rbx
        jmp     prompt_text
.last:                                  ; rcx, r8 = a word -> eax = where it stands last in r12, r13, but behind the prompt; -1 = nowhere
        push    -1
        mov     edi, [go_bytes]
.last_next:
        mov     rsi, r12
        mov     rdx, r13
        call    find_text
        test    rax, rax
        js      .last_done
        mov     [rsp], rax
        lea     rdi, [rax+1]
        jmp     .last_next
.last_done:
        pop     rax
        ret
.slice:                                 ; from edi to esi in r13
        sub     esi, edi
        lea     rdx, [r13+rdi]
        shl     rsi, 32
        or      rsi, V_STR
        jmp     put_val
.put_prompt:
        mov     rsi, r14
        mov     rdx, r15
        jmp     put_val
.own_lines:                             ; the prompt has begun thoughts: with a new line behind the mark?
        mov     rax, r14
        shr     rax, 32
        xor     r13d, r13d
        cmp     byte [r15+rax-1], 10
        sete    r13b
        ret
.put_close:                             ; the mark that ends them, in the same way
        test    r13d, r13d
        jz      .close_only
        mov     eax, [go_thoughts+4]
        test    eax, eax
        jz      .close_line
        add     rax, [go_thoughts+8]
        cmp     byte [rax-1], 10
        je      .close_only
.close_line:
        PUT     10
.close_only:
        mov     rsi, [go_close]
        mov     rdx, [go_close+8]
        call    put_val
        test    r13d, r13d
        jz      .close_ret
        mov     rax, [go_close+8]
        cmp     word [rax], '</'
        jne     .close_ret
        PUT     10, 10
.close_ret:
        ret
.usual_marks:                           ; which marks do thoughts of this model have? -> [go_open], [go_close], ZF set: none
        mov     rcx, [an_open]
        mov     r8, [an_open+8]
        mov     rax, rcx
        shr     rax, 32
        jz      .no_usual
        mov     rax, [an_close]
        mov     rdx, [an_close+8]
        jmp     .usual_set
.no_usual:
        SAVE    rbx, r14
        mov     ebx, [ct_opens]
        lea     r14, [think_table]
.usual_pair:
        call    next_mark
        jz      .usual_none
        SAVE    rcx, r8
        call    next_mark
        mov     rax, rcx
        mov     rdx, r8
        RESTORE rcx, r8
        shr     ebx, 1
        jnc     .usual_pair
        RESTORE rbx, r14
.usual_set:
        mov     [go_open], rcx
        mov     [go_open+8], r8
        mov     [go_close], rax
        mov     [go_close+8], rdx
        or      eax, 1
        ret
.usual_none:
        RESTORE rbx, r14
        ret
.put_thoughts:
        mov     rsi, [go_thoughts]
        mov     rdx, [go_thoughts+8]
        jmp     .put_guarded
.put_answer:
        mov     rsi, [go_text]
        mov     rdx, [go_text+8]
.put_guarded:
        call    guard_text
        mov     rsi, rax
        jmp     put_val

; Which mark of thoughts does the text rsi, rdx end with?  -> eax = 1: the one before them, 2: the one after them,
; 0: none; ecx = the bytes without it (2: without both, when there is nothing between them); [go_open], [go_close] = the pair
marks_end:
        SAVE    rbx, r12, r13, r14, r15
        mov     r15, rsi
        shr     r15, 32
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        mov     r12, rax
        mov     r13, rdx
        mov     ebx, 1
        lea     r14, [think_table]
.pair:
        call    next_mark
        jz      .own
        mov     [go_open], rcx
        mov     [go_open+8], r8
        call    next_mark
        mov     [go_close], rcx
        mov     [go_close+8], r8
        call    .look
        jmp     .pair
.own:                                   ; what only this template has
        cmp     dword [an_close+4], 0
        je      .none
        mov     rax, [an_close]
        mov     rdx, [an_close+8]
        mov     [go_close], rax
        mov     [go_close+8], rdx
        mov     rax, [an_direct]
        mov     rdx, [an_direct+8]
        mov     [go_open], rax
        mov     [go_open+8], rdx
        call    .look
        mov     rax, [an_open]
        mov     rdx, [an_open+8]
        mov     [go_open], rax
        mov     [go_open+8], rdx
        call    .look
.none:
        xor     eax, eax
        mov     ecx, r15d
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret
.look:                                  ; does not return when it is this pair
        mov     rcx, [go_close]
        mov     r8, [go_close+8]
        call    .ends
        je      .closed
        mov     rcx, [go_open]
        mov     r8, [go_open+8]
        call    .ends
        je      .opened
        ret
.opened:
        pop     rax                     ; (where .look came from)
        mov     rcx, r12
        shr     rcx, 32
        sub     ecx, [go_open+4]
        mov     eax, 1
        jmp     .ret
.closed:
        pop     rax
        mov     eax, [go_close+4]
        shl     rax, 32
        sub     r12, rax
        mov     r15, r12                ; the text without this mark
        shr     r15, 32
        mov     rsi, r12
        mov     rdx, r13
        mov     edi, 2
        xor     ecx, ecx
        call    strip
        mov     r12, rax
        mov     rcx, [go_open]
        mov     r8, [go_open+8]
        call    .ends
        jne     .only_close
        mov     r15, r12
        shr     r15, 32
        sub     r15d, [go_open+4]
.only_close:
        mov     ecx, r15d
        mov     eax, 2
        jmp     .ret
.ends:                                  ; rcx, r8 = a mark -> ZF set: the text ends with it; an empty one is none
        mov     rax, rcx
        shr     rax, 32
        jz      .ends_not
        mov     rsi, r12
        mov     rdx, r13
        jmp     at_end
.ends_not:
        or      eax, 1
        ret

; The prompt of the next reply is ready.  Does the text that is there already fit the form that the answer shall have?
prefill_check:
        call    reply_keeps
        call    .counts
        jz      .ret
        cmp     dword [gr_ready], 0
        je      .ret
        cmp     dword [gr_lazy], 0
        jne     .ret
        call    grammar_begin
        call    .text
        test    eax, eax
        jz      .no
.ret:
        ret
.no:
        DIE     "the last message does not fit the form that the reply shall have"
.counts:                                ; ZF set: the grammar has nothing to do with it (calls come after a text, not in it)
        cmp     dword [OF_REPLY(go_on)], GO_ANSWER
        jne     .counts_not
        cmp     dword [rg_must], 0
        jne     .counts_not
        or      eax, 1
        ret
.counts_not:
        cmp     eax, eax
        ret
.text:
        mov     rdi, [OF_REPLY(go_text)+8]
        mov     esi, [OF_REPLY(go_text)+4]
        jmp     grammar_text

reply_keeps:                            ; what the reply needs to know of its prompt, see OF_REPLY
        lea     rsi, [go_vars]
        lea     rdi, [rg_vars]
        mov     ecx, go_vars_end - go_vars
        rep     movsb
        mov     eax, [rq_must]
        mov     [rg_must], eax
        ret

; The reply begins, and a part of it is there already: that goes to the grammar, and with "echo" to the reader
prefill_reply:
        cmp     dword [OF_REPLY(go_on)], GO_NONE
        je      .ret
        call    prefill_check.counts
        jz      .echo
        cmp     dword [gr_on], GR_ON
        jne     .echo
        call    prefill_check.text
.echo:
        cmp     dword [OF_REPLY(go_echo)], 0
        je      .ret
        mov     rdi, [OF_REPLY(go_thoughts)+8]
        mov     esi, [OF_REPLY(go_thoughts)+4]
        mov     edx, 1
        test    esi, esi
        jz      .answer
        call    reply_tell
.answer:
        cmp     dword [OF_REPLY(go_on)], GO_ANSWER
        jne     .ret
        mov     rdi, [OF_REPLY(go_text)+8]
        mov     esi, [OF_REPLY(go_text)+4]
        xor     edx, edx
        test    esi, esi
        jnz     reply_tell
.ret:
        ret
