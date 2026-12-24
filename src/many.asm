; ======================================================================
; many.asm - requests for several replies: "n", "best_of", lists of prompts;
;            and "echo"
; ======================================================================
;
; Some threads share the work.  Each of them takes the next reply that nobody has begun, and makes it like that of
; a request of its own, with a CN of its own: they are calculated together when there are seats (seats.asm).  What
; they want to send goes into a list, and only the thread of the connection sends: so pieces do not get mixed up.
; Whole answers are kept until all are there, and become one.
;
; Several replies to the same prompt: the first one reads it, but for the last token, and puts its cache aside;
; the others begin with that.

MANY_MAX        equ 1024                ; replies to a request
MANY_WORKERS    equ 4                   ; threads, when it is not known yet how many replies there can be at a time

struc MJ                                ; one of the replies
  .text         resq 1                  ; the whole answer, memory of its own
  .bytes        resd 1
  .status       resd 1                  ; 0 = there is none
  .score        resq 1                  ; mean of the logarithms of the probabilities of its tokens
endstruc

struc MP                                ; one of the prompts
  .open         resd 1                  ; 1 = it has been read, the other replies to it can begin
  .left         resd 1                  ; replies that are not over
  .image        resq 1                  ; the cache with it (keep.asm), 0 = there is none
endstruc

struc MN
  .lock         resd 1                  ; 0 = free, 1 = taken, 2 = taken, and somebody may wait
  .bell         resd 1                  ; another number: there is something for the thread of the connection
  .next         resd 1                  ; the first reply that nobody has begun
  .left         resd 1                  ; threads at work
  .over         resd 1                  ; replies that are complete
  .stop         resd 1                  ; 1 = nobody wants them any more
  .open         resd 1                  ; 1 = the head of a stream can go out
  .n            resd 1                  ; replies to each prompt that are made,
  .give         resd 1                  ;   and those of them that are answered
  .total        resd 1
  .kind         resd 1                  ; RK_*
  .tokens_in    resd 1                  ; the sums for "usage"
  .tokens_kept  resd 1
  .tokens_out   resd 1
  .conn         resq 1                  ; CN of the connection
  .make         resq 1                  ; what makes tokens of the request
  .time         resq 1
  .id           resb 32
  .queue        resq 1                  ; what is to be sent
  .queue_n      resq 1
  .queue_room   resq 1
  .jobs         resb MANY_MAX * MJ_size
  .prompts      resb MANY_MAX * MP_size
endstruc

section .bss
        alignb  8
; of the reply that has the engine (seat_parts):
rq_echo         resb VAL_size           ; the prompt, when it belongs to the answer; V_UNDEF: it does not
rq_index        resd 1                  ; which of the replies to this request it is,
rq_child        resd 1                  ;   and which of those to its prompt
rq_chars        resd 1                  ; characters in front of the tokens that have been sent: for "text_offset"
rq_rows         resd 1                  ; dwords in pb_rows that belong to the prompt
pb_hide         resd 1                  ; 1 = the probabilities are only for best_of
rq_many_end:

section CODE

; ---- which prompts, and how many replies ---------------------------------------

; "prompt" of a request: rax, rdx -> ecx = how many prompts these are.  A list with a number in it is one prompt
prompts_in:
        mov     ecx, 1
        cmp     eax, V_LIST
        jne     .ret
        mov     r8d, [rdx+LS.n]
        test    r8d, r8d
        jz      .ret
        mov     r9, [rdx+LS.at]
        mov     r10d, r8d
.next:
        cmp     dword [r9], V_INT
        je      .ret
        add     r9, 16
        dec     r10d
        jnz     .next
        mov     ecx, r8d
.ret:
        ret

prompt_of:                              ; rax, rdx = "prompt" -> the one that this reply is for
        call    prompts_in
        cmp     eax, V_LIST
        jne     .ret
        cmp     dword [rdx+LS.n], 0
        je      .ret
        mov     r9, [rdx+LS.at]
        cmp     ecx, 1
        jne     .several
        cmp     dword [rdx+LS.n], 1
        jne     .ret
        cmp     dword [r9], V_INT
        je      .ret
.several:
        mov     r10, [rq_conn]
        mov     r10, [r10+CN.many]
        xor     eax, eax
        test    r10, r10
        jz      .this
        mov     eax, [rq_index]
        xor     edx, edx
        div     dword [r10+MN.n]
.this:
        shl     eax, 4
        mov     rdx, [r9+rax+8]
        mov     rax, [r9+rax]
        cmp     eax, V_DICT
        jne     .ret
        mov     rsi, rax                ; {"prompt_string": text}
        push    rdx
        push    rdx
        FIELD   "multimodal_data"
        pop     rdx
        cmp     eax, V_LIST
        jne     .text
        cmp     dword [rdx+LS.n], 0
        je      .text
        mov     rcx, [rq_conn]
        mov     dword [rcx+CN.status], 501
        DIE     "this program knows texts only, no pictures and no sound"
.text:
        pop     rdx
        mov     esi, V_DICT
        FIELD   "prompt_string"
.ret:
        ret

; rdi = LS of the request, rsi = what makes tokens of it -> eax = replies to each prompt, edx = those that are wanted,
; ecx = prompts; or an error
many_count:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, rdi
        mov     r13, rsi
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "n"
        cmp     eax, V_NONE
        ja      .n
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "n_cmpl"
.n:
        call    .number
        mov     ebp, eax
        mov     r14d, eax
        lea     rax, [chat_prepare]
        cmp     r13, rax
        je      .one_prompt
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "best_of"
        cmp     eax, V_NONE
        jbe     .no_best
        call    .number
        mov     r14d, eax
        cmp     r14d, ebp
        jae     .best
        DIE     "best_of must not be less than n"
.best:
        je      .no_best
        FLAG    r12, "stream", 0
        test    eax, eax
        jz      .no_best
        DIE     "with best_of more than n there can be no stream: which replies are the best is known only at the end"
.no_best:
        lea     rax, [text_prepare]
        cmp     r13, rax
        jne     .one_prompt
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "prompt"
        call    prompts_in
        jmp     .prompts
.one_prompt:
        mov     ecx, 1
.prompts:
        mov     eax, ecx
        mul     r14
        cmp     rax, MANY_MAX
        ja      .too_many
        mov     eax, r14d
        mov     edx, ebp
        RESTORE rbx, rbp, r12, r13, r14
        ret
.number:                                ; rax, rdx = value -> eax, 1 when there is none
        cmp     eax, V_NONE
        ja      .there
        mov     eax, 1
        ret
.there:
        cmp     eax, V_INT
        jne     .bad
        test    rdx, rdx
        jle     .bad
        cmp     rdx, MANY_MAX
        ja      .too_many
        mov     eax, edx
        ret
.bad:
        DIE     "n and best_of must be whole numbers from 1 on"
.too_many:
        DIE     "at most 1024 replies to a request are possible"

; ---- the thread of the connection ------------------------------------------------

; rax = what makes tokens of the request, esi = RK_*
many_request:
        SAVE    rbp, r12, r13, r14, r15
        mov     r12, rax
        mov     r13d, esi
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rax, [many_count]
        mov     rdi, [rbx+CN.json]
        mov     rsi, r12
        call    try
        test    ecx, ecx
        jnz     .counted
        call    answer_failed
        jmp     .ret
.counted:
        call    desk_leave              ; (keeps rax, rdx)
        mov     r14d, eax
        mov     r15d, edx
        cmp     eax, 1
        jne     .several
        lea     rax, [text_prepare]
        cmp     r12, rax
        jne     .single
        mov     esi, V_DICT
        mov     rdx, [rbx+CN.json]
        FIELD   "prompt"
        call    prompts_in
        cmp     ecx, 1
        jne     .prompts
.single:                                ; the usual case
        mov     rax, r12
        mov     esi, r13d
        RESTORE rbp, r12, r13, r14, r15
        jmp     reply_request
.several:
        mov     ecx, 1
        lea     rax, [text_prepare]
        cmp     r12, rax
        jne     .prompts
        mov     esi, V_DICT
        mov     rdx, [rbx+CN.json]
        FIELD   "prompt"
        call    prompts_in
.prompts:
        push    rcx
        push    rcx
        call    tape_begin
        mov     edi, MN_size
        call    plat_alloc
        mov     rbp, rax
        pop     rcx
        pop     rcx
        mov     [rbp+MN.conn], rbx
        mov     [rbp+MN.make], r12
        mov     [rbp+MN.kind], r13d
        mov     [rbp+MN.n], r14d
        mov     [rbp+MN.give], r15d
        lea     rdx, [rbp+MN.prompts]
        mov     eax, ecx
.prompt:
        mov     [rdx+MP.left], r14d
        add     rdx, MP_size
        dec     eax
        jnz     .prompt
        imul    ecx, r14d
        mov     [rbp+MN.total], ecx
        mov     r14d, ecx
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rdi, [rbp+MN.id]
        mov     esi, 24
        call    id_new
        call    desk_leave
        call    plat_unix_time
        mov     [rbp+MN.time], rax
        mov     eax, [seats_n]          ; as many threads as there can be replies at a time
        test    eax, eax
        jnz     .workers
        mov     eax, MANY_WORKERS
.workers:
        cmp     r14d, eax
        cmova   r14d, eax
        mov     dword [rbp+MN.left], 1  ; (this one: nobody is the last before all are there)
.start:
        lock inc dword [rbp+MN.left]
        lea     rdi, [many_work]
        mov     rsi, rbp
        call    plat_thread
        test    eax, eax
        jnz     .started
        lock dec dword [rbp+MN.left]
        jmp     .all
.started:
        dec     r14d
        jnz     .start
.all:
        lock dec dword [rbp+MN.left]
        ; what they write goes out
.look:
        mov     r14d, [rbp+MN.bell]
        mov     r15d, [rbp+MN.left]
        call    .send
        test    r15d, r15d              ; (looked at first: nothing can have come since)
        jz      .over
        lea     rdi, [rbp+MN.bell]
        mov     esi, r14d
        call    plat_wait
        jmp     .look
.over:
        call    many_answer
        mov     rdi, [rbp+MN.queue]
        call    .free
        lea     r12, [rbp+MN.jobs]
        lea     r13, [rbp+MN.prompts]
        mov     r14d, [rbp+MN.total]
.rest:
        mov     rdi, [r12+MJ.text]
        call    .free
        mov     rdi, [r13+MP.image]
        call    .free
        add     r12, MJ_size
        add     r13, MP_size
        dec     r14d
        jnz     .rest
        mov     rdi, rbp
        call    plat_free
.ret:
        RESTORE rbp, r12, r13, r14, r15
        ret
.free:
        test    rdi, rdi
        jnz     plat_free
        ret
.send:
        mov     rdi, rbp
        call    many_lock
        mov     r12, [rbp+MN.queue]
        mov     r13, [rbp+MN.queue_n]
        xor     eax, eax
        mov     [rbp+MN.queue], rax
        mov     [rbp+MN.queue_n], rax
        mov     [rbp+MN.queue_room], rax
        mov     rdi, rbp
        call    many_unlock
        cmp     dword [rbp+MN.open], 0
        je      .sent
        cmp     dword [rbx+CN.streaming], 0
        jne     .head
        call    stream_open
        call    rs_flush
.head:
        test    r12, r12
        jz      .sent
        mov     rdi, r12
        mov     rsi, r13
        call    rs_both
        call    rs_flush
        mov     rdi, r12
        call    plat_free
.sent:
        call    nobody_wants
        test    eax, eax
        jz      .send_ret
        mov     dword [rbp+MN.stop], 1
.send_ret:
        ret

many_lock:                              ; rdi = MN
        mov     ecx, 1
        xor     eax, eax
        lock cmpxchg [rdi+MN.lock], ecx
        je      .ret
        push    rdi
.wait:
        mov     rdi, [rsp]
        mov     eax, 2
        xchg    [rdi+MN.lock], eax
        test    eax, eax
        jz      .mine
        lea     rdi, [rdi+MN.lock]
        mov     esi, 2
        call    plat_wait
        jmp     .wait
.mine:
        pop     rdi
.ret:
        ret

many_unlock:                            ; rdi = MN
        xor     eax, eax
        xchg    [rdi+MN.lock], eax
        cmp     eax, 2
        jne     .ret
        lea     rdi, [rdi+MN.lock]
        jmp     plat_wake_all
.ret:
        ret

many_ring:                              ; rdi = MN: the thread of the connection looks again
        lock inc dword [rdi+MN.bell]
        lea     rdi, [rdi+MN.bell]
        jmp     plat_wake_all

; ---- the threads that make the replies ----------------------------------------------

many_work:                              ; a thread begins here, rcx = MN
        mov     rbp, rcx
        call    set_float_mode
        mov     edi, CN_size
        call    plat_alloc
        mov     rbx, rax
        mov     r12, [rbp+MN.conn]
        mov     rax, [r12+CN.sock]
        mov     [rbx+CN.sock], rax
        mov     rax, [r12+CN.path]
        mov     [rbx+CN.path], rax
        mov     rax, [r12+CN.query]
        mov     [rbx+CN.query], rax
        mov     rax, [r12+CN.came]
        mov     [rbx+CN.came], rax
        mov     [rbx+CN.many], rbp
        mov     rax, [r12+CN.tape]
        mov     [rbx+CN.tape], rax
.next:
        mov     eax, 1
        lock xadd [rbp+MN.next], eax
        cmp     eax, [rbp+MN.total]
        jae     .over
        mov     [rbx+CN.index], eax
        xor     edx, edx
        div     dword [rbp+MN.n]
        mov     r14d, edx               ; the reply number r14 to the prompt r13
        shl     eax, 4
        lea     r13, [rbp+MN.prompts+rax]
        test    r14d, r14d
        jz      .ready
.closed:
        cmp     dword [r13+MP.open], 0
        jne     .ready
        lea     rdi, [r13+MP.open]
        xor     esi, esi
        call    plat_wait
        jmp     .closed
.ready:
        cmp     dword [rbp+MN.stop], 0
        jne     .done
        xor     eax, eax
        mov     [rbx+CN.status], eax
        mov     [rbx+CN.streaming], eax
        mov     [rbx+CN.gone], eax
        mov     [rbx+CN.olen], eax
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rdi, [rbx+CN.arena]
        call    ar_reset
        mov     rdi, [r12+CN.body]      ; every one gets an object of its own: they are changed
        mov     rsi, [r12+CN.body_n]
        call    json_read
        call    desk_leave
        mov     [rbx+CN.json], rdx
        mov     rax, [rbp+MN.make]
        mov     esi, [rbp+MN.kind]
        call    reply_request
.done:
        mov     rdi, r13
        call    prompt_open             ; (whatever has happened: the others must not wait for ever)
        lock dec dword [r13+MP.left]
        jnz     .next
        xor     edi, edi
        xchg    [r13+MP.image], rdi
        test    rdi, rdi
        jz      .next
        call    plat_free
        jmp     .next
.over:
        lea     rdi, [rbx+CN.arena]
        call    ar_free
        lea     rdi, [rbx+CN.scratch]
        call    ar_free
        mov     rdi, rbx
        call    plat_free
        mov     rdi, rbp                ; (behind the last one MN can go away: the lock keeps it until then)
        call    many_lock
        dec     dword [rbp+MN.left]
        lock inc dword [rbp+MN.bell]
        lea     rdi, [rbp+MN.bell]
        call    plat_wake_all
        mov     rdi, rbp
        call    many_unlock
        jmp     plat_thread_end

prompt_open:                            ; rdi = MP
        mov     eax, 1
        xchg    [rdi+MP.open], eax
        test    eax, eax
        jnz     .ret
        lea     rdi, [rdi+MP.open]
        jmp     plat_wake_all
.ret:
        ret

; What http.asm does with the data of a reply that is one of many (rbx = its CN)
many_event:                             ; rax, rdx = text, ecx = 1: the data of an event, 0: as it goes over the line
        SAVE    rbp, r12, r13, r14
        mov     rbp, [rbx+CN.many]
        mov     r12, rdx
        mov     r13, rax
        shr     r13, 32
        mov     r14d, ecx
        mov     rdi, rbp
        call    many_lock
        test    r14d, r14d
        jz      .text
        LSTR    rdi, esi, "data: "
        call    .put
.text:
        mov     rdi, r12
        mov     rsi, r13
        call    .put
        test    r14d, r14d
        jz      .there
        LSTR    rdi, esi, 10, 10
        call    .put
.there:
        mov     dword [rbp+MN.open], 1
        mov     rdi, rbp
        call    many_unlock
        mov     rdi, rbp
        call    many_ring
        RESTORE rbp, r12, r13, r14
        ret
.put:                                   ; rdi, rsi = data
        SAVE    rdi, rsi
        mov     rax, [rbp+MN.queue_n]
        add     rax, rsi
        cmp     rax, [rbp+MN.queue_room]
        jbe     .room
        lea     rdi, [rax+rax+65536]
        push    rdi
        call    plat_alloc
        pop     qword [rbp+MN.queue_room]
        mov     rdi, rax
        mov     rsi, [rbp+MN.queue]
        mov     [rbp+MN.queue], rax
        mov     rcx, [rbp+MN.queue_n]
        test    rsi, rsi
        jz      .room
        push    rsi
        rep     movsb
        pop     rdi
        call    plat_free
.room:
        RESTORE rsi, rcx
        mov     rdi, [rbp+MN.queue]
        add     rdi, [rbp+MN.queue_n]
        add     [rbp+MN.queue_n], rcx
        rep     movsb
        ret

many_open:                              ; the head of the stream can go out
        mov     rdi, [rbx+CN.many]
        mov     dword [rdi+MN.open], 1
        jmp     many_ring

many_whole:                             ; edi = status, rsi, rdx = text: a whole answer, or an error
        SAVE    r12, r13, r14
        mov     r13, rsi
        shr     r13, 32
        mov     r12, rdx
        mov     r14, [rbx+CN.many]
        cmp     edi, 200
        je      .job
        mov     dword [r14+MN.stop], 1  ; then the others are not needed
.job:
        mov     eax, [rbx+CN.index]
        imul    eax, eax, MJ_size
        lea     r14, [r14+MN.jobs+rax]
        push    rdi
        lea     rdi, [r13+1]
        call    plat_alloc
        mov     [r14+MJ.text], rax
        mov     [r14+MJ.bytes], r13d
        mov     rdi, rax
        mov     rsi, r12
        mov     rcx, r13
        rep     movsb
        cmp     dword [rsp], 200
        jne     .status
        call    many_score
        movsd   [r14+MJ.score], xmm0
.status:
        pop     rax
        mov     [r14+MJ.status], eax
        RESTORE r12, r13, r14
        ret

many_score:                             ; -> xmm0 = the mean of the logarithms, for best_of
        xorpd   xmm0, xmm0
        mov     rdx, [pb_rows]
        test    rdx, rdx
        jz      .ret
        mov     ecx, [rq_rows]
        xor     r8d, r8d
        mov     r9, [rdx+LS.at]
.next:
        cmp     ecx, [rdx+LS.n]
        jae     .mean
        cvtss2sd xmm1, [r9+rcx*4+4]
        addsd   xmm0, xmm1
        inc     r8d
        mov     eax, [r9+rcx*4+8]
        lea     ecx, [rcx+rax*2+3]
        jmp     .next
.mean:
        test    r8d, r8d
        jz      .ret
        cvtsi2sd xmm1, r8d
        divsd   xmm0, xmm1
.ret:
        ret

; ---- a reply that is one of many ------------------------------------------------------

many_begin:                             ; at the end of rq_common, with the choice of words; r12 = LS of the request
        xor     eax, eax
        mov     [rq_echo], rax
        mov     [rq_index], eax
        mov     [rq_child], eax
        mov     [rq_chars], eax
        mov     [rq_rows], eax
        mov     [pb_hide], eax
        mov     r8, [rbx+CN.many]
        test    r8, r8
        jz      .ret
        mov     eax, [rbx+CN.index]
        mov     [rq_index], eax
        xor     edx, edx
        div     dword [r8+MN.n]
        mov     [rq_child], edx
        mov     ecx, [choice+SMP.seed]  ; the same number for all would give the same replies
        cmp     ecx, -1
        je      .random
        add     ecx, edx
        mov     [choice+SMP.seed], rcx
.random:
        mov     rax, [r8+MN.time]
        mov     [rq_time], rax
        lea     rsi, [r8+MN.id]
        lea     rdi, [rq_id]
        mov     ecx, 24
        rep     movsb
        mov     eax, [r8+MN.n]
        cmp     eax, [r8+MN.give]
        je      .ret
        cmp     dword [pb_on], 0
        jne     .ret
        mov     dword [pb_on], 1
        mov     dword [pb_n], 0
        mov     dword [pb_post], 0
        mov     dword [pb_hide], 1
.ret:
        ret

many_prompt:                            ; -> rax = MP of the reply, 0: it is the only one to its prompt
        mov     rax, [rq_conn]
        test    rax, rax
        jz      .ret
        mov     rax, [rax+CN.many]
        test    rax, rax
        jz      .ret
        mov     rcx, rax
        mov     eax, [rcx+MN.n]
        dec     eax
        jz      .ret
        mov     eax, [rq_index]
        xor     edx, edx
        div     dword [rcx+MN.n]
        shl     eax, 4
        lea     rax, [rcx+MN.prompts+rax]
.ret:
        ret

; Before the cache is looked at: another reply has read the prompt already
many_load:
        cmp     dword [serving], 0
        je      .ret
        cmp     dword [rq_child], 0
        je      .ret
        call    echo_probs              ; (then it has to read all of it itself)
        jnz     .ret
        call    many_prompt
        test    rax, rax
        jz      .ret
        SAVE    rbx
        mov     rbx, [rax+MP.image]
        test    rbx, rbx
        jz      .none
        mov     rsi, [cache_ids]
        mov     ecx, [n_past]
        call    keep_common
        cmp     eax, [rbx+KI.past]
        jae     .there
        call    keep_put                ; what the cache has now is not lost
        mov     rdi, rbx
        call    keep_load
.there:
        mov     dword [turn_fresh], 0
.none:
        RESTORE rbx
.ret:
        ret

; eax = tokens of the prompt that the cache has -> eax = the same after this: all but the last one are read here, when
; other replies wait for them, or when the probabilities of all of them are wanted
many_read:
        cmp     dword [serving], 0
        je      .ret
        SAVE    rbx, r12, r13, r14
        mov     r12d, eax
        call    echo_probs
        jz      .no_echo
        call    echo_read
        mov     r12d, eax
.no_echo:
        cmp     dword [rq_child], 0
        jne     .as_it_is
        call    many_prompt
        test    rax, rax
        jz      .as_it_is
        mov     r13, rax
        mov     esi, [turn_count]
        dec     esi
        jz      .open
        sub     esi, r12d
        jle     .image
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+r12*4]
        xor     edx, edx
        call    eval_tokens
        cmp     dword [stop_flag], 0
        jne     .as_it_is
        mov     r12d, [turn_count]
        dec     r12d
.image:
        call    keep_can
        jz      .open
        call    keep_size
        mov     rdi, rax
        call    quiet_alloc
        test    rax, rax
        jz      .open
        mov     rbx, rax
        call    keep_size
        mov     rdi, rbx
        call    keep_save
        mov     [r13+MP.image], rbx
.open:
        mov     rdi, r13
        call    prompt_open
.as_it_is:
        mov     eax, r12d
        RESTORE rbx, r12, r13, r14
.ret:
        ret

; ---- the prompt in the answer, "echo" -------------------------------------------------

; "echo": true for /v1/completions.  r12 = LS of the request, the prompt is in rq_prompt and in tokens[]; with the desk
echo_wanted:
        FLAG    r12, "echo", 0
        test    eax, eax
        jz      .ret
        SAVE    rbx, r12, r13
        mov     rax, [rq_prompt]
        mov     rdx, [rq_prompt+8]
        cmp     eax, V_STR
        je      .there
        mov     edi, 2048
        call    ar_alloc
        mov     r13, rax
        xor     ebx, ebx
        SB_BEGIN
.next:
        cmp     ebx, [turn_count]
        jae     .text
        lea     rax, [tokens]
        mov     edi, [rax+rbx*4]
        inc     ebx
        mov     rax, r13
        call    piece_at
        mov     rdi, rax
        mov     esi, edx
        call    put
        jmp     .next
.text:
        SB_END
.there:
        mov     [rq_echo], rax
        mov     [rq_echo+8], rdx
        call    echo_probs
        jz      .plain
        mov     dword [turn_fresh], 1   ; the scores of all of its tokens are needed
.plain:
        RESTORE rbx, r12, r13
.ret:
        ret

echo_probs:                             ; -> ZF clear: the probabilities of the tokens of the prompt are wanted too
        cmp     dword [rq_echo], V_UNDEF
        je      .ret
        cmp     dword [pb_hide], 0
        jne     .no
        cmp     dword [pb_on], 0
.ret:
        ret
.no:
        cmp     eax, eax
        ret

echo_read:                              ; reads all tokens but the last, and notes how likely each of them was -> eax = tokens read
        SAVE    rbx, r12, r13, r14
        mov     rdi, [cache_ids]        ; nothing says how likely the first one is
        mov     edi, [rdi]
        call    probs_first
        xor     r12d, r12d
.next:
        mov     ebx, [turn_count]
        dec     ebx
        sub     ebx, r12d
        jle     .read
        cmp     dword [stop_flag], 0
        jne     .read
        mov     eax, [draft_scores]
        cmp     ebx, eax
        cmova   ebx, eax
        cmp     ebx, [n_batch]
        cmova   ebx, [n_batch]
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+r12*4]
        mov     esi, ebx
        mov     edx, ebx
        call    decode
        mov     r13, [logits]
        xor     r14d, r14d
.note:
        mov     rcx, [cache_ids]
        lea     eax, [r12+r14+1]
        mov     edi, [rcx+rax*4]
        mov     eax, [bufs + B_L*BF_size + BF.stride]
        imul    rax, r14
        add     rax, r13
        mov     [logits], rax
        call    probs_note
        inc     r14d
        cmp     r14d, ebx
        jb      .note
        add     r12d, ebx
        mov     rax, [eval_tell]
        test    rax, rax
        jz      .next
        mov     edi, r12d
        mov     esi, [turn_count]
        call    rax
        jmp     .next
.read:
        mov     eax, r12d
        mov     rdx, [pb_rows]
        mov     ecx, [rdx+LS.n]
        mov     [rq_rows], ecx
        RESTORE rbx, r12, r13, r14
        ret

; ---- the answer ------------------------------------------------------------------------

put_rq_index:                           ; which of the replies
        mov     edi, [rq_index]
        jmp     put_int

; "usage" belongs to all replies together: the last one that is complete sends it.  -> ZF set: this is not the last one
many_usage:
        mov     rdx, [rbx+CN.many]
        test    rdx, rdx
        jz      .only
        mov     ecx, [count_reply]
        lock add [rdx+MN.tokens_out], ecx
        cmp     dword [rq_child], 0     ; every prompt counts once
        jne     .counted
        mov     ecx, [turn_count]
        lock add [rdx+MN.tokens_in], ecx
        mov     ecx, [turn_kept]
        lock add [rdx+MN.tokens_kept], ecx
.counted:
        mov     eax, 1
        lock xadd [rdx+MN.over], eax
        inc     eax
        cmp     eax, [rdx+MN.total]
        jne     .no
        mov     eax, [rdx+MN.tokens_in] ; (this reply is over: it does not need its own numbers any more)
        mov     [turn_count], eax
        mov     eax, [rdx+MN.tokens_kept]
        mov     [turn_kept], eax
        mov     eax, [rdx+MN.tokens_out]
        mov     [count_reply], eax
.only:
        or      eax, 1
        ret
.no:
        cmp     eax, eax
        ret

many_answer:                            ; all replies are over: the end of the stream, or the whole answer.  rbp = MN
        call    nobody_wants
        test    eax, eax
        jnz     .ret
        mov     r12d, [rbp+MN.total]    ; was there an error?
        lea     r13, [rbp+MN.jobs]
        mov     r14d, 200
        mov     dword [rbx+CN.status], 0
.look:
        mov     eax, [r13+MJ.status]
        test    eax, eax
        jz      .look_next
        cmp     eax, 200
        jne     .error
        inc     dword [rbx+CN.status]
.look_next:
        add     r13, MJ_size
        dec     r12d
        jnz     .look
        cmp     dword [rbx+CN.streaming], 0
        jne     .stream
        mov     eax, [rbx+CN.status]
        cmp     eax, [rbp+MN.total]
        je      .whole
        ERROR_ANSWER 500, "the replies could not be made"
.ret:
        ret
.error:
        mov     edi, eax
        mov     esi, [r13+MJ.bytes]
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, [r13+MJ.text]
        cmp     dword [rbx+CN.streaming], 0
        je      answer_json
        mov     rax, rsi
        jmp     event_send
.stream:
        cmp     dword [rbp+MN.kind], RK_OWN
        je      .ret
        VTEXT   "[DONE]"
        jmp     event_send

.whole:
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        SB_BEGIN
        cmp     dword [rbp+MN.kind], RK_OWN
        jne     .choices
        PUT     '['                     ; the form of llama.cpp: a list of answers
        lea     r13, [rbp+MN.jobs]
        mov     r12d, [rbp+MN.total]
.own:
        mov     rdi, [r13+MJ.text]
        mov     esi, [r13+MJ.bytes]
        call    put
        add     r13, MJ_size
        dec     r12d
        jz      .own_end
        PUT     ','
        jmp     .own
.own_end:
        PUT     ']'
        jmp     .made
.choices:                               ; the form of OpenAI: the first answer gets the "choices" of all, and the sums
        call    list_new
        mov     r14, rdx
        xor     r12d, r12d              ; prompts
.prompt:
        mov     r13d, [rbp+MN.give]
.choice:
        call    .best                   ; -> r8 = MJ
        mov     rdi, [r8+MJ.text]
        mov     esi, [r8+MJ.bytes]
        mov     dword [r8+MJ.status], 0
        call    json_read
        cmp     eax, V_DICT
        jne     .choice_next
        mov     [rbx+CN.json], rdx
        mov     rsi, rax
        FIELD   "choices"
        cmp     eax, V_LIST
        jne     .choice_next
        mov     rcx, [rdx+LS.at]
        push    qword [rcx+8]
        push    qword [rcx]
        mov     rdi, [rcx+8]
        mov     r8d, [r14+LS.n]
        mov     ecx, V_INT
        VTEXT_IN rsi, rdx, "index"
        call    dict_set
        pop     rsi
        pop     rdx
        mov     rdi, r14
        call    list_add
.choice_next:
        dec     r13d
        jnz     .choice
        inc     r12d
        mov     eax, r12d
        imul    eax, [rbp+MN.n]
        cmp     eax, [rbp+MN.total]
        jb      .prompt
        mov     rdi, [rbx+CN.json]
        mov     ecx, V_LIST
        mov     r8, r14
        VTEXT_IN rsi, rdx, "choices"
        call    dict_set
        mov     rdi, [rbx+CN.json]      ; (the speed of one of them says nothing about all)
        VTEXT_IN rsi, rdx, "timings"
        call    dict_drop
        mov     rdi, [rbx+CN.json]
        VTEXT_IN rsi, rdx, "usage"
        call    dict_drop
        mov     rdx, [rbx+CN.json]
        mov     esi, V_DICT
        call    json_compact
        call    json_put
        mov     rax, [sb_n]             ; "usage" comes behind the rest
        dec     rax
        mov     [sb_n], rax
        mov     edi, [rbp+MN.tokens_in]
        mov     esi, [rbp+MN.tokens_kept]
        mov     edx, [rbp+MN.tokens_out]
        call    put_usage_of
        PUT     '}'
.made:
        SB_END
        call    desk_leave
        mov     rsi, rax
        mov     edi, 200
        jmp     answer_json
.best:                                  ; -> r8 = the best reply to the prompt r12 that is left, or the next one
        mov     eax, r12d
        mov     ecx, [rbp+MN.n]
        mul     ecx
        imul    eax, eax, MJ_size
        lea     rdx, [rbp+MN.jobs+rax]
        xor     r8d, r8d
.best_next:
        cmp     dword [rdx+MJ.status], 0
        je      .best_step
        test    r8, r8
        jz      .better
        mov     eax, [rbp+MN.n]
        cmp     eax, [rbp+MN.give]
        je      .best_step
        movsd   xmm0, [rdx+MJ.score]
        ucomisd xmm0, [r8+MJ.score]
        jbe     .best_step
.better:
        mov     r8, rdx
.best_step:
        add     rdx, MJ_size
        dec     ecx
        jnz     .best_next
        ret
