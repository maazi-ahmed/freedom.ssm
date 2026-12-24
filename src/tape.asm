; ======================================================================
; tape.asm - replies that outlive their connection, orders for a reply that is being written, and news about models
; ======================================================================
;
; A request for a stream can have a header "X-Conversation-Id".  Then all events of the stream are kept too, and the reply
; goes on when its reader goes away.  He finds it again:
;   GET /v1/stream?conv_id=...&from=BYTES   what there is from there on, and all that follows
;   POST /v1/streams/lookup                 {"conversation_ids": [...]}: which of them are known, and are they complete?
;   DELETE /v1/stream?conv_id=...           nobody wants it any more: the reply ends

TAPES           equ 32
TAPE_MOST       equ 4 << 20             ; bytes of a reply that are kept, the last ones
TAPE_TIME       equ 300                 ; seconds that a complete one is kept
TAPE_ID         equ 256
TAPE_READ       equ 32768

struc TP
  .state        resd 1                  ; 0 = free, 1 = the reply is being written, 2 = it is complete
  .stop         resd 1                  ; 1 = nobody wants it any more
  .bell         resd 1                  ; another number: there is more
  .number       resd 1                  ; every reply gets another one
  .begun        resq 1                  ; seconds since 1970
  .over         resq 1
  .data         resq 1
  .n            resq 1                  ; bytes that are kept,
  .room         resq 1
  .lost         resq 1                  ;   and those before them that are not
  .id_n         resd 1                  ; 0 = nobody can find it any more
                resd 1
  .id           resb TAPE_ID
endstruc

section .bss
        alignb  8
tape_lock       resd 1
tape_count      resd 1
tapes           resb TAPES * TP_size
models_changed  resd 1                  ; another number: there is another model on this computer, or one less
                resd 1

section CODE

%macro TAPES_TAKE 0
        lea     rdi, [tape_lock]
        call    many_lock
%endmacro
%macro TAPES_LEAVE 0
        lea     rdi, [tape_lock]
        call    many_unlock
%endmacro

tape_find:                              ; rsi, ecx = name -> rax = TP, 0 = there is none; with the lock
        lea     rax, [tapes]
        mov     r8d, TAPES
.next:
        cmp     dword [rax+TP.state], 0
        je      .step
        cmp     [rax+TP.id_n], ecx
        jne     .step
        SAVE    rsi, rcx
        lea     rdi, [rax+TP.id]
        repe    cmpsb
        RESTORE rsi, rcx
        je      .ret
.step:
        add     rax, TP_size
        dec     r8d
        jnz     .next
        xor     eax, eax
.ret:
        ret

tape_free:                              ; rdx = TP that nobody writes; with the lock; keeps rdx, r8, r9
        SAVE    rdx, r8, r9
        mov     dword [rdx+TP.state], 0
        mov     dword [rdx+TP.id_n], 0
        xor     edi, edi
        xchg    rdi, [rdx+TP.data]
        lock inc dword [rdx+TP.bell]
        test    rdi, rdi
        jz      .no_data
        call    plat_free
.no_data:
        mov     rdx, [rsp+16]
        lea     rdi, [rdx+TP.bell]
        call    plat_wake_all
        RESTORE rdx, r8, r9
        ret

tapes_old:                              ; those that were complete for a long time go away; with the lock
        call    plat_unix_time
        sub     rax, TAPE_TIME
        mov     r9, rax
        lea     rdx, [tapes]
        mov     r8d, TAPES
.next:
        cmp     dword [rdx+TP.state], 2
        jne     .step
        cmp     [rdx+TP.over], r9
        jge     .step
        call    tape_free
.step:
        add     rdx, TP_size
        dec     r8d
        jnz     .next
        ret

; Before a reply: does the request want one?  rbx = CN of the connection
tape_begin:
        cmp     qword [rbx+CN.tape], 0
        jne     .ret
        cmp     qword [rbx+CN.many], 0
        jne     .ret
        HEADER  "x-conversation-id:"
        test    rax, rax
        jz      .ret
        test    edx, edx
        jz      .ret
        cmp     edx, TAPE_ID
        ja      .ret
        SAVE    r12, r13, r14
        mov     r12, rax
        mov     r13d, edx
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rcx, [rbx+CN.json]
        FLAG    rcx, "stream", 0
        mov     r14d, eax
        call    desk_leave
        test    r14d, r14d
        jz      .no
        TAPES_TAKE
        call    tapes_old
        mov     rsi, r12
        mov     ecx, r13d
        call    tape_find               ; a conversation has only one reply: the one before ends
        test    rax, rax
        jz      .place
        mov     dword [rax+TP.stop], 1
        mov     dword [rax+TP.id_n], 0
        cmp     dword [rax+TP.state], 2
        jne     .place
        mov     rdx, rax
        call    tape_free
.place:
        lea     rdx, [tapes]
        mov     r8d, TAPES
        xor     r14d, r14d              ; the oldest one that is complete
.look:
        cmp     dword [rdx+TP.state], 1
        je      .look_next
        ja      .old
        mov     r14, rdx
        jmp     .there
.old:
        test    r14, r14
        jz      .older
        mov     eax, [rdx+TP.number]
        cmp     eax, [r14+TP.number]
        jge     .look_next
.older:
        mov     r14, rdx
.look_next:
        add     rdx, TP_size
        dec     r8d
        jnz     .look
        test    r14, r14
        jz      .full                   ; all of them are being written: then this one is not kept
        mov     rdx, r14
        call    tape_free
.there:
        mov     dword [r14+TP.state], 1
        mov     dword [r14+TP.stop], 0
        inc     dword [tape_count]
        mov     eax, [tape_count]
        mov     [r14+TP.number], eax
        call    plat_unix_time
        mov     [r14+TP.begun], rax
        xor     eax, eax
        mov     [r14+TP.over], rax
        mov     [r14+TP.n], rax
        mov     [r14+TP.room], rax
        mov     [r14+TP.lost], rax
        mov     [r14+TP.id_n], r13d
        lea     rdi, [r14+TP.id]
        mov     rsi, r12
        mov     ecx, r13d
        rep     movsb
        mov     [rbx+CN.tape], r14
.full:
        TAPES_LEAVE
.no:
        RESTORE r12, r13, r14
.ret:
        ret

tape_end:                               ; the connection is over
        mov     rdx, [rbx+CN.tape]
        test    rdx, rdx
        jz      .ret
        TAPES_TAKE
        mov     rdx, [rbx+CN.tape]
        mov     qword [rbx+CN.tape], 0
        cmp     dword [rdx+TP.id_n], 0
        jne     .keep
        call    tape_free
        jmp     .done
.keep:
        mov     dword [rdx+TP.state], 2
        push    rdx
        push    rdx
        call    plat_unix_time
        pop     rdx
        pop     rdx
        mov     [rdx+TP.over], rax
        lock inc dword [rdx+TP.bell]
        lea     rdi, [rdx+TP.bell]
        call    plat_wake_all
.done:
        TAPES_LEAVE
.ret:
        ret

tape_add:                               ; rdi, rsi = data that is sent
        cmp     qword [rbx+CN.tape], 0
        je      .ret
        SAVE    r12, r13, r14
        mov     r12, rdi
        mov     r13, rsi
        TAPES_TAKE
        mov     r14, [rbx+CN.tape]
        cmp     dword [r14+TP.id_n], 0
        je      .done
        cmp     r13, TAPE_MOST
        ja      .done
        mov     rax, [r14+TP.n]
        add     rax, r13
        cmp     rax, TAPE_MOST
        jbe     .fits
        mov     rcx, [r14+TP.n]         ; the older half goes away
        mov     rax, rcx
        shr     rax, 1
        mov     rdx, r13
        cmp     rdx, TAPE_MOST / 2
        jbe     .half
        mov     rax, rcx
.half:
        sub     rcx, rax
        add     [r14+TP.lost], rax
        mov     [r14+TP.n], rcx
        mov     rdi, [r14+TP.data]
        lea     rsi, [rdi+rax]
        rep     movsb
        mov     rax, [r14+TP.n]
        add     rax, r13
.fits:
        cmp     rax, [r14+TP.room]
        jbe     .room
        lea     rdi, [rax+rax+65536]
        mov     [r14+TP.room], rdi
        call    plat_alloc
        mov     rdi, rax
        mov     rsi, [r14+TP.data]
        mov     [r14+TP.data], rax
        mov     rcx, [r14+TP.n]
        test    rsi, rsi
        jz      .room
        push    rsi
        rep     movsb
        pop     rdi
        call    plat_free
.room:
        mov     rdi, [r14+TP.data]
        add     rdi, [r14+TP.n]
        mov     rsi, r12
        mov     rcx, r13
        rep     movsb
        add     [r14+TP.n], r13
        lock inc dword [r14+TP.bell]
.done:
        TAPES_LEAVE
        lea     rdi, [r14+TP.bell]
        call    plat_wake_all
        RESTORE r12, r13, r14
.ret:
        ret

nobody_wants:                           ; -> eax = 1: the reply of the connection rbx can end.  Without a look at the network
        mov     rax, [rbx+CN.tape]
        test    rax, rax
        jz      .here
        mov     eax, [rax+TP.stop]
        ret
.here:
        mov     eax, [rbx+CN.gone]
        ret

section .bss
        alignb  8
; (with the desk)
ts_id           resb TAPE_ID
ts_id_n         resd 1
                resd 1
section CODE

stream_id:                              ; the name in the query -> ts_id; with the desk
        QUERY   "conv_id"
        shr     rax, 32
        jz      .none
        cmp     eax, TAPE_ID
        ja      .long
        mov     [ts_id_n], eax
        mov     ecx, eax
        mov     rsi, rdx
        lea     rdi, [ts_id]
        rep     movsb
        ret
.none:
        DIE     "Missing conversation id in path"
.long:
        mov     dword [rbx+CN.status], 404
        DIE     "Stream not found or expired"

h_stream:                               ; GET /v1/stream?conv_id=...&from=N
        SAVE    r12, r13, r14, r15
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rax, [.find]
        call    try
        test    ecx, ecx
        jnz     .found
        call    answer_failed
        jmp     .ret
.found:
        mov     r12, rax                ; TP, its number, and the place in the stream
        mov     r13d, [rax+TP.number]
        mov     r14, rdx
        call    desk_leave
        mov     edi, TAPE_READ
        call    plat_alloc
        mov     r15, rax
        call    stream_open
        call    rs_flush
.next:
        TAPES_TAKE
        xor     ecx, ecx
        mov     r8d, 1                  ; 1 = that was all
        cmp     [r12+TP.number], r13d
        jne     .copied
        cmp     dword [r12+TP.state], 0
        je      .copied
        mov     rsi, r14
        sub     rsi, [r12+TP.lost]
        js      .copied
        mov     rcx, [r12+TP.n]
        sub     rcx, rsi
        jle     .wait
        mov     eax, TAPE_READ
        cmp     rcx, rax
        cmova   rcx, rax
        add     rsi, [r12+TP.data]
        mov     rdi, r15
        mov     rax, rcx
        rep     movsb
        mov     rcx, rax
        xor     r8d, r8d
        jmp     .copied
.wait:
        xor     ecx, ecx
        cmp     dword [r12+TP.state], 2
        sete    r8b
.copied:
        push    qword [r12+TP.bell]
        SAVE    rcx, r8
        TAPES_LEAVE
        RESTORE rcx, r8
        pop     rsi
        test    ecx, ecx
        jnz     .send
        test    r8d, r8d
        jnz     .over
        lea     rdi, [r12+TP.bell]
        call    plat_wait
        jmp     .look
.send:
        add     r14, rcx
        mov     rdi, r15
        mov     rsi, rcx
        call    rs_str
        call    rs_flush
.look:
        cmp     dword [rbx+CN.gone], 0
        jne     .over
        mov     rdi, [rbx+CN.sock]
        call    plat_gone
        test    eax, eax
        jz      .next
.over:
        mov     rdi, r15
        call    plat_free
.ret:
        RESTORE r12, r13, r14, r15
        ret
.find:                                  ; -> rax = TP, rdx = where to begin
        call    stream_id
        SAVE    r12
        xor     r12d, r12d
        QUERY   "from"
        mov     rcx, rax
        shr     rcx, 32
        jz      .begin
        mov     r12, 0
.digit:
        movzx   eax, byte [rdx]
        sub     eax, '0'
        cmp     eax, 9
        ja      .bad
        mov     r8, 1 << 50
        cmp     r12, r8
        ja      .bad
        imul    r12, r12, 10
        add     r12, rax
        inc     rdx
        dec     ecx
        jnz     .digit
.begin:
        TAPES_TAKE
        call    tapes_old
        lea     rsi, [ts_id]
        mov     ecx, [ts_id_n]
        call    tape_find
        xor     r8d, r8d
        test    rax, rax
        jz      .looked
        cmp     r12, [rax+TP.lost]
        setb    r8b
.looked:
        SAVE    rax, r8
        TAPES_LEAVE
        RESTORE rax, r8
        test    rax, rax
        jz      .none
        test    r8d, r8d
        jnz     .lost
        mov     rdx, r12
        RESTORE r12
        ret
.bad:
        DIE     "Invalid 'from' offset"
.lost:
        DIE     "Stream offset lost, please restart"
.none:
        mov     dword [rbx+CN.status], 404
        DIE     "Stream not found or expired"

h_stream_end:                           ; DELETE /v1/stream?conv_id=...
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rax, [.end]
        call    try
        test    ecx, ecx
        jz      answer_failed
        call    desk_leave
        mov     edi, 204
        xor     esi, esi
        jmp     answer_json
.end:
        call    stream_id
        TAPES_TAKE
        lea     rsi, [ts_id]
        mov     ecx, [ts_id_n]
        call    tape_find
        test    rax, rax
        jz      .gone
        mov     dword [rax+TP.stop], 1
        mov     dword [rax+TP.id_n], 0
        cmp     dword [rax+TP.state], 2
        jne     .gone
        mov     rdx, rax
        call    tape_free
.gone:
        TAPES_LEAVE
        ret

h_streams:                              ; POST /v1/streams/lookup, with the desk
        SAVE    r12, r13, r14, r15
        mov     esi, V_DICT
        mov     rdx, rdi
        FIELD   "conversation_ids"
        xor     r13d, r13d
        cmp     eax, V_LIST
        jne     .begin
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
.begin:
        SB_BEGIN
        PUT     '['
        TAPES_TAKE
        call    tapes_old
        xor     r15d, r15d
.name:
        dec     r13d
        js      .end
        mov     rax, [r12]
        add     r12, 16
        cmp     eax, V_STR
        jne     .name
        shr     rax, 32
        jz      .name
        lea     r14, [tapes]
.tape:
        cmp     dword [r14+TP.state], 0
        je      .step
        mov     rax, [r12-16]
        shr     rax, 32
        mov     ecx, [r14+TP.id_n]
        cmp     ecx, eax
        jb      .step
        je      .compare
        lea     edx, [rax+2]            ; "name::model" is meant by "name" too
        cmp     ecx, edx
        jb      .step
        cmp     word [r14+TP.id+rax], '::'
        jne     .step
.compare:
        mov     ecx, eax
        mov     rsi, [r12-8]
        lea     rdi, [r14+TP.id]
        repe    cmpsb
        jne     .step
        test    r15d, r15d
        jz      .first
        PUT     ','
.first:
        inc     r15d
        PUT     '{"conversation_id":'
        mov     esi, [r14+TP.id_n]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [r14+TP.id]
        call    put_text
        PUT     ',"is_done":'
        mov     edi, [r14+TP.state]
        shr     edi, 1
        call    put_bool
        PUT     ',"total_bytes":'
        mov     rdi, [r14+TP.n]
        add     rdi, [r14+TP.lost]
        call    put_int
        PUT     ',"started_at":'
        mov     rdi, [r14+TP.begun]
        call    put_int
        PUT     ',"completed_at":'
        mov     rdi, [r14+TP.over]
        call    put_int
        PUT     '}'
.step:
        add     r14, TP_size
        lea     rax, [tapes + TAPES * TP_size]
        cmp     r14, rax
        jb      .tape
        jmp     .name
.end:
        TAPES_LEAVE
        PUT     ']'
        SB_END
        RESTORE r12, r13, r14, r15
        ret

; ---- orders for a reply that is being written --------------------------------------

seat_named:                             ; the reply that has the engine gets its name; r12 = LS of the request
        FLAG    r12, "reasoning_control", 0
        mov     rdx, [seat_now]
        test    rdx, rdx
        jz      .ret
        mov     [rdx+SEAT.control], eax
        mov     dword [rdx+SEAT.force], 0
        lea     rsi, [rq_id]
        lea     rdi, [rdx+SEAT.id]
        mov     ecx, 24
        rep     movsb
.ret:
        ret

h_control:                              ; POST /v1/chat/completions/control {"id": ..., "action": "reasoning_end"}, with the desk
        SAVE    r12, r13
        mov     r12, rdi
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "id"
        cmp     eax, V_STR
        jne     .no_id
        shr     rax, 32
        jz      .no_id
        mov     r13d, eax
        push    rdx
        push    rdx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "action"
        mov     rcx, rax
        mov     r8, rdx
        VTEXT   "reasoning_end"
        mov     rsi, rax
        call    same_text
        pop     r12
        pop     r12
        jne     .no_action
        sub     r13d, 24                ; "chatcmpl-" and 24 letters
        jb      .unknown
        add     r12, r13
        lea     rdx, [seats]
        mov     r8d, SEATS_MAX
        xor     r9d, r9d
.seat:
        cmp     dword [rdx+SEAT.state], SS_FREE
        je      .next
        mov     rsi, r12
        lea     rdi, [rdx+SEAT.id]
        mov     ecx, 24
        repe    cmpsb
        jne     .next
        or      r9d, 1
        cmp     dword [rdx+SEAT.control], 0
        je      .next
        mov     dword [rdx+SEAT.force], 1
        or      r9d, 2
.next:
        add     rdx, SEAT_size
        dec     r8d
        jnz     .seat
        cmp     r9d, 1
        jb      .unknown
        je      .not_enabled
        VTEXT   '{"success":true}'
.ret:
        RESTORE r12, r13
        ret
.unknown:
        VTEXT   '{"success":false,"message":"no active completion for this id"}'
        jmp     .ret
.not_enabled:
        VTEXT   '{"success":false,"message":"reasoning control not enabled for this completion"}'
        jmp     .ret
.no_id:
        DIE     "missing completion id"
.no_action:
        DIE     "unknown control action"

; ---- news about models -------------------------------------------------------------------

struc NW                                ; what somebody who listens knows already
  .state        resd 1
  .changed      resd 1
  .sent         resq 1                  ; when the last event was sent
  .loads        resd DL_MAX             ; states of the downloads
  .done         resq DL_MAX
  .id           resb 512                ; the model
endstruc
NEWS_EVERY      equ 250                 ; milliseconds

section .rdata
news_unloaded:  db "unloaded", 0
news_loading:   db "loading", 0
news_loaded:    db "loaded", 0
section CODE

h_news:                                 ; GET /models/sse: a stream of {"model": name, "event": ..., "data": {...}}
        SAVE    rbp, r12, r13, r14, r15
        mov     edi, NW_size
        call    plat_alloc
        mov     rbp, rax
        call    stream_open
        call    rs_flush
        mov     eax, [models_changed]
        mov     [rbp+NW.changed], eax
        call    plat_time_us
        mov     [rbp+NW.sent], rax
        mov     dword [rbp+NW.state], -1 ; the state of the model is the first event
.next:
        lea     rdi, [rbx+CN.scratch]
        call    desk_take
        lea     rdi, [rbx+CN.scratch]
        call    ar_reset
        SB_BEGIN
        ; the model
        mov     r12d, [cur_state]
        cmp     r12d, [rbp+NW.state]
        jne     .model
        lea     rdi, [cur_id]
        lea     rsi, [rbp+NW.id]
        call    .same
        je      .downloads
.model:
        cmp     dword [rbp+NW.state], ST_READY
        jne     .new_model
        lea     rdi, [cur_id]           ; another one was open before
        lea     rsi, [rbp+NW.id]
        call    .same
        je      .new_model
        lea     rsi, [rbp+NW.id]
        lea     r13, [news_unloaded]
        call    .status
.new_model:
        mov     [rbp+NW.state], r12d
        lea     rsi, [cur_id]
        lea     rdi, [rbp+NW.id]
        mov     ecx, 512 / 8
        rep     movsq
        cmp     byte [rbp+NW.id], 0
        je      .downloads
        lea     r13, [news_unloaded]
        lea     rax, [news_loading]
        cmp     r12d, ST_LOADING
        cmove   r13, rax
        lea     rax, [news_loaded]
        cmp     r12d, ST_READY
        cmove   r13, rax
        lea     rsi, [rbp+NW.id]
        call    .status
.downloads:
        lea     r12, [downloads]
        xor     r14d, r14d
.load:
        mov     r13d, [r12+DN.state]
        mov     eax, [rbp+NW.loads+r14*4]
        mov     [rbp+NW.loads+r14*4], r13d
        cmp     r13d, DL_LOADS
        jne     .ends
        mov     rcx, [r12+DN.done]
        xchg    rcx, [rbp+NW.done+r14*8]
        cmp     rcx, [r12+DN.done]
        jne     .progress
        cmp     eax, r13d
        je      .load_next
.progress:
        lea     rsi, [r12+DN.id]
        LSTR    rdx, ecx, '","event":"download_progress","data":{"status":"downloading","progress":{'
        call    .event
        lea     rdi, [r12+DN.now]
        call    put_z_text
        PUT     ':{"done":'
        mov     rdi, [rbp+NW.done+r14*8]
        call    put_int
        PUT     ',"total":'
        mov     rdi, [r12+DN.total]
        call    put_int
        PUT     '}}}}', 10, 10
        jmp     .load_next
.ends:
        cmp     eax, r13d
        je      .load_next
        cmp     r13d, DL_DONE
        jb      .load_next
        lea     rsi, [r12+DN.id]
        LSTR    rdx, ecx, '","event":"download_finished","data":{}}', 10, 10
        cmp     r13d, DL_DONE
        je      .ended
        LSTR    rdx, ecx, '","event":"download_failed","data":{}}', 10, 10
        cmp     r13d, DL_STOPPED
        jne     .ended
        LSTR    rdx, ecx, '","event":"download_failed","data":{"stopped":true}}', 10, 10
.ended:
        call    .event
.load_next:
        add     r12, DN_size
        inc     r14d
        cmp     r14d, DL_MAX
        jb      .load
        mov     eax, [models_changed]
        cmp     eax, [rbp+NW.changed]
        je      .made
        mov     [rbp+NW.changed], eax
        PUT     'data: {"model":"*","event":"models_reload","data":{}}', 10, 10
.made:
        call    plat_time_us
        mov     rcx, rax
        sub     rcx, [rbp+NW.sent]
        cmp     qword [sb_n], 0
        jne     .some
        movsxd  rdx, dword [opt_ping]
        test    rdx, rdx
        jle     .quiet
        imul    rdx, rdx, 1000000
        cmp     rcx, rdx
        jb      .quiet
        PUT     ':', 10, 10
        call    plat_time_us
.some:
        mov     [rbp+NW.sent], rax
.quiet:
        SB_END
        call    desk_leave              ; (keeps rax, rdx)
        mov     rcx, rax
        shr     rcx, 32
        jz      .nothing
        mov     rdi, rdx
        mov     rsi, rcx
        call    rs_str
        call    rs_flush
.nothing:
        cmp     dword [rbx+CN.gone], 0
        jne     .over
        mov     rdi, [rbx+CN.sock]
        call    plat_gone
        test    eax, eax
        jnz     .over
        mov     edi, NEWS_EVERY
        call    plat_sleep
        jmp     .next
.over:
        mov     rdi, rbp
        call    plat_free
        RESTORE rbp, r12, r13, r14, r15
        ret
.same:                                  ; rdi, rsi = texts that end in 0 -> ZF set: they are the same
        mov     al, [rdi]
        cmp     al, [rsi]
        jne     .same_ret
        inc     rdi
        inc     rsi
        test    al, al
        jnz     .same
.same_ret:
        ret
.status:                                ; rsi = the model, r13 = its state
        LSTR    rdx, ecx, '","event":"model_status","data":{"status":"'
        call    .event
        mov     rdi, r13
        call    put_z
        PUT     '"}}', 10, 10
        ret
.event:                                 ; rsi = the model, rdx, ecx = what comes behind its name
        SAVE    rsi, rdx, rcx
        PUT     'data: {"model":'
        mov     rdi, [rsp+16]
        call    put_z_text
        RESTORE rsi, rdx, rcx
        lea     rdi, [rdx+1]            ; (put_z_text has written the quotation mark)
        lea     esi, [rcx-1]
        jmp     put
