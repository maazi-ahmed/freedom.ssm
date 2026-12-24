; ======================================================================
; http.asm - connections: requests come in, answers go out
; ======================================================================
;
; Every connection has a thread of its own and a structure CN; in this file and
; in server.asm rbx is always the connection.  Two locks keep the threads apart:
;
;   the engine   the calculation and what belongs to a reply: tokens, cache, choice, rp_*.
;                One thread has it at a time; how several replies share it stands in seats.asm.
;   the desk     what the program has only once and needs for moments: the arena in use,
;                the text builder, JSON, templates, the tokenizer, PRINT and errors.
;
; Who needs both takes the engine first.  A model is opened and closed only by somebody who
; holds both, so either of them is enough to look at it.  Nobody waits for the network while
; he holds the desk.

HEAD_MAX        equ 65536               ; longest head of a request
BODY_MAX        equ 64 << 20            ;   and what follows it
OUT_ROOM        equ 16384
SEND_PIECE      equ 4096                ; so much fits when a connection takes something at all
CONN_MAX        equ 200                 ; connections at the same time
CONN_REFUSED    equ 56                  ; above them, so many are told that it is too many
REQUEST_TIME    equ 30000000            ; microseconds in which a request has to be there, and more for what is long:
REQUEST_RATE    equ 4                   ;   16 for every byte that has come (some 60 KB a second)

struc CN
  .sock         resq 1
  .gone         resd 1                  ; 1 = the other side hung up
  .olen         resd 1                  ; bytes waiting in .out
  .len          resd 1                  ; bytes received in .in,
  .at           resd 1                  ;   and how many of them have been used
  .head         resd 1                  ; bytes of the head, with the empty line
  .status       resd 1                  ; what a handler wants as status, 0 = the usual
  .streaming    resd 1                  ; 1 = the head of a stream has gone out
  .unread       resd 1                  ; 1 = the body of the request was not read
  .path         resq 1                  ; both in .in, they end in 0
  .query        resq 1
  .origin       resq 1                  ; the page that asks, 0 = no page
  .origin_n     resd 1
                resd 1
  .body         resq 1                  ; memory of its own
  .body_n       resq 1
  .json         resq 1                  ; LS of the object in the body
  .json_kind    resq 1                  ;   V_DICT, or V_LIST with R_LIST
  .lists        resq 1                  ; 1 = a list is allowed there
  .came         resq 1                  ; when the request was there
  .deadline     resq 1                  ; a client that sends slower than this is not waited for
  .seat         resq 1                  ; SEAT: it is a reply, and this thread has the engine for it
  .many         resq 1                  ; MN: it is one of the replies to a request (many.asm), and this is no connection
  .index        resd 1                  ;   and which one
                resd 1
  .tape         resq 1                  ; TP: the stream is kept too, and goes on without a reader (tape.asm)
  .arena        resb AR_size            ; what the request needs
  .scratch      resb AR_size            ; what one piece of a stream needs
  .out          resb OUT_ROOM
  .in           resb HEAD_MAX + 16
endstruc

section .bss
        alignb  8
desk_state      resd 1                  ; 0 = free, 1 = taken, 2 = taken, and somebody may wait
engine_next     resd 1                  ; numbers for those who want the engine,
engine_turn     resd 1                  ;   and the one whose turn it is
conn_count      resd 1
        alignb  8
stream_since    resq 1                  ; when the last event was sent

section CODE

; ---- locks -------------------------------------------------------------

desk_take:                              ; rdi = the arena that is used from now on
        push    rdi
        mov     ecx, 1
        xor     eax, eax
        lock cmpxchg [desk_state], ecx
        je      .mine
.wait:
        mov     eax, 2
        xchg    [desk_state], eax
        test    eax, eax
        jz      .mine
        lea     rdi, [desk_state]
        mov     esi, 2
        call    plat_wait
        jmp     .wait
.mine:
        pop     qword [ar_now]
        ret

desk_leave:                             ; rax, rcx, rdx kept
        xor     r8d, r8d
        xchg    [desk_state], r8d
        cmp     r8d, 2
        jne     .ret
        SAVE    rax, rcx, rdx
        lea     rdi, [desk_state]
        call    plat_wake_all
        RESTORE rax, rcx, rdx
.ret:
        ret

; ---- sending -----------------------------------------------------------

rs_flush:
        mov     edx, [rbx+CN.olen]
        test    edx, edx
        jz      .ret
        mov     dword [rbx+CN.olen], 0
        lea     rsi, [rbx+CN.out]
send_now:                               ; rsi, edx = data
        cmp     dword [rbx+CN.gone], 0
        jne     .ret
        cmp     qword [rbx+CN.seat], 0
        jne     .reply
.send:
        mov     rdi, [rbx+CN.sock]
        call    plat_send
        test    eax, eax
        jnz     .ret
        mov     dword [rbx+CN.gone], 1
.ret:
        ret
.reply:                                 ; others wait: they must not wait for somebody who takes his time to read this
        SAVE    r12, r13
        mov     r12, rsi
        mov     r13d, edx
.piece:
        test    r13d, r13d
        jz      .sent
        mov     rdi, [rbx+CN.sock]
        call    plat_can_send
        test    eax, eax
        jz      .slow
        mov     rsi, r12
        mov     edx, SEND_PIECE
        cmp     edx, r13d
        cmova   edx, r13d
        add     r12, rdx
        sub     r13d, edx
        call    .send
        cmp     dword [rbx+CN.gone], 0
        je      .piece
.sent:
        RESTORE r12, r13
        ret
.slow:
        call    seat_away
        push    rax
        push    rax
        mov     rsi, r12
        mov     edx, r13d
        call    .send
        pop     rdi
        pop     rdi
        RESTORE r12, r13
        jmp     seat_back
rs_flush.ret    equ send_now.ret

rs_str:                                 ; rdi = text, rsi = bytes
        SAVE    r12, r13, r14
        mov     r12, rdi
        mov     r13, rsi
        cmp     r13, OUT_ROOM
        jbe     .more
        call    rs_flush                ; that much goes out directly
.direct:
        mov     edx, 1 << 20
        cmp     r13, rdx
        cmovb   rdx, r13
        mov     r14, rdx
        mov     rsi, r12
        call    send_now
        add     r12, r14
        sub     r13, r14
        jnz     .direct
        jmp     .done
.more:
        test    r13, r13
        jz      .done
        mov     eax, [rbx+CN.olen]
        mov     r14d, OUT_ROOM
        sub     r14d, eax
        jz      .full
        cmp     r14, r13
        cmova   r14, r13
        lea     rdi, [rbx+CN.out+rax]
        mov     rsi, r12
        mov     ecx, r14d
        rep     movsb
        add     [rbx+CN.olen], r14d
        add     r12, r14
        sub     r13, r14
        jmp     .more
.full:
        call    rs_flush
        jmp     .more
.done:
        RESTORE r12, r13, r14
        ret

%macro RS 1+
        LSTR    rdi, esi, %1
        call    rs_str
%endmacro
%define CRLF 13, 10

rs_dec:                                 ; rdi = unsigned number
        mov     rax, rdi
        sub     rsp, 32
        lea     rdi, [rsp+32]
        mov     ecx, 10
        xor     esi, esi
.digit:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        inc     esi
        test    rax, rax
        jnz     .digit
        call    rs_str
        add     rsp, 32
        ret

section .rdata
; status: number, words for the first line, type of an error
%macro STATUS 3
        dw      %1
        db      %%b - %%a
%%a:    db      %2
%%b:    db      %%d - %%c
%%c:    db      %3
%%d:
%endmacro
status_table:
        STATUS  200, "OK", ""
        STATUS  204, "No Content", ""
        STATUS  400, "Bad Request", "invalid_request_error"
        STATUS  401, "Unauthorized", "authentication_error"
        STATUS  403, "Forbidden", "permission_error"
        STATUS  404, "Not Found", "not_found_error"
        STATUS  405, "Method Not Allowed", "invalid_request_error"
        STATUS  411, "Length Required", "invalid_request_error"
        STATUS  413, "Content Too Large", "invalid_request_error"
        STATUS  431, "Request Header Fields Too Large", "invalid_request_error"
        STATUS  501, "Not Implemented", "not_supported_error"
        STATUS  503, "Service Unavailable", "unavailable_error"
        STATUS  500, "Internal Server Error", "server_error"
        dw      0
section CODE

status_find:                            ; edi = status -> rax, edx = its words, r8, r9d = the type of the error
        lea     rcx, [status_table]
.next:
        movzx   eax, word [rcx]
        movzx   edx, byte [rcx+2]
        lea     r8, [rcx+rdx+3]
        movzx   r9d, byte [r8]
        inc     r8
        cmp     eax, edi
        je      .found
        cmp     eax, 500                ; the last one stands for all others
        je      .found
        lea     rcx, [r8+r9]
        jmp     .next
.found:
        lea     rax, [rcx+3]
        ret

rs_head:                                ; edi = status, rsi, edx = type of the content
        SAVE    r12, r13, r14
        mov     r12, rsi
        mov     r13d, edx
        mov     r14d, edi
        RS      "HTTP/1.1 "
        mov     edi, r14d
        call    rs_dec
        RS      " "
        mov     edi, r14d
        call    status_find
        mov     rdi, rax
        mov     esi, edx
        call    rs_str
        RS      CRLF, "Server: ", NAME, CRLF, "Connection: close", CRLF, "Cache-Control: no-cache", CRLF, \
                "X-Content-Type-Options: nosniff", CRLF, "Content-Type: "
        mov     rdi, r12
        mov     esi, r13d
        call    rs_str
        RS      CRLF
        mov     r12, [rbx+CN.origin]
        test    r12, r12
        jz      .ret
        RS      "Access-Control-Allow-Origin: "
        mov     rdi, r12
        mov     esi, [rbx+CN.origin_n]
        call    rs_str
        RS      CRLF, "Vary: Origin", CRLF
        cmp     dword [opt_cors_credentials], 0
        je      .ret
        RS      "Access-Control-Allow-Credentials: true", CRLF
.ret:
        RESTORE r12, r13, r14
        ret

; A whole answer.  edi = status, rsi, rdx = text value, rcx, r8d = type of the content.  Not with the desk
answer:
        cmp     qword [rbx+CN.many], 0
        jne     many_whole
        SAVE    r12, r13
        mov     r12, rsi
        mov     r13, rdx
        shr     r12, 32
        mov     rsi, rcx
        mov     edx, r8d
        call    rs_head
        RS      "Content-Length: "
        mov     rdi, r12
        call    rs_dec
        RS      CRLF, CRLF
        cmp     dword [rbx+CN.in], 'HEAD'
        je      .sent
        mov     rdi, r13
        mov     rsi, r12
        call    rs_str
.sent:
        call    rs_flush
        RESTORE r12, r13
        ret

answer_json:                            ; edi = status, rsi, rdx = text value
        LSTR    rcx, r8d, "application/json; charset=utf-8"
        jmp     answer

; {"error": ...} as a text.  edi = status, rsi, rdx = message; with the desk -> rax, rdx
error_text:
        SAVE    r12, r13, r14
        mov     r12, rsi
        mov     r13, rdx
        mov     r14d, edi
        SB_BEGIN
        PUT     '{'
        mov     rax, [rbx+CN.path]      ; the interface of Anthropic has a type for everything
        test    rax, rax
        jz      .usual
        mov     rcx, "/v1/mess"
        cmp     [rax], rcx
        jne     .usual
        PUT     '"type":"error",'
.usual:
        PUT     '"error":{"code":'
        mov     edi, r14d
        call    put_int
        PUT     ',"message":'
        mov     rsi, r12
        mov     rdx, r13
        call    json_text
        PUT     ',"type":"'
        mov     edi, r14d
        call    status_find
        mov     rdi, r8
        mov     esi, r9d
        call    put
        PUT     '"}}'
        SB_END
        RESTORE r12, r13, r14
        ret

; ERROR_ANSWER status, "text"      without the desk
%macro ERROR_ANSWER 2+
        LSTR    rsi, edx, %2
        mov     edi, %1
        call    answer_error
%endmacro
answer_error:                           ; edi = status, rsi, edx = message
        SAVE    r12, r13, r14
        mov     r12d, edi
        mov     r13, rsi
        mov     r14d, edx
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     edi, r12d
        mov     esi, r14d
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    error_text
        call    desk_leave
        mov     edi, r12d
        mov     rsi, rax
        call    answer_json
        RESTORE r12, r13, r14
        ret

; An error that try has caught: with the desk, which is given back.  The message is in err_text
answer_failed:
        SAVE    r12
        mov     r12d, [rbx+CN.status]
        test    r12d, r12d
        jnz     .status
        mov     r12d, 400
.status:
        lea     rax, [rbx+CN.arena]
        mov     [ar_now], rax
        mov     edi, r12d
        mov     esi, [err_len]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [err_text]
        call    error_text
        call    desk_leave
        mov     edi, r12d
        mov     rsi, rax
        call    answer_json
        RESTORE r12
        ret

stream_open:                            ; the head of a stream of events, once
        cmp     dword [rbx+CN.streaming], 0
        jne     .ret
        inc     dword [rbx+CN.streaming]
        cmp     qword [rbx+CN.many], 0
        jne     many_open
        LSTR    rsi, edx, "text/event-stream"
        mov     edi, 200
        call    rs_head
        RS      "X-Accel-Buffering: no", CRLF, CRLF
.ret:
        ret

event_send:                             ; rax, rdx = text: the data of one event
        mov     ecx, 1
        cmp     qword [rbx+CN.many], 0
        jne     events_send.many
        SAVE    rax, rdx
        call    stream_open
        RS      "data: "
        LSTR    rdi, esi, "data: "
        call    tape_add
        pop     rdi
        pop     rsi
        shr     rsi, 32
        call    rs_both
        LSTR    rdi, esi, 10, 10
        call    rs_both
        jmp     events_send.out
rs_both:                                ; rdi, rsi = text: for the connection and for its tape
        SAVE    rdi, rsi
        call    tape_add
        RESTORE rdi, rsi
        jmp     rs_str
events_send:                            ; rax, rdx = text: one event or several as they go over the line
        xor     ecx, ecx
        cmp     qword [rbx+CN.many], 0
        jne     .many
        SAVE    rax, rdx
        call    stream_open
        pop     rdi
        pop     rsi
        shr     rsi, 32
        call    rs_both
.out:
        call    plat_time_us
        mov     [stream_since], rax
        jmp     rs_flush
.many:
        call    many_event
        jmp     .out

; ---- receiving ---------------------------------------------------------

; Data of the request.  rdi = room, edx = bytes there are -> eax = bytes, 0 or less: it is over
cn_read:
        mov     eax, [rbx+CN.len]
        sub     eax, [rbx+CN.at]
        jz      .net
        cmp     eax, edx
        cmova   eax, edx
        mov     ecx, [rbx+CN.at]
        lea     rsi, [rbx+CN.in+rcx]
        add     [rbx+CN.at], eax
        mov     ecx, eax
        rep     movsb
        ret
.net:
        SAVE    r12, r13
        mov     r12, rdi
        mov     r13d, edx
        call    cn_late
        ja      .late
        mov     rsi, r12
        mov     edx, r13d
        mov     rdi, [rbx+CN.sock]
        call    plat_recv
        test    eax, eax
        jle     .came
        mov     ecx, eax
        shl     rcx, REQUEST_RATE
        add     [rbx+CN.deadline], rcx
.came:
        RESTORE r12, r13
        ret
.late:
        xor     eax, eax
        jmp     .came

cn_late:                                ; -> flags "above": the request has taken too long
        call    plat_time_us
        cmp     rax, [rbx+CN.deadline]
        ret

read_head:                              ; -> eax = 1: a head is there, and its first line is taken apart
        call    plat_time_us
        add     rax, REQUEST_TIME
        mov     [rbx+CN.deadline], rax
.read:
        call    cn_late                 ; (every read gives up after a while, but not a row of them)
        ja      .none
        mov     eax, [rbx+CN.len]
        mov     edx, HEAD_MAX
        sub     edx, eax
        jz      .large
        mov     rdi, [rbx+CN.sock]
        lea     rsi, [rbx+CN.in+rax]
        call    plat_recv
        test    eax, eax
        jle     .none                   ; hung up, or silent for too long
        mov     ecx, [rbx+CN.len]
        add     [rbx+CN.len], eax
        sub     ecx, 3
        jns     .scan
        xor     ecx, ecx
.scan:                                  ; is the empty line after the head there?
        lea     edx, [rcx+4]
        cmp     edx, [rbx+CN.len]
        ja      .read
        cmp     dword [rbx+CN.in+rcx], 0x0A0D0A0D
        je      .head
        inc     ecx
        jmp     .scan
.head:
        mov     [rbx+CN.head], edx
        mov     [rbx+CN.at], edx
        lea     rsi, [rbx+CN.in]        ; METHOD /path?query HTTP/1.1
.method:
        lodsb
        cmp     al, 32
        ja      .method
        jb      .none
        mov     [rbx+CN.path], rsi
        lea     rax, [no_text_here]
        mov     [rbx+CN.query], rax
.path:
        lodsb
        cmp     al, '?'
        je      .query
        cmp     al, 32
        ja      .path
        jb      .none
        jmp     .end
.query:
        mov     byte [rsi-1], 0
        mov     [rbx+CN.query], rsi
.query_next:
        lodsb
        cmp     al, 32
        ja      .query_next
        jb      .none
.end:
        mov     byte [rsi-1], 0
        ; A body that nobody reads must still be taken from the connection, or closing it can lose the answer
        LSTR    rdi, esi, "transfer-encoding:"
        call    header
        test    rax, rax
        jnz     .body
        LSTR    rdi, esi, "content-length:"
        call    header
        test    rax, rax
        jz      .first_line
        cmp     byte [rax], '0'
        je      .first_line
.body:
        mov     dword [rbx+CN.unread], 1
.first_line:
        mov     eax, 1
        ret
.large:
        mov     dword [rbx+CN.unread], 1
        ERROR_ANSWER 431, "the head of the request is too long"
.none:
        xor     eax, eax
        ret
section .rdata
no_text_here:   db 0
section CODE

; A line of the head.  rdi, esi = its name in small letters, with the colon
; -> rax = what it says (0 = there is no such line), edx = bytes
header:
        lea     r8, [rbx+CN.in]
        mov     r9d, [rbx+CN.head]
        add     r9, r8
.line:
        cmp     r8, r9
        jae     .none
        inc     r8
        cmp     byte [r8-1], 10
        jne     .line
        lea     rax, [r8+rsi]
        cmp     rax, r9
        ja      .none
        xor     ecx, ecx
.same:
        movzx   eax, byte [r8+rcx]
        lea     edx, [rax-'A']
        cmp     edx, 25
        ja      .small
        add     eax, 32
.small:
        cmp     al, [rdi+rcx]
        jne     .line
        inc     ecx
        cmp     ecx, esi
        jb      .same
        lea     rax, [r8+rcx]
.space:
        cmp     byte [rax], ' '
        jne     .value
        inc     rax
        jmp     .space
.value:
        xor     edx, edx
.until:                                 ; the head ends with a line end
        cmp     byte [rax+rdx], 32
        jb      .ret
        inc     edx
        jmp     .until
.none:
        xor     eax, eax
        xor     edx, edx
.ret:
        ret

%macro HEADER 1
        LSTR    rdi, esi, %1
        call    header
%endmacro

body_room:                              ; rdi = bytes: that much memory for the body, what is there moves along
        SAVE    r12
        add     rdi, 16
        call    plat_alloc
        mov     r12, rax
        mov     rdi, rax
        mov     rsi, [rbx+CN.body]
        mov     rcx, [rbx+CN.body_n]
        rep     movsb
        mov     rdi, [rbx+CN.body]
        mov     [rbx+CN.body], r12
        test    rdi, rdi
        jz      .ret
        call    plat_free
.ret:
        RESTORE r12
        ret

read_body:                              ; -> eax = 1: it is in .body, .body_n; 0: there was an answer already
        SAVE    r12, r13, r14
        mov     dword [rbx+CN.unread], 1
        HEADER  "transfer-encoding:"
        test    rax, rax
        jz      .length
        cmp     dword [rax], 'chun'
        je      .chunks
.length:
        HEADER  "content-length:"
        xor     r12d, r12d
        test    rax, rax
        jz      .known
        mov     rdi, rax
        call    parse_dec
        test    edx, edx
        jz      .no_length
        mov     r12, rax
.known:
        cmp     r12, BODY_MAX
        ja      .large
        mov     rdi, r12
        call    body_room
        call    .go_on
.more:
        mov     rdx, r12
        sub     rdx, [rbx+CN.body_n]
        jz      .complete
        mov     rdi, [rbx+CN.body]
        add     rdi, [rbx+CN.body_n]
        call    cn_read
        test    eax, eax
        jle     .none
        add     [rbx+CN.body_n], rax
        jmp     .more
.complete:
        mov     dword [rbx+CN.unread], 0
        mov     eax, 1
        jmp     .ret

.chunks:                                ; pieces, each with its length as a line in front of it
        mov     r12d, 65536             ; room there is
        mov     rdi, r12
        call    body_room
        call    .go_on
.chunk:
        xor     r13d, r13d              ; its length
        xor     r14d, r14d              ; digits
.hex:
        call    .byte
        js      .none
        cmp     eax, 13
        je      .hex
        cmp     eax, 10
        je      .hex_end
        cmp     eax, ';'
        je      .hex_rest
        or      eax, 32
        sub     eax, '0'
        cmp     eax, 9
        jbe     .hex_digit
        sub     eax, 'a'-'0'-10
        cmp     eax, 15
        ja      .no_length
.hex_digit:
        shl     r13, 4
        or      r13, rax
        inc     r14d
        cmp     r14d, 8
        ja      .large
        jmp     .hex
.hex_rest:                              ; what else stands in the line
        call    .byte
        js      .none
        cmp     eax, 10
        jne     .hex_rest
.hex_end:
        test    r14d, r14d
        jz      .hex                    ; the end of the line of the chunk before
        test    r13, r13
        jz      .trailer
        mov     rax, [rbx+CN.body_n]
        add     rax, r13
        cmp     rax, BODY_MAX
        ja      .large
        cmp     rax, r12
        jbe     .chunk_data
        lea     r12, [rax*2]
        mov     rdi, r12
        call    body_room
.chunk_data:
        mov     rdi, [rbx+CN.body]
        add     rdi, [rbx+CN.body_n]
        mov     edx, r13d
        call    cn_read
        test    eax, eax
        jle     .none
        add     [rbx+CN.body_n], rax
        sub     r13, rax
        jnz     .chunk_data
        jmp     .chunk
.trailer:                               ; lines up to an empty one
        xor     r14d, r14d
.trailer_next:
        call    .byte
        js      .complete
        cmp     eax, 13
        je      .trailer_next
        cmp     eax, 10
        je      .trailer_line
        inc     r14d
        jmp     .trailer_next
.trailer_line:
        test    r14d, r14d
        jnz     .trailer
        jmp     .complete

.byte:                                  ; -> eax = the next one, SF set: there is none
        push    0
        mov     rdi, rsp
        mov     edx, 1
        call    cn_read
        pop     rcx
        test    eax, eax
        jle     .no_byte
        movzx   eax, cl
        test    eax, eax
        ret
.no_byte:
        or      eax, -1
        ret
.go_on:                                 ; some clients ask first whether they may send it
        HEADER  "expect:"
        test    rax, rax
        jz      .go_ret
        RS      "HTTP/1.1 100 Continue", CRLF, CRLF
        call    rs_flush
.go_ret:
        ret
.no_length:
        ERROR_ANSWER 411, "the length of the request is missing"
        jmp     .none
.large:
        ERROR_ANSWER 413, "the request is too long"
.none:
        xor     eax, eax
.ret:
        RESTORE r12, r13, r14
        ret

read_json:                              ; the body as an object -> .json, eax = 1; 0: there was an answer already
        call    read_body
        test    eax, eax
        jz      .ret
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rdi, [rbx+CN.body]
        mov     rsi, [rbx+CN.body_n]
        call    json_read
        call    desk_leave
        mov     [rbx+CN.json], rdx
        mov     [rbx+CN.json_kind], rax
        cmp     eax, V_DICT
        je      .good
        cmp     eax, V_LIST
        jne     .bad
        cmp     dword [rbx+CN.lists], 0
        je      .bad
.good:
        mov     eax, 1
        ret
.bad:
        ERROR_ANSWER 400, "the request must be a JSON object"
        xor     eax, eax
.ret:
        ret

; A value in the query: ?name=value&...  rdi, ecx = name; with the desk
; -> rax, rdx = it as a text that ends in 0, V_UNDEF = it is not there
query_get:
        SAVE    r12, r13, r14
        mov     r12, rdi
        mov     r13d, ecx
        mov     r14, [rbx+CN.query]
.next:
        cmp     byte [r14], 0
        je      .none
        mov     rdi, r12
        mov     rsi, r14
        mov     ecx, r13d
        repe    cmpsb
        jne     .skip
        cmp     byte [rsi], '='
        je      .value
.skip:
        mov     al, [r14]
        test    al, al
        jz      .none
        inc     r14
        cmp     al, '&'
        jne     .skip
        jmp     .next
.value:
        lea     r14, [rsi+1]
        SB_BEGIN
.char:
        movzx   edi, byte [r14]
        test    edi, edi
        jz      .value_end
        cmp     edi, '&'
        je      .value_end
        inc     r14
        cmp     edi, '+'
        je      .blank
        cmp     edi, '%'
        jne     .put
        movzx   eax, byte [r14]
        call    .hex
        js      .put
        shl     eax, 4
        mov     ecx, eax
        movzx   eax, byte [r14+1]
        call    .hex
        js      .put
        lea     edi, [rcx+rax]
        add     r14, 2
        jmp     .put
.blank:
        mov     edi, ' '
.put:
        call    put_char
        jmp     .char
.value_end:
        xor     edi, edi                ; a 0 behind it, which does not count
        call    put_char
        dec     qword [sb_n]
        SB_END
        jmp     .ret
.none:
        xor     eax, eax
        xor     edx, edx
.ret:
        RESTORE r12, r13, r14
        ret
.hex:                                   ; eax = digit -> its value, SF set: it is none; ecx, edi kept
        sub     eax, '0'
        cmp     eax, 9
        jbe     .hex_ret
        or      eax, 32
        sub     eax, 'a'-'0'
        cmp     eax, 5
        ja      .hex_bad
        add     eax, 10
.hex_ret:
        test    eax, eax
        ret
.hex_bad:
        or      eax, -1
        ret

%macro QUERY 1
        LSTR    rdi, ecx, %1
        call    query_get
%endmacro

; ---- who asks? ---------------------------------------------------------
;
; A page of any site can send requests to this computer too: the browser then names that
; site in Origin.  And a site can give its own name the address 127.0.0.1: then its name
; stands in Host.  Both are refused, unless there is a key that such a page does not know.

section .rdata
home_names:     NAMES   "localhost", "127.0.0.1", "[::1]"
near_ends:      NAMES   ".local", ".lan", ".home", ".internal", ".localhost", ".localdomain"
section CODE

host_end:                               ; rdi, esi = host, perhaps with a port -> esi = bytes without it
        xor     ecx, ecx
        cmp     esi, ecx
        je      .ret
        cmp     byte [rdi], '['
        jne     .next
.bracket:
        cmp     ecx, esi
        jae     .ret
        inc     ecx
        cmp     byte [rdi+rcx-1], ']'
        jne     .bracket
        mov     esi, ecx
.ret:
        ret
.next:
        cmp     ecx, esi
        jae     .ret
        cmp     byte [rdi+rcx], ':'
        je      .port
        inc     ecx
        jmp     .next
.port:
        mov     esi, ecx
        ret

is_home:                                ; rdi, esi = host -> ZF set: this computer itself; rdi, esi kept
        lea     r8, [home_names]
.next:
        movzx   ecx, byte [r8]
        test    ecx, ecx
        jz      .no
        lea     rdx, [r8+1]
        lea     r8, [rdx+rcx]
        cmp     ecx, esi
        jne     .next
        push    rdi
        push    rsi
        call    str_eq
        pop     rsi
        pop     rdi
        jne     .next
        ret
.no:
        or      ecx, 1
        ret

host_ok:                                ; rdi, esi = host without port -> ZF set: a name of this computer
        test    esi, esi
        jz      .yes
        cmp     dword [api_key_set], 0
        jne     .yes
        call    is_home
        je      .yes
        mov     rdx, [opt_host]
        test    rdx, rdx
        jz      .no                     ; only this computer is served
        SAVE    rdi, rsi
        mov     rdi, rdx
        call    str_len
        RESTORE rdi, rsi
        mov     ecx, eax
        SAVE    rdi, rsi
        call    str_eq
        RESTORE rdi, rsi
        je      .ret
        cmp     dword [serve_home], 0
        jne     .no
        cmp     byte [rdi], '['         ; an address of the network cannot be the name of a site,
        je      .ret
        xor     ecx, ecx
        xor     edx, edx                ; letters, points
        xor     r8d, r8d
.letter:
        movzx   eax, byte [rdi+rcx]
        cmp     eax, '.'
        jne     .digit
        inc     r8d
        jmp     .letter_next
.digit:
        sub     eax, '0'
        cmp     eax, 9
        jbe     .letter_next
        inc     edx
.letter_next:
        inc     ecx
        cmp     ecx, esi
        jb      .letter
        test    edx, edx
        jz      .ret
        test    r8d, r8d                ; nor a name without a point,
        jz      .ret
        lea     r8, [near_ends]         ; nor one of these
.end_next:
        movzx   ecx, byte [r8]
        test    ecx, ecx
        jz      .no
        lea     rdx, [r8+1]
        lea     r8, [rdx+rcx]
        cmp     esi, ecx
        jb      .end_next
        SAVE    rdi, rsi
        add     rdi, rsi
        sub     rdi, rcx
        mov     esi, ecx
        call    str_eq
        RESTORE rdi, rsi
        jne     .end_next
.ret:
        ret
.yes:
        cmp     eax, eax
        ret
.no:
        or      ecx, 1
        ret

who_asks:                               ; -> ZF set: somebody who may
        SAVE    r12, r13, r14
        HEADER  "host:"
        mov     rdi, rax
        mov     esi, edx
        call    host_end
        mov     r12, rdi
        mov     r13d, esi
        call    host_ok
        jne     .ret
        HEADER  "origin:"
        test    rax, rax
        jz      .yes
        mov     r14, rax
        mov     [rbx+CN.origin_n], edx
        cmp     qword [opt_cors_origins], 0
        je      .usual
        mov     rdi, rax                ; --cors-origins: a list, * = every page, localhost = as without it
        mov     esi, edx
        call    origin_listed
        je      .good
        cmp     ecx, 1
        jne     .no
        mov     rax, r14
        mov     edx, [rbx+CN.origin_n]
.usual:
        cmp     dword [api_key_set], 0  ; the key decides
        jne     .good
        lea     ecx, [rdx-3]            ; "null" and the like: somebody hides
        test    ecx, ecx
        jle     .no
.scheme:
        cmp     byte [rax], ':'
        jne     .scheme_next
        cmp     word [rax+1], '//'
        je      .host
.scheme_next:
        inc     rax
        dec     ecx
        jnz     .scheme
        jmp     .no
.host:
        lea     rdi, [rax+3]
        mov     esi, ecx
        call    host_end
        call    is_home                 ; pages of programs on this computer
        je      .good
        mov     rdx, r12                ; or our own, under the name that was used
        mov     ecx, r13d
        call    str_eq
        jne     .ret
.good:
        mov     [rbx+CN.origin], r14
.yes:
        cmp     eax, eax
.ret:
        RESTORE r12, r13, r14
        ret
.no:
        or      eax, 1
        jmp     .ret

section .bss
api_key_set     resd 1                  ; 1 = --api-key was given
serve_home      resd 1                  ; 1 = only this computer can reach the server
section CODE

origin_listed:                          ; rdi, esi = the origin -> ZF set: --cors-origins has it; else ecx = 1: it says localhost
        SAVE    r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     r14, [opt_cors_origins]
        xor     r15d, r15d              ; "localhost" is in the list
.entry:
        xor     ecx, ecx
.length:
        mov     al, [r14+rcx]
        test    al, al
        jz      .there
        cmp     al, ','
        je      .there
        inc     ecx
        jmp     .length
.there:
        cmp     ecx, 1
        jne     .words
        cmp     byte [r14], '*'
        je      .yes
.words:
        cmp     ecx, 9
        jne     .same
        cmp     dword [r14], 'loca'
        jne     .same
        cmp     dword [r14+4], 'lhos'
        jne     .same
        mov     r15d, 1
.same:
        push    rcx
        push    rcx
        mov     rdi, r14
        mov     esi, ecx
        mov     rdx, r12
        mov     ecx, r13d
        call    str_eq
        pop     rcx
        pop     rcx
        je      .ret
        cmp     byte [r14+rcx], 0
        lea     r14, [r14+rcx+1]
        jne     .entry
        mov     ecx, r15d
        or      eax, 1
        jmp     .ret
.yes:
        cmp     eax, eax
.ret:
        RESTORE r12, r13, r14, r15
        ret

key_ok:                                 ; -> ZF set: the key of the request is one of ours, or there is none
        cmp     dword [api_key_set], 0
        je      .ret
        SAVE    r12, r13, r14
        HEADER  "authorization:"
        test    rax, rax
        jz      .other
        mov     ecx, [rax]
        or      ecx, 0x20202020
        cmp     ecx, 'bear'
        jne     .other
        sub     edx, 7
        jle     .no
        add     rax, 7
        jmp     .key
.other:
        HEADER  "x-api-key:"
        test    rax, rax
        jz      .no
.key:
        mov     r12, rax
        mov     r13d, edx
        mov     r14, [opt_api_key]      ; one, or several with commas between them
.next:
        xor     ecx, ecx
.length:
        mov     al, [r14+rcx]
        test    al, al
        jz      .compare
        cmp     al, ','
        je      .compare
        inc     ecx
        jmp     .length
.compare:
        cmp     ecx, r13d
        jne     .skip
        test    ecx, ecx
        jz      .skip
        xor     edx, edx                ; always all of it: the time must not tell how much is right
        mov     r8d, ecx
.byte:
        mov     al, [r14+r8-1]
        xor     al, [r12+r8-1]
        or      dl, al
        dec     r8d
        jnz     .byte
        test    dl, dl
        jz      .done
.skip:
        cmp     byte [r14+rcx], 0
        lea     r14, [r14+rcx+1]
        jne     .next
.no:
        or      eax, 1
.done:
        RESTORE r12, r13, r14
.ret:
        ret

; ---- a connection ------------------------------------------------------

connection:                             ; a thread begins here, rcx = the socket
        mov     r12, rcx
        xor     r13d, r13d
        btr     r12, 63                 ; set by the loop that accepts: one too many
        setc    r13b
        call    set_float_mode
        mov     edi, CN_size
        call    plat_alloc
        mov     rbx, rax
        mov     [rbx+CN.sock], r12
        call    read_head
        test    eax, eax
        jz      .over
        test    r13d, r13d
        jnz     .refuse
        call    route
.over:
        call    rs_flush
        call    tape_end
        cmp     dword [rbx+CN.unread], 0
        je      .hang_up
        mov     rdi, [rbx+CN.sock]      ; else the answer could be lost: somebody is still sending
        call    plat_no_more
        mov     r12d, 1024
        call    plat_time_us
        add     rax, REQUEST_TIME
        mov     [rbx+CN.deadline], rax
.drain:
        call    cn_late
        ja      .hang_up
        mov     rdi, [rbx+CN.sock]
        lea     rsi, [rbx+CN.in]
        mov     edx, HEAD_MAX
        call    plat_recv
        test    eax, eax
        jle     .hang_up
        dec     r12d
        jnz     .drain
        jmp     .hang_up
.refuse:
        mov     dword [rbx+CN.unread], 1
        VTEXT   '{"error":{"code":503,"message":"too many connections at once, try again","type":"unavailable_error"}}'
        mov     rsi, rax
        mov     edi, 503
        call    answer_json
        jmp     .over
.hang_up:
        mov     rdi, [rbx+CN.sock]
        call    plat_hangup
        lea     rdi, [rbx+CN.arena]
        call    ar_free
        lea     rdi, [rbx+CN.scratch]
        call    ar_free
        mov     rdi, [rbx+CN.body]
        test    rdi, rdi
        jz      .no_body
        call    plat_free
.no_body:
        mov     rdi, rbx
        call    plat_free
        lock dec dword [conn_count]
        jmp     plat_thread_end

; ROUTE method, "/path", function, flags
R_OPEN          equ 1                   ; no key is needed
R_JSON          equ 2                   ; the body is an object: .json
R_DESK          equ 4                   ; the function runs with the desk; rax, rdx = the answer as JSON
R_FRONT         equ 8                   ; more can follow this path
R_LIST          equ 16                  ; with R_JSON: the body can be a list
%macro ROUTE 4
        dd      %1, %3, %4
        db      %2, 0
%endmacro

route:
        SAVE    r12, r13, r14
        call    who_asks
        je      .allowed
        ERROR_ANSWER 403, "requests from other sites are refused; start the server with --api-key to allow them"
        jmp     .ret
.allowed:
        cmp     dword [rbx+CN.in], 'OPTI'
        je      .options
        lea     r12, [route_table]
        xor     r14d, r14d              ; 1 = the path is known
.next:
        mov     r13d, [r12]
        test    r13d, r13d
        jz      .unknown
        lea     rdi, [r12+12]
        mov     rsi, [rbx+CN.path]
.byte:
        mov     al, [rdi]
        cmp     al, [rsi]
        jne     .other
        inc     rdi
        inc     rsi
        test    al, al
        jnz     .byte
.whole:
        mov     r14d, 1
        mov     eax, [rbx+CN.in]
        cmp     eax, r13d
        je      .found
        cmp     eax, 'HEAD'             ; as GET, the answer stops before the body
        jne     .path_end
        cmp     r13d, 'GET '
        je      .found
        jmp     .path_end
.other:
        test    al, al
        jnz     .rest
        test    dword [r12+8], R_FRONT
        jz      .path_end
        inc     rdi
        jmp     .whole
.rest:
        cmp     byte [rdi], 0
        je      .path_end
        inc     rdi
        jmp     .other
.path_end:
        cmp     byte [rdi-1], 0
        je      .step
        inc     rdi
.step:
        mov     r12, rdi
        jmp     .next
.unknown:
        test    r14d, r14d
        jnz     .method
        ERROR_ANSWER 404, "there is nothing at this address"
        jmp     .ret
.method:
        ERROR_ANSWER 405, "this address does not know that method"
        jmp     .ret
.options:                               ; a page asks what it may do
        mov     edi, 204
        LSTR    rsi, edx, "text/plain"
        call    rs_head
        RS      "Access-Control-Allow-Methods: "
        mov     rdi, [opt_cors_methods]
        test    rdi, rdi
        jz      .methods
        call    str_len
        mov     esi, eax
        mov     rdi, [opt_cors_methods]
        call    rs_str
        jmp     .headers
.methods:
        RS      "GET, POST, DELETE, OPTIONS"
.headers:
        RS      CRLF, "Access-Control-Allow-Headers: "
        mov     rdi, [opt_cors_headers]
        test    rdi, rdi
        jz      .asked
        call    str_len
        mov     esi, eax
        mov     rdi, [opt_cors_headers]
        call    rs_str
        jmp     .options_end
.asked:
        HEADER  "access-control-request-headers:"
        test    rax, rax
        jz      .any
        mov     rdi, rax
        mov     esi, edx
        call    rs_str
        jmp     .options_end
.any:
        RS      "*"
.options_end:
        RS      CRLF, "Access-Control-Max-Age: 600", CRLF, CRLF
        jmp     .ret
.found:
        test    dword [r12+8], R_OPEN
        jnz     .key_ok
        call    key_ok
        je      .key_ok
        mov     dword [rbx+CN.unread], 1
        ERROR_ANSWER 401, "a valid API key is needed"
        jmp     .ret
.key_ok:
        test    dword [r12+8], R_JSON
        jz      .run
        mov     eax, [r12+8]
        and     eax, R_LIST
        mov     [rbx+CN.lists], rax
        call    read_json
        test    eax, eax
        jz      .ret
.run:
        call    plat_time_us
        mov     [rbx+CN.came], rax
        mov     r13d, [r12+4]
        lea     rax, [image_base]
        add     r13, rax
        test    dword [r12+8], R_DESK
        jnz     .desk
        call    r13
        jmp     .ret
.desk:
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rax, r13
        mov     rdi, [rbx+CN.json]
        call    try
        test    ecx, ecx
        jz      .failed
        call    desk_leave
        mov     rsi, rax
        mov     edi, [rbx+CN.status]
        test    edi, edi
        jnz     .status
        mov     edi, 200
.status:
        call    answer_json
        jmp     .ret
.failed:
        call    answer_failed
.ret:
        RESTORE r12, r13, r14
        ret
