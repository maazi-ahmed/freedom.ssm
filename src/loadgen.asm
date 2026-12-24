; ======================================================================
; loadgen.asm - "freedom bench --serve": how much a server does when many
; ask at once.  --serve alone or "--serve own" starts our server in this
; program, "--serve http://HOST:PORT" asks one that runs (ours, the one
; of llama.cpp or vLLM).  For every number of --clients so many threads
; send requests to /v1/completions, one after the other, and measure.
; ======================================================================

LG_CLIENTS_MOST equ 256
LG_REQUESTS     equ 4096                ; of one level
LG_GAPS         equ 1 << 20             ; times between two pieces of a reply
LG_RX           equ 1 << 17
LG_LINE         equ 1 << 16

struc LR                                ; a request
  .first        resd 1                  ; microseconds until the first piece
  .tokens       resd 1                  ; that were written
  .read         resd 1                  ; that were read
  .ok           resd 1
endstruc

struc LT                                ; a client
  .request      resq 1                  ; what it sends
  .rx           resq 1                  ; what has come
  .line         resq 1                  ; the line that is being put together
  .socket       resq 1
  .number       resd 1                  ; of the request
  .used         resd 1                  ; bytes in .line
  .chunked      resd 1
  .left         resq 1                  ; bytes of the chunk that are still to come
  .size_line    resd 1                  ; 1 = the line with the size of a chunk is read
  .size         resq 1
  .status       resd 1                  ; of the answer, 0 = not yet known
  .head         resd 1                  ; 1 = the head is over
  .events       resd 1
  .sent         resq 1                  ; when
  .last         resq 1                  ; when the last piece came
endstruc

section .bss
        alignb  8
lg_url          resq 1                  ; the word after --serve
opt_clients     resq 1                  ; --clients
opt_requests    resd 1                  ; --requests: of every level
lg_ip           resd 1
lg_port         resd 1
lg_own          resd 1
lg_path         resq 1                  ; of the model, for our own server
lg_name         resq 1
lg_host         resb 256                ; HOST:PORT, for the head of a request
lg_model        resb 512                ; what the server calls its model
lg_vocab        resd 1
lg_prompt       resd 1                  ; tokens of a prompt
lg_reply        resd 1                  ; and of a reply
lg_total        resd 1                  ; requests of this level
lg_next         resd 1
lg_done         resd 1                  ; clients that are done
lg_gaps_n       resd 1
lg_failed       resd 1
lg_why          resb 512                ; what the first failure said
lg_why_set      resd 1
lg_levels       resd BL_MOST
lg_levels_n     resd 1
lg_rows         resd 1
lg_wall         resq 1                  ; microseconds of this level
lg_first_req    resd 1                  ; how many of the level, for the sort
lg_values       resd 16                 ; what a row shows, as doubles
lg_recs         resb LR_size * LG_REQUESTS
lg_firsts       resd LG_REQUESTS
lg_gaps         resd LG_GAPS
section CODE

; a word after --serve: rdi = the text
lg_word:
        mov     [lg_url], rdi
        ret

; ---- what is asked --------------------------------------------------------

lg_run:
        mov     rsi, [opt_prompt]
        lea     rdi, [bn_p]
        mov     edx, [opt_read]
        call    numbers
        mov     eax, [bn_p]
        mov     [lg_prompt], eax
        mov     rsi, [bl_predict]
        lea     rdi, [bn_n]
        mov     edx, 128
        call    numbers
        mov     eax, [bn_n]
        mov     [lg_reply], eax
        cmp     dword [lg_prompt], 1
        jl      .bad_length
        cmp     dword [lg_prompt], 100000
        jg      .bad_length
        cmp     dword [lg_reply], 1
        jl      .bad_length
        mov     rsi, [opt_clients]
        lea     rdi, [lg_levels]
        mov     edx, 1
        call    numbers
        mov     [lg_levels_n], eax
        call    bench_form
        mov     dword [lg_vocab], 30000

        mov     rdi, [lg_url]
        test    rdi, rdi
        jz      .own
        cmp     dword [rdi], 'own'
        je      .own
        call    lg_address
        jmp     .there
.bad_length:
        DIE     "bench --serve needs -p and -n of 1 token or more"
.own:
        mov     rax, [opt_model]
        or      rax, [opt_hf]
        jnz     .has_model
        DIE     "bench --serve own needs a model: freedom bench MODEL --serve own"
.has_model:
        call    model_wanted
        mov     [lg_path], rax
        mov     [lg_name], rdx
        call    lg_start
.there:
        ; wait until it answers, and learn what it serves
        xor     ebx, ebx
.health:
        lea     rdi, [w_health]
        call    lg_get                  ; -> eax = status
        cmp     eax, 200
        je      .up
        mov     edi, 50
        call    plat_sleep
        inc     ebx
        mov     eax, 12000              ; ten minutes for a large model
        cmp     dword [lg_own], 0
        jne     .patience
        mov     eax, 100
.patience:
        cmp     ebx, eax
        jb      .health
        DIE     "bench --serve: the server does not answer"
.up:
        call    lg_learn
        ; one request to begin with, not counted
        mov     dword [lg_total], 1
        mov     edi, 1
        call    lg_level
        cmp     dword [lg_failed], 0
        je      .warm
        call    log_on
        PRINT   "bench --serve: the server refuses the requests: "
        lea     rdi, [lg_why]
        call    out_z
        PRINT   10
        call    log_off
        mov     edi, 1
        jmp     plat_exit
.warm:
        xor     r12d, r12d              ; level
.level:
        lea     rax, [lg_levels]
        mov     r13d, [rax+r12*4]
        cmp     r13d, 1
        jge     .least
        mov     r13d, 1
.least:
        cmp     r13d, LG_CLIENTS_MOST
        jle     .most
        mov     r13d, LG_CLIENTS_MOST
.most:
        mov     eax, [opt_requests]
        test    eax, eax
        jg      .said
        lea     eax, [r13*2]            ; two for every client, eight at least
        cmp     eax, 8
        jge     .said
        mov     eax, 8
.said:
        cmp     eax, LG_REQUESTS
        jle     .fits
        mov     eax, LG_REQUESTS
.fits:
        mov     [lg_total], eax
        mov     edi, r13d
        call    lg_level
        mov     edi, r13d
        call    lg_row
        inc     r12d
        cmp     r12d, [lg_levels_n]
        jb      .level
        call    lg_foot
        xor     edi, edi
        jmp     plat_exit

lg_address:                             ; rdi = "http://127.0.0.1:8080"
        SAVE    rbx, r12
        mov     rbx, rdi
        cmp     dword [rbx], 'http'
        jne     .bad
        cmp     word [rbx+4], ':/'
        jne     .bad
        cmp     byte [rbx+6], '/'
        jne     .bad
        add     rbx, 7
        lea     rdi, [lg_host]
        xor     ecx, ecx
        mov     r12d, -1                ; where the port begins
.copy:
        mov     al, [rbx+rcx]
        test    al, al
        jz      .copied
        cmp     al, '/'
        je      .copied
        cmp     al, ':'
        jne     .keep
        mov     r12d, ecx
.keep:
        mov     [rdi+rcx], al
        inc     ecx
        cmp     ecx, 250
        jb      .copy
.copied:
        mov     byte [rdi+rcx], 0
        mov     eax, 80
        cmp     r12d, 0
        jl      .port
        push    rdi
        lea     rdi, [rdi+r12+1]
        call    parse_dec
        pop     rdi
        test    edx, edx
        jz      .bad
        mov     byte [rdi+r12], 0
.port:
        mov     [lg_port], eax
        push    rdi
        call    address_read
        pop     rdi
        jz      .bad
        mov     [lg_ip], eax
        cmp     r12d, 0
        jl      .done
        mov     byte [rdi+r12], ':'
.done:
        RESTORE rbx, r12
        ret
.bad:
        DIE     "--serve needs own or http://ADDRESS:PORT (a number or localhost, no https)"

; ---- our own server, in this program ----------------------------------------

lg_start:
        SAVE    rbx
        mov     dword [lg_own], 1
        mov     dword [lg_ip], 0x0100007F
        mov     eax, [opt_port]
        test    eax, eax
        jnz     .port
        call    plat_time_us
        xor     edx, edx
        mov     ecx, 20000
        div     rcx
        lea     eax, [rdx+20000]
        mov     [opt_port], eax
.port:
        mov     [lg_port], eax
        mov     ebx, eax
        lea     rdi, [lg_host]
        LSTR    rsi, edx, "127.0.0.1:"
        mov     ecx, edx
        rep     movsb
        mov     eax, ebx
        call    lg_number
        mov     byte [rdi], 0
        mov     dword [opt_open], 0
        mov     dword [opt_bench], 0    ; from here on the program is a server
        lea     rdi, [lg_server]
        xor     esi, esi
        call    plat_thread
        test    eax, eax
        jnz     .ret
        DIE     "bench --serve own cannot start a thread here; start freedom serve and give its address"
.ret:
        RESTORE rbx
        ret

lg_server:                              ; a thread begins here
        call    set_float_mode
        mov     rdi, [lg_path]
        mov     rsi, [lg_name]
        jmp     serve

lg_number:                              ; eax = a number, written at rdi
        xor     ecx, ecx
        mov     r8d, 10
.digit:
        xor     edx, edx
        div     r8d
        add     edx, '0'
        push    rdx
        inc     ecx
        test    eax, eax
        jnz     .digit
.write:
        pop     rax
        stosb
        dec     ecx
        jnz     .write
        ret

lg_text:                                ; rsi = text ending in 0, to rdi
.next:
        mov     al, [rsi]
        test    al, al
        jz      .ret
        mov     [rdi], al
        inc     rsi
        inc     rdi
        jmp     .next
.ret:
        ret

%macro LGPUT 1+                         ; text to rdi
        LSTR    rsi, edx, %1
        mov     ecx, edx
        rep     movsb
%endmacro

; ---- short questions --------------------------------------------------------

section .bss
lg_short        resb 1 << 16            ; the answer to one
lg_short_n      resd 1
section CODE

lg_get:                                 ; rdi = a path ending in 0 -> eax = status, 0 = no answer
        SAVE    rbx, r12, r13
        sub     rsp, 1536
        mov     r12, rdi
        xor     r13d, r13d
        mov     edi, [lg_ip]
        mov     esi, [lg_port]
        call    plat_connect
        cmp     rax, -1
        je      .none
        mov     rbx, rax
        mov     rdi, rsp
        LGPUT   "GET "
        mov     rsi, r12
        call    lg_text
        LGPUT   " HTTP/1.1", 13, 10, "Connection: close", 13, 10, "Host: "
        lea     rsi, [lg_host]
        call    lg_text
        call    lg_key
        LGPUT   13, 10, 13, 10
        mov     rdx, rdi
        sub     rdx, rsp
        mov     rsi, rsp
        mov     rdi, rbx
        call    plat_send
        xor     r12d, r12d              ; bytes
.more:
        mov     edx, (1 << 16) - 1
        sub     edx, r12d
        jz      .full
        lea     rsi, [lg_short]
        add     rsi, r12
        mov     rdi, rbx
        call    plat_recv
        test    eax, eax
        jle     .full
        add     r12d, eax
        jmp     .more
.full:
        lea     rax, [lg_short]
        mov     byte [rax+r12], 0
        mov     [lg_short_n], r12d
        mov     rdi, rbx
        call    plat_hangup
        cmp     r12d, 12
        jb      .none
        lea     rdi, [lg_short+9]
        call    parse_dec
        mov     r13d, eax
.none:
        mov     eax, r13d
        add     rsp, 1536
        RESTORE rbx, r12, r13
        ret

lg_key:                                 ; the head line with --api-key, at rdi
        mov     rsi, [opt_api_key]
        test    rsi, rsi
        jz      .ret
        push    rsi
        LGPUT   13, 10, "Authorization: Bearer "
        pop     rsi
.next:
        mov     al, [rsi]
        cmp     al, ','
        je      .ret
        cmp     al, 0
        je      .ret
        mov     [rdi], al
        inc     rsi
        inc     rdi
        jmp     .next
.ret:
        ret

; rdi = text ending in 0 -> rax = behind its first place in lg_short, 0 = it is not there
lg_find:
        SAVE    r12, r13
        mov     r12, rdi
        call    str_len
        mov     r13d, eax
        xor     ecx, ecx
.at:
        mov     eax, ecx
        add     eax, r13d
        cmp     eax, [lg_short_n]
        ja      .none
        lea     rsi, [lg_short]
        add     rsi, rcx
        mov     rdi, r12
        xor     edx, edx
.byte:
        mov     al, [rdi+rdx]
        cmp     al, [rsi+rdx]
        jne     .next
        inc     edx
        cmp     edx, r13d
        jb      .byte
        lea     rax, [rsi+rdx]
        jmp     .ret
.next:
        inc     ecx
        jmp     .at
.none:
        xor     eax, eax
.ret:
        RESTORE r12, r13
        ret

lg_learn:                               ; the name of the model and the size of its vocabulary
        lea     rdi, [w_models]
        call    lg_get
        cmp     eax, 200
        jne     .ret
        lea     rdi, [w_id]
        call    lg_find
        test    rax, rax
        jz      .vocab
        lea     rdi, [lg_model]
        xor     ecx, ecx
.name:
        mov     dl, [rax+rcx]
        cmp     dl, '"'
        je      .named
        test    dl, dl
        jz      .named
        mov     [rdi+rcx], dl
        cmp     dl, '\'
        jne     .plain
        inc     ecx
        mov     dl, [rax+rcx]
        mov     [rdi+rcx], dl
.plain:
        inc     ecx
        cmp     ecx, 500
        jb      .name
.named:
        mov     byte [rdi+rcx], 0
.vocab:
        lea     rdi, [w_vocab]
        call    lg_find
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    parse_dec
        cmp     eax, 300
        jb      .ret
        mov     [lg_vocab], eax
.ret:
        ret

section .rdata
w_health:       db "/health", 0
w_models:       db "/v1/models", 0
w_id:           db '"id":"', 0
w_vocab:        db '"n_vocab":', 0
w_choices:      db '"choices"', 0
w_empty:        db '"choices":[]', 0
w_written:      db '"completion_tokens":', 0
w_read:         db '"prompt_tokens":', 0
section CODE

; ---- a level ------------------------------------------------------------------

lg_level:                               ; edi = clients; [lg_total] requests
        SAVE    rbx, r12, r13
        mov     r12d, edi
        cmp     r12d, [lg_total]
        cmova   r12d, [lg_total]
        mov     dword [lg_next], 0
        mov     dword [lg_done], 0
        mov     dword [lg_gaps_n], 0
        mov     dword [lg_failed], 0
        lea     rdi, [lg_recs]
        mov     ecx, LR_size * LG_REQUESTS / 4
        xor     eax, eax
        rep     stosd
        call    plat_time_us
        mov     r13, rax
        xor     ebx, ebx
.start:
        lea     rdi, [lg_client]
        xor     esi, esi
        call    plat_thread
        test    eax, eax
        jz      .no_thread
        inc     ebx
        cmp     ebx, r12d
        jb      .start
.wait:
        mov     edi, 2
        call    plat_sleep
        cmp     [lg_done], r12d
        jb      .wait
        call    plat_time_us
        sub     rax, r13
        mov     [lg_wall], rax
        RESTORE rbx, r12, r13
        ret
.no_thread:
        DIE     "bench --serve: no more threads can be started"

lg_client:                              ; a thread begins here
        sub     rsp, LT_size + 8
        mov     rbx, rsp
        mov     rdi, rbx
        mov     ecx, LT_size
        xor     eax, eax
        rep     stosb
        mov     eax, [lg_prompt]
        shl     eax, 3
        lea     rdi, [rax+4096]
        call    plat_alloc
        mov     [rbx+LT.request], rax
        mov     edi, LG_RX
        call    plat_alloc
        mov     [rbx+LT.rx], rax
        mov     edi, LG_LINE
        call    plat_alloc
        mov     [rbx+LT.line], rax
.next:
        mov     eax, 1
        lock xadd [lg_next], eax
        cmp     eax, [lg_total]
        jae     .done
        mov     [rbx+LT.number], eax
        call    lg_request
        jmp     .next
.done:
        mov     rdi, [rbx+LT.request]
        call    plat_free
        mov     rdi, [rbx+LT.rx]
        call    plat_free
        mov     rdi, [rbx+LT.line]
        call    plat_free
        lock inc dword [lg_done]
        add     rsp, LT_size + 8
        jmp     plat_thread_end

; rbx = the client; one request, from the connection to the end of the answer
lg_request:
        SAVE    r12, r13, r14, r15
        ; the body first, behind room for the head
        mov     rdi, [rbx+LT.request]
        add     rdi, 1024
        mov     r12, rdi
        LGPUT   '{"model":"'
        lea     rsi, [lg_model]
        call    lg_text
        LGPUT   '","prompt":['
        mov     r13d, [rbx+LT.number]
        imul    r13d, r13d, 7919        ; every request another text, none can be taken from the cache
        add     r13d, [lg_next]
        xor     r14d, r14d
.token:
        imul    r13d, r13d, 1664525
        add     r13d, 1013904223
        mov     eax, r13d
        shr     eax, 8
        mov     ecx, [lg_vocab]
        sub     ecx, 290                ; (past the control tokens and single bytes of most vocabularies)
        xor     edx, edx
        div     ecx
        lea     eax, [rdx+280]
        call    lg_number
        mov     al, ','
        stosb
        inc     r14d
        cmp     r14d, [lg_prompt]
        jb      .token
        dec     rdi
        LGPUT   '],"temperature":0,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true,"cache_prompt":false,"max_tokens":'
        mov     eax, [lg_reply]
        call    lg_number
        mov     al, '}'
        stosb
        mov     r13, rdi
        sub     r13, r12                ; bytes of the body
        ; then the head, moved up to it
        sub     rsp, 1040
        mov     rdi, rsp
        LGPUT   "POST /v1/completions HTTP/1.1", 13, 10, "Connection: close", 13, 10, "Content-Type: application/json", 13, 10, "Host: "
        lea     rsi, [lg_host]
        call    lg_text
        call    lg_key
        LGPUT   13, 10, "Content-Length: "
        mov     eax, r13d
        call    lg_number
        LGPUT   13, 10, 13, 10
        mov     rcx, rdi
        sub     rcx, rsp                ; bytes of the head
        mov     r14, r12
        sub     r14, rcx                ; where all of it begins
        mov     r15, rcx
        mov     rsi, rsp
        mov     rdi, r14
        rep     movsb
        add     rsp, 1040
        add     r13, r15
        mov     dword [rbx+LT.used], 0
        mov     dword [rbx+LT.chunked], 0
        mov     qword [rbx+LT.left], 0
        mov     qword [rbx+LT.size], 0
        mov     dword [rbx+LT.size_line], 1
        mov     dword [rbx+LT.status], 0
        mov     dword [rbx+LT.head], 0
        mov     dword [rbx+LT.events], 0
        call    plat_time_us
        mov     [rbx+LT.sent], rax
        mov     edi, [lg_ip]
        mov     esi, [lg_port]
        call    plat_connect
        cmp     rax, -1
        je      .failed
        mov     [rbx+LT.socket], rax
        mov     rdi, rax
        mov     rsi, r14
        mov     edx, r13d
        call    plat_send
        test    eax, eax
        jz      .over
.more:
        mov     rdi, [rbx+LT.socket]
        mov     rsi, [rbx+LT.rx]
        mov     edx, LG_RX
        call    plat_recv
        test    eax, eax
        jle     .over
        mov     r12d, eax
        call    plat_time_us
        mov     r15, rax                ; when this came
        mov     r13, [rbx+LT.rx]
.byte:
        movzx   eax, byte [r13]
        inc     r13
        call    lg_byte
        dec     r12d
        jnz     .byte
        jmp     .more
.over:
        cmp     dword [rbx+LT.used], 0  ; a last line without its end
        je      .closed
        mov     ecx, [rbx+LT.used]
        call    lg_line
.closed:
        mov     rdi, [rbx+LT.socket]
        call    plat_hangup
        cmp     dword [rbx+LT.status], 200
        jne     .failed
        cmp     dword [rbx+LT.events], 0
        je      .failed
        imul    eax, dword [rbx+LT.number], LR_size
        lea     rcx, [lg_recs]
        add     rcx, rax
        mov     dword [rcx+LR.ok], 1
        cmp     dword [rcx+LR.tokens], 0
        jne     .ret
        mov     eax, [rbx+LT.events]
        mov     [rcx+LR.tokens], eax    ; no usage at the end: the pieces
        jmp     .ret
.failed:
        lock inc dword [lg_failed]
.ret:
        RESTORE r12, r13, r14, r15
        ret

; eax = a byte of the answer, r15 = when it came
lg_byte:
        cmp     dword [rbx+LT.head], 0
        je      .line_byte
        cmp     dword [rbx+LT.chunked], 0
        je      .line_byte
        cmp     dword [rbx+LT.size_line], 0
        je      .in_chunk
        ; the size of the next chunk, in hex
        cmp     al, 10
        je      .size_done
        cmp     al, '0'
        jb      .ret
        mov     ecx, eax
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .digit
        mov     ecx, eax
        or      ecx, 32
        sub     ecx, 'a'-10
        cmp     ecx, 15
        ja      .ret
.digit:
        mov     rdx, [rbx+LT.size]
        shl     rdx, 4
        add     rdx, rcx
        mov     [rbx+LT.size], rdx
        ret
.size_done:
        mov     rcx, [rbx+LT.size]
        test    rcx, rcx
        jz      .ret                    ; (the empty line behind a chunk, or the end)
        mov     [rbx+LT.left], rcx
        mov     qword [rbx+LT.size], 0
        mov     dword [rbx+LT.size_line], 0
        ret
.in_chunk:
        dec     qword [rbx+LT.left]
        jnz     .line_byte
        mov     dword [rbx+LT.size_line], 1
.line_byte:
        mov     ecx, [rbx+LT.used]
        cmp     al, 10
        je      lg_line
        cmp     ecx, LG_LINE - 1
        jae     .ret
        mov     rdx, [rbx+LT.line]
        mov     [rdx+rcx], al
        inc     dword [rbx+LT.used]
.ret:
        ret

lg_line:                                ; a line is complete: ecx = its bytes, r15 = when
        SAVE    r12, r13
        mov     r12, [rbx+LT.line]
        test    ecx, ecx
        jz      .empty
        cmp     byte [r12+rcx-1], 13
        jne     .whole
        dec     ecx
.whole:
        mov     byte [r12+rcx], 0
        mov     r13d, ecx
        mov     dword [rbx+LT.used], 0
        test    ecx, ecx
        jz      .blank
        cmp     dword [rbx+LT.head], 0
        jne     .body
        cmp     dword [rbx+LT.status], 0
        jne     .field
        cmp     ecx, 12
        jb      .ret
        lea     rdi, [r12+9]
        call    parse_dec
        mov     [rbx+LT.status], eax
        jmp     .ret
.field:
        ; "Transfer-Encoding: chunked"
        mov     eax, [r12]
        or      eax, 0x20202020
        cmp     eax, 'tran'
        jne     .ret
        mov     eax, [r12+r13-4]
        cmp     eax, 'nked'
        jne     .ret
        mov     dword [rbx+LT.chunked], 1
        jmp     .ret
.empty:
        mov     dword [rbx+LT.used], 0
.blank:
        cmp     dword [rbx+LT.head], 0
        jne     .ret
        cmp     dword [rbx+LT.status], 0
        je      .ret
        mov     dword [rbx+LT.head], 1
        jmp     .ret
.body:
        cmp     dword [rbx+LT.status], 200
        je      .event
        ; why it was refused
        xor     eax, eax
        mov     ecx, 1
        lock cmpxchg [lg_why_set], ecx
        jne     .ret
        lea     rdi, [lg_why]
        mov     rsi, r12
        mov     ecx, r13d
        cmp     ecx, 500
        jbe     .why
        mov     ecx, 500
.why:
        rep     movsb
        mov     byte [rdi], 0
        jmp     .ret
.event:
        cmp     dword [r12], 'data'
        jne     .ret
        imul    eax, dword [rbx+LT.number], LR_size
        lea     r13, [lg_recs]
        add     r13, rax
        mov     rdi, r12
        lea     rsi, [w_written]
        call    lg_after
        test    rax, rax
        jz      .no_usage
        mov     rdi, rax
        call    parse_dec
        mov     [r13+LR.tokens], eax
        mov     rdi, r12
        lea     rsi, [w_read]
        call    lg_after
        test    rax, rax
        jz      .no_usage
        mov     rdi, rax
        call    parse_dec
        mov     [r13+LR.read], eax
.no_usage:
        mov     rdi, r12
        lea     rsi, [w_choices]
        call    lg_after
        test    rax, rax
        jz      .ret
        mov     rdi, r12
        lea     rsi, [w_empty]
        call    lg_after
        test    rax, rax
        jnz     .ret
        ; a piece of the reply
        inc     dword [rbx+LT.events]
        cmp     dword [rbx+LT.events], 1
        jne     .gap
        mov     rax, r15
        sub     rax, [rbx+LT.sent]
        mov     [r13+LR.first], eax
        jmp     .seen
.gap:
        mov     rax, r15
        sub     rax, [rbx+LT.last]
        mov     ecx, 1
        lock xadd [lg_gaps_n], ecx
        cmp     ecx, LG_GAPS
        jae     .seen
        lea     rdx, [lg_gaps]
        mov     [rdx+rcx*4], eax
.seen:
        mov     [rbx+LT.last], r15
.ret:
        RESTORE r12, r13
        ret

lg_after:                               ; rdi = a line, rsi = a text -> rax = behind it in the line, 0 = not there
        mov     rax, rdi
.at:
        xor     ecx, ecx
.byte:
        mov     dl, [rsi+rcx]
        test    dl, dl
        jz      .found
        cmp     [rax+rcx], dl
        jne     .next
        inc     ecx
        jmp     .byte
.next:
        cmp     byte [rax], 0
        je      .none
        inc     rax
        jmp     .at
.found:
        add     rax, rcx
        ret
.none:
        xor     eax, eax
        ret

; ---- what came out ------------------------------------------------------------

lg_sort:                                ; rdi = numbers, ecx = how many, from the least up (Shell's way)
        mov     r8d, ecx
        shr     r8d, 1
.gap:
        test    r8d, r8d
        jz      .ret
        mov     r9d, r8d
.next:
        cmp     r9d, ecx
        jae     .smaller
        mov     eax, [rdi+r9*4]
        mov     r10d, r9d
.move:
        cmp     r10d, r8d
        jb      .place
        mov     r11d, r10d
        sub     r11d, r8d
        mov     edx, [rdi+r11*4]
        cmp     edx, eax
        jbe     .place
        mov     [rdi+r10*4], edx
        mov     r10d, r11d
        jmp     .move
.place:
        mov     [rdi+r10*4], eax
        inc     r9d
        jmp     .next
.smaller:
        shr     r8d, 1
        jmp     .gap
.ret:
        ret

; rdi = numbers, ecx = how many -> the three values at rsi: mean, 50th and 99th of 100, in milliseconds
lg_three:
        SAVE    rbx, r12, r13
        mov     rbx, rsi
        mov     r12, rdi
        mov     r13d, ecx
        xorpd   xmm0, xmm0
        movsd   [rbx], xmm0
        movsd   [rbx+8], xmm0
        movsd   [rbx+16], xmm0
        test    ecx, ecx
        jz      .ret
        call    lg_sort
        xorpd   xmm0, xmm0
        xor     ecx, ecx
.sum:
        mov     eax, [r12+rcx*4]
        cvtsi2sd xmm1, rax
        addsd   xmm0, xmm1
        inc     ecx
        cmp     ecx, r13d
        jb      .sum
        cvtsi2sd xmm1, r13d
        divsd   xmm0, xmm1
        divsd   xmm0, [m_thousand]
        movsd   [rbx], xmm0
        mov     ecx, 50
        mov     esi, 8
        call    .rank
        mov     ecx, 99
        mov     esi, 16
        call    .rank
.ret:
        RESTORE rbx, r12, r13
        ret
.rank:                                  ; the value that ecx of 100 do not pass
        mov     eax, r13d
        imul    rax, rcx
        add     rax, 99
        xor     edx, edx
        mov     ecx, 100
        div     rcx
        dec     rax
        mov     eax, [r12+rax*4]
        cvtsi2sd xmm0, rax
        divsd   xmm0, [m_thousand]
        movsd   [rbx+rsi], xmm0
        ret

; a row of the table for edi = clients.  lg_values: seconds, requests/s, written/s, all/s, then three of the time to
; the first piece and three of the times between pieces
LV_SECONDS      equ 0
LV_REQUESTS     equ 8
LV_WRITTEN      equ 16
LV_ALL          equ 24
LV_FIRST        equ 32
LV_GAP          equ 56
LV_COUNT        equ 10

section .rdata
lg_names:       db "clients,requests,failed,seconds,requests_per_s,output_tokens_per_s,total_tokens_per_s,"
                db "ttft_ms_mean,ttft_ms_p50,ttft_ms_p99,itl_ms_mean,itl_ms_p50,itl_ms_p99", 0
lg_keys:        db "seconds", 0, "requests_per_s", 0, "output_tokens_per_s", 0, "total_tokens_per_s", 0
                db "ttft_ms_mean", 0, "ttft_ms_p50", 0, "ttft_ms_p99", 0, "itl_ms_mean", 0, "itl_ms_p50", 0, "itl_ms_p99", 0
section CODE

lg_row:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r14d, edi
        call    out_flush
        ; sums
        xor     r12d, r12d              ; tokens written
        xor     r13d, r13d              ; tokens read
        xor     ebp, ebp                ; requests that were answered
        lea     rsi, [lg_recs]
        lea     rdi, [lg_firsts]
        xor     ecx, ecx
.sum:
        cmp     dword [rsi+LR.ok], 0
        je      .skip
        mov     eax, [rsi+LR.tokens]
        add     r12, rax
        mov     eax, [rsi+LR.read]
        test    eax, eax
        jnz     .read
        mov     eax, [lg_prompt]
.read:
        add     r13, rax
        mov     eax, [rsi+LR.first]
        mov     [rdi+rbp*4], eax
        inc     ebp
.skip:
        add     rsi, LR_size
        inc     ecx
        cmp     ecx, [lg_total]
        jb      .sum
        lea     rbx, [lg_values]
        cvtsi2sd xmm1, qword [lg_wall]
        divsd   xmm1, [m_million]
        movsd   [rbx+LV_SECONDS], xmm1
        cvtsi2sd xmm0, ebp
        divsd   xmm0, xmm1
        movsd   [rbx+LV_REQUESTS], xmm0
        cvtsi2sd xmm0, r12
        divsd   xmm0, xmm1
        movsd   [rbx+LV_WRITTEN], xmm0
        add     r12, r13
        cvtsi2sd xmm0, r12
        divsd   xmm0, xmm1
        movsd   [rbx+LV_ALL], xmm0
        lea     rdi, [lg_firsts]
        mov     ecx, ebp
        lea     rsi, [rbx+LV_FIRST]
        call    lg_three
        lea     rdi, [lg_gaps]
        mov     ecx, [lg_gaps_n]
        cmp     ecx, LG_GAPS
        jbe     .gaps
        mov     ecx, LG_GAPS
.gaps:
        lea     rsi, [rbx+LV_GAP]
        call    lg_three

        cmp     dword [bn_form], BO_MD
        je      .md
        cmp     dword [bn_form], BO_CSV
        je      .csv
        cmp     dword [bn_form], BO_JSON
        jne     .object
        cmp     dword [lg_rows], 0
        jne     .comma
        PRINT   "[", 10
        jmp     .object
.comma:
        PRINT   ",", 10
.object:
        PRINT   '{"build":"', NAME, " ", VERSION, '","model":"'
        lea     rdi, [lg_model]
        call    str_len
        mov     esi, eax
        lea     rdi, [lg_model]
        call    out_quoted
        PRINT   '","clients":'
        mov     edi, r14d
        call    out_dec
        PRINT   ',"requests":'
        mov     edi, [lg_total]
        call    out_dec
        PRINT   ',"failed":'
        mov     edi, [lg_failed]
        call    out_dec
        PRINT   ',"prompt_tokens":'
        mov     edi, [lg_prompt]
        call    out_dec
        PRINT   ',"output_tokens":'
        mov     edi, [lg_reply]
        call    out_dec
        lea     r12, [lg_keys]
        xor     r13d, r13d
.key:
        PRINT   ',"'
        mov     rdi, r12
        call    out_z
        PRINT   '":'
        movsd   xmm0, [rbx+r13*8]
        mov     edi, 3
        call    out_fix
.next_key:
        inc     r12
        cmp     byte [r12-1], 0
        jne     .next_key
        inc     r13d
        cmp     r13d, LV_COUNT
        jb      .key
        PRINT   "}"
        cmp     dword [bn_form], BO_JSONL
        jne     .done
        PRINT   10
        jmp     .done
.csv:
        cmp     dword [lg_rows], 0
        jne     .csv_row
        lea     rdi, [lg_names]
        call    out_z
        PRINT   10
.csv_row:
        mov     edi, r14d
        call    out_dec
        PRINT   ","
        mov     edi, [lg_total]
        call    out_dec
        PRINT   ","
        mov     edi, [lg_failed]
        call    out_dec
        xor     r13d, r13d
.value:
        PRINT   ","
        movsd   xmm0, [rbx+r13*8]
        mov     edi, 3
        call    out_fix
        inc     r13d
        cmp     r13d, LV_COUNT
        jb      .value
        PRINT   10
        jmp     .done
.md:
        cmp     dword [lg_rows], 0
        jne     .md_row
        PRINT   "| clients | requests | failed |    req/s | output t/s |  total t/s | TTFT ms mean / p50 / p99   | between tokens ms mean / p50 / p99 |", 10
        PRINT   "|--------:|---------:|-------:|---------:|-----------:|-----------:|---------------------------:|-----------------------------------:|", 10
.md_row:
        PRINT   "| "
        call    cell_begin
        mov     edi, r14d
        call    out_dec
        CELL    -7
        mov     edi, [lg_total]
        call    out_dec
        CELL    -8
        mov     edi, [lg_failed]
        call    out_dec
        CELL    -6
        movsd   xmm0, [rbx+LV_REQUESTS]
        mov     edi, 2
        call    out_fix
        CELL    -8
        movsd   xmm0, [rbx+LV_WRITTEN]
        mov     edi, 1
        call    out_fix
        CELL    -10
        movsd   xmm0, [rbx+LV_ALL]
        mov     edi, 1
        call    out_fix
        CELL    -10
        lea     r12, [rbx+LV_FIRST]
        call    .three
        CELL    -26
        lea     r12, [rbx+LV_GAP]
        call    .three
        mov     edi, -34
        xor     esi, esi
        call    cell_end
        dec     dword [out_len]
        PRINT   10
.done:
        inc     dword [lg_rows]
        call    out_flush
        cmp     dword [lg_failed], 0
        je      .ret
        call    log_on
        PRINT   "the first failure: "
        lea     rdi, [lg_why]
        call    out_z
        PRINT   10
        call    log_off
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.three:
        movsd   xmm0, [r12]
        mov     edi, 1
        call    out_fix
        PRINT   " / "
        movsd   xmm0, [r12+8]
        mov     edi, 1
        call    out_fix
        PRINT   " / "
        movsd   xmm0, [r12+16]
        mov     edi, 1
        jmp     out_fix

lg_foot:
        cmp     dword [bn_form], BO_JSON
        je      .json
        cmp     dword [bn_form], BO_MD
        jne     out_flush
        PRINT   10, "prompts of "
        mov     edi, [lg_prompt]
        call    out_dec
        PRINT   " tokens, replies of "
        mov     edi, [lg_reply]
        call    out_dec
        PRINT   "; model "
        lea     rdi, [lg_model]
        call    out_z
        PRINT   "; build: ", NAME, " ", VERSION, 10
        jmp     out_flush
.json:
        PRINT   10, "]", 10
        jmp     out_flush
