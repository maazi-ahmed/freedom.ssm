; ======================================================================
; seats.asm - several replies at the same time
; ======================================================================
;
; A reply is written by the thread of its connection, as if there were no others: it reads the
; prompt, chooses a token, sends it, asks for the next scores.  All of this is done with the
; engine (http.asm), so by one thread at a time; and what belongs to a reply (seat_parts) is
; exchanged when another one takes the engine.
;
; Only decode is different.  The tokens are put down, and the thread waits.  As soon as all replies
; wait - or are busy with sending to somebody who is slow - the last one calculates one batch
; for all of them: one token for everybody who writes, and what room is left for those who read.
; Then everybody goes on.  A reply that is alone calculates at once and notices nothing of this.
;
; Who has to be alone - to open a model, say - waits at the entrance until all replies are over;
; nobody can pass him there.

SS_FREE         equ 0
SS_WORKS        equ 1                   ; it has the engine or will take it: the others wait for it
SS_WAITS        equ 2                   ; it wants scores
SS_AWAY         equ 3                   ; it sends, and somebody is slow

SEATS_AUTO      equ 4                   ; without --parallel, if there is memory
SEATS_LARGE     equ 16                  ;   and with a graphics processor, if there is room there

struc SEAT                              ; a reply
  .run          resb RUN_size           ; the tokens it wants to have calculated, all of them together
  .done         resd 1                  ;   and how many of them are
  .state        resd 1                  ; SS_*
  .bell         resd 1                  ; another number: look again
  .shared       resd 1                  ; its scores are among those of others in B_L
  .control      resd 1                  ; 1 = the request allows orders for the reply (tape.asm),
  .force        resd 1                  ;   and one was: the thoughts have to end
  .id           resb 24
  .vars         resq 1                  ; what belongs to it, while another one has the engine
  .region       resq 1                  ; RG, 0 = none yet
  .scores       resq 1                  ; memory for scores that must outlast the next batch
  .scores_n     resd 1                  ;   its bytes,
                resd 1
  .logits       resq 1                  ;   and the place in it that comes next
                alignb 8
endstruc

section .data
        align   8, db 0
draft_scores    dd 1                    ; scores that a reply can want at once
seats_auto      dd SEATS_AUTO           ; what "as the memory allows" begins with
opt_parallel    dd -1                   ; --parallel, -1 = as the memory allows
opt_unified     dd -1                   ; 1 = --kv-unified: every text can have the whole context, 0 = a part of it
opt_share       dd 0                    ; --prompt-share: tokens of prompts in a batch while others write, 0 = a quarter

section .bss
        alignb  8
seats           resb SEATS_MAX * SEAT_size
seat_now        resq 1                  ; the reply that has the engine, 0 = somebody else has it
seat_vars       resq 1                  ; the one whose variables are in their places
seat_bytes      resq 1                  ; bytes of all these variables
seat_alone      resd 1                  ; 1 = the engine is held by somebody who is alone,
seat_wants      resd 1                  ;   or a reply finds that it has to be
door_next       resd 1                  ; the entrance: numbers for those who come,
door_turn       resd 1                  ;   and the one who can go in
seats_left      resd 1                  ; another number: somebody has gone
seat_first      resd 1                  ; the reply whose prompt is read first in the next batch
region_clock    resd 1

section .mbss
        alignb  8
seats_n         resd 1                  ; replies at the same time
                resd 1

section .rdata
        align   4, db 0
%macro PART 2                           ; first byte, first byte behind
        dd      %1, %2
%endmacro
seat_parts:
        PART    turn_count, turn_vars_end
        PART    turn_fresh, turn_fresh + 4
        PART    piece_tell, ct_part
        PART    rp_half, rp_vars_end
        PART    stop_word, stop_vars_end
        PART    rq_conn, rq_tools
        PART    rq_kind, rq_number
        PART    rq_id, rq_id + 32
        PART    call_tools, call_tools + 8
        PART    gr_arena, gr_piece
        PART    gr_start, gr_root + 4
        PART    choice, rx_count
        PART    bias_n, bias_vars_end
        PART    rq_form, rq_form + VAL_size
        PART    ev_text, ev_id + 24
        PART    rg_vars, rg_must + 4
        PART    time_prompt, one_token + 4
        PART    stream_since, stream_since + 8
        PART    st_buf, st_len + 4
        PART    pb_rows, pb_piece
        PART    stop_flag, stop_flag + 4
        PART    steer_wish, steer_wish + 4
        PART    lora_wish, lora_wish_end
        PART    rq_echo, rq_many_end
        PART    spec_vars, spec_vars_end
        dd      0

section CODE

; ---- how many ---------------------------------------------------------------

seats_want:                             ; -> eax = replies at the same time that are wished for
        mov     eax, 1
        cmp     dword [serving], 0
        je      .ret
        cmp     dword [rc_whole], 0
        jne     .ret
        cmp     dword [vs_on], 0        ; with pictures, whose tokens have to be read together
        jne     .ret
        mov     eax, [opt_parallel]
        test    eax, eax
        jg      .said
        mov     eax, [seats_auto]
.said:
        cmp     eax, SEATS_MAX
        jbe     .ret
        mov     eax, SEATS_MAX
.ret:
        ret

seats_context:                          ; edi = tokens of the context -> eax = those that every text has
        push    rdi
        call    seats_want
        pop     rdi
        mov     ecx, eax
        mov     eax, edi
        cmp     dword [opt_parallel], 0
        jle     .ret
        cmp     dword [opt_unified], 1
        je      .ret
        xor     edx, edx
        div     ecx
.ret:
        ret

ECHO_SCORES     equ 8                   ; for "echo" with probabilities: the prompt is read faster when more scores fit in
ECHO_BYTES      equ 64 << 20            ;   but not at any price

seats_before:                           ; before the memory for the model is shared out
        SAVE    rbx
        call    spec_columns
        mov     ebx, eax
        cmp     dword [serving], 0
        jne     .server
        mov     [draft_scores], ebx
        cmp     ebx, 1
        je      .ret
        mov     [logit_cols], ebx
        jmp     .ret
.server:
        mov     dword [seats_auto], SEATS_AUTO
  %ifdef VULKAN
        mov     rax, [opt_ngl]          ; with a graphics processor, try for more (-ngl 0 says without)
        test    rax, rax
        jz      .may
        cmp     word [rax], '0'
        je      .sized
.may:
        call    gpu_open
        test    eax, eax
        jz      .sized
        mov     dword [seats_auto], SEATS_LARGE
.sized:
  %endif
        call    seats_want
        mov     r8d, eax
        mov     eax, [hp_vocab]
        shl     rax, 2
        imul    rax, r8
        mov     rcx, rax                ; bytes of a score for everybody
        mov     eax, ECHO_BYTES
        xor     edx, edx
        div     rcx
        mov     ecx, ECHO_SCORES
        cmp     eax, ecx
        cmova   eax, ecx
        cmp     eax, [n_batch]
        cmova   eax, [n_batch]
        cmp     eax, ebx
        cmovb   eax, ebx
        mov     [draft_scores], eax
        imul    eax, r8d
        mov     [logit_cols], eax
.ret:
        RESTORE rbx
        ret

seats_after:                            ; and behind that
        call    seats_want
        mov     [seats_n], eax
        cmp     eax, 1
        je      .ret
        cmp     dword [opt_parallel], 0
        jg      .ret
        call    gpu_texts_most          ; as many as the graphics processors have room for,
        mov     [seats_n], eax
  %ifdef VULKAN
        cmp     dword [gpu_layers], 0   ; on the processor more at a time only makes each one slower
        jne     .devices
        cmp     eax, SEATS_AUTO
        jbe     .devices
        mov     dword [seats_n], SEATS_AUTO
.devices:
  %endif
        call    plat_memory             ;   and half of the memory here
        shr     rax, 1
        xor     edx, edx
        mov     rcx, [kv_total]
        test    rcx, rcx
        jz      .ret
        div     rcx
        test    rax, rax
        jnz     .some
        inc     eax
.some:
        mov     ecx, [seats_n]
        cmp     rax, rcx
        jae     .ret
        mov     [seats_n], eax
.ret:
        ret

seats_active:                           ; -> eax = replies that are being made, edx = those that wait for scores; rcx, r8 changed
        xor     eax, eax
        xor     edx, edx
        lea     rcx, [seats]
        mov     r8d, SEATS_MAX
.next:
        cmp     dword [rcx+SEAT.state], SS_FREE
        je      .free
        inc     eax
        cmp     dword [rcx+SEAT.state], SS_WAITS
        jne     .free
        inc     edx
.free:
        add     rcx, SEAT_size
        dec     r8d
        jnz     .next
        ret

replies_now:                            ; -> eax = requests that are in work, edx = those that wait at the entrance
        call    seats_active
        add     eax, [seat_alone]
        mov     edx, [door_next]
        sub     edx, [door_turn]
        sub     edx, [seat_alone]
        jns     .ret
        xor     edx, edx
.ret:
        ret

; ---- the entrance -------------------------------------------------------------

door_wait:                              ; until it is our turn
        mov     eax, 1
        lock xadd [door_next], eax
        push    rax
.look:
        mov     esi, [door_turn]
        cmp     esi, [rsp]
        je      .mine
        lea     rdi, [door_turn]
        call    plat_wait
        jmp     .look
.mine:
        pop     rax
        ret

door_open:                              ; the next one can come
        lock inc dword [door_turn]
        lea     rdi, [door_turn]
        jmp     plat_wake_all

seat_take:                              ; a reply comes in -> rax = its SEAT; with the engine
        SAVE    rbx, r12
        call    door_wait
.look:
        mov     r12d, [seats_left]
        call    seats_active
        mov     ecx, [seats_n]
        cmp     ecx, 1                  ; (no model is open yet)
        adc     ecx, 0
        cmp     eax, ecx
        jb      .free
        lea     rdi, [seats_left]
        mov     esi, r12d
        call    plat_wait
        jmp     .look
.free:
        lea     rbx, [seats]
.find:
        cmp     dword [rbx+SEAT.state], SS_FREE
        je      .found
        add     rbx, SEAT_size
        jmp     .find
.found:
        mov     qword [rbx+SEAT.region], 0
        mov     dword [rbx+SEAT.shared], 0
        mov     qword [rbx+SEAT.logits], 0
        mov     dword [rbx+SEAT.state], SS_WORKS
        call    door_open
        mov     rdi, rbx
        call    seat_enter
        mov     rax, rbx
        RESTORE rbx, r12
        ret

seat_leave:                             ; rdi = the reply that has the engine: it is over
        push    rdi
        mov     rax, [rdi+SEAT.region]
        test    rax, rax
        jz      .no_region
        mov     dword [rax+RG.busy], 0
        inc     dword [region_clock]
        mov     ecx, [region_clock]
        mov     [rax+RG.used], ecx
.no_region:
        mov     dword [rdi+SEAT.state], SS_FREE
        call    seats_go
        mov     qword [seat_now], 0
        call    baton_leave
        pop     rdi
        lock inc dword [seats_left]
        lea     rdi, [seats_left]
        jmp     plat_wake_all

engine_take:                            ; for somebody who must be alone: all replies are over, and no other one begins
        call    door_wait
alone_wait:
.look:
        mov     r8d, [seats_left]
        push    r8
        push    r8
        call    seats_active
        pop     rsi
        pop     rsi
        test    eax, eax
        jz      .alone
        lea     rdi, [seats_left]
        call    plat_wait
        jmp     .look
.alone:
        mov     dword [seat_alone], 1
        jmp     baton_take

engine_leave:
        mov     dword [seat_alone], 0
        call    baton_leave
        jmp     door_open

; The reply rdi has the engine, and finds that it needs it alone: it leaves its place and comes in again, when all others
; are gone.  -> rax = its SEAT.  Until seat_opened nobody else can come in
seat_again:
        SAVE    rbx
        call    seat_leave
        call    engine_take
        lea     rbx, [seats]
        mov     qword [rbx+SEAT.region], 0
        mov     dword [rbx+SEAT.shared], 0
        mov     dword [rbx+SEAT.state], SS_WORKS
        mov     rdi, rbx
        call    seat_exchange
        mov     rax, rbx
        RESTORE rbx
        ret

seat_opened:                            ; the others may come in again
        mov     dword [seat_alone], 0
        jmp     door_open

; ---- the engine goes from one reply to another ------------------------------------

baton_take:                             ; one after the other, in the order in which they come
        mov     eax, 1
        lock xadd [engine_next], eax
        push    rax
.look:
        mov     esi, [engine_turn]
        cmp     esi, [rsp]
        je      .mine
        lea     rdi, [engine_turn]
        call    plat_wait
        jmp     .look
.mine:
        pop     rax
        ret

baton_leave:
        lock inc dword [engine_turn]
        lea     rdi, [engine_turn]
        jmp     plat_wake_all

seat_enter:                             ; rdi = a reply: it takes the engine
        push    rdi
        push    rdi
        call    baton_take
        pop     rdi
        pop     rdi
seat_exchange:                          ; ... has it: its variables come to their places
        mov     [seat_now], rdi
        mov     rax, [rdi+SEAT.logits]
        cmp     dword [rdi+SEAT.shared], 0
        je      .own_scores
        mov     rax, [rdi+SEAT.run+RUN.scores]
.own_scores:
        mov     [logits], rax
        push    rdi
        mov     rdi, [rdi+SEAT.region]
        test    rdi, rdi
        jz      .no_region
        call    region_enter
.no_region:
        pop     rdi
        cmp     rdi, [seat_vars]
        je      .ret
        SAVE    rbx, r12
        mov     rbx, rdi
        cmp     qword [rbx+SEAT.vars], 0
        jne     .memory
        call    .size
        mov     rdi, rax
        call    plat_alloc              ; (at the first reply here: if that fails the program ends)
        mov     [rbx+SEAT.vars], rax
.memory:
        mov     rdx, [seat_vars]
        test    rdx, rdx
        jz      .in
        mov     r8, [rdx+SEAT.vars]
        xor     r9d, r9d
        call    .copy
.in:
        mov     [seat_vars], rbx
        mov     r8, [rbx+SEAT.vars]
        mov     r9d, 1
        call    .copy
        RESTORE rbx, r12
.ret:
        ret
.size:                                  ; -> rax = bytes of all parts
        lea     rdx, [seat_parts]
        xor     eax, eax
.size_next:
        mov     ecx, [rdx]
        test    ecx, ecx
        jz      .size_ret
        mov     r8d, [rdx+4]
        sub     r8d, ecx
        add     r8d, 7
        and     r8d, -8
        add     eax, r8d
        add     rdx, 8
        jmp     .size_next
.size_ret:
        ret
.copy:                                  ; r8 = memory; r9d = 0: from the places into it, 1: back
        lea     rdx, [seat_parts]
        lea     r10, [image_base]
.copy_next:
        mov     esi, [rdx]
        test    esi, esi
        jz      .copy_ret
        mov     ecx, [rdx+4]
        sub     ecx, esi
        add     rsi, r10
        mov     rdi, r8
        lea     r11d, [rcx+7]
        and     r11d, -8
        add     r8, r11
        test    r9d, r9d
        jz      .way
        xchg    rsi, rdi
.way:
        mov     eax, ecx
        shr     ecx, 3
        rep     movsq
        mov     ecx, eax
        and     ecx, 7
        rep     movsb
        add     rdx, 8
        jmp     .copy_next
.copy_ret:
        ret

seats_go:                               ; a reply does not work any more: if all the others wait, one of them has to calculate
        lea     rcx, [seats]
        mov     r8d, SEATS_MAX
        xor     edx, edx
.next:
        mov     eax, [rcx+SEAT.state]
        cmp     eax, SS_WORKS
        je      .ret
        cmp     eax, SS_WAITS
        cmove   rdx, rcx
        add     rcx, SEAT_size
        dec     r8d
        jnz     .next
        test    rdx, rdx
        jnz     seat_ring
.ret:
        ret

seat_ring:                              ; rdx = a reply that waits: it looks again
        lock inc dword [rdx+SEAT.bell]
        lea     rdi, [rdx+SEAT.bell]
        jmp     plat_wake_all

; Somebody is slow: while his thread sends, the others go on.  Both keep all registers of the caller but rax, rcx,
; rdx, rsi, rdi, r8-r11
seat_away:
        SAVE    rbx
        mov     rbx, [seat_now]
        mov     rax, [logits]
        mov     [rbx+SEAT.logits], rax
        cmp     dword [rbx+SEAT.shared], 0
        je      .kept
        cmp     qword [rbx+SEAT.region], 0
        je      .kept
        mov     eax, [bufs + B_L*BF_size + BF.stride]
        imul    eax, [draft_scores]     ; the next batch writes over the scores
        cmp     [rbx+SEAT.scores_n], eax
        jae     .room
        push    rax
        mov     rdi, [rbx+SEAT.scores]
        test    rdi, rdi
        jz      .new
        call    plat_free
.new:
        mov     rdi, [rsp]
        call    plat_alloc
        mov     [rbx+SEAT.scores], rax
        pop     rax
        mov     [rbx+SEAT.scores_n], eax
.room:
        mov     rdi, [rbx+SEAT.scores]
        mov     [rbx+SEAT.logits], rdi
        mov     rsi, [logits]           ; from the one that is used now on
        mov     ecx, [spec_left]
        inc     ecx
        imul    ecx, [bufs + B_L*BF_size + BF.stride]
        shr     ecx, 2
        rep     movsd
        mov     dword [rbx+SEAT.shared], 0
.kept:
        mov     dword [rbx+SEAT.state], SS_AWAY
        call    seats_go
        mov     qword [seat_now], 0
        call    baton_leave
        mov     rax, rbx
        RESTORE rbx
        ret                             ; -> rax = the reply, for seat_back

seat_back:                              ; rdi = the reply
        mov     dword [rdi+SEAT.state], SS_WORKS
        jmp     seat_enter

; ---- calculating together ------------------------------------------------------------

decode:                                 ; as decode_alone, for a reply or for somebody who is alone
        cmp     qword [seat_now], 0
        jne     .together
        call    decode_alone
        jmp     net_check               ; (a worker may be gone)
.together:
        SAVE    rbx, r12
        mov     rbx, [seat_now]
        mov     r8d, edx
        mov     rdx, rdi
        mov     edi, [n_past]
        shl     rdi, 2
        add     rdi, [cache_ids]
        mov     rax, [region_now]
        mov     [rbx+SEAT.run+RUN.region], rax
        mov     [rbx+SEAT.run+RUN.tokens], rdi
        mov     [rbx+SEAT.run+RUN.n], esi
        mov     [rbx+SEAT.run+RUN.want], r8d
        mov     ecx, esi
        mov     rsi, rdx
        rep     movsd                   ; the variables of this reply will not be there
        mov     dword [rbx+SEAT.done], 0
        mov     dword [rbx+SEAT.state], SS_WAITS
.look:
        mov     eax, [rbx+SEAT.done]
        cmp     eax, [rbx+SEAT.run+RUN.n]
        jae     .done
        lea     rcx, [seats]            ; does somebody still work?
        mov     r8d, SEATS_MAX
.others:
        cmp     dword [rcx+SEAT.state], SS_WORKS
        je      .wait
        add     rcx, SEAT_size
        dec     r8d
        jnz     .others
        call    seats_batch
        jmp     .look
.wait:
        mov     r12d, [rbx+SEAT.bell]
        mov     qword [seat_now], 0
        call    baton_leave
.sleep:
        lea     rdi, [rbx+SEAT.bell]
        mov     esi, r12d
        call    plat_wait
        cmp     [rbx+SEAT.bell], r12d
        je      .sleep
        mov     rdi, rbx
        call    seat_enter
        jmp     .look
.done:
        mov     dword [rbx+SEAT.state], SS_WORKS
        mov     dword [rbx+SEAT.shared], 1
        mov     rax, [rbx+SEAT.run+RUN.scores]
        mov     [logits], rax
        mov     rdi, [rbx+SEAT.region]
        call    region_enter
        call    net_check
        RESTORE rbx, r12
        ret

section .bss
        alignb  8
sh_runs         resb SEATS_MAX * RUN_size
sh_of           resq SEATS_MAX          ; the replies that these runs are of
sh_count        resd 1
sh_room         resd 1                  ; tokens that this batch can still have
section CODE

seats_batch:                            ; one batch for all who wait; with the engine
        SAVE    rbx, rbp, r12, r13
        mov     dword [sh_count], 0
        mov     eax, [n_batch]
        mov     [sh_room], eax
        inc     dword [seat_first]      ; every time somebody else is the first
        ; those who write, or want all scores: all of their tokens
        xor     ebp, ebp
.short:
        call    .turn
        jne     .short_next
        call    .long_one
        ja      .short_next
        mov     eax, [rbx+SEAT.run+RUN.n]
        call    .add
.short_next:
        inc     ebp
        cmp     ebp, SEATS_MAX
        jb      .short
        ; those who read share the rest; when others write, not too much of it, because they have to wait
        cmp     dword [sh_count], 0
        je      .long
        mov     eax, [opt_share]
        test    eax, eax
        jg      .share
        mov     eax, [n_batch]
        shr     eax, 2
        inc     eax
.share:
        cmp     eax, [sh_room]
        jae     .long
        mov     [sh_room], eax
.long:
        xor     r13d, r13d              ; how many read
        xor     ebp, ebp
.count:
        call    .seat
        jne     .count_next
        call    .long_one
        jbe     .count_next
        inc     r13d
.count_next:
        inc     ebp
        cmp     ebp, SEATS_MAX
        jb      .count
        test    r13d, r13d
        jz      .run
        xor     ebp, ebp
.read:
        cmp     dword [sh_room], 0
        je      .run
        call    .turn
        jne     .read_next
        call    .long_one
        jbe     .read_next
        mov     eax, [sh_room]          ; an equal part of what is left, rounded up
        add     eax, r13d
        dec     eax
        xor     edx, edx
        div     r13d
        dec     r13d
        mov     ecx, [rbx+SEAT.run+RUN.n]
        sub     ecx, [rbx+SEAT.done]
        cmp     eax, ecx
        cmova   eax, ecx
        call    .add
.read_next:
        inc     ebp
        cmp     ebp, SEATS_MAX
        jb      .read
.run:
        lea     rdi, [sh_runs]
        mov     esi, [sh_count]
        call    batch_run
        inc     qword [mt_batches]
        mov     eax, [sh_count]
        add     [mt_busy], rax
        ; who has all of his scores?
        xor     ebp, ebp
.result:
        lea     rax, [sh_of]
        mov     rbx, [rax+rbp*8]
        imul    r12d, ebp, RUN_size
        lea     rax, [sh_runs]
        add     r12, rax
        mov     eax, [r12+RUN.n]
        add     eax, [rbx+SEAT.done]
        mov     [rbx+SEAT.done], eax
        cmp     eax, [rbx+SEAT.run+RUN.n]
        jb      .result_next
        mov     rax, [r12+RUN.scores]
        mov     [rbx+SEAT.run+RUN.scores], rax
        mov     dword [rbx+SEAT.shared], 1
        mov     dword [rbx+SEAT.state], SS_WORKS
        cmp     rbx, [seat_now]
        je      .result_next
        mov     rdx, rbx
        call    seat_ring
.result_next:
        inc     ebp
        cmp     ebp, [sh_count]
        jb      .result
        RESTORE rbx, rbp, r12, r13
        ret
.long_one:                              ; the reply rbx -> flags as if: is it one that reads?
        mov     eax, [rbx+SEAT.run+RUN.n]
        cmp     eax, 1
        je      .long_ret
        cmp     eax, [rbx+SEAT.run+RUN.want]
.long_ret:
        ret
.turn:                                  ; the same as .seat, but counted from another one every time
        push    rbp
        add     ebp, [seat_first]
        and     ebp, SEATS_MAX - 1
        call    .seat
        pop     rbp
        ret
.seat:                                  ; ebp = number -> rbx = the reply, ZF set: it waits
        imul    ebx, ebp, SEAT_size
        lea     rax, [seats]
        add     rbx, rax
        cmp     dword [rbx+SEAT.state], SS_WAITS
        ret
.add:                                   ; eax = tokens of the reply rbx for this batch
        cmp     eax, [sh_room]
        ja      .full
        mov     ecx, [sh_count]
        cmp     ecx, [logit_cols]
        jae     .full
        sub     [sh_room], eax
        inc     dword [sh_count]
        lea     rdx, [sh_of]
        mov     [rdx+rcx*8], rbx
        imul    ecx, ecx, RUN_size
        lea     rdx, [sh_runs]
        add     rdx, rcx
        mov     rcx, [rbx+SEAT.run+RUN.region]
        mov     [rdx+RUN.region], rcx
        mov     [rdx+RUN.n], eax
        mov     ecx, [rbx+SEAT.done]
        add     eax, ecx
        shl     rcx, 2
        add     rcx, [rbx+SEAT.run+RUN.tokens]
        mov     [rdx+RUN.tokens], rcx
        xor     ecx, ecx                ; scores after the last ones only
        cmp     eax, [rbx+SEAT.run+RUN.n]
        jb      .want
        mov     ecx, [rbx+SEAT.run+RUN.want]
.want:
        mov     [rdx+RUN.want], ecx
.full:
        ret

; ---- which text is in the cache? --------------------------------------------------------

; For the prompt in tokens[]: the region that knows most of it, of those that no reply uses
region_choose:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, [seat_now]
        test    rbx, rbx
        jz      .ret
        mov     rdi, [region_now]       ; (what stands in n_past ... belongs to that)
        mov     eax, [n_past]
        mov     [rdi+RG.past], eax
        xor     r12d, r12d              ; the best one,
        or      ebp, -1                 ;   the tokens that it knows,
        xor     r13d, r13d              ;   its number
        lea     r14, [regions]
.next:
        cmp     r13d, [regions_n]
        jae     .looked
        cmp     dword [r14+RG.busy], 0
        jne     .step
        mov     rsi, [r14+RG.ids]
        mov     ecx, [r14+RG.past]
        call    keep_common
        cmp     dword [turn_fresh], 0
        je      .fresh
        xor     eax, eax
.fresh:
        cmp     eax, ebp
        jl      .step
        jg      .better
        mov     eax, [r14+RG.past]      ; an empty one is better than others that know as much, then the oldest
        test    eax, eax
        jz      .best
        cmp     dword [r12+RG.past], 0
        je      .step
        mov     eax, [r14+RG.used]
        cmp     eax, [r12+RG.used]
        jae     .step
        jmp     .best
.better:
        mov     ebp, eax
.best:
        mov     r12, r14
.step:
        add     r14, RG_size
        inc     r13d
        jmp     .next
.looked:
        test    r12, r12
        jz      .new
        cmp     ebp, KEEP_LEAST
        jge     .take
        cmp     dword [r12+RG.past], 0
        je      .take
        mov     eax, [regions_n]
        cmp     eax, [seats_n]
        jae     .take
.new:                                   ; none is free, or a text would be lost: one more
        mov     rdi, [rp_arena]
        call    desk_take
        lea     rax, [region_new]
        call    try
        test    ecx, ecx
        jz      .no_memory
        call    desk_leave
        mov     r12, rax
        jmp     .take
.no_memory:
        call    desk_leave
        mov     eax, [regions_n]        ; then there are not more replies at the same time
        mov     [seats_n], eax
        test    r12, r12
        jnz     .take
        call    seat_away               ; and this one waits until another one is over
        push    rax
        push    rax
        mov     edi, 20
        call    plat_sleep
        pop     rdi
        pop     rdi
        call    seat_back
        RESTORE rbx, rbp, r12, r13, r14
        jmp     region_choose
.take:
        call    net_fresh
        mov     dword [r12+RG.busy], 1
        mov     [rbx+SEAT.region], r12
        mov     rdi, r12
        call    region_enter
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

regions_filled:                         ; -> eax = tokens of all texts that are remembered
        mov     rdx, [region_now]
        test    rdx, rdx
        jz      .none
        mov     eax, [n_past]
        sub     eax, [rdx+RG.past]
        lea     rdx, [regions]
        mov     ecx, [regions_n]
.next:
        add     eax, [rdx+RG.past]
        add     rdx, RG_size
        dec     ecx
        jg      .next
        ret
.none:
        xor     eax, eax
        ret

region_number:                          ; -> eax = the number of the text in the cache
        mov     rax, [region_now]
        lea     rdx, [regions]
        sub     rax, rdx
        xor     edx, edx
        mov     ecx, RG_size
        div     ecx
        ret
