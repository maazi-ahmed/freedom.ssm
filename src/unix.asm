; ======================================================================
; unix.asm - everything the program asks from the operating system, as far
;            as Linux and macOS do it in the same way.  In front of it
;            stands linux.asm or macos.asm with SYS, which calls the
;            system, its numbers, and the functions that are different.
;            Only https is left to another program, curl.
; ======================================================================

%define UNIX
%define HOME_ENV "HOME"                 ; which variable names the folder of the user
%define NET_HINT " (the program curl is needed for that)"

S_FOLDER        equ 0x4000              ; in ST.mode
S_FILE          equ 0x8000
S_KIND          equ 0xF000

section .bss
        alignb  8
listen_sock     resd 1
stop_flag       resd 1                  ; set by Ctrl+C while a reply is being written
busy_flag       resd 1                  ; 1 while a reply is being written
in_pos          resd 1
in_len          resd 1
argc            resd 1
argv            resq 256
in_buf          resb 65536

section CODE

; ---- start and end ---------------------------------------------------

plat_init:
        SAVE    rbx
        lea     rbx, [.signals]
.next:
        movzx   edi, byte [rbx]
        test    edi, edi
        jz      .pipe
        lea     rsi, [on_crash]
        call    on_signal
        inc     rbx
        jmp     .next
.pipe:                                  ; a connection that is gone is no reason to end
        mov     edi, 13
        mov     esi, 1                  ; pass over
        call    on_signal
        ; Ctrl+C, unless the program that started this one does not want it
        sub     rsp, 32
        mov     edi, 2
        xor     esi, esi
        mov     rdx, rsp
        mov     r10d, 8
        SYS     sigaction
        mov     rax, [rsp]
        add     rsp, 32
        cmp     rax, 1
        je      .ret
        mov     edi, 2
        lea     rsi, [on_ctrl_c]
        call    on_signal
.ret:
        RESTORE rbx
        ret
section .rdata
.signals:       db 11, SIG_DISK, 4, 8, 0
section CODE

plat_exit:                              ; edi = exit code
        mov     ebx, edi
        call    out_flush
        mov     edi, ebx
        SYS     exit_group

; Ctrl+C stops the reply being written; with none, it ends the program.
on_ctrl_c:
        cmp     dword [busy_flag], 0
        je      .end
        mov     dword [stop_flag], 1
        ret
.end:
        mov     edi, 130
        SYS     exit_group

; A crash prints where it happened: the address inside the image can be
; looked up in the listing NASM writes (build.sh -l bin/freedom.lst).
on_crash:                               ; edi = number, rsi = what happened, rdx = registers
        cld
        mov     ebx, edi
        mov     r12, rsi
        CRASH_REGS r13
        call    log_on
        cmp     ebx, SIG_DISK
        jne     .other
        PRINT   10, "error: the model file can no longer be read from the disk", 10
        jmp     .end
.other:
        PRINT   10, "internal error "
        mov     edi, ebx
        call    out_dec
        PRINT   " at image+"
        mov     rdi, [r13+CRASH_AT]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   ", address "
        mov     rdi, [r12+CRASH_PLACE]
        call    out_hex
        PRINT   10, CRASH_NAMES
        mov     r14, r13
        mov     r15d, 16
.reg:
        PRINT   " "
        mov     rdi, [r14]
        call    out_hex
        add     r14, 8
        dec     r15d
        jnz     .reg
        PRINT   10
.end:
        call    out_flush
        mov     edi, 3
        SYS     exit_group

plat_env:                               ; rdi = name, rsi = room, edx = bytes there are -> eax = bytes of the value, 0 = none
        call    environment
.next:
        mov     r8, [rax]
        test    r8, r8
        jz      .none
        add     rax, 8
        xor     ecx, ecx
.letter:
        movzx   r9d, byte [rdi+rcx]
        test    r9d, r9d
        jz      .end
        cmp     r9b, [r8+rcx]
        jne     .next
        inc     ecx
        jmp     .letter
.end:
        cmp     byte [r8+rcx], '='
        jne     .next
        lea     r8, [r8+rcx+1]
        xor     ecx, ecx
.copy:
        cmp     ecx, edx
        jae     .none                   ; too long
        movzx   eax, byte [r8+rcx]
        mov     [rsi+rcx], al
        inc     ecx
        test    eax, eax
        jnz     .copy
        lea     eax, [rcx-1]
        ret
.none:
        xor     eax, eax
        ret

plat_program_dir:                       ; rdi = room for 3072 bytes -> the folder of the program, with / at its end; eax = bytes
        SAVE    rbx
        mov     rbx, rdi
        call    own_path
        test    rax, rax
        jns     .cut
        xor     eax, eax
.cut:
        test    eax, eax
        jz      .ret
        cmp     byte [rbx+rax-1], '/'
        je      .ret
        dec     eax
        jmp     .cut
.ret:
        mov     byte [rbx+rax], 0
        RESTORE rbx
        ret
; ---- memory ------------------------------------------------------------

plat_alloc:                             ; rdi = bytes -> rax = zeroed memory, or the program ends
        push    rdi
        lea     rsi, [rdi+8191]         ; the page in front of it knows the size
        and     rsi, -4096
        call    map_memory
        pop     rdi
        js      .fail
        mov     [rax], rsi
        add     rax, 4096
        ret
.fail:
        mov     rbx, rdi
        call    fail_begin
        PRINT   "not enough memory, "
        mov     rdi, rbx
        shr     rdi, 20
        call    out_dec
        PRINT   " MB more are needed"
        jmp     fail_end

map_memory:                             ; rsi = bytes, whole pages -> rax = new memory, SF set: there is none; rsi kept
        xor     edi, edi
        mov     edx, 3                  ; read and write
        mov     r10d, MAP_OWN
        mov     r8, -1
        xor     r9d, r9d
        SYS     mmap
        test    rax, rax
        ret

plat_free:                              ; rdi = what plat_alloc gave
        sub     rdi, 4096
        mov     rsi, [rdi]
        SYS     munmap
        ret

plat_prefetch:                          ; rdi = address, rsi = bytes: read them from the disk early
        mov     eax, edi
        and     eax, 4095
        sub     rdi, rax
        add     rsi, rax
        mov     edx, 3
        SYS     madvise
        ret

; ---- files ---------------------------------------------------------------

plat_map_file:                          ; rdi = path -> rax = contents (0 = cannot open), rdx = size
        SAVE    rbx, r12, r13
        xor     r12d, r12d
        mov     esi, O_CLOEXEC
        SYS     open
        test    eax, eax
        js      .ret
        mov     ebx, eax
        sub     rsp, ST_size
        mov     edi, ebx
        mov     rsi, rsp
        SYS     fstat
        mov     ecx, [rsp+ST.mode]
        mov     r13, [rsp+ST.size]
        add     rsp, ST_size
        test    eax, eax
        js      .close
        and     ecx, S_KIND
        cmp     ecx, S_FILE
        jne     .close
        xor     edi, edi
        mov     rsi, r13
        mov     edx, 1                  ; only read
        mov     r10d, 2
        mov     r8d, ebx
        xor     r9d, r9d
        SYS     mmap                    ; an empty file gives an error here
        test    rax, rax
        js      .close
        mov     r12, rax
.close:
        mov     edi, ebx
        SYS     close
.ret:
        mov     rax, r12
        mov     rdx, r13
        RESTORE rbx, r12, r13
        ret

plat_unmap:                             ; rdi = what plat_map_file gave, rsi = size
        SYS     munmap
        ret

plat_make_dir:                          ; rdi = path of a folder; nothing happens when it is there already
        mov     esi, 0o777
        SYS     mkdir
        ret

plat_remove_dir:                        ; rdi = path of a folder: it goes away when it is empty
        SYS     rmdir
        ret

plat_delete:                            ; rdi = path of a file -> eax = 0: it is still there
        SYS     unlink
        jmp     worked

plat_rename:                            ; rdi = file, rsi = its new path -> eax = 0: that did not work
        SYS     rename
worked:                                 ; eax = answer of the kernel -> eax = 1, or 0 for an error
        not     eax
        shr     eax, 31
        ret

plat_file_size:                         ; rdi = path -> rax = bytes, -1: there is no such file
        sub     rsp, ST_size
        mov     rsi, rsp
        SYS     stat
        test    eax, eax
        js      .none
        mov     eax, [rsp+ST.mode]
        and     eax, S_KIND
        cmp     eax, S_FOLDER
        je      .none
        mov     rax, [rsp+ST.size]
        jmp     .ret
.none:
        mov     rax, -1
.ret:
        add     rsp, ST_size
        ret

plat_open_write:                        ; rdi = path, esi = 1: go on at its end -> rax = the file, -1: that did not work
        mov     eax, O_WRITE | O_CREATE | O_CLOEXEC | O_APPEND
        test    esi, esi
        mov     esi, O_WRITE | O_CREATE | O_CLOEXEC | O_EMPTY
        cmovnz  esi, eax
        mov     edx, 0o666
        SYS     open
        test    rax, rax
        jns     .ret
        mov     rax, -1
.ret:
        ret

plat_write_file:                        ; rdi = file, rsi = data, rdx = bytes -> eax = 0: not all was written
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
.more:
        mov     eax, 1
        test    r13, r13
        jz      .ret
        mov     edi, ebx
        mov     rsi, r12
        mov     edx, 1 << 30
        cmp     r13, rdx
        cmovb   rdx, r13
        SYS     write
        cmp     rax, -E_INTERRUPTED
        je      .more
        cmp     rax, -E_NOT_NOW
        je      .wait
        test    rax, rax
        jle     .fail
        add     r12, rax
        sub     r13, rax
        jmp     .more
.wait:
        mov     edi, 1
        call    plat_sleep
        jmp     .more
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

plat_close:                             ; rdi = file
        SYS     close
        ret

; ---- terminal --------------------------------------------------------

plat_write:                             ; rdi = text, rsi = bytes, edx = 0 stdout, 1 stderr
        mov     rcx, rdi
        lea     edi, [rdx+1]
        mov     rdx, rsi
        mov     rsi, rcx
        call    plat_write_file
        test    eax, eax
        jnz     .ret
        cmp     dword [serving], 0      ; nobody reads it any more
        jne     .ret
        mov     edi, 1
        SYS     exit_group
.ret:
        ret

plat_read_line:                         ; rdi = buffer, esi = room -> eax = bytes, -1 at the end of input
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        xor     ebx, ebx
.next:
        mov     eax, [in_pos]
        cmp     eax, [in_len]
        jb      .byte
        xor     edi, edi
        lea     rsi, [in_buf]
        mov     edx, 65536
        SYS     read
        mov     dword [in_pos], 0
        mov     dword [in_len], 0
        test    eax, eax
        jle     .end
        mov     [in_len], eax
        jmp     .next
.end:
        test    ebx, ebx                ; last line without a line end
        jnz     .trim
        mov     ebx, -1
        jmp     .ok
.byte:
        lea     rdx, [in_buf]
        movzx   ecx, byte [rdx+rax]
        inc     dword [in_pos]
        cmp     ecx, 10
        je      .trim
        cmp     ebx, r13d
        jae     .next                   ; too long, the rest is dropped
        mov     [r12+rbx], cl
        inc     ebx
        jmp     .next
.trim:
        test    ebx, ebx
        jz      .ok
        cmp     byte [r12+rbx-1], 13
        jne     .ok
        dec     ebx
        jmp     .trim
.ok:
        mov     eax, ebx
        RESTORE rbx, r12, r13
        ret

; ---- time, processors, threads ---------------------------------------

plat_time_us:                           ; -> rax = microseconds
        mov     edi, CLOCK_STEADY
clock_us:                               ; edi = which clock -> rax = microseconds
        sub     rsp, 16
        mov     rsi, rsp
        SYS     gettime
        mov     rax, [rsp+8]
        xor     edx, edx
        mov     ecx, 1000
        div     rcx
        imul    rcx, [rsp], 1000000
        add     rax, rcx
        add     rsp, 16
        ret

plat_unix_time:                         ; -> rax = seconds since 1970
        xor     edi, edi
        call    clock_us
        xor     edx, edx
        mov     ecx, 1000000
        div     rcx
        ret

decimal:                                ; eax = number, written to rdi; rdi = its end
        xor     ecx, ecx
        mov     r8d, 10
.divide:
        xor     edx, edx
        div     r8
        push    rdx
        inc     ecx
        test    rax, rax
        jnz     .divide
.write:
        pop     rax
        add     al, '0'
        stosb
        dec     ecx
        jnz     .write
        ret

plat_yield:
        SYS     sched_yield
        ret

plat_sleep:                             ; edi = milliseconds
        mov     eax, edi
        xor     edx, edx
        mov     ecx, 1000
        div     ecx
        imul    edx, edx, 1000000
        push    rdx
        push    rax
        mov     rdi, rsp
        xor     esi, esi
        SYS     nanosleep
        add     rsp, 16
        ret

; ---- network -----------------------------------------------------------

SOCK_TIME       equ 30                  ; give up on a silent one after 30 seconds

plat_listen:                            ; edi = port, esi = IPv4 address, its first byte lowest -> eax = 1 when it is ours
        SAVE    rbx, r12
        mov     ebx, edi
        mov     r12d, esi
        mov     edi, 2                  ; IPv4
        mov     esi, SOCK_STREAM
        xor     edx, edx
        SYS     socket
        test    eax, eax
        js      .fail
        mov     [listen_sock], eax
        push    1
        mov     edi, eax
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_REUSE
        mov     r10, rsp
        mov     r8d, 4
        SYS     setsockopt
        pop     rax
        push    0
        mov     eax, r12d
        shl     rax, 32
        xchg    bl, bh
        shl     ebx, 16
        or      ebx, SOCK_FAMILY
        or      rax, rbx
        push    rax
        mov     edi, [listen_sock]
        mov     rsi, rsp
        mov     edx, 16
        SYS     bind
        add     rsp, 16
        test    eax, eax
        js      .close
        mov     edi, [listen_sock]
        mov     esi, 64
        SYS     listen
        test    eax, eax
        js      .close
        mov     eax, 1
        jmp     .ret
.close:
        mov     edi, [listen_sock]
        SYS     close
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12
        ret

plat_accept:                            ; waits for a connection -> rax = socket, -1 = none
        SAVE    rbx
        mov     edi, [listen_sock]
        call    accept_one
        test    eax, eax
        js      .none
        mov     ebx, eax
        push    1                       ; send every piece at once
        mov     edi, ebx
        mov     esi, 6
        mov     edx, 1
        mov     r10, rsp
        mov     r8d, 4
        SYS     setsockopt
        pop     rax
        push    0
        push    SOCK_TIME
        mov     edi, ebx
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_RECV_TIME
        mov     r10, rsp
        mov     r8d, 16
        SYS     setsockopt
        mov     edi, ebx
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_SEND_TIME
        mov     r10, rsp
        mov     r8d, 16
        SYS     setsockopt
        add     rsp, 16
        mov     eax, ebx
        jmp     .ret
.none:
        mov     rax, -1
.ret:
        RESTORE rbx
        ret

plat_connect:                           ; edi = IPv4 address, its first byte lowest, esi = port -> rax = socket, -1 = none
        SAVE    rbx, r12, r13
        mov     r12d, edi
        mov     r13d, esi
        mov     edi, 2                  ; IPv4
        mov     esi, SOCK_STREAM
        xor     edx, edx
        SYS     socket
        test    eax, eax
        js      .none
        mov     ebx, eax
        push    0
        mov     eax, r12d
        shl     rax, 32
        mov     ecx, r13d
        xchg    cl, ch
        shl     ecx, 16
        or      ecx, SOCK_FAMILY
        or      rax, rcx
        push    rax
        mov     edi, ebx
        mov     rsi, rsp
        mov     edx, 16
        SYS     connect
        add     rsp, 16
        test    eax, eax
        js      .close
        push    1                       ; send every piece at once
        mov     edi, ebx
        mov     esi, 6
        mov     edx, 1
        mov     r10, rsp
        mov     r8d, 4
        SYS     setsockopt
        pop     rax
        mov     eax, ebx
        jmp     .ret
.close:
        mov     edi, ebx
        SYS     close
.none:
        mov     rax, -1
.ret:
        RESTORE rbx, r12, r13
        ret

plat_sock_time:                         ; rdi = socket, esi = seconds that a transfer may stand still, 0 = for ever;
        SAVE    rbx, r12                ;   a side that is silently gone is noticed, too
        mov     ebx, edi
        mov     r12d, esi
        push    0
        push    r12
        mov     edi, ebx
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_RECV_TIME
        mov     r10, rsp
        mov     r8d, 16
        SYS     setsockopt
        mov     edi, ebx
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_SEND_TIME
        mov     r10, rsp
        mov     r8d, 16
        SYS     setsockopt
        add     rsp, 16
        push    1
        mov     edi, ebx
        mov     esi, SOCK_OPTIONS
        mov     edx, SOCK_ALIVE
        mov     r10, rsp
        mov     r8d, 4
        SYS     setsockopt
        pop     rax
        RESTORE rbx, r12
        ret

plat_reserve:                           ; rdi = bytes -> rax = addresses for them, memory only for what is written, 0 = none
        mov     rsi, rdi
        add     rsi, 4095
        and     rsi, -4096
        xor     edi, edi
        mov     edx, 3                  ; read and write
        mov     r10d, MAP_OWN | MAP_LAZY
        mov     r8, -1
        xor     r9d, r9d
        SYS     mmap
        test    rax, rax
        jns     .ret
        xor     eax, eax
.ret:
        ret

plat_commit:                            ; rdi = address in them, rsi = bytes -> eax = 1
        mov     eax, 1
        ret

plat_release:                           ; rdi = what plat_reserve gave, rsi = bytes
        add     rsi, 4095
        and     rsi, -4096
        SYS     munmap
        ret

plat_recv:                              ; rdi = socket, rsi = buffer, edx = room -> eax = bytes, 0 or less: over
        mov     edx, edx
        xor     r10d, r10d
        xor     r8d, r8d
        xor     r9d, r9d
        SYS     recvfrom
        ret

plat_send:                              ; rdi = socket, rsi = data, edx = bytes -> eax = 1 when sent
        SAVE    rbx, r12, r13
        mov     ebx, edi
        mov     r12, rsi
        mov     r13d, edx
.more:
        mov     eax, 1
        test    r13d, r13d
        jz      .ret
        mov     edi, ebx
        mov     rsi, r12
        mov     edx, r13d
        mov     r10d, SEND_QUIET
        xor     r8d, r8d
        xor     r9d, r9d
        SYS     sendto
        test    rax, rax
        jle     .fail
        add     r12, rax
        sub     r13d, eax
        jmp     .more
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

plat_gone:                              ; rdi = socket -> eax = 1: the other side has hung up
        SAVE    rbx
        mov     ebx, edi
        mov     eax, edi
        bts     rax, 32                 ; the socket, and: is there something to read?
        push    rax
        mov     rdi, rsp
        mov     esi, 1
        xor     edx, edx
        SYS     poll
        movzx   ecx, word [rsp+6]
        test    eax, eax
        jle     .no
        test    ecx, 0x38               ; an error, or hung up
        jnz     .yes
        mov     edi, ebx                ; something has come: data, or the end
        mov     rsi, rsp
        mov     edx, 1
        mov     r10d, 2                 ; only look at it
        xor     r8d, r8d
        xor     r9d, r9d
        SYS     recvfrom
        test    eax, eax
        jle     .yes
.no:
        xor     eax, eax
        jmp     .ret
.yes:
        mov     eax, 1
.ret:
        pop     rcx
        RESTORE rbx
        ret

plat_can_send:                          ; rdi = socket -> eax = 1: some thousand bytes can be sent without waiting
        mov     eax, edi
        bts     rax, 34                 ; POLLOUT
        push    rax
        mov     rdi, rsp
        mov     esi, 1
        xor     edx, edx
        SYS     poll
        test    eax, eax
        setne   al                      ; (an error will be found while sending)
        movzx   eax, al
        pop     rcx
        ret

plat_no_more:                           ; rdi = socket: nothing more will be sent
        mov     esi, 1
        SYS     shutdown
        ret

plat_hangup:                            ; rdi = socket
        push    rdi
        mov     esi, 1
        SYS     shutdown
        pop     rdi
        SYS     close
        ret

; ---- other programs ------------------------------------------------------

wait_end:                               ; edi = number of a program: wait until it has ended -> eax = 0: all went well
        push    0
        mov     rsi, rsp
        xor     edx, edx
        xor     r10d, r10d
        SYS     wait4
        pop     rax
        ret

; The same as spawn, for its output.  rdi = arguments, esi = what it reads
; -> eax = its number, 0 or less: it is not there; edx = a file to read what it writes
start_reading:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        push    0
        mov     rdi, rsp
        call    new_pipe
        pop     rbx                     ; low half: to read, high half: to write
        js      .ret
        mov     rdi, r12
        mov     esi, r13d
        mov     rdx, rbx
        shr     rdx, 32
        call    spawn
        mov     r12d, eax
        mov     rdi, rbx
        shr     rdi, 32
        SYS     close
        mov     eax, r12d
        mov     edx, ebx
        test    eax, eax
        jg      .ret
        mov     edi, ebx
        SYS     close
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

; ---- downloads ---------------------------------------------------------

HTTP_HEAD_MAX        equ 65536

struc HT                                ; a download
  .fn           resq 1
  .arg          resq 1
  .from         resq 1
  .token        resq 1
  .skip         resq 1                  ; bytes that are not wanted
  .args         resq 4
  .pid          resd 1
  .in           resd 1
  .status       resd 1
  .inside       resd 1                  ; 1 = the heads are over
  .head_n       resd 1
                resd 1
  .head         resb HTTP_HEAD_MAX + 16
  .data         resb 65536
endstruc

; curl does the work: it gets its orders through its input, where no other user of the computer can see
; the key, and gives all heads and the data to its output.
; rdi = address (http or https), rsi = first byte that is wanted, rdx = function for the data,
; rcx = its last argument, r8 = key for huggingface.co, or 0.
; The function gets rdi = data, rsi = bytes, rdx = that argument, and gives eax = 0 to end it.
; -> eax = status of HTTP, 0: no connection, -1: ended by the function, -2: the connection broke
plat_http:
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     r13, rdx
        mov     r14, rcx
        SAVE    rsi, r8
        mov     edi, HT_size
        call    plat_alloc
        mov     rbx, rax
        RESTORE rsi, r8
        mov     [rbx+HT.fn], r13
        mov     [rbx+HT.arg], r14
        mov     [rbx+HT.from], rsi
        mov     [rbx+HT.token], r8
        ; the orders
        lea     rdi, [rbx+HT.data]
        lea     rsi, [.orders]
        call    .copy
        mov     rsi, r12
        call    .quoted
        mov     rax, [rbx+HT.from]
        test    rax, rax
        jz      .no_range
        lea     rsi, [.range]
        call    .copy
        mov     rax, [rbx+HT.from]
        call    decimal
        lea     rsi, [.range_end]
        call    .copy
.no_range:
        mov     rax, [rbx+HT.token]
        test    rax, rax
        jz      .no_token
        lea     rsi, [.key]
        call    .copy
        mov     rsi, [rbx+HT.token]
        call    .quoted
.no_token:
        lea     r12, [rbx+HT.data]
        sub     rdi, r12
        mov     r13, rdi                ; bytes of them
        push    0
        mov     rdi, rsp
        call    new_pipe
        pop     r14
        js      .done
        lea     rdi, [rbx+HT.args]
        lea     rax, [.curl]
        mov     [rdi], rax
        lea     rax, [.plain]           ; without the settings of the user, which could change the output
        mov     [rdi+8], rax
        lea     rax, [.input]
        mov     [rdi+16], rax
        mov     esi, r14d
        call    start_reading
        mov     [rbx+HT.pid], eax
        mov     [rbx+HT.in], edx
        mov     edi, r14d
        SYS     close
        shr     r14, 32
        cmp     dword [rbx+HT.pid], 0
        jle     .no_orders
        mov     edi, r14d
        mov     rsi, r12
        mov     rdx, r13
        call    plat_write_file
.no_orders:
        mov     rdi, r12                ; the key is in there
        mov     rcx, r13
        xor     eax, eax
        rep     stosb
        mov     edi, r14d
        SYS     close
        cmp     dword [rbx+HT.pid], 0
        jle     .done

.read:
        mov     edi, [rbx+HT.in]
        lea     rsi, [rbx+HT.data]
        mov     edx, 65536
        SYS     read
        cmp     rax, -E_INTERRUPTED
        je      .read
        test    rax, rax
        jle     .over
        lea     r12, [rbx+HT.data]
        mov     r13, rax
        cmp     dword [rbx+HT.inside], 0
        jne     .deliver
.head:                                  ; a head ends with an empty line
        movzx   eax, byte [r12]
        inc     r12
        dec     r13
        mov     ecx, [rbx+HT.head_n]
        cmp     ecx, HTTP_HEAD_MAX
        jae     .head_next
        cmp     eax, 13
        je      .head_next
        lea     rdx, [rbx+HT.head]
        mov     [rdx+rcx], al
        inc     dword [rbx+HT.head_n]
        cmp     eax, 10
        jne     .head_next
        cmp     byte [rdx+rcx-1], 10
        jne     .head_next
        call    .status
        jnz     .inside
.head_next:
        test    r13, r13
        jnz     .head
        jmp     .read
.inside:
        mov     dword [rbx+HT.inside], 1
        mov     eax, [rbx+HT.status]
        cmp     eax, 300
        jae     .stop
        cmp     eax, 206                ; else the server sends everything from the beginning
        je      .deliver
        mov     rax, [rbx+HT.from]
        mov     [rbx+HT.skip], rax
.deliver:
        mov     rdi, r12
        mov     rsi, r13
        mov     rax, [rbx+HT.skip]
        cmp     rax, rsi
        cmova   rax, rsi
        sub     [rbx+HT.skip], rax
        add     rdi, rax
        sub     rsi, rax
        jz      .read
        mov     rdx, [rbx+HT.arg]
        call    [rbx+HT.fn]
        test    eax, eax
        jnz     .read
        mov     dword [rbx+HT.status], -1
.stop:                                  ; the rest is not wanted
        mov     edi, [rbx+HT.pid]
        mov     esi, 15
        SYS     kill
        call    .end
        jmp     .done
.over:
        call    .end
        test    eax, eax
        jz      .done
        cmp     dword [rbx+HT.status], 0
        je      .done
        mov     dword [rbx+HT.status], -2
.done:
        mov     r12d, [rbx+HT.status]
        mov     rdi, rbx
        call    plat_free
        mov     eax, r12d
        RESTORE rbx, r12, r13, r14
        ret

.end:                                   ; -> eax = 0: curl was content
        mov     edi, [rbx+HT.in]
        SYS     close
        mov     edi, [rbx+HT.pid]
        jmp     wait_end

.status:                                ; -> ZF set: another head follows this one
        mov     ecx, [rbx+HT.head_n]
        mov     dword [rbx+HT.head_n], 0
        lea     rsi, [rbx+HT.head]
        mov     byte [rsi+rcx], 0
.word:                                  ; HTTP/2 200
        lodsb
        test    al, al
        jz      .none
        cmp     al, ' '
        jne     .word
        xor     edx, edx
.digit:
        lodsb
        sub     al, '0'
        cmp     al, 9
        ja      .number
        movzx   eax, al
        imul    edx, edx, 10
        add     edx, eax
        jmp     .digit
.number:
        dec     rsi
        mov     al, 1
        mov     [rbx+HT.status], edx
        cmp     edx, 200
        jb      .none
        cmp     edx, 300
        jb      .last
        cmp     edx, 400
        jae     .last
.line:                                  ; somewhere else: curl goes there, when it is said where
        test    al, al
        jz      .last
        lodsb
        cmp     al, 10
        jne     .line
        mov     rax, [rsi]
        mov     rdx, 0x2020202020202020
        or      rax, rdx
        mov     rdx, 'location'
        cmp     rax, rdx
        jne     .line_next
        cmp     byte [rsi+8], ':'
        je      .none
.line_next:
        mov     al, 1
        jmp     .line
.last:
        or      eax, 1
        ret
.none:
        cmp     eax, eax
        ret

.copy:                                  ; the text rsi to rdi; rdi = its end
        lodsb
        stosb
        test    al, al
        jnz     .copy
        dec     rdi
        ret
.quoted:                                ; the same, with a quote and a line end after it
        lodsb
        test    al, al
        jz      .quoted_end
        cmp     al, ' '
        jb      .quoted
        cmp     al, '"'
        je      .escape
        cmp     al, '\'
        jne     .plain_letter
.escape:
        mov     byte [rdi], '\'
        inc     rdi
.plain_letter:
        stosb
        jmp     .quoted
.quoted_end:
        mov     word [rdi], '"' | 10 << 8
        add     rdi, 2
        ret

section .rdata
.curl:          db "curl", 0
.plain:         db "-q", 0
.input:         db "-K-", 0
.orders:        db "silent", 10, "show-error", 10, "include", 10, "suppress-connect-headers", 10, "location", 10
                db "max-redirs = 10", 10, "globoff", 10, "connect-timeout = 30", 10
                db "speed-limit = 1", 10, "speed-time = 60", 10, 'proto = "=http,https"', 10
                db 'user-agent = "gguf-downloader/1.0"', 10, 'url = "', 0
.range:         db 'range = "', 0
.range_end:     db '-"', 10, 0
.key:           db 'header = "Authorization: Bearer ', 0
section CODE
