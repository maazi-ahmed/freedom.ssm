; ======================================================================
; unix.asm - everything the program asks from the operating system, on
;            Linux.  There is no library between them: it calls the kernel.
;            Only https is left to another program, curl.
; ======================================================================

%define UNIX
%define HOME_ENV "HOME"                 ; which variable names the folder of the user
%define NET_HINT " (the program curl is needed for that)"

; SYS name    calls the kernel.  Arguments rdi rsi rdx r10 r8 r9 -> rax, negative: it did not work.
;             Changes rcx and r11, too
%macro SYS 1
        mov     eax, SYS_%1
        syscall
%endmacro

SYS_read        equ 0
SYS_write       equ 1
SYS_open        equ 2
SYS_close       equ 3
SYS_stat        equ 4
SYS_fstat       equ 5
SYS_poll        equ 7
SYS_mmap        equ 9
SYS_mprotect    equ 10
SYS_munmap      equ 11
SYS_sigaction   equ 13
SYS_sigprocmask equ 14
SYS_sigreturn   equ 15
SYS_sched_yield equ 24
SYS_madvise     equ 28
SYS_dup2        equ 33
SYS_nanosleep   equ 35
SYS_socket      equ 41
SYS_sendto      equ 44
SYS_recvfrom    equ 45
SYS_shutdown    equ 48
SYS_bind        equ 49
SYS_listen      equ 50
SYS_setsockopt  equ 54
SYS_clone       equ 56
SYS_vfork       equ 58
SYS_execve      equ 59
SYS_exit        equ 60
SYS_wait4       equ 61
SYS_kill        equ 62
SYS_rename      equ 82
SYS_mkdir       equ 83
SYS_rmdir       equ 84
SYS_unlink      equ 87
SYS_readlink    equ 89
SYS_sysinfo     equ 99
SYS_statfs      equ 137
SYS_futex       equ 202
SYS_getaffinity equ 204
SYS_getdents    equ 217
SYS_gettime     equ 228
SYS_exit_group  equ 231
SYS_fstatat     equ 262
SYS_accept4     equ 288
SYS_pipe2       equ 293

O_WRITE         equ 1                   ; 0 = only read
O_CREATE        equ 0x40
O_EMPTY         equ 0x200
O_APPEND        equ 0x400
O_FOLDER        equ 0x10000
O_CLOEXEC       equ 0x80000             ; programs that are started from here do not get the file

struc ST                                ; what the kernel tells about a file
                resb 24
  .mode         resd 1
                resb 20
  .size         resq 1
                resb 88
endstruc
S_FOLDER        equ 0x4000              ; in ST.mode
S_FILE          equ 0x8000
S_KIND          equ 0xF000

STACK_BYTES     equ 2 << 20             ; for every thread

section .bss
        alignb  8
start_stack     resq 1                  ; the stack as the kernel gave it: arguments and environment
listen_sock     resd 1
stop_flag       resd 1                  ; set by Ctrl+C while a reply is being written
busy_flag       resd 1                  ; 1 while a reply is being written
in_pos          resd 1
in_len          resd 1
argc            resd 1
argv            resq 256
in_buf          resb 65536

section .text

; ---- start and end ---------------------------------------------------

unix_start:                             ; the kernel begins here
        mov     [start_stack], rsp
        jmp     start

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
.signals:       db 11, 7, 4, 8, 0
section .text

on_signal:                              ; edi = number, rsi = function for it
        push    0                       ; nothing else is held back meanwhile
        lea     rax, [.restore]
        push    rax
        push    0x14000004              ; calls go on after it, three arguments
        push    rsi
        mov     rsi, rsp
        xor     edx, edx
        mov     r10d, 8
        SYS     sigaction
        add     rsp, 32
        ret
.restore:
        SYS     sigreturn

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
        mov     r13, rdx
        call    log_on
        cmp     ebx, 7
        jne     .other
        PRINT   10, "error: the model file can no longer be read from the disk", 10
        jmp     .end
.other:
        PRINT   10, "internal error "
        mov     edi, ebx
        call    out_dec
        PRINT   " at image+"
        mov     rdi, [r13+168]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   ", address "
        mov     rdi, [r12+16]
        call    out_hex
        PRINT   10, "r8-r15 rdi rsi rbp rbx rdx rax rcx rsp:"
        lea     r14, [r13+40]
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

plat_args:
        mov     rsi, [start_stack]
        mov     ecx, [rsi]
        cmp     ecx, 255
        jbe     .count
        mov     ecx, 255
.count:
        mov     [argc], ecx
        add     rsi, 8
        lea     rdi, [argv]
        rep     movsq
        ret

environment:                            ; -> rax = pointers to its texts, the last one is 0
        mov     rax, [start_stack]
        mov     rcx, [rax]
        lea     rax, [rax+rcx*8+16]
        ret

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
        mov     rsi, rdi
        lea     rdi, [.self]
        mov     edx, 3071
        SYS     readlink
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
section .rdata
.self:          db "/proc/self/exe", 0
section .text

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
        mov     r10d, 0x22              ; of our own, no file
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

plat_memory:                            ; -> rax = bytes of memory this computer has
        sub     rsp, 128
        mov     rdi, rsp
        SYS     sysinfo
        mov     eax, [rsp+104]          ; the unit
        imul    rax, [rsp+32]
        add     rsp, 128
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

; Calls a function for everything in a folder.  rdi = path of the folder, rsi = function, rdx = its last argument.
; The function gets rdi = name (ends in 0), esi = 1 for a folder, rdx = bytes, rcx = that argument.
; -> eax = 0: there is no such folder
DIR_ROOM        equ 8192
plat_dir:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, DIR_ROOM + ST_size
        mov     r12, rsi
        mov     r13, rdx
        mov     esi, O_FOLDER | O_CLOEXEC
        SYS     open
        mov     ebx, eax
        xor     eax, eax
        test    ebx, ebx
        js      .ret
.read:
        mov     edi, ebx
        mov     rsi, rsp
        mov     edx, DIR_ROOM
        SYS     getdents
        test    eax, eax
        jle     .end
        mov     r14, rsp
        lea     r15, [rsp+rax]
.entry:
        lea     rbp, [r14+19]           ; its name
        cmp     word [rbp], '.'         ; the folder itself, and the one it is in
        je      .skip
        cmp     word [rbp], '..'
        jne     .ask
        cmp     byte [rbp+2], 0
        je      .skip
.ask:
        mov     edi, ebx
        mov     rsi, rbp
        lea     rdx, [rsp+DIR_ROOM]
        xor     r10d, r10d
        SYS     fstatat
        test    eax, eax
        js      .skip
        mov     rdi, rbp
        mov     eax, [rsp+DIR_ROOM+ST.mode]
        and     eax, S_KIND
        xor     esi, esi
        cmp     eax, S_FOLDER
        sete    sil
        mov     rdx, [rsp+DIR_ROOM+ST.size]
        mov     rcx, r13
        call    r12
.skip:
        movzx   eax, word [r14+16]
        add     r14, rax
        cmp     r14, r15
        jb      .entry
        jmp     .read
.end:
        mov     edi, ebx
        SYS     close
        mov     eax, 1
.ret:
        add     rsp, DIR_ROOM + ST_size
        RESTORE rbx, rbp, r12, r13, r14, r15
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

plat_disk_free:                         ; rdi = path of a folder -> rax = bytes that are free there
        sub     rsp, 128
        mov     rsi, rsp
        SYS     statfs
        test    eax, eax
        mov     rax, -1
        js      .ret
        mov     rax, [rsp+8]
        imul    rax, [rsp+32]
.ret:
        add     rsp, 128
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
        cmp     rax, -4                 ; a signal came
        je      .more
        cmp     rax, -11                ; not now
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
        mov     edi, 1                  ; a clock nobody sets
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

; The time zone is a matter of files with rules; the program date knows them.
plat_local_time:                        ; rdi = room for 7 dwords: year, month, day, hour, minute, second, day of the week
        SAVE    rbx, r12, r13
        sub     rsp, 128
        mov     rbx, rdi
        lea     rax, [.date]
        mov     [rsp], rax
        lea     rax, [.form]
        mov     [rsp+8], rax
        mov     qword [rsp+16], 0
        mov     rdi, rsp
        mov     esi, -1
        call    start_reading           ; -> eax = its number, edx = what it writes
        mov     r12d, eax
        mov     r13d, edx
        test    eax, eax
        jle     .none
        mov     edi, r13d
        lea     rsi, [rsp+32]
        mov     edx, 95
        SYS     read
        push    rax
        mov     edi, r13d
        SYS     close
        mov     edi, r12d
        call    wait_end
        pop     rax
        cmp     eax, 20
        jl      .none
        mov     byte [rsp+32+rax], 0
        lea     rsi, [rsp+32]
        xor     ecx, ecx
.number:
        xor     edx, edx
.digit:
        movzx   eax, byte [rsi]
        inc     rsi
        sub     eax, '0'
        cmp     eax, 9
        ja      .number_end
        imul    edx, edx, 10
        add     edx, eax
        jmp     .digit
.number_end:
        mov     [rbx+rcx*4], edx
        inc     ecx
        cmp     ecx, 7
        jb      .number
        jmp     .ret
.none:                                  ; that of Greenwich
        call    plat_unix_time
        xor     edx, edx
        mov     ecx, 60
        div     rcx
        mov     [rbx+20], edx
        xor     edx, edx
        div     rcx
        mov     [rbx+16], edx
        xor     edx, edx
        mov     ecx, 24
        div     rcx
        mov     [rbx+12], edx
        mov     r8, rax                 ; days since 1970, a Thursday
        add     rax, 4
        xor     edx, edx
        mov     ecx, 7
        div     rcx
        mov     [rbx+24], edx
        ; years of 400: a year begins in March here, so that the odd day is its last
        lea     rax, [r8+719468]
        xor     edx, edx
        mov     ecx, 146097
        div     rcx
        mov     r9, rax                 ; times 400 years
        mov     r8, rdx                 ; day of them
        mov     rax, r8
        xor     edx, edx
        mov     ecx, 1460
        div     rcx
        mov     r10, r8
        sub     r10, rax
        mov     rax, r8
        xor     edx, edx
        mov     ecx, 36524
        div     rcx
        add     r10, rax
        mov     rax, r8
        xor     edx, edx
        mov     ecx, 146096
        div     rcx
        sub     r10, rax
        mov     rax, r10
        xor     edx, edx
        mov     ecx, 365
        div     rcx
        mov     r10, rax                ; year of them
        imul    r11, rax, 365
        mov     rax, r10
        shr     rax, 2
        add     r11, rax
        mov     rax, r10
        xor     edx, edx
        mov     ecx, 100
        div     rcx
        sub     r11, rax
        sub     r8, r11                 ; day of the year
        imul    r9, r9, 400
        add     r9, r10
        lea     rax, [r8+r8*4+2]
        xor     edx, edx
        mov     ecx, 153
        div     rcx
        mov     r10, rax                ; month, 0 = March
        imul    rax, rax, 153
        add     rax, 2
        xor     edx, edx
        mov     ecx, 5
        div     rcx
        sub     r8, rax
        inc     r8
        mov     [rbx+8], r8d
        lea     eax, [r10+3]
        cmp     eax, 12
        jbe     .month
        sub     eax, 12
        inc     r9
.month:
        mov     [rbx+4], eax
        mov     [rbx], r9d
.ret:
        add     rsp, 128
        RESTORE rbx, r12, r13
        ret
section .rdata
.date:          db "date", 0
.form:          db "+%Y %m %d %H %M %S %w", 0
section .text

; Counts the first ones of those that share a core
plat_cores:                             ; -> eax = processor cores (not hardware threads)
        SAVE    rbx, r12, r13
        sub     rsp, 128 + 128
        xor     edi, edi
        mov     esi, 128
        mov     rdx, rsp
        SYS     getaffinity
        xor     r12d, r12d
        test    eax, eax
        jle     .one
        lea     r13d, [rax*8]
        xor     ebx, ebx
.next:
        bt      [rsp], rbx              ; may we use it?
        jnc     .step
        lea     rsi, [.path]
        lea     rdi, [rsp+128]
        mov     ecx, .number - .path
        rep     movsb
        mov     eax, ebx
        call    decimal
        lea     rsi, [.rest]
        mov     ecx, .rest_end - .rest
        rep     movsb
        lea     rdi, [rsp+128]
        mov     esi, O_CLOEXEC
        SYS     open
        test    eax, eax
        js      .count
        push    rax
        mov     edi, eax
        lea     rsi, [rsp+8+128]
        mov     edx, 100
        SYS     read
        xchg    rax, [rsp]
        mov     edi, eax
        SYS     close
        pop     rax
        test    eax, eax
        jle     .count
        mov     byte [rsp+128+rax], 0
        lea     rsi, [rsp+128]
        xor     edx, edx
.digit:
        movzx   eax, byte [rsi]
        inc     rsi
        sub     eax, '0'
        cmp     eax, 9
        ja      .first
        imul    edx, edx, 10
        add     edx, eax
        jmp     .digit
.first:
        cmp     edx, ebx
        jne     .step
.count:
        inc     r12d
.step:
        inc     ebx
        cmp     ebx, r13d
        jb      .next
.one:
        mov     eax, 1
        cmp     r12d, eax
        cmovb   r12d, eax
        mov     eax, r12d
        add     rsp, 128 + 128
        RESTORE rbx, r12, r13
        ret
section .rdata
.path:          db "/sys/devices/system/cpu/cpu"
.number:
.rest:          db "/topology/thread_siblings_list", 0
.rest_end:
section .text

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

; The highest 32 bytes of the stack of a thread: its function, the argument, and the stack itself
plat_thread:                            ; rdi = function (gets its argument in rcx), rsi = argument
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13, rsi
        mov     esi, STACK_BYTES
        call    map_memory
        js      .none
        mov     rbx, rax
        mov     rdi, rax                ; the lowest page of it cannot be used: a stack too deep is noticed
        mov     esi, 4096
        xor     edx, edx
        SYS     mprotect
        lea     rsi, [rbx+STACK_BYTES-32]
        mov     [rsi], r12
        mov     [rsi+8], r13
        mov     [rsi+16], rbx
        mov     edi, 0x000D0F00         ; memory, files, signals and the place in memory are shared; r8 = fs
        xor     edx, edx
        xor     r10d, r10d
        lea     r8, [rsi+16]
        SYS     clone
        test    rax, rax
        jz      .begin
        js      .no_thread
        mov     eax, 1
.ret:
        RESTORE rbx, r12, r13
        ret
.no_thread:
        mov     rdi, rbx
        mov     esi, STACK_BYTES
        SYS     munmap
.none:
        xor     eax, eax                ; eax = 0 when there is no thread
        jmp     .ret
.begin:                                 ; the new thread
        pop     rax
        pop     rcx
        xor     ebp, ebp
        call    rax

plat_thread_end:                        ; ends the calling thread
        lea     rsi, [.all]             ; no signal may come while there is no stack
        xor     edi, edi
        xor     edx, edx
        mov     r10d, 8
        SYS     sigprocmask
        mov     rdi, [fs:0]
        mov     esi, STACK_BYTES
        SYS     munmap
        xor     edi, edi
        SYS     exit
section .rdata
        align   8, db 0
.all:           dq -1
section .text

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

plat_wait:                              ; rdi = address of a dword: sleep while it is esi
        mov     edx, esi
        mov     esi, 128                ; wait, only for threads of this program
        xor     r10d, r10d
        SYS     futex
        ret

plat_wake_all:                          ; rdi = that address
        mov     esi, 129
        mov     edx, 0x7FFFFFFF
        SYS     futex
        ret

; ---- network -----------------------------------------------------------

SOCK_TIME       equ 30                  ; give up on a silent one after 30 seconds

plat_listen:                            ; edi = port, esi = IPv4 address, its first byte lowest -> eax = 1 when it is ours
        SAVE    rbx, r12
        mov     ebx, edi
        mov     r12d, esi
        mov     edi, 2                  ; IPv4
        mov     esi, 1 | O_CLOEXEC      ; stream
        xor     edx, edx
        SYS     socket
        test    eax, eax
        js      .fail
        mov     [listen_sock], eax
        push    1                       ; the port is free as soon as the program has ended
        mov     edi, eax
        mov     esi, 1
        mov     edx, 2
        mov     r10, rsp
        mov     r8d, 4
        SYS     setsockopt
        pop     rax
        push    0
        mov     eax, r12d
        shl     rax, 32
        xchg    bl, bh
        shl     ebx, 16
        or      ebx, 2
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
        xor     esi, esi
        xor     edx, edx
        mov     r10d, O_CLOEXEC
        SYS     accept4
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
        mov     esi, 1
        mov     edx, 20
        mov     r10, rsp
        mov     r8d, 16
        SYS     setsockopt
        mov     edi, ebx
        mov     esi, 1
        mov     edx, 21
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
        mov     r10d, 0x4000            ; no signal when it is gone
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

; Starts one.  rdi = pointers to its name and arguments, the last one 0; esi = the file it reads, edx = the
; one it writes, -1 = none; what it complains about comes to our stderr -> eax = its number, 0 or less: it is not there
spawn:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 4096 + 16
        mov     r12, rdi
        mov     r13d, esi
        mov     r14d, edx
        lea     rdi, [.null]
        mov     esi, 2 | O_CLOEXEC
        SYS     open
        mov     r15d, eax
        test    r13d, r13d
        cmovs   r13d, eax
        test    r14d, r14d
        cmovs   r14d, eax
        call    environment
        mov     rbx, rax
        mov     dword [rsp+4096], 0
        SYS     vfork                   ; the new process shares the memory until it has become the other program
        test    eax, eax
        jnz     .parent
        mov     edi, r13d
        xor     esi, esi
        SYS     dup2
        mov     edi, r14d
        mov     esi, 1
        SYS     dup2
        lea     rdi, [.path]            ; the folders of programs
        mov     rbp, rbx
.variable:
        mov     rsi, [rbp]
        add     rbp, 8
        test    rsi, rsi
        jz      .usual
        cmp     dword [rsi], 'PATH'
        jne     .variable
        cmp     byte [rsi+4], '='
        jne     .variable
        add     rsi, 5
        jmp     .folder
.usual:
        lea     rsi, [.path]
.folder:
        mov     rdi, rsp
        lea     rdx, [rsp+3800]
.letter:
        lodsb
        test    al, al
        jz      .slash
        cmp     al, ':'
        je      .slash
        cmp     rdi, rdx
        jae     .letter
        stosb
        jmp     .letter
.slash:
        mov     r15d, eax               ; 0 = this was the last one
        mov     al, '/'
        stosb
        mov     rcx, [r12]
.name:
        mov     al, [rcx]
        inc     rcx
        stosb
        test    al, al
        jnz     .name
        mov     r13, rsi
        mov     rdi, rsp
        mov     rsi, r12
        mov     rdx, rbx
        SYS     execve                  ; comes back only when it is not there
        mov     rsi, r13
        test    r15b, r15b
        jnz     .folder
        mov     dword [rsp+4096], 1
        mov     edi, 127
        SYS     exit
.parent:
        mov     ebx, eax
        mov     edi, r15d
        SYS     close
        cmp     dword [rsp+4096], 0
        je      .ret
        mov     edi, ebx
        call    wait_end
        xor     ebx, ebx
.ret:
        mov     eax, ebx
        add     rsp, 4096 + 16
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
section .rdata
.null:          db "/dev/null", 0
.path:          db "/usr/local/bin:/usr/bin:/bin", 0
section .text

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
        mov     esi, O_CLOEXEC
        SYS     pipe2
        pop     rbx                     ; low half: to read, high half: to write
        test    eax, eax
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

plat_open_url:                          ; rdi = address: shows it in the user's browser
        SAVE    rbx
        sub     rsp, 32
        mov     rbx, rdi
        LSTR    rdi, ecx, "DISPLAY", 0  ; without windows there is no browser to open
        mov     rsi, rsp
        mov     edx, 32
        call    plat_env
        test    eax, eax
        jnz     .show
        LSTR    rdi, ecx, "WAYLAND_DISPLAY", 0
        mov     rsi, rsp
        mov     edx, 32
        call    plat_env
        test    eax, eax
        jz      .ret
.show:
        LSTR    rdi, ecx, "xdg-open", 0
        mov     [rsp], rdi
        mov     [rsp+8], rbx
        mov     qword [rsp+16], 0
        mov     rdi, rsp
        mov     esi, -1
        mov     edx, -1
        call    spawn
.ret:
        add     rsp, 32
        RESTORE rbx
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
        mov     esi, O_CLOEXEC
        SYS     pipe2
        pop     r14
        test    eax, eax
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
        cmp     rax, -4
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
section .text
