; ======================================================================
; macos.asm - how macOS is asked: through its system library, because only
;             that stays the same from one version to the next.  What macOS
;             has in common with Linux is in unix.asm.
; ======================================================================

; SYS name    calls a function of the library, see IMPORTS in macho64.inc.  Everything is as with the kernel of Linux:
;             arguments rdi rsi rdx r10 r8 r9 -> rax, negative: the number of the error.  Changes rcx and r11, too
%macro SYS 1
        call    sys_%1
%endmacro

O_WRITE         equ 1                   ; 0 = only read
O_APPEND        equ 8
O_CREATE        equ 0x200
O_EMPTY         equ 0x400
O_CLOEXEC       equ 0x1000000           ; programs that are started from here do not get the file

struc ST                                ; what the system tells about a file
                resb 4
  .mode         resd 1                  ; (the upper half is something else)
                resb 88
  .size         resq 1
                resb 40
endstruc

MAP_OWN         equ 0x1002              ; memory of our own, no file
MAP_LAZY        equ 0x40                ;   pages only when they are written, nothing is put aside for them
SOCK_ALIVE      equ 8                   ; a side that is silently gone is noticed
E_INTERRUPTED   equ 4                   ; a signal came
E_NOT_NOW       equ 35
CLOCK_STEADY    equ 6                   ; a clock nobody sets
SOCK_FAMILY     equ 16 | 2 << 8         ; how an address begins: its 16 bytes, IPv4
SOCK_STREAM     equ 1
SOCK_OPTIONS    equ 0xFFFF              ; those of all sockets
SOCK_REUSE      equ 4                   ;   the port is free as soon as the program has ended
SOCK_RECV_TIME  equ 0x1006
SOCK_SEND_TIME  equ 0x1005
SEND_QUIET      equ 0                   ; (the signal for a side that is gone is passed over)

SIG_DISK        equ 10                  ; a file that is used as memory cannot be read
CRASH_PLACE     equ 24                  ; where the address is that was wrong
CRASH_AT        equ 128                 ; behind the first register: the address of the instruction
%define CRASH_NAMES "rax rbx rcx rdx rdi rsi rbp rsp r8-r15:"
%macro CRASH_REGS 1                     ; rdx = what the system tells -> the 16 registers, behind them rip
        mov     %1, [rdx+48]
        add     %1, 16
%endmacro

STACK_BYTES     equ 2 << 20             ; for every thread

section .bss
        alignb  8
start_args      resq 1
start_env       resq 1
start_n         resd 1

section CODE

; ---- calls ---------------------------------------------------------------

%macro IMPORT 3
sys_%1:
        lea     rax, [import_%1]
  %ifidn %3, INT
        jmp     sys_int
  %else
        jmp     sys_long
  %endif
%endmacro
        IMPORTS

sys_int:                                ; the function whose address is at rax gives 32 bits
        call    sys_call
        cdqe
        jmp     sys_result
sys_long:
        call    sys_call
sys_result:
        cmp     rax, -1
        je      .error
        ret
.error:
        lea     rax, [import_errno]
        call    sys_call
        mov     eax, [rax]
        neg     rax
        ret

sys_call:                               ; a function of C keeps less than the kernel of Linux, and wants the stack even
        push    rbx
        mov     rbx, rsp
        push    rdi
        push    rsi
        push    rdx
        push    r8
        push    r9
        push    r10
        mov     r11, [rax]
        mov     rcx, r10
        and     rsp, -16
        xor     eax, eax                ; no vectors among the arguments
        call    r11
        mov     rdi, [rbx-8]
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-24]
        mov     r8, [rbx-32]
        mov     r9, [rbx-40]
        mov     r10, [rbx-48]
        mov     rsp, rbx
        pop     rbx
        ret

; ---- start -------------------------------------------------------------

unix_start:                             ; called like main: edi = arguments, rsi = pointers to them, rdx = environment
        mov     [start_n], edi
        mov     [start_args], rsi
        mov     [start_env], rdx
        jmp     start

on_signal:                              ; edi = number, rsi = function for it
        mov     rax, 0x42 << 32         ; calls go on after it, three arguments; nothing else is held back meanwhile
        push    rax
        push    rsi
        mov     rsi, rsp
        xor     edx, edx
        SYS     sigaction
        add     rsp, 16
        ret

plat_args:
        mov     ecx, [start_n]
        cmp     ecx, 255
        jbe     .count
        mov     ecx, 255
.count:
        mov     [argc], ecx
        mov     rsi, [start_args]
        lea     rdi, [argv]
        rep     movsq
        ret

environment:                            ; -> rax = pointers to its texts, the last one is 0
        mov     rax, [start_env]
        ret

own_path:                               ; rdi = room for 3072 bytes -> rax = bytes of the path of this program, 0: nobody knows
        SAVE    rbx
        sub     rsp, 1024 + 16
        mov     rbx, rdi
        mov     rdi, rsp
        lea     rsi, [rsp+1024]
        mov     dword [rsi], 1024
        SYS     own_path
        test    eax, eax
        mov     eax, 0
        jnz     .ret
        mov     rdi, rsp                ; without links and dots
        mov     rsi, rbx
        SYS     realpath
        test    rax, rax
        jle     .none
        mov     rdi, rbx
        call    str_len
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        add     rsp, 1024 + 16
        RESTORE rbx
        ret

setting:                                ; rdi = name of a number the system knows -> rax, 0: there is none
        push    0
        push    8                       ; its bytes
        lea     rsi, [rsp+8]
        mov     rdx, rsp
        xor     r10d, r10d
        xor     r8d, r8d
        SYS     sysctl
        pop     rcx
        pop     rcx
        test    eax, eax
        mov     eax, 0
        cmovns  rax, rcx
        ret

plat_memory:                            ; -> rax = bytes of memory this computer has
        lea     rdi, [.name]
        jmp     setting
section .rdata
.name:          db "hw.memsize", 0
section CODE

plat_free_memory:                       ; -> rax = bytes of memory there are (what is free is not asked for here)
        jmp     plat_memory

; Those that are fast, when there are two kinds of them
plat_cores:                             ; -> eax = processor cores (not hardware threads)
        lea     rdi, [.fast]
        call    setting
        test    eax, eax
        jg      .ret
        lea     rdi, [.all]
        call    setting
        test    eax, eax
        jg      .ret
        mov     eax, 1
.ret:
        ret
section .rdata
.fast:          db "hw.perflevel0.physicalcpu", 0
.all:           db "hw.physicalcpu", 0
section CODE

; ---- folders -------------------------------------------------------------

; Calls a function for everything in a folder.  rdi = path of the folder, rsi = function, rdx = its last argument.
; The function gets rdi = name (ends in 0), esi = 1 for a folder, rdx = bytes, rcx = that argument.
; -> eax = 0: there is no such folder
plat_dir:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, ST_size
        mov     r12, rsi
        mov     r13, rdx
        SYS     opendir
        mov     rbx, rax
        test    rax, rax
        mov     eax, 0
        jle     .ret
        mov     rdi, rbx
        SYS     dirfd
        mov     ebp, eax
.entry:
        mov     rdi, rbx
        SYS     readdir
        test    rax, rax
        jle     .end
        lea     r14, [rax+21]           ; its name
        cmp     word [r14], '.'         ; the folder itself, and the one it is in
        je      .entry
        cmp     word [r14], '..'
        jne     .ask
        cmp     byte [r14+2], 0
        je      .entry
.ask:
        mov     edi, ebp
        mov     rsi, r14
        mov     rdx, rsp
        xor     r10d, r10d
        SYS     fstatat
        test    eax, eax
        js      .entry
        mov     rdi, r14
        mov     eax, [rsp+ST.mode]
        and     eax, S_KIND
        xor     esi, esi
        cmp     eax, S_FOLDER
        sete    sil
        mov     rdx, [rsp+ST.size]
        mov     rcx, r13
        call    r12
        jmp     .entry
.end:
        mov     rdi, rbx
        SYS     closedir
        mov     eax, 1
.ret:
        add     rsp, ST_size
        RESTORE rbx, rbp, r12, r13, r14
        ret

plat_disk_free:                         ; rdi = path of a folder -> rax = bytes that are free there
        sub     rsp, 2176
        mov     rsi, rsp
        SYS     statfs
        test    eax, eax
        mov     rax, -1
        js      .ret
        mov     eax, [rsp]
        imul    rax, [rsp+24]
.ret:
        add     rsp, 2176
        ret

; ---- threads -------------------------------------------------------------

plat_thread:                            ; rdi = function (gets its argument in rcx), rsi = argument -> eax = 0: there is no thread
        SAVE    rbx, r12, r13
        sub     rsp, 80                 ; how the thread shall be (64 bytes), its number
        mov     r12, rdi
        mov     r13, rsi
        mov     esi, 4096               ; for the two
        call    map_memory
        js      .none
        mov     rbx, rax
        mov     [rbx], r12
        mov     [rbx+8], r13
        mov     rdi, rsp
        SYS     attr_new
        mov     rdi, rsp
        mov     esi, STACK_BYTES
        SYS     attr_stack
        mov     rdi, rsp
        mov     esi, 2                  ; nobody waits for its end
        SYS     attr_alone
        lea     rdi, [rsp+64]
        mov     rsi, rsp
        lea     rdx, [.begin]
        mov     r10, rbx
        SYS     thread_new
        mov     r12d, eax
        mov     rdi, rsp
        SYS     attr_end
        mov     eax, 1
        test    r12d, r12d
        jz      .ret
        mov     rdi, rbx
        mov     esi, 4096
        SYS     munmap
.none:
        xor     eax, eax
.ret:
        add     rsp, 80
        RESTORE rbx, r12, r13
        ret
.begin:                                 ; the new thread, rdi = where the two are
        push    qword [rdi]
        push    qword [rdi+8]
        mov     esi, 4096
        SYS     munmap
        pop     rcx
        pop     rax
        xor     ebp, ebp
        call    rax

plat_thread_end:                        ; ends the calling thread
        xor     edi, edi
        SYS     thread_end

plat_wait:                              ; rdi = address of a dword: sleep while it is esi
        mov     edx, esi
        mov     rsi, rdi
        mov     edi, 1                  ; compare and wait
        xor     r10d, r10d              ; as long as it takes
        SYS     ulock_wait
        ret

plat_wake_all:                          ; rdi = that address
        mov     rsi, rdi
        mov     edi, 0x101
        xor     edx, edx
        SYS     ulock_wake
        ret

; ---- time ----------------------------------------------------------------

plat_local_time:                        ; rdi = room for 7 dwords: year, month, day, hour, minute, second, day of the week
        SAVE    rbx
        sub     rsp, 64                 ; what the library makes of the time (56 bytes), the time
        mov     rbx, rdi
        call    plat_unix_time
        mov     [rsp+56], rax
        lea     rdi, [rsp+56]
        mov     rsi, rsp
        SYS     localtime
        lea     rsi, [.places]
        xor     ecx, ecx
.next:
        movzx   edx, byte [rsi+rcx]
        mov     eax, [rsp+rdx]
        mov     [rbx+rcx*4], eax
        inc     ecx
        cmp     ecx, 7
        jb      .next
        add     dword [rbx], 1900
        inc     dword [rbx+4]           ; 0 is January there
        add     rsp, 64
        RESTORE rbx
        ret
section .rdata
.places:        db 20, 16, 12, 8, 4, 0, 24
section CODE

; ---- network, other programs -------------------------------------------

accept_one:                             ; edi = socket that listens -> eax = a connection, negative: none
        xor     esi, esi
        xor     edx, edx
        SYS     accept
        ret

plat_send_now:                          ; rdi = socket, rsi = data, edx = bytes -> eax = bytes sent without waiting, 0 = none
        SAVE    rbx, r12, r13, r14      ; (macOS ignores MSG_DONTWAIT on TCP sends, so O_NONBLOCK is set around the call)
        mov     ebx, edi
        mov     r12, rsi
        mov     r13d, edx
        mov     esi, 3                  ; F_GETFL
        xor     edx, edx
        SYS     fcntl
        test    eax, eax
        js      .none
        mov     r14d, eax
        mov     edi, ebx
        mov     esi, 4                  ; F_SETFL
        mov     edx, r14d
        or      edx, 4                  ; O_NONBLOCK
        SYS     fcntl
        mov     edi, ebx
        mov     rsi, r12
        mov     edx, r13d
        xor     r10d, r10d
        xor     r8d, r8d
        xor     r9d, r9d
        SYS     sendto
        mov     r12, rax
        mov     edi, ebx
        mov     esi, 4                  ; F_SETFL
        mov     edx, r14d
        SYS     fcntl
        xor     eax, eax
        test    r12, r12
        cmovg   eax, r12d
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13, r14
        ret

new_pipe:                               ; rdi = place for two dwords: the end to read, the end to write -> SF set: there is none
        SYS     pipe
        test    eax, eax
        ret

; Starts a program.  rdi = pointers to its name and arguments, the last one 0; esi = the file it reads, edx = the
; one it writes, -1 = none; what it complains about comes to our stderr -> eax = its number, 0 or less: it is not there
spawn:
        SAVE    rbx, r12, r13, r14, r15
        sub     rsp, 32                 ; its number, what happens to its files, how it is started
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
        lea     rdi, [rsp+8]
        SYS     files_new
        lea     rdi, [rsp+8]
        mov     esi, r13d
        xor     edx, edx
        SYS     files_dup2
        lea     rdi, [rsp+8]
        mov     esi, r14d
        mov     edx, 1
        SYS     files_dup2
        lea     rdi, [rsp+8]
        mov     esi, 2
        SYS     files_keep
        lea     rdi, [rsp+16]
        SYS     spawn_new
        lea     rdi, [rsp+16]
        mov     esi, 0x4000             ; it gets no other file of ours
        SYS     spawn_flags
        mov     rdi, rsp
        mov     rsi, [r12]
        lea     rdx, [rsp+8]
        lea     r10, [rsp+16]
        mov     r8, r12
        mov     r9, [start_env]
        SYS     spawn
        xor     ebx, ebx
        test    eax, eax
        jnz     .started
        mov     ebx, [rsp]
.started:
        lea     rdi, [rsp+8]
        SYS     files_end
        lea     rdi, [rsp+16]
        SYS     spawn_end
        mov     edi, r15d
        SYS     close
        mov     eax, ebx
        add     rsp, 32
        RESTORE rbx, r12, r13, r14, r15
        ret
section .rdata
.null:          db "/dev/null", 0
section CODE

plat_open_url:                          ; rdi = address: shows it in the user's browser
        push    0
        push    rdi
        LSTR    rdi, ecx, "open", 0
        push    rdi
        mov     rdi, rsp
        mov     esi, -1
        mov     edx, -1
        call    spawn
        add     rsp, 24
        ret
