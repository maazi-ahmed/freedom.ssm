; ======================================================================
; linux.asm - how Linux is asked.  There is no library between them: the
;             program calls the kernel.  What Linux has in common with
;             macOS is in unix.asm.
; ======================================================================

%ifdef ARM64

; On ARM64 Linux, the generic syscall table is used: there are no legacy calls
; (open, stat, dup2, poll, mkdir, rmdir, unlink, rename, readlink, vfork).
; SYS translates those names here so unix.asm can stay almost unchanged.
%macro SYS 1
  %ifidn %1, open
        SAVE    rdi, rsi, rdx, r10
        mov     r10d, edx
        mov     edx, esi
        mov     rsi, rdi
        mov     rdi, -100               ; AT_FDCWD
        mov     eax, SYS_openat
        syscall
        RESTORE rdi, rsi, rdx, r10
  %elifidn %1, stat
        SAVE    rdi, rsi, rdx, r10
        mov     rdx, rsi
        mov     rsi, rdi
        mov     rdi, -100
        xor     r10d, r10d
        mov     eax, SYS_fstatat
        syscall
        RESTORE rdi, rsi, rdx, r10
  %elifidn %1, mkdir
        SAVE    rdi, rsi, rdx
        mov     edx, esi
        mov     rsi, rdi
        mov     rdi, -100
        mov     eax, SYS_mkdirat
        syscall
        RESTORE rdi, rsi, rdx
  %elifidn %1, rmdir
        SAVE    rdi, rsi, rdx
        mov     rsi, rdi
        mov     rdi, -100
        mov     edx, 0x200              ; AT_REMOVEDIR
        mov     eax, SYS_unlinkat
        syscall
        RESTORE rdi, rsi, rdx
  %elifidn %1, unlink
        SAVE    rdi, rsi, rdx
        mov     rsi, rdi
        mov     rdi, -100
        xor     edx, edx
        mov     eax, SYS_unlinkat
        syscall
        RESTORE rdi, rsi, rdx
  %elifidn %1, rename
        SAVE    rdi, rsi, rdx, r10
        mov     rcx, rsi
        mov     rsi, rdi
        mov     rdi, -100
        mov     rdx, -100
        mov     r10, rcx
        mov     eax, SYS_renameat
        syscall
        RESTORE rdi, rsi, rdx, r10
  %elifidn %1, readlink
        SAVE    rdi, rsi, rdx, r10
        mov     r10d, edx
        mov     rdx, rsi
        mov     rsi, rdi
        mov     rdi, -100
        mov     eax, SYS_readlinkat
        syscall
        RESTORE rdi, rsi, rdx, r10
  %elifidn %1, dup2
        SAVE    rdx
        cmp     edi, esi
        je      %%dup_same
        xor     edx, edx
        mov     eax, SYS_dup3
        syscall
        jmp     %%dup_done
  %%dup_same:
        mov     eax, esi
  %%dup_done:
        RESTORE rdx
  %elifidn %1, poll
        SAVE    rdx, r10, r8
        sub     rsp, 16
        test    edx, edx
        js      %%poll_inf
        mov     eax, edx
        xor     edx, edx
        mov     ecx, 1000
        div     ecx
        imul    edx, edx, 1000000
        mov     [rsp], rax
        mov     [rsp+8], rdx
        mov     rdx, rsp
        jmp     %%poll_go
  %%poll_inf:
        xor     edx, edx
  %%poll_go:
        xor     r10d, r10d
        mov     r8d, 8
        mov     eax, SYS_ppoll
        syscall
        add     rsp, 16
        RESTORE rdx, r10, r8
  %else
        mov     eax, SYS_%1
        syscall
  %endif
%endmacro

SYS_dup3        equ 24
SYS_mkdirat     equ 34
SYS_unlinkat    equ 35
SYS_renameat    equ 38
SYS_statfs      equ 43
SYS_openat      equ 56
SYS_close       equ 57
SYS_pipe2       equ 59
SYS_getdents    equ 61
SYS_read        equ 63
SYS_write       equ 64
SYS_ppoll       equ 73
SYS_pread       equ 67
SYS_readlinkat  equ 78
SYS_fstatat     equ 79
SYS_fstat       equ 80
SYS_exit        equ 93
SYS_exit_group  equ 94
SYS_futex       equ 98
SYS_nanosleep   equ 101
SYS_gettime     equ 113
SYS_getaffinity equ 123
SYS_sched_yield equ 124
SYS_kill        equ 129
SYS_sigaction   equ 134
SYS_sigprocmask equ 135
SYS_sigreturn   equ 139
SYS_prctl       equ 167
SYS_sysinfo     equ 179
SYS_socket      equ 198
SYS_connect     equ 203
SYS_bind        equ 200
SYS_listen      equ 201
SYS_sendto      equ 206
SYS_recvfrom    equ 207
SYS_setsockopt  equ 208
SYS_shutdown    equ 210
SYS_munmap      equ 215
SYS_clone       equ 220
SYS_execve      equ 221
SYS_mmap        equ 222
SYS_mprotect    equ 226
SYS_madvise     equ 233
SYS_accept4     equ 242
SYS_wait4       equ 260
SYS_vfork       equ 0x10000             ; none of the kernel: tools/arm64.py makes a clone of it,
SYS_c_call      equ 0x11000             ;   and calls a function of a library: rdi = function, rsi = 16 arguments

O_WRITE         equ 1                   ; 0 = only read
O_CREATE        equ 0x40
O_EMPTY         equ 0x200
O_APPEND        equ 0x400
O_FOLDER        equ 0x4000              ; O_DIRECTORY on ARM64 Linux
O_CLOEXEC       equ 0x80000

struc ST                                ; asm-generic struct stat on ARM64 Linux
                resb 16
  .mode         resd 1
                resb 28
  .size         resq 1
                resb 72
endstruc

%else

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
SYS_pread       equ 17
SYS_sched_yield equ 24
SYS_madvise     equ 28
SYS_dup2        equ 33
SYS_nanosleep   equ 35
SYS_socket      equ 41
SYS_connect     equ 42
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
SYS_prctl       equ 157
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

%endif

MAP_OWN         equ 0x22                ; memory of our own, no file
MAP_LAZY        equ 0x4000              ;   pages only when they are written, nothing is put aside for them
SOCK_ALIVE      equ 9                   ; a side that is silently gone is noticed
E_INTERRUPTED   equ 4                   ; a signal came
E_NOT_NOW       equ 11
CLOCK_STEADY    equ 1                   ; a clock nobody sets
SOCK_FAMILY     equ 2                   ; how an address begins: IPv4
SOCK_STREAM     equ 1 | O_CLOEXEC
SOCK_OPTIONS    equ 1                   ; those of all sockets
SOCK_REUSE      equ 2                   ;   the port is free as soon as the program has ended
SOCK_RECV_TIME  equ 20
SOCK_SEND_TIME  equ 21
SEND_QUIET      equ 0x4000              ; no signal when the other side is gone
SEND_NOW        equ 0x40                ; do not wait when the buffer is full

SIG_DISK        equ 7                   ; a file that is used as memory cannot be read
CRASH_PLACE     equ 16                  ; where the address is that was wrong
%ifdef ARM64
CRASH_AT        equ 256                 ; behind the first register: the address of the instruction
%define CRASH_NAMES "rax rcx rdx rbx rsp rbp rsi rdi r8-r15:"
%macro CRASH_REGS 1                     ; rdx = what the kernel tells -> the 16 registers
        lea     %1, [rdx+184]
%endmacro
%else
CRASH_AT        equ 128
%define CRASH_NAMES "r8-r15 rdi rsi rbp rbx rdx rax rcx rsp:"
%macro CRASH_REGS 1
        lea     %1, [rdx+40]
%endmacro
%endif

; LIBC function, arguments (registers of 64 bits but rax and r10, numbers, qword [..]) -> rax: calls a function of a library.
; Only rbx rbp r12-r15 are kept
%macro LIBC 1-*
  %assign %%n %0 - 1
  %rep %0 - 1
    %rotate -1
        push    %1
  %endrep
  %rotate -1
        mov     rax, [lib_%1]
        mov     r10d, %%n
        call    c_call
        add     rsp, %%n * 8
%endmacro

STACK_BYTES     equ 2 << 20             ; for every thread
C_STACK_BYTES   equ 8 << 20             ;   that also runs functions of libraries

section .bss
        alignb  8
start_stack     resq 1                  ; the stack as the kernel gave it: arguments and environment
section CODE

; ---- start -------------------------------------------------------------

unix_start:                             ; the kernel begins here, or the loader of the system
        mov     [start_stack], rsp
        mov     rax, [lib___libc_start_main]
        test    rax, rax
        jz      start
        mov     ecx, [rsp]
        lea     rsi, [rsp+8]
        lea     rdi, [c_main]
        lea     r8, [rsp]
        LIBC    __libc_start_main, rdi, rcx, rsi, 0, 0, rdx, r8

; ---- libraries -----------------------------------------------------------
;
; The program needs none, and the kernel starts it without the loader of the system (there is no PT_INTERP).
; Only the drivers of graphics processors are libraries.  For them the program runs itself once more, through
; that loader (plat_again): it finds the list "dynamic" in this file, brings libc into memory and writes the
; addresses of the functions below to lib_*.

%macro LIBNAMES 1-*
  %rep %0
        dq      lib_%1
        dq      (SYM_N << 32) | REL_ADDRESS, 0
    %assign SYM_N SYM_N+1
    %rotate 1
  %endrep
%endmacro
%macro LIBSYMS 1-*
  %rep %0
        dd      sn_%1 - lib_strings
        db      0x20, 0                 ; it may be missing
        dw      0
        dq      0, 0
    %rotate 1
  %endrep
%endmacro
%macro LIBSTRINGS 1-*
  %rep %0
sn_%1:  db      %str(%1), 0
    %rotate 1
  %endrep
%endmacro
%macro LIBPLACES 1-*
  %rep %0
lib_%1: dq      0
    %rotate 1
  %endrep
%endmacro
%macro LIBALL 1
        %1      __libc_start_main, dlopen, dlsym, pthread_create, pthread_attr_init, pthread_attr_setstacksize
        %1      pthread_attr_setdetachstate, pthread_key_create, pthread_setspecific, pthread_getspecific
%endmacro
%ifdef ARM64
REL_ADDRESS     equ 1025                ; R_AARCH64_GLOB_DAT: the address of a symbol,
REL_HERE        equ 1027                ;   and of a place in this program
%else
REL_ADDRESS     equ 6
REL_HERE        equ 8
%endif

section .rdata
        align   8, db 0
lib_relocs:
        dq      lib_loader, REL_HERE, lib_loader
  %assign SYM_N 1
        LIBALL  LIBNAMES
lib_relocs_end:
lib_symbols:
        dq      0, 0, 0
        LIBALL  LIBSYMS
lib_hash:                               ; (nobody looks for something in here)
        dd      1, SYM_N, 0
        times   SYM_N dd 0
lib_strings:
        db      0
sn_c:   db      "libc.so.6", 0          ; (these three: plat_again looks whether they are there)
sn_dl:  db      "libdl.so.2", 0         ; these two are empty since glibc 2.34, before they have dlopen and pthread_create
sn_pt:  db      "libpthread.so.0", 0
        LIBALL  LIBSTRINGS
lib_strings_end:
section .data
        align   8, db 0
dynamic:
        dq      1, sn_c - lib_strings
        dq      1, sn_dl - lib_strings
        dq      1, sn_pt - lib_strings
        dq      4, lib_hash
        dq      5, lib_strings
        dq      6, lib_symbols
        dq      7, lib_relocs
        dq      8, lib_relocs_end - lib_relocs
        dq      9, 24
        dq      10, lib_strings_end - lib_strings
        dq      11, 24
        dq      0, 0
dynamic_end:
lib_loader:     dq 0                    ; not 0: the loader has started us
        LIBALL  LIBPLACES
section .bss
        alignb  8
c_ready         resd 1                  ; 1 = functions of libraries can be called
c_key           resd 1                  ; where a thread keeps its rsp
c_attr          resb 128                ; how threads are made
section CODE

; Calls a function of a library.  rax = function, r10d = arguments on the stack, the first one lowest, at most 16
; -> rax.  Only rbx rbp r12-r15 are kept
c_call:
        push    rbp
        mov     rbp, rsp
        sub     rsp, 160
        and     rsp, -16
        mov     ecx, r10d
        lea     rsi, [rbp+16]
        mov     rdi, rsp
        rep     movsq
%ifdef ARM64
        mov     rdi, rax
        mov     rsi, rsp
        SYS     c_call
%else
        mov     r11, rax
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, [rsp+16]
        mov     rcx, [rsp+24]
        mov     r8, [rsp+32]
        mov     r9, [rsp+40]
        add     rsp, 48                 ; the others stay on the stack
        xor     eax, eax
        call    r11
%endif
        leave
        ret

c_main:                                 ; libc is ready and begins with the program (it never comes back)
        lea     rcx, [c_attr]
        LIBC    pthread_attr_init, rcx
        lea     rcx, [c_attr]
        LIBC    pthread_attr_setstacksize, rcx, C_STACK_BYTES
        lea     rcx, [c_attr]
        LIBC    pthread_attr_setdetachstate, rcx, 1
        lea     rcx, [c_key]
        LIBC    pthread_key_create, rcx, 0
        mov     dword [c_ready], 1
        mov     rax, [start_stack]      ; the name for ps and killall, not that of the loader
        mov     rsi, [rax+8]
        test    rsi, rsi
        jz      start
        mov     rcx, rsi
.letter:
        mov     al, [rcx]
        inc     rcx
        cmp     al, '/'
        cmove   rsi, rcx
        test    al, al
        jnz     .letter
        mov     edi, 15
        SYS     prctl
        jmp     start

; Runs the program once more, through the loader of the system.  Comes back when that does not work, or has been
; done.  The loader is the one that /bin/sh wants, for it surely works here; else one at the usual places
AGAIN_ROOM      equ 4096
plat_again:
        cmp     qword [lib_loader], 0
        jne     .ret
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbp, rsp
        sub     rsp, AGAIN_ROOM * 2
        mov     r12, rsp                ; path of the program,
        lea     r13, [rsp+AGAIN_ROOM]   ;   and of a loader
        mov     rdi, r12
        call    own_path
        test    rax, rax
        jle     .end
        cmp     rax, 3071               ; (it is cut off)
        jae     .end
        mov     byte [r12+rax], 0
        mov     rdi, r12                ; the loader must be able to read it
        call    .open
        js      .end
        mov     edi, eax
        SYS     close
        ; its arguments: loader, program, those of ours
        mov     rsi, [start_stack]
        mov     ecx, [rsi]
        lea     rax, [rcx*8+32]
        sub     rsp, rax
        and     rsp, -16
        mov     r14, rsp
        mov     [r14], r13
        mov     [r14+8], r12
        lea     rdi, [r14+16]
        lea     rsi, [rsi+16]
        jecxz   .no_name
        dec     ecx
.no_name:
        rep     movsq
        mov     qword [rdi], 0
        call    environment
        mov     r15, rax
        call    .shell
        jz      .usual
        mov     rdi, r13
        call    .run
.usual:
        lea     rbx, [.loaders]
.next:
        cmp     byte [rbx], 0
        je      .end
        mov     rdi, rbx
        call    .run
.skip:
        inc     rbx
        cmp     byte [rbx-1], 0
        jne     .skip
        jmp     .next
.end:
        mov     rsp, rbp
        RESTORE rbx, rbp, r12, r13, r14, r15
.ret:
        ret

; rdi = path of a loader.  Comes back when it is not there, or one of the libraries in "dynamic" is not: it would end
; the program then
.run:
        SAVE    rbx, r12, r13
        sub     rsp, AGAIN_ROOM
        mov     [r14], rdi
        mov     rsi, rdi                ; its folder
        mov     rdx, rsp
        mov     rdi, rsp
        lea     rcx, [rsp+AGAIN_ROOM-1]
.path:
        lodsb
        cmp     al, '/'
        cmove   rdx, rdi
        stosb
        test    al, al
        jz      .cut
        cmp     rdi, rcx
        jb      .path
.cut:
        mov     byte [rdx], 0
        cmp     dword [rdx+4], 'musl'   ; (that one is all of them itself)
        je      .start
        lea     rbx, [sn_c]
        mov     r13d, 3
.library:
        mov     r12, rsp
        call    in_folders
        jns     .has
        lea     r12, [lib_folders]
        call    in_folders
        js      .run_end
.has:
        inc     rbx
        cmp     byte [rbx-1], 0
        jne     .has
        dec     r13d
        jnz     .library
.start:
        mov     rdi, [r14]
        mov     rsi, r14
        mov     rdx, r15
        SYS     execve
.run_end:
        add     rsp, AGAIN_ROOM
        RESTORE rbx, r12, r13
        ret

.open:                                  ; rdi = path -> eax = file, SF set: there is none
        mov     esi, O_CLOEXEC
        SYS     open
        test    eax, eax
        ret

.shell:                                 ; the loader of /bin/sh goes to r13 -> ZF set: it has none that we could use
        lea     rdi, [.sh]
        call    .open
        js      .no
        mov     ebx, eax
        xor     r10d, r10d
        call    .read
        cmp     eax, 64
        jb      .close
        cmp     dword [r13], 0x464C457F
        jne     .close
        cmp     byte [r13+4], 2         ; 64 bits,
        jne     .close
        mov     ax, [image_base+18]     ;   the same kind of processor
        cmp     ax, [r13+18]
        jne     .close
        mov     r10, [r13+32]
        movzx   ecx, word [r13+56]
        cmp     r10, AGAIN_ROOM - 56
        ja      .close
        lea     rax, [r13+r10]
        lea     rsi, [r13+AGAIN_ROOM-56]
.segment:
        dec     ecx
        js      .close
        cmp     rax, rsi
        ja      .close
        cmp     dword [rax], 3          ; the path of its loader
        je      .found
        add     rax, 56
        jmp     .segment
.found:
        mov     r10, [rax+8]
        call    .read
        test    eax, eax
        jle     .close
        mov     byte [r13+AGAIN_ROOM-1], 0
        mov     edi, ebx
        SYS     close
        cmp     byte [r13], '/'
        jne     .no
        or      eax, 1
        ret
.close:
        mov     edi, ebx
        SYS     close
.no:
        xor     eax, eax
        ret
.read:                                  ; ebx = file, r10 = from where on -> rax = bytes in r13
        mov     edi, ebx
        mov     rsi, r13
        mov     edx, AGAIN_ROOM
        SYS     pread
        ret
section .rdata
.sh:            db "/bin/sh", 0
.loaders:
%ifdef ARM64
                db "/lib/ld-linux-aarch64.so.1", 0, "/lib64/ld-linux-aarch64.so.1", 0
                db "/lib/ld-musl-aarch64.so.1", 0, 0
%else
                db "/lib64/ld-linux-x86-64.so.2", 0, "/lib/ld-linux-x86-64.so.2", 0
                db "/lib/ld-musl-x86_64.so.1", 0, 0
%endif
section CODE

; rsi = name of a library for graphics processors -> ZF set: there surely is none, or no such processor
plat_may_have:
        SAVE    rbx, r12
        sub     rsp, 4096
        mov     rbx, rsi
        lea     r12, [.devices]
.device:
        cmp     byte [r12], 0
        je      .none
        mov     rdi, r12
        call    path_there
        jns     .library
.device_end:
        inc     r12
        cmp     byte [r12-1], 0
        jne     .device_end
        jmp     .device
.library:
        LSTR    rdi, ecx, "LD_LIBRARY_PATH", 0
        mov     rsi, rsp
        mov     edx, 4096
        call    plat_env
        mov     r12, rsp
        test    eax, eax
        jz      .usual
        call    in_folders
        jns     .yes
.usual:
        lea     r12, [lib_folders]
        call    in_folders
        jns     .yes
.none:
        add     rsp, 4096
        xor     eax, eax
        jmp     .ret
.yes:
        add     rsp, 4096
        or      eax, 1
.ret:
        RESTORE rbx, r12
        ret
section .rdata
.devices:       db "/dev/dri/renderD128", 0, "/dev/dri/renderD129", 0, "/dev/nvidiactl", 0, "/dev/dxg", 0, 0
lib_folders:
%ifdef ARM64
                db "/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu:"
%else
                db "/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:"
%endif
                db "/usr/lib64:/lib64:/usr/lib:/lib:/usr/local/lib64:/usr/local/lib", 0
section CODE

path_there:                             ; rdi = path -> SF set: there is nothing
        sub     rsp, ST_size
        mov     rsi, rsp
        SYS     stat
        add     rsp, ST_size
        test    eax, eax
        ret

in_folders:                             ; r12 = folders with ":" between them, rbx = name -> SF clear: it is in one
        SAVE    r12, r13
        sub     rsp, 512
.folder:
        mov     rdi, rsp
        lea     rdx, [rsp+400]
.letter:
        mov     al, [r12]
        test    al, al
        jz      .name
        inc     r12
        cmp     al, ':'
        je      .name
        cmp     rdi, rdx
        jae     .letter
        stosb
        jmp     .letter
.name:
        movzx   r13d, al                ; 0 = this was the last one
        mov     al, '/'
        stosb
        mov     rsi, rbx
.copy:
        lodsb
        stosb
        test    al, al
        jnz     .copy
        mov     rdi, rsp
        call    path_there
        jns     .ret
        test    r13d, r13d
        jnz     .folder
        mov     eax, -1
.ret:
        add     rsp, 512
        test    eax, eax
        RESTORE r12, r13
        ret

; ---- signals, the command line ------------------------------------------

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

own_path:                               ; rdi = room for 3072 bytes -> rax = bytes of the path of this program, negative: nobody knows
        cmp     qword [lib_loader], 0
        jne     .again
        mov     rsi, rdi
        lea     rdi, [.self]
        mov     edx, 3071
        SYS     readlink
        ret
.again:                                 ; "self" is the loader now, and our path is where it got it from (plat_again)
        mov     rcx, [start_stack]
        mov     rsi, [rcx+8]
        mov     rax, -1
        test    rsi, rsi
        jz      .none
        xor     eax, eax
.copy:
        mov     cl, [rsi+rax]
        test    cl, cl
        jz      .none
        mov     [rdi+rax], cl
        inc     eax
        cmp     eax, 3071
        jb      .copy
.none:
        ret
section .rdata
.self:          db "/proc/self/exe", 0
section CODE

plat_memory:                            ; -> rax = bytes of memory this computer has
        sub     rsp, 128
        mov     rdi, rsp
        SYS     sysinfo
        mov     eax, [rsp+104]          ; the unit
        imul    rax, [rsp+32]
        add     rsp, 128
        ret

plat_free_memory:                       ; -> rax = bytes of memory that are free (MemAvailable), else all of it
        SAVE    rbx, r12
        sub     rsp, 1024
        lea     rdi, [.name]
        xor     esi, esi
        xor     edx, edx
        SYS     open
        test    eax, eax
        js      .all
        mov     ebx, eax
        mov     edi, eax
        mov     rsi, rsp
        mov     edx, 1023
        SYS     read
        mov     r12, rax
        mov     edi, ebx
        SYS     close
        test    r12, r12
        jle     .all
        mov     byte [rsp+r12], 0
        xor     ecx, ecx
        mov     rax, 'MemAvail'
.look:
        lea     rdx, [rcx+8]
        cmp     rdx, r12
        ja      .all
        cmp     [rsp+rcx], rax
        je      .found
        inc     ecx
        jmp     .look
.found:
        add     ecx, 8
        xor     eax, eax
.skip:
        movzx   edx, byte [rsp+rcx]
        test    edx, edx
        jz      .all
        inc     ecx
        sub     edx, '0'
        cmp     edx, 9
        ja      .skip
        dec     ecx
.digit:
        movzx   edx, byte [rsp+rcx]
        sub     edx, '0'
        cmp     edx, 9
        ja      .done
        imul    rax, rax, 10
        add     rax, rdx
        inc     ecx
        jmp     .digit
.done:
        shl     rax, 10                 ; it says kB
        jmp     .ret
.all:
        call    plat_memory
.ret:
        add     rsp, 1024
        RESTORE rbx, r12
        ret
section .rdata
.name:          db "/proc/meminfo", 0
section CODE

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
section CODE

; The highest 32 bytes of the stack of a thread: its function, the argument, and the stack itself
plat_thread:                            ; rdi = function (gets its argument in rcx), rsi = argument
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13, rsi
        cmp     dword [c_ready], 0
        jne     .of_libc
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
.of_libc:                               ; libraries want the threads of libc
        mov     esi, 4096
        call    map_memory
        js      .none
        mov     rbx, rax
        mov     [rbx], r12
        mov     [rbx+8], r13
        push    0
        mov     rdi, rsp
        lea     rsi, [c_attr]
        lea     rdx, [c_thread]
        LIBC    pthread_create, rdi, rsi, rdx, rbx
        pop     rcx
        test    eax, eax
        mov     eax, 1
        jz      .ret
        mov     rdi, rbx
        mov     esi, 4096
        SYS     munmap
        jmp     .none
.begin:                                 ; the new thread
        pop     rax
        pop     rcx
        xor     ebp, ebp
        call    rax

plat_thread_end:                        ; ends the calling thread
        cmp     dword [c_ready], 0
        jne     c_thread_end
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
section CODE

c_thread:                               ; the new thread of libc: rdi = a page with the function and its argument
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     rdx, rsp
        mov     ecx, [c_key]
        LIBC    pthread_setspecific, rcx, rdx
        mov     r12, [rbx]
        mov     r13, [rbx+8]
        mov     rdi, rbx
        mov     esi, 4096
        SYS     munmap
        mov     rcx, r13
        xor     ebp, ebp
        call    r12
c_thread_end:                           ; from any depth of the stack back to libc, which ends the thread
        mov     ecx, [c_key]
        LIBC    pthread_getspecific, rcx
        mov     rsp, rax
        RESTORE rbx, rbp, r12, r13, r14, r15
        xor     eax, eax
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

; ---- network, other programs -------------------------------------------

accept_one:                             ; edi = socket that listens -> eax = a connection, negative: none
        xor     esi, esi
        xor     edx, edx
        mov     r10d, O_CLOEXEC
        SYS     accept4
        ret

plat_send_now:                          ; rdi = socket, rsi = data, edx = bytes -> eax = bytes sent without waiting, 0 = none
        mov     r10d, SEND_QUIET | SEND_NOW
        xor     r8d, r8d
        xor     r9d, r9d
        SYS     sendto
        test    rax, rax
        mov     ecx, 0
        cmovle  eax, ecx
        ret

new_pipe:                               ; rdi = place for two dwords: the end to read, the end to write -> SF set: there is none
        mov     esi, O_CLOEXEC
        SYS     pipe2
        test    eax, eax
        ret

; Starts a program.  rdi = pointers to its name and arguments, the last one 0; esi = the file it reads, edx = the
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
section CODE

; ---- time ----------------------------------------------------------------

section .bss
        alignb  8
zone_quarter    resq 1                  ; the quarter of an hour, since 1970, in which it was asked for
zone_ahead      resq 1                  ; seconds the clocks here are ahead of the one of Greenwich
section CODE

plat_local_time:                        ; rdi = room for 7 dwords: year, month, day, hour, minute, second, day of the week
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        call    plat_unix_time
        mov     r12, rax
        xor     edx, edx
        mov     ecx, 900                ; clocks are changed at the end of a quarter
        div     rcx
        cmp     rax, [zone_quarter]
        je      .known
        mov     r13, rax
        call    zone_ask
        mov     [zone_ahead], rax
        mov     [zone_quarter], r13
.known:
        mov     rax, r12
        add     rax, [zone_ahead]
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
        RESTORE rbx, r12, r13
        ret

; The time zone is a matter of files with rules; the program date knows them.
zone_ask:                               ; -> rax = seconds the clocks here are ahead, 0: nobody knows
        SAVE    rbx, r12, r13
        sub     rsp, 64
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
        xor     ebx, ebx
        test    eax, eax
        jle     .ret
        mov     edi, r13d
        lea     rsi, [rsp+32]
        mov     edx, 31
        SYS     read
        cmp     eax, 5                  ; +hhmm
        jl      .end
        xor     ecx, ecx
.digit:
        movzx   edx, byte [rsp+33+rcx]
        sub     edx, '0'
        cmp     edx, 9
        ja      .end
        lea     rax, [.times]
        imul    edx, [rax+rcx*4]
        add     ebx, edx
        inc     ecx
        cmp     ecx, 4
        jb      .digit
        cmp     byte [rsp+32], '-'
        jne     .end
        neg     rbx
.end:
        mov     edi, r13d
        SYS     close
        mov     edi, r12d
        call    wait_end
.ret:
        mov     rax, rbx
        add     rsp, 64
        RESTORE rbx, r12, r13
        ret
section .rdata
        align   4, db 0
.times:         dd 36000, 3600, 600, 60
.date:          db "date", 0
.form:          db "+%z", 0
section CODE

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
