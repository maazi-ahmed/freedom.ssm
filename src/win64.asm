; ======================================================================
; win64.asm - everything the program asks from the operating system.
;             Another system needs only its own version of the plat_*
;             functions in this file.
; ======================================================================

section .data
        align   4, db 0
imports:
        DLLDESC kernel32
        DLLDESC synch
        DLLDESC ws2_32
        DLLDESC winhttp
        times   5 dd 0
imports_end:

DLLIMPORT kernel32, "KERNEL32.dll", \
        ExitProcess, GetStdHandle, WriteFile, ReadFile, ReadConsoleW, \
        GetConsoleMode, SetConsoleOutputCP, GetConsoleOutputCP, \
        CreateFileW, GetFileSizeEx, CreateFileMappingW, MapViewOfFile, CloseHandle, \
        UnmapViewOfFile, FindFirstFileW, FindNextFileW, FindClose, CreateDirectoryW, RemoveDirectoryW, \
        DeleteFileW, MoveFileExW, \
        GetFileAttributesExW, GetDiskFreeSpaceExW, GetEnvironmentVariableW, GetModuleFileNameW, Sleep, \
        VirtualAlloc, VirtualFree, PrefetchVirtualMemory, GlobalMemoryStatusEx, \
        GetCommandLineW, WideCharToMultiByte, MultiByteToWideChar, \
        QueryPerformanceCounter, QueryPerformanceFrequency, \
        CreateThread, SwitchToThread, GetLogicalProcessorInformation, \
        AddVectoredExceptionHandler, SetUnhandledExceptionFilter, SetConsoleCtrlHandler, GetLastError, \
        GetSystemTimeAsFileTime, GetLocalTime, ExitThread, LoadLibraryW, GetProcAddress
DLLIMPORT synch, "api-ms-win-core-synch-l1-2-0.dll", \
        WaitOnAddress, WakeByAddressAll
DLLIMPORT ws2_32, "WS2_32.dll", \
        WSAStartup, socket, bind, listen, accept, recv, send, closesocket, setsockopt, shutdown, WSAPoll, connect
DLLIMPORT winhttp, "WINHTTP.dll", \
        WinHttpOpen, WinHttpConnect, WinHttpOpenRequest, WinHttpSetOption, WinHttpAddRequestHeaders, \
        WinHttpSendRequest, WinHttpReceiveResponse, WinHttpQueryHeaders, WinHttpReadData, WinHttpCloseHandle, \
        WinHttpSetTimeouts

%define HOME_ENV "USERPROFILE"          ; which variable names the folder of the user

CMD_MAX         equ 262144              ; a command line has at most 32767 UTF-16 units
LINE_W          equ 32768
WPATH           equ 1024                ; longest path, in UTF-16 units

section .bss
        alignb  8
h_in            resq 1
h_out           resq 1
h_err           resq 1
qpc_freq        resq 1
prefetch_rng    resq 2
in_is_con       resd 1
out_is_con      resd 1
old_cp          resd 1
io_count        resd 1                  ; for the console only: one thread at a time
stop_flag       resd 1                  ; set by Ctrl+C while a reply is being written
busy_flag       resd 1                  ; 1 while a reply is being written
imp_ShellExecuteW resq 1                ; looked up only when it is needed
listen_sock     resq 1
sock_addr       resb 16
sock_opt        resd 1
sys_time        resq 2
wsa_data        resb 512
in_pos          resd 1
in_len          resd 1
argc            resd 1
                resd 1
argv            resq 256
cmd_buf         resb CMD_MAX
wide_buf        resw LINE_W             ; a line from the console
in_buf          resb 4096
cpu_info        resb 32*512

section CODE

; ---- start and end ---------------------------------------------------

plat_init:
        mov     ecx, -10
        WCALL   GetStdHandle
        mov     [h_in], rax
        mov     ecx, -11
        WCALL   GetStdHandle
        mov     [h_out], rax
        mov     ecx, -12
        WCALL   GetStdHandle
        mov     [h_err], rax
        mov     rcx, [h_in]
        lea     rdx, [io_count]
        WCALL   GetConsoleMode
        mov     [in_is_con], eax
        mov     rcx, [h_out]
        lea     rdx, [io_count]
        WCALL   GetConsoleMode
        mov     [out_is_con], eax
        WCALL   GetConsoleOutputCP
        mov     [old_cp], eax
        mov     ecx, 65001              ; the console shows UTF-8
        WCALL   SetConsoleOutputCP
        lea     rcx, [qpc_freq]
        WCALL   QueryPerformanceFrequency
        mov     ecx, 1
        lea     rdx, [crash_handler]
        WCALL   AddVectoredExceptionHandler
        lea     rcx, [crash_last]
        WCALL   SetUnhandledExceptionFilter
        lea     rcx, [ctrl_handler]
        mov     edx, 1
        WCALL   SetConsoleCtrlHandler
        ret

plat_exit:                              ; edi = exit code
        mov     ebx, edi
        call    out_flush
        mov     ecx, [old_cp]
        test    ecx, ecx
        jz      .exit
        WCALL   SetConsoleOutputCP
.exit:
        mov     ecx, ebx
        WCALL   ExitProcess

; Ctrl+C stops the reply being written; with none, it ends the program.
ctrl_handler:                           ; Windows calls it: ecx = event
        test    ecx, ecx
        jnz     .no
        cmp     dword [busy_flag], 0
        je      .no
        mov     dword [stop_flag], 1
        mov     eax, 1
        ret
.no:                                    ; the program will end: put the console back
        mov     ecx, [old_cp]
        test    ecx, ecx
        jz      .end
        WCALL   SetConsoleOutputCP
.end:
        xor     eax, eax
        ret

; A crash prints where it happened: the address inside the image can be
; looked up in the listing NASM writes.
crash_handler:                          ; Windows calls it: rcx = EXCEPTION_POINTERS
        mov     rax, [rcx]
        cmp     dword [rax], 0xC0000000
        jb      .not_ours
        cmp     dword [rax], 0xE06D7363 ; thrown inside a graphics driver, which catches it
        je      .not_ours
        cmp     dword [rax], 0xC0000006
        je      crash_fatal
        lea     rdx, [image_base]       ; what fails elsewhere may be caught there, by a driver or the system
        mov     r8d, [rdx+60]
        mov     r8d, [rdx+r8+80]        ; bytes of our image
        mov     r9, [rax+16]
        sub     r9, rdx
        cmp     r9, r8
        jb      crash_fatal
.not_ours:
        xor     eax, eax                ; keep searching
        ret
crash_last:                             ; the same, when nobody has caught it
        mov     rax, [rcx]
crash_fatal:
        mov     r12, rax
        mov     r13, [rcx+8]            ; CONTEXT
        cld
        call    log_on
        cmp     dword [r12], 0xC0000006
        jne     .other
        PRINT   10, "error: the model file can no longer be read from the disk", 10
        jmp     .end
.other:
        PRINT   10, "internal error "
        mov     edi, [r12]
        call    out_hex
        PRINT   " at image+"
        mov     rdi, [r12+16]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   ", address "
        mov     rdi, [r12+40]
        call    out_hex
        PRINT   10, "rax rcx rdx rbx rsp rbp rsi rdi r8-r15:"
        lea     r14, [r13+0x78]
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
        mov     ecx, 3
        WCALL   ExitProcess

; ---- memory and files ------------------------------------------------

plat_alloc:                             ; rdi = bytes -> rax = zeroed memory, or the program ends
        push    rdi
        xor     ecx, ecx
        mov     rdx, rdi
        mov     r8d, 0x3000             ; reserve and commit
        mov     r9d, 4                  ; read and write
        WCALL   VirtualAlloc
        pop     rdi
        test    rax, rax
        jz      .fail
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

plat_free:                              ; rdi = what plat_alloc gave
        mov     rcx, rdi
        xor     edx, edx
        mov     r8d, 0x8000
        WCALL   VirtualFree
        ret

plat_memory:                            ; -> rax = bytes of memory this computer has
        sub     rsp, 64
        mov     dword [rsp], 64
        mov     rcx, rsp
        WCALL   GlobalMemoryStatusEx
        mov     rax, [rsp+8]
        add     rsp, 64
        ret

; Room for texts in UTF-16 on the stack.  FRAME bytes ... ENDFRAME; the room is [rbp-bytes]
%macro FRAME 1
        push    rbp
        mov     rbp, rsp
        sub     rsp, %1
%endmacro
%macro ENDFRAME 0
        mov     rsp, rbp
        pop     rbp
%endmacro

; rdi = text in UTF-8 that ends in 0, rsi = room for WPATH units: there it is written in UTF-16,
; as an empty text when it is too long.  Changes what every call of Windows changes
to_wide:
        mov     r8, rdi
        mov     word [rsi], 0
        mov     ecx, 65001
        xor     edx, edx
        mov     r9d, -1
        WCALL   MultiByteToWideChar, rsi, WPATH
        ret

; rsi = text in UTF-16 that ends in 0, rdi = room, edx = bytes there are -> eax = bytes written with the 0, or 0
from_wide:
        mov     r8, rsi
        mov     eax, edx
        mov     ecx, 65001
        xor     edx, edx
        mov     r9d, -1
        WCALL   WideCharToMultiByte, rdi, rax, 0, 0
        ret

plat_map_file:                          ; rdi = path -> rax = contents (0 = cannot open), rdx = size
        SAVE    rbx, r12, r13
        FRAME   WPATH*2 + 16
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        xor     r12d, r12d
        lea     rcx, [rbp-WPATH*2]
        mov     edx, 0x80000000         ; read
        mov     r8d, 5                  ; others may read it too, and give it another name
        xor     r9d, r9d
        WCALL   CreateFileW, 3, 0x80, 0
        cmp     rax, -1
        je      .ret
        mov     rbx, rax
        mov     rcx, rax
        lea     rdx, [rbp-WPATH*2-8]
        WCALL   GetFileSizeEx
        test    eax, eax
        jz      .close
        mov     rcx, rbx
        xor     edx, edx
        mov     r8d, 2                  ; read only
        xor     r9d, r9d
        WCALL   CreateFileMappingW, 0, 0
        test    rax, rax
        jz      .close
        mov     r13, rax
        mov     rcx, rax
        mov     edx, 4
        xor     r8d, r8d
        xor     r9d, r9d
        WCALL   MapViewOfFile, 0
        mov     r12, rax
        mov     rcx, r13
        WCALL   CloseHandle
.close:
        mov     rcx, rbx
        WCALL   CloseHandle
.ret:
        mov     rax, r12
        mov     rdx, [rbp-WPATH*2-8]
        ENDFRAME
        RESTORE rbx, r12, r13
        ret

plat_unmap:                             ; rdi = what plat_map_file gave, rsi = size
        mov     rcx, rdi
        WCALL   UnmapViewOfFile
        ret

; Calls a function for everything in a folder.  rdi = path of the folder, rsi = function, rdx = its last argument.
; The function gets rdi = name (UTF-8, ends in 0), esi = 1 for a folder, rdx = bytes, rcx = that argument.
; -> eax = 0: there is no such folder
plat_dir:
        SAVE    rbx, r12, r13, r14
        FRAME   WPATH*2 + 592 + 1024
%define DIR_DATA rbp - WPATH*2 - 592
%define DIR_NAME rbp - WPATH*2 - 592 - 1024
        mov     r12, rsi
        mov     r13, rdx
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rdi, [rbp-WPATH*2]      ; path\*
        xor     eax, eax
        mov     ecx, WPATH - 3
        repne   scasw
        xor     r14d, r14d
        test    ecx, ecx
        jz      .ret
        mov     dword [rdi-2], '\' | '*' << 16
        mov     word [rdi+2], 0
        lea     rcx, [rbp-WPATH*2]
        lea     rdx, [DIR_DATA]
        WCALL   FindFirstFileW
        cmp     rax, -1
        je      .ret
        mov     rbx, rax
        inc     r14d
.next:
        lea     rsi, [DIR_DATA + 44]
        lea     rdi, [DIR_NAME]
        mov     edx, 1024
        call    from_wide
        test    eax, eax
        jz      .skip
        cmp     word [DIR_NAME], '.'    ; the folder itself, and the one it is in
        je      .skip
        cmp     word [DIR_NAME], '..'
        jne     .tell
        cmp     byte [DIR_NAME + 2], 0
        je      .skip
.tell:
        lea     rdi, [DIR_NAME]
        mov     esi, [DIR_DATA]
        shr     esi, 4
        and     esi, 1
        mov     edx, [DIR_DATA + 28]
        shl     rdx, 32
        mov     eax, [DIR_DATA + 32]
        or      rdx, rax
        mov     rcx, r13
        call    r12
.skip:
        mov     rcx, rbx
        lea     rdx, [DIR_DATA]
        WCALL   FindNextFileW
        test    eax, eax
        jnz     .next
        mov     rcx, rbx
        WCALL   FindClose
.ret:
        mov     eax, r14d
        ENDFRAME
        RESTORE rbx, r12, r13, r14
        ret

plat_make_dir:                          ; rdi = path of a folder; nothing happens when it is there already
        FRAME   WPATH*2
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        xor     edx, edx
        WCALL   CreateDirectoryW
        ENDFRAME
        ret

plat_remove_dir:                        ; rdi = path of a folder: it goes away when it is empty
        FRAME   WPATH*2
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        WCALL   RemoveDirectoryW
        ENDFRAME
        ret

plat_delete:                            ; rdi = path of a file -> eax = 0: it is still there
        FRAME   WPATH*2
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        WCALL   DeleteFileW
        ENDFRAME
        ret

plat_rename:                            ; rdi = file, rsi = its new path -> eax = 0: that did not work
        FRAME   WPATH*2
        push    rsi
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        pop     rdi
        sub     rsp, WPATH*2
        lea     rsi, [rbp-WPATH*4]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        lea     rdx, [rbp-WPATH*4]
        mov     r8d, 1                  ; another file of that name goes away
        WCALL   MoveFileExW
        ENDFRAME
        ret

plat_file_size:                         ; rdi = path -> rax = bytes, -1: there is no such file
        FRAME   WPATH*2 + 48
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        xor     edx, edx
        lea     r8, [rbp-WPATH*2-48]
        WCALL   GetFileAttributesExW
        test    eax, eax
        jz      .none
        test    dword [rbp-WPATH*2-48], 16      ; a folder is no file
        jnz     .none
        mov     eax, [rbp-WPATH*2-48+28]
        shl     rax, 32
        mov     edx, [rbp-WPATH*2-48+32]
        or      rax, rdx
        jmp     .ret
.none:
        mov     rax, -1
.ret:
        ENDFRAME
        ret

plat_disk_free:                         ; rdi = path of a folder -> rax = bytes that are free there
        FRAME   WPATH*2 + 16
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        mov     rax, -1
        mov     [rbp-WPATH*2-8], rax
        lea     rcx, [rbp-WPATH*2]
        lea     rdx, [rbp-WPATH*2-8]
        xor     r8d, r8d
        xor     r9d, r9d
        WCALL   GetDiskFreeSpaceExW
        mov     rax, [rbp-WPATH*2-8]
        ENDFRAME
        ret

plat_open_write:                        ; rdi = path, esi = 1: go on at its end -> rax = the file, -1: that did not work
        SAVE    rbx
        FRAME   WPATH*2
        mov     ebx, esi
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [rbp-WPATH*2]
        mov     edx, 0x40000000         ; write
        mov     eax, 2                  ; create, or empty it
        test    ebx, ebx
        jz      .open
        mov     edx, 4                  ; append
        mov     eax, 4                  ; open, or create it
.open:
        mov     r8d, 1
        xor     r9d, r9d
        WCALL   CreateFileW, rax, 0x80, 0
        ENDFRAME
        RESTORE rbx
        ret

plat_write_file:                        ; rdi = file, rsi = data, rdx = bytes -> eax = 0: not all was written
        SAVE    rbx, r12, r13, r14
        push    0
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
.more:
        mov     r8d, 0x4000000
        cmp     r13, r8
        cmovb   r8, r13
        mov     eax, 1
        test    r8d, r8d
        jz      .ret
        mov     rcx, rbx
        mov     rdx, r12
        mov     r9, rsp
        WCALL   WriteFile, 0
        test    eax, eax
        jz      .ret
        mov     eax, [rsp]
        test    eax, eax
        jz      .ret
        add     r12, rax
        sub     r13, rax
        jmp     .more
.ret:
        pop     rcx
        RESTORE rbx, r12, r13, r14
        ret

plat_close:                             ; rdi = file
        mov     rcx, rdi
        WCALL   CloseHandle
        ret

plat_env:                               ; rdi = name, rsi = room, edx = bytes there are -> eax = bytes of the value, 0 = none
        SAVE    rbx, r12
        FRAME   WPATH*2 + 128
        mov     rbx, rsi
        mov     r12d, edx
        lea     rdx, [rbp-WPATH*2-128]
        xor     ecx, ecx
.name:                                  ; names are short and plain
        movzx   eax, byte [rdi+rcx]
        mov     [rdx+rcx*2], ax
        inc     ecx
        test    eax, eax
        jnz     .name
        mov     rcx, rdx
        lea     rdx, [rbp-WPATH*2]
        mov     r8d, WPATH
        WCALL   GetEnvironmentVariableW
        dec     eax
        cmp     eax, WPATH - 1
        jae     .none
        lea     rsi, [rbp-WPATH*2]
        mov     rdi, rbx
        mov     edx, r12d
        call    from_wide
        dec     eax
        jns     .ret
.none:
        xor     eax, eax
.ret:
        ENDFRAME
        RESTORE rbx, r12
        ret

plat_program_dir:                       ; rdi = room for 3072 bytes -> the folder of the program, with \ at its end; eax = bytes
        SAVE    rbx
        FRAME   WPATH*2
        mov     rbx, rdi
        xor     ecx, ecx
        lea     rdx, [rbp-WPATH*2]
        mov     r8d, WPATH
        WCALL   GetModuleFileNameW
        lea     rsi, [rbp-WPATH*2]
        mov     rdi, rbx
        mov     edx, 3072
        call    from_wide
.cut:
        test    eax, eax
        jz      .ret
        cmp     byte [rbx+rax-1], '\'
        je      .ret
        dec     eax
        jmp     .cut
.ret:
        mov     byte [rbx+rax], 0
        ENDFRAME
        RESTORE rbx
        ret

plat_prefetch:                          ; rdi = address, rsi = bytes: read them from the disk early
        mov     [prefetch_rng], rdi
        mov     [prefetch_rng+8], rsi
        mov     rcx, -1
        mov     edx, 1
        lea     r8, [prefetch_rng]
        xor     r9d, r9d
        WCALL   PrefetchVirtualMemory
        ret

; ---- console ---------------------------------------------------------

plat_write:                             ; rdi = text, rsi = bytes, edx = 0 stdout, 1 stderr
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13, rsi
        mov     rbx, [h_out]
        test    edx, edx
        jz      .more
        mov     rbx, [h_err]
.more:
        test    r13, r13
        jz      .done
        mov     rcx, rbx
        mov     rdx, r12
        mov     r8, r13
        lea     r9, [io_count]
        WCALL   WriteFile, 0
        test    eax, eax
        jz      .done
        mov     eax, [io_count]
        test    eax, eax
        jz      .done
        add     r12, rax
        sub     r13, rax
        jmp     .more
.done:
        RESTORE rbx, r12, r13
        ret

plat_read_line:                         ; rdi = buffer, esi = room -> eax = bytes, -1 at the end of input
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        xor     ebx, ebx
        cmp     dword [in_is_con], 0
        je      .file
        mov     rcx, [h_in]
        lea     rdx, [wide_buf]
        mov     r8d, LINE_W - 8
        lea     r9, [io_count]
        WCALL   ReadConsoleW, 0
        test    eax, eax
        jz      .eof
        mov     r9d, [io_count]
        test    r9d, r9d
        jz      .eof
        cmp     word [wide_buf], 26     ; Ctrl+Z
        je      .eof
        mov     ecx, 65001
        xor     edx, edx
        lea     r8, [wide_buf]
        WCALL   WideCharToMultiByte, r12, r13, 0, 0
        mov     ebx, eax
        jmp     .trim
.file:
        mov     eax, [in_pos]
        cmp     eax, [in_len]
        jb      .byte
        mov     rcx, [h_in]
        lea     rdx, [in_buf]
        mov     r8d, 4096
        lea     r9, [in_len]
        WCALL   ReadFile, 0
        mov     dword [in_pos], 0
        cmp     dword [in_len], 0
        jne     .file
        test    ebx, ebx                ; last line without a line end
        jnz     .trim
        jmp     .eof
.byte:
        lea     rdx, [in_buf]
        movzx   ecx, byte [rdx+rax]
        inc     dword [in_pos]
        cmp     ecx, 10
        je      .trim
        cmp     ebx, r13d
        jae     .file                   ; too long, the rest is dropped
        mov     [r12+rbx], cl
        inc     ebx
        jmp     .file
.trim:
        test    ebx, ebx
        jz      .ok
        mov     al, [r12+rbx-1]
        cmp     al, 13
        je      .cut
        cmp     al, 10
        jne     .ok
.cut:
        dec     ebx
        jmp     .trim
.eof:
        mov     ebx, -1
.ok:
        mov     eax, ebx
        RESTORE rbx, r12, r13
        ret

; ---- time, processors, threads ---------------------------------------

plat_time_us:                           ; -> rax = microseconds
        push    0
        mov     rcx, rsp
        WCALL   QueryPerformanceCounter
        pop     rax
        mov     ecx, 1000000
        mul     rcx
        div     qword [qpc_freq]
        ret

plat_cores:                             ; -> eax = processor cores (not hardware threads)
        lea     rcx, [cpu_info]
        lea     rdx, [io_count]
        mov     dword [rdx], 32*512
        WCALL   GetLogicalProcessorInformation
        test    eax, eax
        jz      .one
        mov     ecx, [io_count]
        shr     ecx, 5
        jz      .one
        lea     rdx, [cpu_info]
        xor     eax, eax
.next:
        cmp     dword [rdx+8], 0        ; an entry about a core
        jne     .skip
        inc     eax
.skip:
        add     rdx, 32
        dec     ecx
        jnz     .next
        test    eax, eax
        jnz     .ret
.one:
        mov     eax, 1
.ret:
        ret

plat_thread:                            ; rdi = function (gets its argument in rcx), rsi = argument
        xor     ecx, ecx
        xor     edx, edx
        mov     r8, rdi
        mov     r9, rsi
        WCALL   CreateThread, 0, 0
        test    rax, rax
        jz      .ret
        mov     rcx, rax                ; the thread goes on without this handle
        WCALL   CloseHandle
        mov     eax, 1
.ret:
        ret                             ; eax = 0 when there is no thread

plat_thread_end:                        ; ends the calling thread
        xor     ecx, ecx
        WCALL   ExitThread

plat_yield:
        WCALL   SwitchToThread
        ret

plat_sleep:                             ; edi = milliseconds
        mov     ecx, edi
        WCALL   Sleep
        ret

plat_wait:                              ; rdi = address of a dword: sleep while it is esi
        push    rsi
        mov     rcx, rdi
        mov     rdx, rsp
        mov     r8d, 4
        mov     r9d, -1
        WCALL   WaitOnAddress
        pop     rsi
        ret

plat_wake_all:                          ; rdi = that address
        mov     rcx, rdi
        WCALL   WakeByAddressAll
        ret

plat_unix_time:                         ; -> rax = seconds since 1970
        push    0
        mov     rcx, rsp
        WCALL   GetSystemTimeAsFileTime
        pop     rax
        mov     rcx, 116444736000000000
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, 10000000
        div     rcx
        ret

plat_local_time:                        ; rdi = room for 7 dwords: year, month, day, hour, minute, second, day of the week
        SAVE    rbx
        mov     rbx, rdi
        lea     rcx, [sys_time]
        WCALL   GetLocalTime
        lea     rdx, [sys_time]
        lea     r8, [.order]
        xor     ecx, ecx
.next:
        movzx   eax, byte [r8+rcx]
        movzx   eax, word [rdx+rax]
        mov     [rbx+rcx*4], eax
        inc     ecx
        cmp     ecx, 7
        jb      .next
        RESTORE rbx
        ret
section .rdata
.order:         db 0, 2, 6, 8, 10, 12, 4
section CODE

; ---- network -----------------------------------------------------------

plat_listen:                            ; edi = port, esi = IPv4 address, its first byte lowest -> eax = 1 when it is ours
        SAVE    rbx, r12
        mov     ebx, edi
        mov     r12d, esi
        mov     ecx, 0x0202
        lea     rdx, [wsa_data]
        WCALL   WSAStartup
        test    eax, eax
        jnz     .fail
        mov     ecx, 2                  ; IPv4
        mov     edx, 1                  ; stream
        mov     r8d, 6                  ; TCP
        WCALL   socket
        cmp     rax, -1
        je      .fail
        mov     [listen_sock], rax
        mov     dword [sock_opt], 1     ; no other program may use the port too
        mov     rcx, rax
        mov     edx, 0xFFFF
        mov     r8d, -5
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     eax, ebx
        xchg    al, ah
        shl     eax, 16
        or      eax, 2
        mov     [sock_addr], eax
        mov     [sock_addr+4], r12d
        mov     rcx, [listen_sock]
        lea     rdx, [sock_addr]
        mov     r8d, 16
        WCALL   bind
        test    eax, eax
        jnz     .fail
        mov     rcx, [listen_sock]
        mov     edx, 64
        WCALL   listen
        test    eax, eax
        jnz     .fail
        mov     eax, 1
        jmp     .ret
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12
        ret

plat_accept:                            ; waits for a connection -> rax = socket, -1 = none
        SAVE    rbx
        mov     rcx, [listen_sock]
        xor     edx, edx
        xor     r8d, r8d
        WCALL   accept
        mov     rbx, rax
        cmp     rax, -1
        je      .ret
        mov     dword [sock_opt], 1     ; send every piece at once
        mov     rcx, rbx
        mov     edx, 6
        mov     r8d, 1
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     dword [sock_opt], 30000 ; give up on a silent one after 30 seconds
        mov     rcx, rbx
        mov     edx, 0xFFFF
        mov     r8d, 0x1006
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     rcx, rbx
        mov     edx, 0xFFFF
        mov     r8d, 0x1005
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     rax, rbx
.ret:
        RESTORE rbx
        ret

plat_recv:                              ; rdi = socket, rsi = buffer, edx = room -> eax = bytes, 0 or less: over
        mov     rcx, rdi
        mov     r8d, edx
        mov     rdx, rsi
        xor     r9d, r9d
        WCALL   recv
        ret

plat_send:                              ; rdi = socket, rsi = data, edx = bytes -> eax = 1 when sent
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13d, edx
.more:
        test    r13d, r13d
        jz      .sent
        mov     rcx, rbx
        mov     rdx, r12
        mov     r8d, r13d
        xor     r9d, r9d
        WCALL   send
        test    eax, eax
        jle     .fail
        add     r12, rax
        sub     r13d, eax
        jmp     .more
.sent:
        mov     eax, 1
        jmp     .ret
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

plat_gone:                              ; rdi = socket -> eax = 1: the other side has hung up
        SAVE    rbx
        mov     rbx, rdi
        push    0                       ; one byte
        push    0x0100                  ; WSAPOLLFD: the socket, POLLRDNORM
        push    rdi
        mov     rcx, rsp
        mov     edx, 1
        xor     r8d, r8d
        WCALL   WSAPoll
        movzx   ecx, word [rsp+10]
        lea     rdx, [rsp+16]
        test    eax, eax
        jle     .no
        test    ecx, 3                  ; an error, or hung up
        jnz     .yes
        mov     rcx, rbx                ; something has come: data, or the end
        mov     r8d, 1
        mov     r9d, 2                  ; only look at it
        WCALL   recv
        test    eax, eax
        jle     .yes
.no:
        xor     eax, eax
        jmp     .ret
.yes:
        mov     eax, 1
.ret:
        add     rsp, 24
        RESTORE rbx
        ret

plat_send_now:                          ; rdi = socket, rsi = data, edx = bytes -> eax = bytes sent without waiting, 0 = none
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13d, edx
        push    0x0010                  ; WSAPOLLFD: the socket, POLLWRNORM
        push    rbx
        mov     rcx, rsp
        mov     edx, 1
        xor     r8d, r8d
        WCALL   WSAPoll
        add     rsp, 16
        test    eax, eax
        jle     .no
        mov     r8d, 4096
        cmp     r8d, r13d
        cmova   r8d, r13d
        mov     rcx, rbx
        mov     rdx, r12
        xor     r9d, r9d
        WCALL   send
        test    eax, eax
        jg      .ret
.no:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

plat_no_more:                           ; rdi = socket: nothing more will be sent
        mov     rcx, rdi
        mov     edx, 1
        WCALL   shutdown
        ret

plat_hangup:                            ; rdi = socket
        SAVE    rbx
        mov     rbx, rdi
        mov     rcx, rdi
        mov     edx, 1                  ; nothing more from us
        WCALL   shutdown
        mov     rcx, rbx
        WCALL   closesocket
        RESTORE rbx
        ret

plat_connect:                           ; edi = IPv4 address, its first byte lowest, esi = port -> rax = socket, -1 = none
        SAVE    rbx, r12, r13
        mov     r12d, edi
        mov     r13d, esi
        mov     ecx, 0x0202
        lea     rdx, [wsa_data]
        WCALL   WSAStartup
        mov     ecx, 2                  ; IPv4
        mov     edx, 1                  ; stream
        mov     r8d, 6                  ; TCP
        WCALL   socket
        cmp     rax, -1
        je      .ret
        mov     rbx, rax
        mov     eax, r13d
        xchg    al, ah
        shl     eax, 16
        or      eax, 2
        mov     [sock_to], eax
        mov     [sock_to+4], r12d
        mov     qword [sock_to+8], 0
        mov     rcx, rbx
        lea     rdx, [sock_to]
        mov     r8d, 16
        WCALL   connect
        test    eax, eax
        jnz     .fail
        mov     dword [sock_opt], 1     ; send every piece at once
        mov     rcx, rbx
        mov     edx, 6
        mov     r8d, 1
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     rax, rbx
        jmp     .ret
.fail:
        mov     rcx, rbx
        WCALL   closesocket
        mov     rax, -1
.ret:
        RESTORE rbx, r12, r13
        ret

plat_sock_time:                         ; rdi = socket, esi = seconds that a transfer may stand still, 0 = for ever;
        SAVE    rbx                     ;   a side that is silently gone is noticed, too
        mov     rbx, rdi
        imul    eax, esi, 1000
        mov     [sock_opt], eax
        mov     rcx, rbx
        mov     edx, 0xFFFF
        mov     r8d, 0x1006
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     rcx, rbx
        mov     edx, 0xFFFF
        mov     r8d, 0x1005
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        mov     dword [sock_opt], 1
        mov     rcx, rbx
        mov     edx, 0xFFFF
        mov     r8d, 8                  ; SO_KEEPALIVE
        lea     r9, [sock_opt]
        WCALL   setsockopt, 4
        RESTORE rbx
        ret

plat_reserve:                           ; rdi = bytes -> rax = addresses for them without memory yet, 0 = none
        xor     ecx, ecx
        mov     rdx, rdi
        mov     r8d, 0x2000             ; reserve
        mov     r9d, 4
        WCALL   VirtualAlloc
        ret

plat_commit:                            ; rdi = address in them, rsi = bytes -> eax = 1: there is memory now, zeroed
        mov     rcx, rdi
        mov     rdx, rsi
        mov     r8d, 0x1000             ; commit
        mov     r9d, 4
        WCALL   VirtualAlloc
        test    rax, rax
        setne   al
        movzx   eax, al
        ret

plat_release:                           ; rdi = what plat_reserve gave, rsi = bytes
        mov     rcx, rdi
        xor     edx, edx
        mov     r8d, 0x8000
        WCALL   VirtualFree
        ret

plat_free_memory:                       ; -> rax = bytes of memory that are free
        sub     rsp, 64
        mov     dword [rsp], 64
        mov     rcx, rsp
        WCALL   GlobalMemoryStatusEx
        mov     rax, [rsp+16]
        add     rsp, 64
        ret

section .bss
        alignb  8
sock_to         resb 16
section CODE

section .rdata
        align   2, db 0
w_shell:        dw 's','h','e','l','l','3','2','.','d','l','l',0
w_open:         dw 'o','p','e','n',0
z_execute:      db "ShellExecuteW", 0
section CODE

plat_open_url:                          ; rdi = address: shows it in the user's browser
        FRAME   WPATH*2
        lea     rsi, [rbp-WPATH*2]
        call    to_wide
        lea     rcx, [w_shell]
        WCALL   LoadLibraryW
        test    rax, rax
        jz      .ret
        mov     rcx, rax
        lea     rdx, [z_execute]
        WCALL   GetProcAddress
        test    rax, rax
        jz      .ret
        mov     [imp_ShellExecuteW], rax
        xor     ecx, ecx
        lea     rdx, [w_open]
        lea     r8, [rbp-WPATH*2]
        xor     r9d, r9d
        WCALL   ShellExecuteW, 0, 1
.ret:
        ENDFRAME
        ret

; ---- downloads ---------------------------------------------------------

section .rdata
        align   2, db 0
%macro WTEXT 2                          ; label, "text": in UTF-16
  %strlen %%n %2
%1:
  %assign %%i 1
  %rep %%n
    %substr %%c %2 %%i
        dw      %%c
    %assign %%i %%i+1
  %endrep
        dw      0
%endmacro
WTEXT w_get, "GET"
WTEXT w_agent, "gguf-downloader/1.0"
WTEXT w_range, "Range: bytes="
WTEXT w_auth, "Authorization: Bearer "
section CODE

struc HT                                ; a download
  .fn           resq 1
  .arg          resq 1
  .from         resq 1
  .token        resq 1
  .session      resq 1
  .connect      resq 1
  .request      resq 1
  .count        resd 1
  .status       resd 1
  .hops         resd 1
  .port         resd 1
  .secure       resd 1
                resd 1
  .skip         resq 1                  ; bytes that are not wanted
  .path         resq 1                  ; in .url
  .host         resw 256
  .head         resw 2048
  .url          resw 4096
  .data         resb 65536
endstruc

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
        mov     r8, r12
        mov     ecx, 65001
        xor     edx, edx
        mov     r9d, -1
        lea     rax, [rbx+HT.url]
        WCALL   MultiByteToWideChar, rax, 4096
        lea     rcx, [w_agent]
        mov     edx, 4                  ; as the system is set up, with a proxy or without
        xor     r8d, r8d
        xor     r9d, r9d
        WCALL   WinHttpOpen, 0
        test    rax, rax
        jnz     .opened
        lea     rcx, [w_agent]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        WCALL   WinHttpOpen, 0
        test    rax, rax
        jz      .done
.opened:
        mov     [rbx+HT.session], rax
        mov     rcx, rax
        mov     edx, 30000
        mov     r8d, 30000
        mov     r9d, 30000
        WCALL   WinHttpSetTimeouts, 60000
.again:
        ; the address: scheme, host, port, path
        lea     rsi, [rbx+HT.url]
        xor     eax, eax
        cmp     word [rsi+8], 's'
        sete    al
        mov     [rbx+HT.secure], eax
        mov     ecx, 80
        mov     edx, 443
        test    eax, eax
        cmovnz  ecx, edx
        mov     [rbx+HT.port], ecx
        lea     rsi, [rsi+rax*2+14]     ; after http:// or https://
        lea     rdi, [rbx+HT.host]
        mov     ecx, 255
.host:
        mov     ax, [rsi]
        cmp     ax, '/'
        je      .host_end
        test    ax, ax
        jz      .host_end
        cmp     ax, ':'
        je      .port
        mov     [rdi], ax
        add     rsi, 2
        add     rdi, 2
        dec     ecx
        jnz     .host
        jmp     .done
.port:
        add     rsi, 2
        xor     edx, edx
.digit:
        movzx   eax, word [rsi]
        sub     eax, '0'
        cmp     eax, 9
        ja      .port_end
        imul    edx, edx, 10
        add     edx, eax
        add     rsi, 2
        jmp     .digit
.port_end:
        movzx   edx, dx
        mov     [rbx+HT.port], edx
.host_end:
        mov     word [rdi], 0
        mov     [rbx+HT.path], rsi
        mov     rcx, [rbx+HT.session]
        lea     rdx, [rbx+HT.host]
        mov     r8d, [rbx+HT.port]
        xor     r9d, r9d
        WCALL   WinHttpConnect
        mov     [rbx+HT.connect], rax
        test    rax, rax
        jz      .done
        mov     rcx, rax
        lea     rdx, [w_get]
        mov     r8, [rbx+HT.path]
        xor     r9d, r9d
        mov     eax, [rbx+HT.secure]
        neg     eax
        and     eax, 0x00800000
        WCALL   WinHttpOpenRequest, 0, 0, rax
        mov     [rbx+HT.request], rax
        test    rax, rax
        jz      .done
        mov     dword [rbx+HT.count], 2 ; redirections are followed here: the key is only for the first host
        mov     rcx, rax
        mov     edx, 63
        lea     r8, [rbx+HT.count]
        mov     r9d, 4
        WCALL   WinHttpSetOption
        cmp     qword [rbx+HT.from], 0
        je      .no_range
        lea     rdi, [rbx+HT.head]
        lea     rsi, [w_range]
        call    .copy
        mov     rax, [rbx+HT.from]
        call    .number
        mov     dword [rdi], '-'
        call    .add_head
.no_range:
        mov     rax, [rbx+HT.token]
        test    rax, rax
        jz      .no_token
        cmp     dword [rbx+HT.hops], 0
        jne     .no_token
        lea     rdi, [rbx+HT.head]
        lea     rsi, [w_auth]
        call    .copy
        mov     rsi, [rbx+HT.token]
        mov     ecx, 1024
.token:
        movzx   eax, byte [rsi]
        mov     [rdi], ax
        test    eax, eax
        jz      .token_end
        inc     rsi
        add     rdi, 2
        dec     ecx
        jnz     .token
        mov     word [rdi], 0
.token_end:
        call    .add_head
.no_token:
        mov     rcx, [rbx+HT.request]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        WCALL   WinHttpSendRequest, 0, 0, 0
        test    eax, eax
        jz      .no_answer
        mov     rcx, [rbx+HT.request]
        xor     edx, edx
        WCALL   WinHttpReceiveResponse
        test    eax, eax
        jz      .no_answer
        mov     dword [rbx+HT.count], 4
        mov     rcx, [rbx+HT.request]
        mov     edx, 19 | 0x20000000    ; the status, as a number
        xor     r8d, r8d
        lea     r9, [rbx+HT.status]
        lea     rax, [rbx+HT.count]
        WCALL   WinHttpQueryHeaders, rax, 0
        mov     eax, [rbx+HT.status]
        cmp     eax, 300
        jb      .body
        cmp     eax, 400
        jae     .done
        inc     dword [rbx+HT.hops]     ; somewhere else
        cmp     dword [rbx+HT.hops], 10
        ja      .done
        mov     dword [rbx+HT.count], 2 * 2048 - 2
        mov     rcx, [rbx+HT.request]
        mov     edx, 33                 ; Location
        xor     r8d, r8d
        lea     r9, [rbx+HT.head]
        lea     rax, [rbx+HT.count]
        WCALL   WinHttpQueryHeaders, rax, 0
        test    eax, eax
        jz      .done
        call    .hang_up
        lea     rsi, [rbx+HT.head]
        lea     rdi, [rbx+HT.url]
        cmp     word [rsi], '/'         ; on the same host
        jne     .whole
        mov     rdi, [rbx+HT.path]
.whole:
        call    .copy
        jmp     .again

.body:
        cmp     eax, 206                ; else the server sends everything from the beginning
        je      .read
        mov     rax, [rbx+HT.from]
        mov     [rbx+HT.skip], rax
.read:
        mov     rcx, [rbx+HT.request]
        lea     rdx, [rbx+HT.data]
        mov     r8d, 65536
        lea     r9, [rbx+HT.count]
        WCALL   WinHttpReadData
        test    eax, eax
        jz      .broken
        mov     esi, [rbx+HT.count]
        test    esi, esi
        jz      .done
        lea     rdi, [rbx+HT.data]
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
        jmp     .done
.broken:
        mov     dword [rbx+HT.status], -2
        jmp     .done
.no_answer:
        mov     dword [rbx+HT.status], 0
.done:
        call    .hang_up
        mov     rcx, [rbx+HT.session]
        jrcxz   .free
        WCALL   WinHttpCloseHandle
.free:
        mov     r12d, [rbx+HT.status]
        mov     rdi, rbx
        call    plat_free
        mov     eax, r12d
        RESTORE rbx, r12, r13, r14
        ret

.hang_up:
        mov     rcx, [rbx+HT.request]
        jrcxz   .no_request
        WCALL   WinHttpCloseHandle
.no_request:
        mov     rcx, [rbx+HT.connect]
        jrcxz   .no_connection
        WCALL   WinHttpCloseHandle
.no_connection:
        mov     qword [rbx+HT.request], 0
        mov     qword [rbx+HT.connect], 0
        ret
.copy:                                  ; the text rsi to rdi; rdi = its end
        mov     ax, [rsi]
        mov     [rdi], ax
        test    ax, ax
        jz      .copied
        add     rsi, 2
        add     rdi, 2
        jmp     .copy
.copied:
        ret
.number:                                ; rax in digits to rdi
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
        add     eax, '0'
        mov     [rdi], ax
        add     rdi, 2
        dec     ecx
        jnz     .write
        ret
.add_head:
        mov     rcx, [rbx+HT.request]
        lea     rdx, [rbx+HT.head]
        mov     r8d, -1
        mov     r9d, 0x20000000
        WCALL   WinHttpAddRequestHeaders
        ret

; ---- command line ----------------------------------------------------
; Splits it into argv[] (UTF-8, each ending in 0) by the usual Windows rules.

plat_args:
        WCALL   GetCommandLineW
        mov     r8, rax
        mov     ecx, 65001
        xor     edx, edx
        mov     r9d, -1
        lea     rax, [cmd_buf]
        WCALL   WideCharToMultiByte, rax, CMD_MAX, 0, 0
        lea     rsi, [cmd_buf]          ; read here
        mov     rdi, rsi                ; write here, never ahead of reading
        lea     r8, [argv]
        xor     r9d, r9d                ; argc
.arg:
        mov     al, [rsi]
        cmp     al, ' '
        je      .space
        cmp     al, 9
        jne     .begin
.space:
        inc     rsi
        jmp     .arg
.begin:
        test    al, al
        jz      .end
        cmp     r9d, 255
        jae     .end
        mov     [r8+r9*8], rdi
        inc     r9d
        xor     ecx, ecx                ; inside quotes?
.char:
        mov     al, [rsi]
        test    al, al
        jz      .finish
        cmp     al, '\'
        je      .slash
        cmp     al, '"'
        je      .quote
        test    ecx, ecx
        jnz     .copy
        cmp     al, ' '
        je      .finish
        cmp     al, 9
        je      .finish
.copy:
        mov     [rdi], al
        inc     rdi
        inc     rsi
        jmp     .char
.quote:
        xor     ecx, 1
        inc     rsi
        jmp     .char
.slash:
        xor     edx, edx                ; count the backslashes
.count:
        cmp     byte [rsi+rdx], '\'
        jne     .counted
        inc     edx
        jmp     .count
.counted:
        add     rsi, rdx
        mov     r10d, edx
        cmp     byte [rsi], '"'
        jne     .put
        shr     edx, 1                  ; before a quote every two make one
.put:
        test    edx, edx
        jz      .putdone
        mov     byte [rdi], '\'
        inc     rdi
        dec     edx
        jmp     .put
.putdone:
        cmp     byte [rsi], '"'
        jne     .char
        test    r10d, 1
        jz      .char
        mov     byte [rdi], '"'         ; \" is a quote as text
        inc     rdi
        inc     rsi
        jmp     .char
.finish:
        mov     al, [rsi]
        mov     byte [rdi], 0
        inc     rdi
        test    al, al
        jz      .end
        inc     rsi
        jmp     .arg
.end:
        mov     [argc], r9d
        ret
