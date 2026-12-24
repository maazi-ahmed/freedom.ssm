; ======================================================================
; threads.asm - runs a job on all threads
;
; A job is a function and a number of chunks.  Every thread calls the
; function, which takes chunks (macro CHUNK) until none is left.  Faster
; threads take more chunks, so a busy core does not hold up the others.
;
; A thread enters a job and leaves it again.  When no chunk is left the job
; is closed and ends as soon as the threads inside have left: a thread that
; sleeps, or whose core was given to another program, is not waited for.
; ======================================================================

SPIN_WORKER     equ 4000                ; looks for a new job before a thread goes to sleep
SPIN_MAIN       equ 20000               ; looks for the end of a job before giving the core away

section .bss
        alignb  64
job_next        resd 1                  ; number of the next chunk (own cache line, all threads write it)
        alignb  64
job_state       resq 1                  ; low half: threads inside, bit 31 = closed; high half: number of the job
        alignb  64
job_fn          resq 1
job_chunks      resd 1
n_threads       resd 1
job_sleepers    resd 1
        alignb  64

JOB_CLOSED      equ 1 << 31

section CODE

; %1 = 32-bit register for the number of the chunk, %2 = where to go when there is none
%macro CHUNK 2
        mov     %1, 1
        lock xadd [job_next], %1
        cmp     %1, [job_chunks]
        jae     %2
%endmacro

; Small results are rounded to 0 instead of being kept as denormals, which
; many processors calculate a hundred times slower.
set_float_mode:
%ifndef ARM64                           ; (there it is the first thing a thread does: tools/arm64.py)
        push    rax
        stmxcsr [rsp]
        or      dword [rsp], 0x8040
        ldmxcsr [rsp]
        pop     rax
%endif
        ret

pool_start:                             ; n_threads - 1 threads beside this one
        SAVE    rbx
        call    set_float_mode
        mov     ebx, 1
.next:
        cmp     ebx, [n_threads]
        jae     .done
        lea     rdi, [worker]
        mov     esi, ebx
        call    plat_thread
        inc     ebx
        jmp     .next
.done:
        RESTORE rbx
        ret

worker:                                 ; a thread begins here, ecx = its number
        mov     ebx, ecx
        call    set_float_mode
        xor     r12d, r12d              ; last job seen
.wait:
        mov     r13d, SPIN_WORKER
.spin:
        mov     rax, [job_state]
        mov     rcx, rax
        shr     rcx, 32
        cmp     ecx, r12d
        jne     .new
        pause
        dec     r13d
        jnz     .spin
        lock inc dword [job_sleepers]
        lea     rdi, [job_state+4]
        mov     esi, r12d
        call    plat_wait               ; returns at once if there is a new job already
        lock dec dword [job_sleepers]
        jmp     .wait
.new:
        cmp     ebx, [n_threads]        ; (bench measures with fewer threads than it has started)
        jae     .missed
        test    eax, eax
        js      .missed
        lea     rdx, [rax+1]
        lock cmpxchg [job_state], rdx   ; enter, unless something changed in this moment
        jne     .spin
        mov     r12d, ecx
        mov     edi, ebx
        call    [job_fn]
        lock dec dword [job_state]      ; leave
        jmp     .wait
.missed:
        mov     r12d, ecx               ; closed already, the next one
        jmp     .spin

%ifdef PROFILE                          ; nasm -DPROFILE: --bench shows where the time goes
section .bss
prof_fn         resq 16
prof_time       resq 16
prof_wait       resq 16
section CODE
pool_run:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        call    plat_time_us
        mov     r13, rax
        mov     rdi, r12
        call    pool_run_plain
        call    plat_time_us
        sub     rax, r13
        lea     rcx, [prof_fn]
.find:
        cmp     [rcx], r12
        je      .add
        cmp     qword [rcx], 0
        je      .new
        add     rcx, 8
        jmp     .find
.new:
        mov     [rcx], r12
.add:
        add     [rcx + (prof_time - prof_fn)], rax
        RESTORE rbx, r12, r13
        ret
prof_show:
        SAVE    rbx, r12
        call    log_on
        xor     ebx, ebx
.next:
        lea     r12, [prof_fn]
        mov     rdi, [r12+rbx*8]
        test    rdi, rdi
        jz      .end
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   " "
        mov     rdi, [r12+rbx*8 + (prof_time - prof_fn)]
        call    out_dec
        PRINT   " us", 10
        inc     ebx
        jmp     .next
.end:
        RESTORE rbx, r12
        ret
%define pool_run pool_run_plain
%endif

; rdi = function (it gets the number of the thread in edi), esi = chunks
pool_run:
        test    esi, esi
        jz      .ret
        mov     dword [job_next], 0
        mov     [job_chunks], esi
        cmp     esi, 1
        je      .alone
        cmp     dword [n_threads], 1
        je      .alone
        mov     [job_fn], rdi
        mov     eax, [job_state+4]      ; nobody is inside, so nobody else changes it
        inc     eax
        shl     rax, 32
        xchg    [job_state], rax        ; go.  (A plain store could come after the look at the sleepers)
        cmp     dword [job_sleepers], 0
        je      .awake
        lea     rdi, [job_state+4]
        call    plat_wake_all
.awake:
        xor     edi, edi
        call    [job_fn]
        lock or dword [job_state], JOB_CLOSED
        mov     ecx, SPIN_MAIN
.wait:
        cmp     dword [job_state], JOB_CLOSED
        je      .ret                    ; the last one has left
        pause
        dec     ecx
        jnz     .wait
        call    plat_yield              ; the machine is busy, let the others finish
        mov     ecx, 100
        jmp     .wait
.alone:
        mov     rax, rdi
        xor     edi, edi
        jmp     rax
.ret:
        ret
%ifdef PROFILE
%undef pool_run
%endif
