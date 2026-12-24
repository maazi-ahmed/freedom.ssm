; ======================================================================
; print.asm - text output, numbers to text and back
; ======================================================================

OUT_MAX         equ 65536

section .bss
        alignb  8
out_len         resd 1
out_err         resd 1                  ; 0 = the buffer goes to stdout, 1 = to stderr, 2 = into err_text
out_buf         resb OUT_MAX
num_buf         resb 32
ERR_MAX         equ 1000
err_len         resd 1                  ; what went wrong
err_text        resb ERR_MAX
        alignb  8
fail_stack      resq 1                  ; where to go on after an error, 0 = the program ends
fail_to         resq 1

section CODE

; Replies go to stdout, everything about them to stderr.
log_on:
        call    out_flush
        mov     dword [out_err], 1
        ret
log_off:
        call    out_flush
        mov     dword [out_err], 0
        ret

out_flush:
        mov     esi, [out_len]
        test    esi, esi
        jz      .ret
        mov     dword [out_len], 0
        lea     rdi, [out_buf]
        mov     edx, [out_err]
        cmp     edx, 2
        je      .error
        cmp     edx, 1
        jne     plat_write
        cmp     qword [log_file], 0     ; the log goes into --log-file as well
        je      .no_file
        SAVE    rdi, rsi
        mov     rdx, rsi
        mov     rsi, rdi
        mov     rdi, [log_file]
        call    plat_write_file
        RESTORE rdi, rsi
        mov     edx, 1
.no_file:
        cmp     dword [log_quiet], 0
        je      plat_write
        ret
.error:
        xchg    rsi, rdi                ; the message of an error, as much as there is room
        mov     ecx, ERR_MAX
        sub     ecx, [err_len]
        cmp     ecx, edi
        cmova   ecx, edi
        lea     rdi, [err_text]
        mov     eax, [err_len]
        add     rdi, rax
        add     [err_len], ecx
        rep     movsb
.ret:
        ret

out_str:                                ; rdi = text, rsi = bytes
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
.more:
        mov     eax, [out_len]
        mov     ebx, OUT_MAX
        sub     ebx, eax
        cmp     r13d, ebx
        cmovb   ebx, r13d
        lea     rdi, [out_buf]
        add     rdi, rax
        mov     rsi, r12
        mov     ecx, ebx
        rep     movsb
        add     [out_len], ebx
        add     r12, rbx
        sub     r13d, ebx
        jz      .done
        call    out_flush
        jmp     .more
.done:
        RESTORE rbx, r12, r13
        ret

out_z:                                  ; rdi = text ending in 0
        call    str_len
        mov     esi, eax
        jmp     out_str

out_char:                               ; dil = character
        mov     [num_buf], dil
        lea     rdi, [num_buf]
        mov     esi, 1
        jmp     out_str

out_dec:                                ; rdi = unsigned number
        mov     rax, rdi
        lea     rdi, [num_buf+31]
        lea     r8, [num_buf+31]
        mov     ecx, 10
.digit:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        test    rax, rax
        jnz     .digit
        mov     rsi, r8
        sub     rsi, rdi
        jmp     out_str

out_int:                                ; rdi = signed number
        test    rdi, rdi
        jns     out_dec
        push    rdi
        PRINT   "-"
        pop     rdi
        neg     rdi
        jmp     out_dec

out_hex:                                ; rdi = number, without leading zeros
        lea     rsi, [num_buf+31]
        mov     r8, rsi
.digit:
        mov     eax, edi
        and     eax, 15
        cmp     eax, 10
        jb      .low
        add     eax, 'a'-'0'-10
.low:
        add     eax, '0'
        dec     rsi
        mov     [rsi], al
        shr     rdi, 4
        jnz     .digit
        mov     rdi, rsi
        mov     rsi, r8
        sub     rsi, rdi
        jmp     out_str

out_fix:                                ; xmm0 = double, edi = digits after the point (0..9)
        SAVE    rbx, r12, r13
        mov     r12d, edi
        xorps   xmm1, xmm1
        ucomisd xmm0, xmm1
        jae     .positive
        subsd   xmm1, xmm0
        sub     rsp, 8
        movsd   [rsp], xmm1
        PRINT   "-"
        movsd   xmm0, [rsp]
        add     rsp, 8
.positive:
        mov     ebx, 1
        mov     ecx, r12d
        test    ecx, ecx
        jz      .scaled
.scale:
        imul    rbx, rbx, 10
        dec     ecx
        jnz     .scale
.scaled:
        cvtsi2sd xmm1, rbx
        mulsd   xmm0, xmm1
        cvtsd2si rax, xmm0
        xor     edx, edx
        div     rbx
        mov     r13, rdx
        mov     rdi, rax
        call    out_dec
        test    r12d, r12d
        jz      .done
        PRINT   "."
.frac:                                  ; digits of r13 from the highest down
        mov     rax, rbx
        xor     edx, edx
        mov     ecx, 10
        div     rcx
        mov     rbx, rax
        mov     rax, r13
        xor     edx, edx
        div     rbx
        mov     r13, rdx
        lea     edi, [rax+'0']
        call    out_char
        dec     r12d
        jnz     .frac
.done:
        RESTORE rbx, r12, r13
        ret

out_f32:                                ; xmm0 = float, edi = digits after the point
        cvtss2sd xmm0, xmm0
        jmp     out_fix

put_dec:                                ; eax = number, written at rdi; rdi moves on
        mov     ecx, 10
        xor     r8d, r8d
.digit:
        xor     edx, edx
        div     ecx
        push    rdx
        inc     r8d
        test    eax, eax
        jnz     .digit
.write:
        pop     rdx
        add     dl, '0'
        mov     [rdi], dl
        inc     rdi
        dec     r8d
        jnz     .write
        ret

; ---- strings ---------------------------------------------------------

str_len:                                ; rdi = text ending in 0 -> eax = bytes, rdi kept
        xor     eax, eax
.next:
        cmp     byte [rdi+rax], 0
        je      .ret
        inc     eax
        jmp     .next
.ret:
        ret

str_eq:                                 ; rdi, esi  =  rdx, ecx ?  -> ZF set when equal
        cmp     esi, ecx
        jne     .ret
        test    ecx, ecx
        jz      .ret
.next:
        mov     al, [rdi]
        cmp     al, [rdx]
        jne     .ret
        inc     rdi
        inc     rdx
        dec     ecx
        jnz     .next
.ret:
        ret

; Number at the start of a text.  rdi = text ending in 0 (or anything that
; is not a digit) -> rax = value, rdi = first character after it, edx = digits
parse_dec:
        xor     eax, eax
        xor     edx, edx
.next:
        movzx   ecx, byte [rdi]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .ret
        imul    rax, rax, 10
        add     rax, rcx
        inc     rdi
        inc     edx
        cmp     edx, 18
        jb      .next
.ret:
        ret

; rdi = text -> xmm0 = float, rdi = after it, edx = digits seen
; Accepts  -12.5  .5  1e-3
parse_f32:
        SAVE    rbx, r12, r13
        xor     ebx, ebx                ; sign
        cmp     byte [rdi], '-'
        jne     .plus
        inc     ebx
        inc     rdi
        jmp     .int
.plus:
        cmp     byte [rdi], '+'
        jne     .int
        inc     rdi
.int:
        call    parse_dec
        mov     r12d, edx               ; digits
        xor     r13d, r13d              ; power of ten
        cvtsi2sd xmm0, rax
        cmp     byte [rdi], '.'
        jne     .exp
        inc     rdi
        call    parse_dec
        add     r12d, edx
        cvtsi2sd xmm1, rax
        test    edx, edx
        jz      .exp
.shift:
        divsd   xmm1, [c_ten]
        dec     edx
        jnz     .shift
        addsd   xmm0, xmm1
.exp:
        test    r12d, r12d
        jz      .done
        mov     al, [rdi]
        or      al, 32
        cmp     al, 'e'
        jne     .done
        inc     rdi
        xor     r13d, r13d
        cmp     byte [rdi], '-'
        jne     .eplus
        inc     r13d
        inc     rdi
        jmp     .edigits
.eplus:
        cmp     byte [rdi], '+'
        jne     .edigits
        inc     rdi
.edigits:
        call    parse_dec
        cmp     eax, 60
        jbe     .escale
        mov     eax, 60
.escale:
        test    eax, eax
        jz      .done
        test    r13d, r13d
        jnz     .ediv
        mulsd   xmm0, [c_ten]
        jmp     .enext
.ediv:
        divsd   xmm0, [c_ten]
.enext:
        dec     eax
        jmp     .escale
.done:
        test    ebx, ebx
        jz      .ret
        xorps   xmm1, xmm1
        subsd   xmm1, xmm0
        movaps  xmm0, xmm1
.ret:
        cvtsd2ss xmm0, xmm0
        mov     edx, r12d
        RESTORE rbx, r12, r13
        ret

section .rdata
        align   8, db 0
c_ten:  dq      10.0

section CODE

; An error: fail_begin, then the message with PRINT and the like, then jump to
; fail_end.  The program ends, unless somebody waits for errors (fail_stack).
fail_begin:
        call    out_flush
        mov     dword [out_err], 2
        mov     dword [err_len], 0
        ret
fail_end:
        call    log_on
        mov     rax, [fail_stack]
        test    rax, rax
        jz      .end
        mov     rsp, rax
        mov     qword [fail_stack], 0
        jmp     [fail_to]
.end:
        mov     dword [log_quiet], 0    ; (what ends the program is always said)
        PRINT   "error: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
        mov     edi, 1
        jmp     plat_exit

die_msg:                                ; rdi = text, esi = bytes
        SAVE    rdi, rsi
        call    fail_begin
        RESTORE rdi, rsi
        call    out_str
        jmp     fail_end

; ---- memory that belongs to the model --------------------------------

MEM_MAX         equ 4096
section .bss
        alignb  8
mem_list        resq MEM_MAX
mem_count       resd 1
                resd 1
section CODE

mem_alloc:                              ; rdi = bytes -> rax = zeroed memory, until mem_release
        call    plat_alloc
        mov     ecx, [mem_count]
        cmp     ecx, MEM_MAX
        jae     .full
        inc     dword [mem_count]
        lea     rdx, [mem_list]
        mov     [rdx+rcx*8], rax
        ret
.full:
        DIE     "the model needs too many pieces of memory"

mem_release:                            ; gives all of it back
        SAVE    rbx, r12
        lea     r12, [mem_list]
        xor     ebx, ebx
.next:
        cmp     ebx, [mem_count]
        jae     .done
        mov     rdi, [r12+rbx*8]
        call    plat_free
        inc     ebx
        jmp     .next
.done:
        mov     dword [mem_count], 0
        RESTORE rbx, r12
        ret
