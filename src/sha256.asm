; ======================================================================
; sha256.asm - the checksum by which a downloaded model is recognised
; ======================================================================

struc SHA
  .h            resd 8
  .bytes        resq 1                  ; all until now
  .rest         resb 64                 ; what does not fill a block yet
endstruc

section .rdata
        align   16, db 0
sha_first:      dd 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
sha_k:          dd 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
                dd 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
                dd 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
                dd 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
                dd 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
                dd 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
                dd 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
                dd 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
section .text

sha_begin:                              ; rdi = SHA
        lea     rsi, [sha_first]
        mov     ecx, 8
        rep     movsd
        mov     qword [rdi], 0
        ret

; One of the 64 steps; the registers change their roles instead of their values
%macro SHA_STEP 9                       ; a b c d e f g h, number
        mov     r12d, %5
        ror     r12d, 14
        xor     r12d, %5
        ror     r12d, 5
        xor     r12d, %5
        ror     r12d, 6                 ; e >> 6 ^ e >> 11 ^ e >> 25, turning
        add     %8, r12d
        mov     r13d, %6
        xor     r13d, %7
        and     r13d, %5
        xor     r13d, %7                ; f where e has a bit, else g
        add     %8, r13d
        add     %8, [rbp + (%9)*4]
        add     %8, [rsp + (%9)*4]
        add     %4, %8
        mov     r12d, %1
        ror     r12d, 9
        xor     r12d, %1
        ror     r12d, 11
        xor     r12d, %1
        ror     r12d, 2                 ; a >> 2 ^ a >> 13 ^ a >> 22
        add     %8, r12d
        mov     r12d, %1
        mov     r13d, %1
        or      r12d, %3
        and     r13d, %3
        and     r12d, %2
        or      r12d, r13d              ; what most of a, b, c have
        add     %8, r12d
%endmacro

sha_blocks:                             ; rdi = SHA, rsi = data, rdx = blocks of 64 bytes
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 256 + 24
        mov     [rsp+256], rdi
        mov     r14, rsi
        mov     r15, rdx
        lea     rbp, [sha_k]
.block:
        test    r15, r15
        jz      .done
        dec     r15
        xor     ecx, ecx
.load:
        mov     eax, [r14+rcx*4]
        bswap   eax
        mov     [rsp+rcx*4], eax
        inc     ecx
        cmp     ecx, 16
        jb      .load
        add     r14, 64
.extend:
        mov     eax, [rsp+rcx*4-15*4]
        mov     edx, eax
        mov     ebx, eax
        ror     eax, 7
        ror     edx, 18
        shr     ebx, 3
        xor     eax, edx
        xor     eax, ebx
        mov     r8d, [rsp+rcx*4-2*4]
        mov     edx, r8d
        mov     ebx, r8d
        ror     r8d, 17
        ror     edx, 19
        shr     ebx, 10
        xor     r8d, edx
        xor     r8d, ebx
        add     eax, r8d
        add     eax, [rsp+rcx*4-16*4]
        add     eax, [rsp+rcx*4-7*4]
        mov     [rsp+rcx*4], eax
        inc     ecx
        cmp     ecx, 64
        jb      .extend
        mov     rdi, [rsp+256]
        mov     eax, [rdi]
        mov     ebx, [rdi+4]
        mov     ecx, [rdi+8]
        mov     edx, [rdi+12]
        mov     r8d, [rdi+16]
        mov     r9d, [rdi+20]
        mov     r10d, [rdi+24]
        mov     r11d, [rdi+28]
  %assign i 0
  %rep 8
        SHA_STEP eax, ebx, ecx, edx, r8d, r9d, r10d, r11d, i
        SHA_STEP r11d, eax, ebx, ecx, edx, r8d, r9d, r10d, i+1
        SHA_STEP r10d, r11d, eax, ebx, ecx, edx, r8d, r9d, i+2
        SHA_STEP r9d, r10d, r11d, eax, ebx, ecx, edx, r8d, i+3
        SHA_STEP r8d, r9d, r10d, r11d, eax, ebx, ecx, edx, i+4
        SHA_STEP edx, r8d, r9d, r10d, r11d, eax, ebx, ecx, i+5
        SHA_STEP ecx, edx, r8d, r9d, r10d, r11d, eax, ebx, i+6
        SHA_STEP ebx, ecx, edx, r8d, r9d, r10d, r11d, eax, i+7
    %assign i i+8
  %endrep
        add     [rdi], eax
        add     [rdi+4], ebx
        add     [rdi+8], ecx
        add     [rdi+12], edx
        add     [rdi+16], r8d
        add     [rdi+20], r9d
        add     [rdi+24], r10d
        add     [rdi+28], r11d
        jmp     .block
.done:
        add     rsp, 256 + 24
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

sha_add:                                ; rdi = SHA, rsi = data, rdx = bytes
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        mov     eax, [rbx+SHA.bytes]
        add     [rbx+SHA.bytes], rdx
        and     eax, 63
        jz      .whole
        mov     ecx, 64                 ; first fill the block that is begun
        sub     ecx, eax
        cmp     rcx, r13
        cmova   rcx, r13
        lea     rdi, [rbx+SHA.rest+rax]
        mov     rsi, r12
        add     r12, rcx
        sub     r13, rcx
        add     eax, ecx
        rep     movsb
        cmp     eax, 64
        jb      .ret
        mov     rdi, rbx
        lea     rsi, [rbx+SHA.rest]
        mov     edx, 1
        call    sha_blocks
.whole:
        mov     rdx, r13
        shr     rdx, 6
        jz      .tail
        mov     rdi, rbx
        mov     rsi, r12
        call    sha_blocks
        mov     rax, r13
        and     rax, -64
        add     r12, rax
        and     r13, 63
.tail:
        lea     rdi, [rbx+SHA.rest]
        mov     rsi, r12
        mov     rcx, r13
        rep     movsb
.ret:
        RESTORE rbx, r12, r13
        ret

sha_end:                                ; rdi = SHA, rsi = room for 64 hex digits
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12, rsi
        mov     rax, [rbx+SHA.bytes]
        mov     r8, rax
        shl     r8, 3
        and     eax, 63
        lea     rdi, [rbx+SHA.rest+rax]
        mov     byte [rdi], 0x80
        inc     rdi
        mov     ecx, 63
        sub     ecx, eax
        push    r8
        cmp     ecx, 8
        jae     .fits
        xor     eax, eax
        rep     stosb
        mov     rdi, rbx
        lea     rsi, [rbx+SHA.rest]
        mov     edx, 1
        call    sha_blocks
        lea     rdi, [rbx+SHA.rest]
        mov     ecx, 64
.fits:
        sub     ecx, 8
        xor     eax, eax
        rep     stosb
        pop     r8
        bswap   r8
        mov     [rbx+SHA.rest+56], r8
        mov     rdi, rbx
        lea     rsi, [rbx+SHA.rest]
        mov     edx, 1
        call    sha_blocks
        xor     ecx, ecx
.word:
        mov     eax, [rbx+rcx*4]
        mov     edx, 8
.digit:
        rol     eax, 4
        mov     edi, eax
        and     edi, 15
        cmp     edi, 10
        jb      .number
        add     edi, 'a'-'0'-10
.number:
        add     edi, '0'
        mov     [r12], dil
        inc     r12
        dec     edx
        jnz     .digit
        inc     ecx
        cmp     ecx, 8
        jb      .word
        RESTORE rbx, r12
        ret
