; ======================================================================
; float.asm - numbers of 64 bits with a point, to decimal digits and back
;
; Such a number is u * 2^t.  Multiplied by a power of ten it is a fraction
; of two whole numbers of up to a thousand bits; their quotient, and
; whether something is left, is all that is needed to round it exactly.
; ======================================================================

BIG             equ 20                  ; words of 64 bits for one of them, the lowest one first
POWER_MAX       equ 400                 ; powers of ten beyond are too big, or nothing

section CODE

; rdi = big number, ecx = its words, rsi = factor -> multiplied, ecx = its words
; Changes rax, rdx, r8, r9
big_mul:
        xor     r8d, r8d
        xor     r9d, r9d
.word:
        mov     rax, [rdi+r9*8]
        mul     rsi
        add     rax, r8
        adc     rdx, 0
        mov     [rdi+r9*8], rax
        mov     r8, rdx
        inc     r9d
        cmp     r9d, ecx
        jb      .word
        test    r8, r8
        jz      .ret
        mov     [rdi+rcx*8], r8
        inc     ecx
.ret:
        ret

big_five:                               ; the same with 5 to the power of esi; changes rsi and r10, too
        mov     r10d, esi
.many:
        mov     rsi, 7450580596923828125        ; 5 to the power of 27, the last one with 64 bits
        sub     r10d, 27
        js      .rest
        call    big_mul
        jmp     .many
.rest:
        add     r10d, 27
        mov     esi, 1
.five:
        dec     r10d
        js      big_mul
        lea     rsi, [rsi+rsi*4]
        jmp     .five

big_up:                                 ; the same with 2 to the power of esi
        mov     r10d, esi
        shr     r10d, 6
        xchg    ecx, esi
        mov     eax, 1
        shl     rax, cl
        mov     ecx, esi
        mov     rsi, rax
        call    big_mul
        mov     eax, ecx
.word:                                  ; and whole words up
        dec     eax
        js      .below
        mov     rdx, [rdi+rax*8]
        lea     r8d, [rax+r10]
        mov     [rdi+r8*8], rdx
        jmp     .word
.below:
        add     ecx, r10d
.zero:
        dec     r10d
        js      .ret
        mov     qword [rdi+r10*8], 0
        jmp     .zero
.ret:
        ret

big_bits:                               ; rdi = big number, ecx = its words -> eax = its bits
        mov     rax, [rdi+rcx*8-8]
        bsr     rax, rax
        shl     ecx, 6
        lea     eax, [rax+rcx-63]
        ret

; rdi * 10^esi * 2^edx -> rax = the whole number, its lowest bit is also set when something is left behind the
; point; edx = 1: it is too big.  Everything below 2^62 fits
scaled:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 2 * 8 * BIG
        xor     eax, eax
        test    rdi, rdi
        jz      .fits
        mov     [rsp], rdi              ; above the line
        mov     qword [rsp+8*BIG], 1    ; below it
        mov     r12d, 1                 ; words of them
        mov     r13d, 1
        lea     ebp, [rsi+rdx]          ; the power of two; what remains of the one of ten is one of five
        mov     rdi, rsp
        mov     ecx, 1
        test    esi, esi
        js      .divided
        call    big_five
        mov     r12d, ecx
        jmp     .size
.divided:
        neg     esi
        add     rdi, 8 * BIG
        call    big_five
        mov     r13d, ecx
.size:
        mov     rdi, rsp
        mov     ecx, r12d
        call    big_bits
        mov     ebx, eax
        add     rdi, 8 * BIG
        mov     ecx, r13d
        call    big_bits
        lea     edx, [rbx+rbp]
        sub     edx, eax                ; the quotient has so many bits, or one more
        cmp     edx, 62
        jg      .too_big
        cmp     edx, -1
        mov     ecx, 1
        cmovl   eax, ecx
        jl      .fits
        ; both move up until the highest bit below the line is that of a word
        mov     r15d, ebp               ; bits for the number above
        xor     r14d, r14d              ; and below
        test    ebp, ebp
        jns     .moves
        mov     r14d, ebp
        neg     r14d
        xor     r15d, r15d
.moves:
        add     eax, r14d
        neg     eax
        and     eax, 63
        add     r14d, eax
        add     r15d, eax
        mov     ecx, r13d
        mov     esi, r14d
        call    big_up
        mov     r13d, ecx
        mov     rdi, rsp
        mov     ecx, r12d
        mov     esi, r15d
        call    big_up
.longer:                                ; one word more above than below
        cmp     ecx, r13d
        ja      .divide
        mov     qword [rsp+rcx*8], 0
        inc     ecx
        jmp     .longer
.divide:
        lea     rdi, [rsp+8*BIG]
        mov     rdx, [rsp+r13*8]
        mov     rax, [rsp+r13*8-8]
        div     qword [rdi+r13*8-8]
        mov     rbx, rax                ; the quotient, or a little more
        xor     r8d, r8d
        xor     ecx, ecx
.take:
        mov     rax, [rdi+rcx*8]
        mul     rbx
        add     rax, r8
        adc     rdx, 0
        sub     [rsp+rcx*8], rax
        adc     rdx, 0
        mov     r8, rdx
        inc     ecx
        cmp     ecx, r13d
        jb      .take
        sub     [rsp+rcx*8], r8
        jnc     .taken
.give:                                  ; once too often
        dec     rbx
        mov     edx, r13d
        xor     ecx, ecx
.back:
        mov     rax, [rdi+rcx*8]
        adc     [rsp+rcx*8], rax
        inc     rcx
        dec     edx
        jnz     .back
        adc     qword [rsp+rcx*8], 0
        jnc     .give
.taken:
        xor     eax, eax
.left:
        or      rax, [rsp+r13*8]
        dec     r13d
        jns     .left
        test    rax, rax
        setnz   al
        movzx   eax, al
        or      rax, rbx
.fits:
        xor     edx, edx
.ret:
        add     rsp, 2 * 8 * BIG
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.too_big:
        mov     edx, 1
        jmp     .ret

; rdi = bits of a number -> it is rdi * 2^edx, but for its sign.  Changes rax
float_parts:
        mov     rdx, rdi
        shr     rdx, 52
        and     edx, 0x7FF
        shl     rdi, 12
        shr     rdi, 12
        test    edx, edx
        jz      .tiny
        bts     rdi, 52
        sub     edx, 1075
        ret
.tiny:
        mov     edx, -1074
        ret

; rdi = bits of a number, esi = power -> rax = the number, without its sign, times ten to this power, rounded to a
; whole one, to the even one in the middle; below 0: it is too big
to_decimal:
        call    float_parts
        cmp     edx, 0x7FF - 1075       ; infinite, or no number
        je      .too_big
        cmp     esi, POWER_MAX
        jg      .too_big
        xor     eax, eax
        cmp     esi, -POWER_MAX
        jl      .ret
        add     edx, 2                  ; two bits behind the point
        call    scaled
        test    edx, edx
        jnz     .too_big
        mov     rdx, rax
        shr     rdx, 2
        and     edx, 1
        lea     rax, [rax+rdx+1]
        shr     rax, 2
.ret:
        ret
.too_big:
        or      rax, -1
        ret

; rdi * 10^esi, edx = 1: negative -> rax = the bits of the nearest number
from_decimal:
        SAVE    rbx, rbp, r12
        mov     r12, rdx
        shl     r12, 63
        xor     ebp, ebp
        test    rdi, rdi
        jz      .ret
        cmp     esi, -POWER_MAX
        jl      .ret
        cmp     esi, POWER_MAX
        jg      .infinite
        bsr     rax, rdi
        imul    ebx, esi, 217706        ; 2^16 times the logarithm of 10
        sar     ebx, 16
        add     ebx, eax                ; the logarithm of all, or up to 2 less
        neg     ebx
        add     ebx, 60                 ; so many bits up it has 60 to 62 bits in front of the point
        mov     edx, ebx
        call    scaled
        bsr     rcx, rax
        mov     ebp, ecx
        sub     ebp, ebx                ; the power of two of its highest bit
        sub     ecx, 52                 ; bits that have to go
        add     ebp, 1022
        jns     .round
        sub     ecx, ebp                ; a tiny number has fewer
        xor     ebp, ebp
        cmp     ecx, 63
        ja      .ret
.round:
        mov     rdx, rax
        shr     rdx, cl
        mov     r8d, 1
        shl     r8, cl
        lea     r9, [r8-1]
        and     r9, rax                 ; what goes
        shr     r8, 1                   ; the middle
        shl     rbp, 52
        add     rbp, rdx
        cmp     r9, r8
        jb      .rounded
        ja      .up
        test    dl, 1
        jz      .rounded
.up:
        inc     rbp
.rounded:
        mov     rax, 0x7FF0000000000000
        cmp     rbp, rax
        jb      .ret
.infinite:
        mov     rbp, 0x7FF0000000000000
.ret:
        lea     rax, [rbp+r12]
        RESTORE rbx, rbp, r12
        ret

; r12 = bits of a number above 0 -> the fewest digits that are read back as this number, and the nearest of those:
; r13 = as a whole number, ebx = how many, ebp = the power of ten of the first one
float_digits:
        SAVE    r14, r15
        mov     rdi, r12
        call    float_parts
        bsr     rax, rdi
        add     eax, edx
        imul    ebp, eax, 78913         ; 2^18 times the logarithm of 2 for the base 10
        sar     ebp, 18                 ; the power of ten, or one less
.all:
        mov     ebx, 17                 ; so many are always enough
        mov     rdi, r12
        mov     esi, 16
        sub     esi, ebp
        call    to_decimal
        mov     r13, rax
        mov     rax, 100000000000000000
        cmp     r13, rax
        jb      .first
        inc     ebp
        jmp     .all
.first:
        mov     r14d, 1                 ; the least that is still possible
.try:
        cmp     r14d, ebx
        jae     .ret
        lea     r15d, [r14+rbx]
        shr     r15d, 1
        mov     rdi, r12
        lea     esi, [r15-1]
        sub     esi, ebp
        call    to_decimal
        push    rax
        call    .same
        je      .enough
        mov     rax, r12                ; below a power of two the numbers lie closer together: the digits
        shl     rax, 12                 ; above it may do when nearer ones below it do not
        jnz     .more
        inc     qword [rsp]
        call    .same
        je      .enough
.more:
        pop     rax
        lea     r14d, [r15+1]
        jmp     .try
.enough:
        pop     r13
        mov     ebx, r15d
        jmp     .try
.ret:
        RESTORE r14, r15
        ret
.same:                                  ; are the digits on the stack read as the number? -> ZF
        mov     rdi, [rsp+8]
        lea     esi, [rbp+1]
        sub     esi, r15d
        xor     edx, edx
        call    from_decimal
        cmp     rax, r12
        ret
