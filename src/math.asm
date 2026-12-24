; ======================================================================
; math.asm - logarithm, exponential, sine and cosine in double precision
; ======================================================================

section .rdata
        align   16, db 0
m_signbit:      dq 0x8000000000000000, 0
m_log2e:        dq 1.4426950408889634
m_ln2_hi:       dq 6.93147180369123816490e-01
m_ln2_lo:       dq 1.90821492927058770002e-10
m_ln2:          dq 0.69314718055994530942
m_sqrt2:        dq 1.4142135623730950488
m_one:          dq 1.0
m_two:          dq 2.0
m_half:         dq 0.5
m_2_pi:         dq 0.63661977236758134308
m_pi:           dq 3.14159265358979323846
m_pio2_1:       dq 1.57079632673412561417e+00   ; pi/2 in two parts, the first with 33 bits
m_pio2_2:       dq 6.07710050650619224932e-11
m_sin:          dq 1.58969099521155010221e-10, -2.50507602534068634195e-08, 2.75573137070700676789e-06
                dq -1.98412698298579493134e-04, 8.33333333332248946124e-03, -1.66666666666666324348e-01
m_cos:          dq -1.13596475577881948265e-11, 2.08757232129817482790e-09, -2.75573143513906633035e-07
                dq 2.48015872894767294178e-05, -1.38888888888741095749e-03, 4.16666666666666019037e-02

section .text

; e to the power of xmm0.  Changes rax, rcx, xmm0-3
exp_d:
        movsd   xmm1, xmm0
        mulsd   xmm1, [m_log2e]
        cvtsd2si rcx, xmm1              ; to the nearest
        cmp     rcx, -1000
        jge     .not_small
        xorps   xmm0, xmm0
        ret
.not_small:
        cmp     rcx, 1000
        jle     .not_big
        mov     ecx, 1000
.not_big:
        cvtsi2sd xmm1, rcx
        movsd   xmm2, xmm1
        mulsd   xmm1, [m_ln2_hi]
        subsd   xmm0, xmm1
        mulsd   xmm2, [m_ln2_lo]
        subsd   xmm0, xmm2              ; r = x - n ln 2
        movsd   xmm1, [m_one]
        mov     eax, 14
.term:                                  ; 1 + r/1 (1 + r/2 (1 + r/3 ...
        mulsd   xmm1, xmm0
        cvtsi2sd xmm2, eax
        divsd   xmm1, xmm2
        addsd   xmm1, [m_one]
        dec     eax
        jnz     .term
        shl     rcx, 52
        movq    rax, xmm1
        add     rax, rcx
        movq    xmm0, rax
        ret

; the natural logarithm of xmm0 > 0.  Changes rax, rcx, xmm0-4
ln_d:
        movq    rax, xmm0
        mov     rcx, rax
        shr     rcx, 52
        sub     ecx, 1023
        shl     rax, 12
        shr     rax, 12
        mov     rdx, 0x3FF0000000000000
        or      rax, rdx
        movq    xmm0, rax               ; 1 <= m < 2
        ucomisd xmm0, [m_sqrt2]
        jb      .low
        mulsd   xmm0, [m_half]
        inc     ecx
.low:
        movsd   xmm1, xmm0
        subsd   xmm0, [m_one]
        addsd   xmm1, [m_one]
        divsd   xmm0, xmm1              ; t = (m-1) / (m+1)
        movsd   xmm3, xmm0
        mulsd   xmm3, xmm3
        xorps   xmm1, xmm1
        mov     eax, 23
.term:                                  ; 2 (t + t^3/3 + t^5/5 + ...)
        mulsd   xmm1, xmm3
        cvtsi2sd xmm2, eax
        movsd   xmm4, [m_two]
        divsd   xmm4, xmm2
        addsd   xmm1, xmm4
        sub     eax, 2
        jns     .term
        mulsd   xmm0, xmm1
        cvtsi2sd xmm1, ecx
        mulsd   xmm1, [m_ln2]
        addsd   xmm0, xmm1
        ret

; xmm0 = sine, xmm1 = cosine of xmm0 (up to a few millions).  Changes rax, rcx, xmm0-5
sincos_d:
        movsd   xmm1, xmm0
        mulsd   xmm1, [m_2_pi]
        cvtsd2si rax, xmm1              ; quarter turns, to the nearest
        cvtsi2sd xmm1, rax
        movsd   xmm2, xmm1
        mulsd   xmm1, [m_pio2_1]
        subsd   xmm0, xmm1
        mulsd   xmm2, [m_pio2_2]
        subsd   xmm0, xmm2              ; r, at most an eighth of a turn
        movsd   xmm3, xmm0
        mulsd   xmm3, xmm3              ; r^2
        lea     rcx, [m_sin]
        movsd   xmm1, [rcx]
        movsd   xmm2, [rcx + (m_cos - m_sin)]
  %assign i 8
  %rep 5
        mulsd   xmm1, xmm3
        addsd   xmm1, [rcx + i]
        mulsd   xmm2, xmm3
        addsd   xmm2, [rcx + (m_cos - m_sin) + i]
    %assign i i+8
  %endrep
        mulsd   xmm1, xmm3
        mulsd   xmm1, xmm0
        addsd   xmm0, xmm1              ; sin r = r + r^3 (...)
        mulsd   xmm2, xmm3
        subsd   xmm2, [m_half]
        mulsd   xmm2, xmm3
        movsd   xmm1, [m_one]
        addsd   xmm1, xmm2              ; cos r = 1 - r^2/2 + r^4 (...)
        test    al, 1
        jz      .even
        movsd   xmm2, xmm0              ; a quarter turn further: sin = cos r, cos = -sin r
        movsd   xmm0, xmm1
        xorpd   xmm2, [m_signbit]
        movsd   xmm1, xmm2
.even:
        test    al, 2
        jz      .ret
        xorpd   xmm0, [m_signbit]
        xorpd   xmm1, [m_signbit]
.ret:
        ret

; xmm0 to the power of xmm1, xmm0 > 0.  Changes rax, rcx, rdx, xmm0-5
pow_d:
        movsd   xmm5, xmm1
        call    ln_d
        mulsd   xmm0, xmm5
        jmp     exp_d

floor_d:                                ; xmm0 rounded down.  Changes rax, xmm1
        cvttsd2si rax, xmm0
        cvtsi2sd xmm1, rax
        ucomisd xmm1, xmm0
        jbe     .set
        subsd   xmm1, [m_one]
.set:
        movapd  xmm0, xmm1
        ret
