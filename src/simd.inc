; ======================================================================
; simd.inc - vector code written once for two kinds of processor
;
;   SIMD avx2     AVX2 + FMA + F16C     v0..v15 = ymm0..ymm15
;   SIMD ssse3    SSSE3 and older       v0..v15 = xmm0..xmm15
;
; Names in CAPITALS are the portable instructions below: always with a
; separate destination.  Names in small letters are real instructions.
; In SSSE3 code a memory operand of an arithmetic instruction has to be
; aligned to 16, so data from the model file is loaded with LDU first.
; ======================================================================

%macro SIMD 1
  %ifidn %1, avx2
    %define AVX 1
    %define VSZ 32
    %define VFL 8
    %define KN(n) n %+ _avx2
    %define v0  ymm0
    %define v1  ymm1
    %define v2  ymm2
    %define v3  ymm3
    %define v4  ymm4
    %define v5  ymm5
    %define v6  ymm6
    %define v7  ymm7
    %define v8  ymm8
    %define v9  ymm9
    %define v10 ymm10
    %define v11 ymm11
    %define v12 ymm12
    %define v13 ymm13
    %define v14 ymm14
    %define v15 ymm15
  %else
    %define AVX 0
    %define VSZ 16
    %define VFL 4
    %define KN(n) n %+ _ssse3
    %define v0  xmm0
    %define v1  xmm1
    %define v2  xmm2
    %define v3  xmm3
    %define v4  xmm4
    %define v5  xmm5
    %define v6  xmm6
    %define v7  xmm7
    %define v8  xmm8
    %define v9  xmm9
    %define v10 xmm10
    %define v11 xmm11
    %define v12 xmm12
    %define v13 xmm13
    %define v14 xmm14
    %define v15 xmm15
  %endif
%endmacro

; name, 1 when the sources may be swapped, destination, a, b
%macro OP3 5
  %if AVX
        v%1     %3, %4, %5
  %else
    %ifidni %3, %4
        %1      %3, %5
    %elifidni %3, %5
      %if %2
        %1      %3, %4
      %else
        %error the destination of %1 is also its second source
      %endif
    %else
        movaps  %3, %4
        %1      %3, %5
    %endif
  %endif
%endmacro

%macro ADDPS 3
        OP3     addps, 1, %1, %2, %3
%endmacro
%macro SUBPS 3
        OP3     subps, 0, %1, %2, %3
%endmacro
%macro MULPS 3
        OP3     mulps, 1, %1, %2, %3
%endmacro
%macro DIVPS 3
        OP3     divps, 0, %1, %2, %3
%endmacro
%macro MAXPS 3
        OP3     maxps, 1, %1, %2, %3
%endmacro
%macro MINPS 3
        OP3     minps, 1, %1, %2, %3
%endmacro
%macro ANDPS 3
        OP3     andps, 1, %1, %2, %3
%endmacro
%macro ORPS 3
        OP3     orps, 1, %1, %2, %3
%endmacro
%macro XORPS 3
        OP3     xorps, 1, %1, %2, %3
%endmacro
%macro ADDSS 3
        OP3     addss, 1, %1, %2, %3
%endmacro
%macro SUBSS 3
        OP3     subss, 0, %1, %2, %3
%endmacro
%macro MULSS 3
        OP3     mulss, 1, %1, %2, %3
%endmacro
%macro DIVSS 3
        OP3     divss, 0, %1, %2, %3
%endmacro
%macro PADDD 3
        OP3     paddd, 1, %1, %2, %3
%endmacro
%macro PAND 3
        OP3     pand, 1, %1, %2, %3
%endmacro
%macro POR 3
        OP3     por, 1, %1, %2, %3
%endmacro
%macro PANDN 3                          ; (not a) and b
        OP3     pandn, 0, %1, %2, %3
%endmacro
%macro PADDB 3
        OP3     paddb, 1, %1, %2, %3
%endmacro
%macro PSUBB 3
        OP3     psubb, 0, %1, %2, %3
%endmacro
%macro PCMPEQB 3
        OP3     pcmpeqb, 1, %1, %2, %3
%endmacro
%macro PMAXUB 3
        OP3     pmaxub, 1, %1, %2, %3
%endmacro
%macro PSHUFB 3                         ; bytes of a, chosen by b
        OP3     pshufb, 0, %1, %2, %3
%endmacro
%macro PXOR 3
        OP3     pxor, 1, %1, %2, %3
%endmacro
%macro PSADBW 3
        OP3     psadbw, 1, %1, %2, %3
%endmacro
%macro PSIGNB 3                         ; a with the signs of b
        OP3     psignb, 0, %1, %2, %3
%endmacro
%macro PMADDWD 3
        OP3     pmaddwd, 1, %1, %2, %3
%endmacro
%macro PMADDUBSW 3                      ; a unsigned, b signed
        OP3     pmaddubsw, 0, %1, %2, %3
%endmacro

; shifts by a constant: name, destination, source, count
%macro SHIFT 4
  %if AVX
        v%1     %2, %3, %4
  %else
    %ifnidni %2, %3
        movdqa  %2, %3
    %endif
        %1      %2, %4
  %endif
%endmacro

; two operands: name, destination, source
%macro OP2 3
  %if AVX
        v%1     %2, %3
  %else
        %1      %2, %3
  %endif
%endmacro

%macro PSHUFD 3                         ; destination, source, constant
  %if AVX
        vpshufd %1, %2, %3
  %else
        pshufd  %1, %2, %3
  %endif
%endmacro

%macro LDA 2                            ; load, aligned
        OP2     movaps, %1, %2
%endmacro
%macro LDU 2                            ; load, any address
        OP2     movups, %1, %2
%endmacro
%macro STA 2
        OP2     movaps, %1, %2
%endmacro
%macro STU 2
        OP2     movups, %1, %2
%endmacro
%macro LDSS 2
        OP2     movss, %1, %2
%endmacro
%macro STSS 2
        OP2     movss, %1, %2
%endmacro

%macro ZERO 1-*
  %rep %0
    %if AVX
        vxorps  %1, %1, %1
    %else
        xorps   %1, %1
    %endif
    %rotate 1
  %endrep
%endmacro

%macro BC4 2                            ; all lanes = the float (or dword) at an address
  %if AVX
        vbroadcastss %1, %2
  %else
        movss   %1, %2
        shufps  %1, %1, 0
  %endif
%endmacro

%macro BC4R 2                           ; all lanes of register number %1 = lowest lane of number %2
  %if AVX
        vbroadcastss ymm%1, xmm%2
  %else
    %if %1 != %2
        movaps  xmm%1, xmm%2
    %endif
        shufps  xmm%1, xmm%1, 0
  %endif
%endmacro

%macro FMA3 4                           ; %1 += %2 * %3        (%4 is changed)
  %if AVX
        vfmadd231ps %1, %2, %3
  %else
        movaps  %4, %3
        mulps   %4, %2
        addps   %1, %4
  %endif
%endmacro
%macro FNMA3 4                          ; %1 -= %2 * %3        (%4 is changed)
  %if AVX
        vfnmadd231ps %1, %2, %3
  %else
        movaps  %4, %3
        mulps   %4, %2
        subps   %1, %4
  %endif
%endmacro
%macro HORNER 3                         ; %1 = %1 * %2 + %3
  %if AVX
        vfmadd213ps %1, %2, %3
  %else
        mulps   %1, %2
        addps   %1, %3
  %endif
%endmacro

; Eight or sixteen BF16 numbers at an aligned address as floats: %1 = the lower
; half of every 128 bits, %2 = the upper half, %4 holds zeros.
%macro WIDEN 4
  %if AVX
        vpunpcklwd %1, %4, %3
        vpunpckhwd %2, %4, %3
  %else
        movdqa  %1, %4
        movdqa  %2, %4
        punpcklwd %1, %3
        punpckhwd %2, %3
  %endif
%endmacro

; The following take register numbers.
%macro HSUM 2                           ; xmm%1 = sum of the lanes of %1    (%2 is changed)
  %if AVX
        vextractf128 xmm%2, ymm%1, 1
        vaddps  xmm%1, xmm%1, xmm%2
        vhaddps xmm%1, xmm%1, xmm%1
        vhaddps xmm%1, xmm%1, xmm%1
  %else
        haddps  xmm%1, xmm%1
        haddps  xmm%1, xmm%1
  %endif
%endmacro
%macro HSUM4 4                          ; xmm%1 = sums of %1, %2, %3, %4    (all are changed)
  %if AVX
        vhaddps ymm%1, ymm%1, ymm%2
        vhaddps ymm%3, ymm%3, ymm%4
        vhaddps ymm%1, ymm%1, ymm%3
        vextractf128 xmm%2, ymm%1, 1
        vaddps  xmm%1, xmm%1, xmm%2
  %else
        haddps  xmm%1, xmm%2
        haddps  xmm%3, xmm%4
        haddps  xmm%1, xmm%3
  %endif
%endmacro
%macro HMAX 2                           ; xmm%1 = largest lane of %1        (%2 is changed)
  %if AVX
        vextractf128 xmm%2, ymm%1, 1
        vmaxps  xmm%1, xmm%1, xmm%2
        vpshufd xmm%2, xmm%1, 0x4E
        vmaxps  xmm%1, xmm%1, xmm%2
        vpshufd xmm%2, xmm%1, 0xB1
        vmaxss  xmm%1, xmm%1, xmm%2
  %else
        pshufd  xmm%2, xmm%1, 0x4E
        maxps   xmm%1, xmm%2
        pshufd  xmm%2, xmm%1, 0xB1
        maxss   xmm%1, xmm%2
  %endif
%endmacro

%macro VRET 0
  %if AVX
        vzeroupper
  %endif
        ret
%endmacro

; A half-precision number without F16C: r32 %2 = its bits -> xmm %1.
; Changes %2 and r11.  Must not rely on denormal arithmetic, because the
; processor is told to treat denormals as zero.
%macro H2F 2
        mov     r11d, %2
        and     r11d, 0x7FFF
        test    r11d, 0x7C00
        jz      %%small
        shl     r11d, 13
        add     r11d, 112 << 23
        jmp     %%sign
%%small:                                ; mantissa * 2^-24
        cvtsi2ss %1, r11d
        mulss   %1, [c_2m24]
        movd    r11d, %1
%%sign:
        shl     %2, 16
        and     %2, 0x80000000
        or      r11d, %2
        movd    %1, r11d
%endmacro

; ---- constants, eight of each ----------------------------------------
section .rdata
        align   64, db 0
vconst_start:
%macro VCONST 2
        times   -(($-vconst_start) & 31) db 0  ; an error here: something before it broke the alignment
%1:     times   8 dd %2
%endmacro
        VCONST  c_abs,     0x7FFFFFFF
        VCONST  c_sign,    0x80000000
        VCONST  c_one,     1.0
        VCONST  c_exp_hi,  88.0
        VCONST  c_exp_lo,  -86.0
        VCONST  c_log2e,   1.44269504088896341
        VCONST  c_ln2_hi,  0.693359375
        VCONST  c_ln2_lo,  -2.12194440e-4
        VCONST  c_p0,      1.9875691500e-4
        VCONST  c_p1,      1.3981999507e-3
        VCONST  c_p2,      8.3334519073e-3
        VCONST  c_p3,      4.1665795894e-2
        VCONST  c_p4,      1.6666665459e-1
        VCONST  c_p5,      5.0000001201e-1
        VCONST  c_gelu_a,  1.5957691216057308   ; 2*sqrt(2/pi)
        VCONST  c_gelu_b,  0.07135481627159       ; that * 0.044715
        VCONST  c_half_neg, -0.5
        VCONST  c_erf_p,   0.231641888          ; 0.3275911 / sqrt(2)
        VCONST  c_erf1,    0.127414796          ; the coefficients of 7.1.26 in Abramowitz and
        VCONST  c_erf2,    -0.142248368         ;   Stegun's handbook, each divided by two
        VCONST  c_erf3,    0.7107068705
        VCONST  c_erf4,    -0.7265760135
        VCONST  c_erf5,    0.5307027145
        VCONST  c_01,      0x01010101
        VCONST  c_02,      0x02020202
        VCONST  c_03,      0x03030303
        VCONST  c_04,      0x04040404
        VCONST  c_0f,      0x0F0F0F0F
        VCONST  c_10,      0x10101010
        VCONST  c_20,      0x20202020
        VCONST  c_30,      0x30303030
        VCONST  c_80,      0x80808080
        VCONST  c_f0,      0xF0F0F0F0
        VCONST  c_08,      0x08080808
        VCONST  c_40,      0x40404040
        VCONST  c_43,      0x2B2B2B2B           ; 43 four times
        VCONST  c_86,      0x56565656           ; above 256 / 3,
        VCONST  c_171,     0xABABABAB           ;   and above twice that
        VCONST  c_8000,    0x00008000
        VCONST  c_h_abs,   0x00007FFF           ; parts of a half-precision number
        VCONST  c_h_exp,   0x00007C00
        VCONST  c_h_bias,  112 << 23
        VCONST  c_h_tiny,  5.9604644775390625e-8        ; 2^-24
        VCONST  c_e_abs,   0x0000007F           ; and of one of eight bits
        VCONST  c_e_bias,  120 << 23
        VCONST  c_e_tiny,  0.001953125                  ; 2^-9
        VCONST  c_d7,      7
        VCONST  c_w1,      0x00010001
        VCONST  c_8f,      8.0
        VCONST  c_16f,     16.0
        VCONST  c_64f,     64.0
        VCONST  c_4v,      4.0
        VCONST  c_two_f,   2.0
        VCONST  c_at1,     0.66666666666        ; 2/3, 2/5, 2/7, 2/9: the series of atanh
        VCONST  c_at2,     0.4
        VCONST  c_at3,     0.28571428571
        VCONST  c_at4,     0.24
c_0to7:         dd      0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0
c_second:       times 4 dd 0, 0xFFFFFFFF                ; only the second of two numbers
c_minus1:       times 4 dd 0, 0x80000000                ; signs for the second of two numbers,
c_minus2:       times 2 dd 0, 0, 0x80000000, 0x80000000 ;   the second two of four,
c_minus4:       dd      0, 0, 0, 0                      ;   the second four of eight
                times 4 dd 0x80000000
        times   -(($-vconst_start) & 31) db 0
c_packd:        dd      0, 4, 1, 5, 2, 6, 3, 7  ; order after the 256-bit packs
c_low2:         times 2 db 0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13        ; the lower half of a
c_high2:        times 2 db 2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15    ; dword twice; the upper
c_bits:         times 4 dq 0x8040201008040201   ; one bit for each byte
c_bits_lo:      dq      0, 0x0101010101010101   ; which byte holds the bit
c_bits_hi:      dq      0x0202020202020202, 0x0303030303030303
c_scale32:                                      ; one of eight 16-bit numbers in every lane
  %assign i 0
  %rep 8
        times 16 db 2*i, 2*i + 1
    %assign i i+1
  %endrep
c_iq4:                                          ; what the 16 nibbles stand for in IQ4 weights,
        times 2 db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
c_fp4:                                          ;   and twice the floats that four bits can hold
        times 2 db 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
c_127:          dd      127.0
c_8th:          dd      0.125
c_4th:          dd      0.25
c_9f:           dd      9.0
c_43f:          dd      43.0
c_2m10:         dd      0.0009765625
c_two:          dd      2
c_2m24:         dd      5.9604644775390625e-8
c_4f:           dd      4.0
c_32f:          dd      32.0
c_lowest:       dd      0xFF7FFFFF              ; the lowest float

; e to the power of %1, in place, relative error about 1e-7.
; %2 %3 %4 are changed.  Below -86 the result is about 4e-38, as good as 0.
%macro EXPV 4
        MINPS   %1, %1, [c_exp_hi]
        MAXPS   %1, %1, [c_exp_lo]
        MULPS   %2, %1, [c_log2e]
        OP2     cvtps2dq, %2, %2                ; n = nearest integer
        OP2     cvtdq2ps, %3, %2
        FNMA3   %1, %3, [c_ln2_hi], %4          ; r = x - n*ln 2, in two steps
        FNMA3   %1, %3, [c_ln2_lo], %4
        LDA     %4, [c_p0]
        HORNER  %4, %1, [c_p1]
        HORNER  %4, %1, [c_p2]
        HORNER  %4, %1, [c_p3]
        HORNER  %4, %1, [c_p4]
        HORNER  %4, %1, [c_p5]
        MULPS   %3, %1, %1
        MULPS   %4, %4, %3
        ADDPS   %4, %4, %1
        ADDPS   %4, %4, [c_one]                 ; e^r
        SHIFT   pslld, %2, %2, 23
        PADDD   %1, %4, %2                      ; times 2^n
%endmacro

section .text
