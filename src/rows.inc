; ======================================================================
; rows.inc - whole rows straight from the file, times one column.  Included
;            twice, like kernels.inc.
;
; For writing, one token at a time: unpacking a row first and multiplying
; it afterwards (kernels.inc) is worth it only when several columns use the
; unpacked row.  Here it happens in one go, nothing is stored in between.
;
;   rdi = row, rcx = column (activations), edx = units, r11 = from the column
;   to its records (types with blocks of 32)            -> xmm0 = the sum
; ======================================================================

; Blocks of 32: DOT_ROW is in kmacros.inc.
KN(dot_q4_0):
        DOT_ROW 4, 18, 0, 8
KN(dot_q4_1):
        DOT_ROW 4, 20, 1, 0
KN(dot_q5_0):
        DOT_ROW 5, 22, 0, 16
KN(dot_q5_1):
        DOT_ROW 5, 24, 1, 0
KN(dot_q8_0):
        DOT_ROW 8, 34, 0, 0

; ---- weights of one or two bits ---------------------------------------
; They are d * (t - 1) with t = 0, 1, 2 (or 3), and d is the same for a whole block, but the
; activations have another scale for every 32.  So: d * (sum of scale * (sum of t * x) - sum of
; scale * (sum of x)); the second one is known, see quant_b.  r8 = the records of the activations

%ifndef DOT_FEW
%define DOT_FEW

%macro FEW_BEGIN 0
        lea     r8, [rcx+r11]
        LDA     v15, [c_w1]
        LDA     v14, [c_second]
        LDA     v6, [c_03]
        ZERO    v7, v12
        align   16
.block:
        ZERO    v4
%endmacro

; The unit %1 of a block, its t in v0 (SSSE3: xmm0 and xmm1)
%macro FEW_UNIT 1
  %if AVX
        vpmaddubsw ymm0, ymm0, [rcx + (%1)*32]
        vpmaddwd ymm0, ymm0, ymm15
        vcvtdq2ps ymm0, ymm0
        vbroadcastss ymm1, [r8 + (%1)*8]
        vfmadd231ps ymm4, ymm0, ymm1
  %else
        pmaddubsw xmm0, [rcx + (%1)*32]
        pmaddubsw xmm1, [rcx + (%1)*32 + 16]
        paddw   xmm0, xmm1
        pmaddwd xmm0, xmm15
        cvtdq2ps xmm0, xmm0
        movss   xmm1, [r8 + (%1)*8]
        shufps  xmm1, xmm1, 0
        mulps   xmm0, xmm1
        addps   xmm4, xmm0
  %endif
%endmacro

; The end of a block with %1 units in %2 bytes, d at %3
%macro FEW_END 3
  %assign i 0
  %rep (%1*8 + VSZ-1) / VSZ
    %if %1*8 < VSZ
        ANDPS   xmm1, xmm14, [r8 + i*VSZ]
    %else
        ANDPS   v1, v14, [r8 + i*VSZ]
    %endif
        SUBPS   v4, v4, v1
    %assign i i+1
  %endrep
        HALF    1, [rdi + %3]
        BC4R    1, 1
        FMA3    v12, v4, v1, v2
        add     r8, %1*8
        add     rcx, %1*32
        add     rdi, %2
        sub     edx, %1
        ja      .block
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET
%endmacro

; The unit %1 has its weights as digits of base 3, the highest ones of the bytes in the xmm registers
; number %2 and %3: t = byte * 3 / 256, made with averages, which round up: hence the 1
%macro TRIT_UNIT 3
  %if AVX
        vinserti128 ymm0, ymm%2, xmm%3, 1
        vpsubusb ymm0, ymm0, [c_01]
        vpavgb  ymm1, ymm0, ymm7
        vpavgb  ymm0, ymm0, ymm1
        vpsrlw  ymm0, ymm0, 6
        vpand   ymm0, ymm0, ymm6
  %else
    %assign h 0
    %rep 2
      %if h
        %define FROM xmm%3
      %else
        %define FROM xmm%2
      %endif
        movdqa  xmm %+ h, FROM
        psubusb xmm %+ h, [c_01]
        movdqa  xmm2, xmm %+ h
        pavgb   xmm %+ h, xmm7
        pavgb   xmm %+ h, xmm2
        psrlw   xmm %+ h, 6
        pand    xmm %+ h, xmm6
      %assign h h+1
    %endrep
  %endif
        FEW_UNIT %1
%endmacro
%macro NEXT_TRIT 2                              ; register %1 = three times register %2, byte by byte
        PADDB   xmm%1, xmm%2, xmm%2
        PADDB   xmm%1, xmm%1, xmm%2
%endmacro
%endif ; DOT_FEW

KN(dot_ptq1_0):                                 ; 16 bytes of five digits, 8 bytes of five, 2 of four, d
        FEW_BEGIN
        LDU     xmm8, [rdi]
        NEXT_TRIT 9, 8
        TRIT_UNIT 0, 8, 9
        NEXT_TRIT 8, 9
        NEXT_TRIT 9, 8
        TRIT_UNIT 1, 8, 9
        NEXT_TRIT 8, 9                          ; the fifth digits of the first 16
        LDU     xmm9, [rdi+12]
        SHIFT   psrldq, xmm9, xmm9, 4           ; the other ten bytes
        NEXT_TRIT 10, 9
        NEXT_TRIT 11, 10
        NEXT_TRIT 13, 11
        OP3     punpckhwd, 0, xmm3, xmm9, xmm10 ; the last two: digits 1 and 2, 3 and 4
        OP3     punpckhwd, 0, xmm5, xmm11, xmm13
        OP3     punpckldq, 0, xmm3, xmm3, xmm5
        OP3     punpcklqdq, 0, xmm9, xmm9, xmm10
        TRIT_UNIT 2, 8, 9
        NEXT_TRIT 8, 13
        OP3     punpcklqdq, 0, xmm11, xmm11, xmm13
        OP3     punpcklqdq, 0, xmm8, xmm8, xmm3
        TRIT_UNIT 3, 11, 8
        FEW_END 4, 28, 26

%macro TWO_BITS 1                               ; d, two bits for each of %1*32 weights
        FEW_BEGIN
  %assign u 0
  %rep %1
    %if AVX
        vpmovzxbd ymm0, [rdi + 2 + u*8]         ; a byte with four weights for every four bytes
    %else
        movd    xmm1, [rdi + 2 + u*8 + 4]
        punpcklbw xmm1, xmm7
        punpcklwd xmm1, xmm7
        movdqa  xmm2, xmm1
        pslld   xmm2, 12
        por     xmm1, xmm2
        movdqa  xmm2, xmm1
        pslld   xmm2, 6
        por     xmm1, xmm2
        pand    xmm1, xmm6
        movd    xmm0, [rdi + 2 + u*8]
        punpcklbw xmm0, xmm7
        punpcklwd xmm0, xmm7
    %endif
        SHIFT   pslld, v2, v0, 12
        POR     v0, v0, v2
        SHIFT   pslld, v2, v0, 6
        POR     v0, v0, v2
        PAND    v0, v0, v6
        FEW_UNIT u
    %assign u u+1
  %endrep
        FEW_END %1, 2 + %1*8, 0
%endmacro

KN(dot_q2_0):
        TWO_BITS 2
KN(dot_pq2_0):
        TWO_BITS 4
%unmacro TWO_BITS 1

KN(dot_q1_0):                                   ; d, a bit for each of 128 weights: t = 0 or 2
        FEW_BEGIN
        LDA     v5, [c_bits]
  %assign u 0
  %rep 4
    %if AVX
        vpbroadcastd ymm0, [rdi + 2 + u*4]
        vpshufb ymm0, ymm0, [c_bits_lo]         ; and c_bits_hi
    %else
        movd    xmm0, [rdi + 2 + u*4]
        movdqa  xmm1, xmm0
        pshufb  xmm0, [c_bits_lo]
        pshufb  xmm1, [c_bits_hi]
        pand    xmm1, xmm5
        pcmpeqb xmm1, xmm5
        pand    xmm1, [c_02]
    %endif
        PAND    v0, v0, v5
        PCMPEQB v0, v0, v5
        PAND    v0, v0, [c_02]
        FEW_UNIT u
    %assign u u+1
  %endrep
        FEW_END 4, 18, 0

KN(dot_tq2_0):                                  ; two bits for each of 256, arranged as in Q2_K, d
        FEW_BEGIN
  %assign i 0
  %rep 2
        LDU     v8, [rdi + i*32]
    %if AVX == 0
        movdqu  xmm9, [rdi + i*32 + 16]
    %endif
    %assign n 0
    %rep 4
        SHIFT   psrlw, v0, v8, 2*n
        PAND    v0, v0, v6
      %if AVX == 0
        movdqa  xmm1, xmm9
        psrlw   xmm1, 2*n
        pand    xmm1, xmm6
      %endif
        FEW_UNIT i*4+n
      %assign n n+1
    %endrep
    %assign i i+1
  %endrep
        FEW_END 8, 66, 64

; ---- blocks of 256 ---------------------------------------------------
; The scales are whole numbers, and so is the sum over a block: only at its end it
; becomes a float, times d and the scale of the activations.

%ifndef DOT_K
%define DOT_K

; Eight scales of 6 bits at [rdi+4] as words in v6, and the sum of the activations times
; the eight offsets that follow them as floats in xmm5: Q4_K and Q5_K, see K_SCALES
%macro SCALES32 0
        mov     eax, [rdi+4]                    ; the eight scales in rax, the eight offsets in r8
        mov     r8d, [rdi+8]
        mov     r9d, [rdi+12]
        mov     r10d, eax
        shr     r10d, 2
        and     r10d, 0x30303030
        mov     r11d, r9d
        and     r11d, 0x0F0F0F0F
        or      r10d, r11d
        and     eax, 0x3F3F3F3F
        shl     r10, 32
        or      rax, r10
        mov     r10d, r8d
        shr     r10d, 2
        and     r10d, 0x30303030
        shr     r9d, 4
        and     r9d, 0x0F0F0F0F
        or      r10d, r9d
        and     r8d, 0x3F3F3F3F
        shl     r10, 32
        or      r8, r10
  %if AVX
        vmovq   xmm6, rax
        vmovq   xmm5, r8
        vpmovzxbw xmm6, xmm6
        vpmovzxbw xmm5, xmm5
        vinserti128 ymm6, ymm6, xmm6, 1
        vpmaddwd xmm5, xmm5, [rcx+XB_SUMS32]
        vcvtdq2ps xmm5, xmm5
  %else
        movq    xmm6, rax
        movq    xmm5, r8
        pxor    xmm4, xmm4
        punpcklbw xmm6, xmm4
        punpcklbw xmm5, xmm4
        pmaddwd xmm5, [rcx+XB_SUMS32]
        cvtdq2ps xmm5, xmm5
  %endif
%endmacro

; The end of such a block of %1 bytes: v12 += v4 * d, xmm13 -= xmm5 * dmin
%macro K_BLOCK32 1
        OP2     cvtdq2ps, v4, v4
  %if AVX
        vmovd   xmm0, [rdi]                     ; d and dmin, times the scale of the activations
        vcvtph2ps xmm0, xmm0
        vbroadcastss xmm1, [rcx+XB_D]
        vmulps  xmm0, xmm0, xmm1
        vbroadcastss ymm1, xmm0
        vmovshdup xmm0, xmm0
        vbroadcastss xmm0, xmm0
        vfmadd231ps ymm12, ymm4, ymm1
        vfnmadd231ps xmm13, xmm5, xmm0
  %else
        HALF    0, [rdi]
        HALF    1, [rdi+2]
        movss   xmm2, [rcx+XB_D]
        mulss   xmm0, xmm2
        mulss   xmm1, xmm2
        shufps  xmm0, xmm0, 0
        shufps  xmm1, xmm1, 0
        mulps   xmm4, xmm0
        mulps   xmm5, xmm1
        addps   xmm12, xmm4
        subps   xmm13, xmm5
  %endif
        add     rdi, %1
        add     rcx, XB_SIZE
        dec     edx
        jnz     .block
        ADDPS   v12, v12, v13
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET
%endmacro

; v0 and v1: 32 weights each, the part %2 of the numbers %1 and %1+1.  v4 += scale * w * x
%macro K_PAIR32 2
        PMADDUBSW v0, v0, [rcx + (%1)*32 + (%2)*VSZ]
        PMADDUBSW v1, v1, [rcx + (%1)*32 + 32 + (%2)*VSZ]
  %if %2 == 0
        PSHUFB  v2, v6, [rsi + (%1)*32]
        PSHUFB  v3, v6, [rsi + (%1)*32 + 32]
  %endif
        PMADDWD v0, v0, v2
        PMADDWD v1, v1, v3
        PADDD   v4, v4, v0
        PADDD   v4, v4, v1
%endmacro

; Sixteen scales in the bytes of xmm%1, one for 16 weights: as words in v6 and v7, eight in every
; 128 bits.  v9 = the sum of the scales times the activations (%2 = 0: not wanted)
%macro SCALES16 2
  %if AVX
        vpmovsxbw ymm7, xmm%1
  %else
        movdqa  xmm7, xmm%1
        punpcklbw xmm6, xmm%1
        punpckhbw xmm7, xmm7
        psraw   xmm6, 8
        psraw   xmm7, 8
  %endif
        SCALE_WORDS %2
%endmacro
%macro SCALE_WORDS 1                            ; the same with words in ymm7 (SSSE3: xmm6 and xmm7)
  %if AVX
    %if %1
        vpmaddwd ymm9, ymm7, [rcx+XB_SUMS]
    %endif
        vpermq  ymm6, ymm7, 0x44
        vpermq  ymm7, ymm7, 0xEE
  %else
    %if %1
        movdqa  xmm9, [rcx+XB_SUMS]
        movdqa  xmm2, [rcx+XB_SUMS+16]
        pmaddwd xmm9, xmm6
        pmaddwd xmm2, xmm7
        paddd   xmm9, xmm2
    %endif
  %endif
%endmacro

; v4 += scale * v%3, which are the products of the weights %1*32 + %2*VSZ and so on.  v%4 is changed
%macro K_TIMES16 4
  %if AVX
    %assign HALF_NUMBER 2*(%1)
  %else
    %assign HALF_NUMBER 2*(%1) + (%2)
  %endif
  %assign FROM 6 + HALF_NUMBER/8
        PSHUFB  v%4, v %+ FROM, [KN(sc_shuf) + (HALF_NUMBER & 7)*16]
        PMADDWD v%3, v%3, v%4
        PADDD   v4, v4, v%3
%endmacro
%macro K_ROW16 3                                ; the weights in v%3 are number %1*32 + %2*VSZ
        PMADDUBSW v%3, v%3, [rcx + (%1)*32 + (%2)*VSZ]
        K_TIMES16 %1, %2, %3, 1
%endmacro

; The end of a block of %1 bytes with d at %2: v12 += d * (v4 - v9 * 2^%3)
%macro K_BLOCK16 3
  %if %3
        SHIFT   pslld, v9, v9, %3
        OP3     psubd, 0, v4, v4, v9
  %endif
        HALF    0, [rdi + %2]
        MULSS   xmm0, xmm0, [rcx+XB_D]
        BC4R    0, 0
        OP2     cvtdq2ps, v4, v4
        FMA3    v12, v4, v0, v1
        add     rdi, %1
        add     rcx, XB_SIZE
        dec     edx
        jnz     .block
%endmacro
%endif ; DOT_K

KN(dot_q4k):                                    ; value = d * scale * w - dmin * offset
        LDA     v7, [c_0f]
        ZERO    v12, v13
        lea     rsi, [c_scale32]
.block:
        SCALES32
        ZERO    v4
  %assign i 0
  %rep 4                                        ; 64 weights: 32 low nibbles, then 32 high ones
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 16 + i*32 + j*VSZ]
        SHIFT   psrlw, v1, v0, 4
        PAND    v0, v0, v7
        PAND    v1, v1, v7
        K_PAIR32 2*i, j
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        K_BLOCK32 144

KN(dot_q5k):                                    ; the same with a fifth bit
        LDA     v7, [c_0f]
        LDA     v8, [c_10]
        ZERO    v12, v13
        lea     rsi, [c_scale32]
.block:
        SCALES32
        ZERO    v4
        LDU     v10, [rdi+16]
  %if AVX == 0
        movdqu  xmm11, [rdi+32]
  %endif
  %assign i 0
  %rep 4
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 48 + i*32 + j*VSZ]
        SHIFT   psrlw, v1, v0, 4
        PAND    v0, v0, v7
        PAND    v1, v1, v7
      %assign n 10 + j
      %if i < 2                                 ; bit 2i of these bytes to bit 4, and bit 2i+1
        SHIFT   psllw, v9, v %+ n, 4 - 2*i
        PAND    v9, v9, v8
        POR     v0, v0, v9
        SHIFT   psllw, v9, v %+ n, 3 - 2*i
      %elif i == 2
        PAND    v9, v8, v %+ n
        POR     v0, v0, v9
        SHIFT   psrlw, v9, v %+ n, 1
      %else
        SHIFT   psrlw, v9, v %+ n, 2
        PAND    v9, v9, v8
        POR     v0, v0, v9
        SHIFT   psrlw, v9, v %+ n, 3
      %endif
        PAND    v9, v9, v8
        POR     v1, v1, v9
        K_PAIR32 2*i, j
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        K_BLOCK32 176

KN(dot_q6k):                                    ; value = d * scale * (w - 32)
        LDA     v10, [c_0f]
        LDA     v11, [c_30]
        ZERO    v12
.block:
        LDU     xmm0, [rdi+192]
        SCALES16 0, 1
        ZERO    v4
  %assign i 0
  %rep 2                                        ; 128 weights: 64 bytes of low nibbles, 32 of upper bits
    %assign j 0
    %rep 32/VSZ
        LDU     v5, [rdi + 128 + i*32 + j*VSZ]
        LDU     v2, [rdi + i*64 + j*VSZ]
        LDU     v3, [rdi + i*64 + 32 + j*VSZ]
        SHIFT   psllw, v1, v5, 4
        PAND    v0, v2, v10
        PAND    v1, v1, v11
        POR     v0, v0, v1
        K_ROW16 4*i, j, 0
        SHIFT   psllw, v1, v5, 2
        PAND    v0, v3, v10
        PAND    v1, v1, v11
        POR     v0, v0, v1
        K_ROW16 4*i + 1, j, 0
        SHIFT   psrlw, v2, v2, 4
        PAND    v1, v5, v11
        PAND    v2, v2, v10
        POR     v2, v2, v1
        K_ROW16 4*i + 2, j, 2
        SHIFT   psrlw, v3, v3, 4
        SHIFT   psrlw, v1, v5, 2
        PAND    v3, v3, v10
        PAND    v1, v1, v11
        POR     v3, v3, v1
        K_ROW16 4*i + 3, j, 3
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        K_BLOCK16 210, 208, 5
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET

KN(dot_q3k):                                    ; value = d * scale * (w - 4)
        LDA     v10, [c_03]
        LDA     v11, [c_04]
        ZERO    v12
.block:
        Q3_SCALES
        SCALES16 0, 1
        ZERO    v4
  %assign i 0
  %rep 2                                        ; 128 weights: 32 bytes of bit pairs, and a bit in each
    %assign j 0                                 ;   of the first 32 bytes
    %rep 32/VSZ
        LDU     v5, [rdi + 32 + i*32 + j*VSZ]
        LDU     v3, [rdi + j*VSZ]
      %assign n 0
      %rep 4
        %if n
        SHIFT   psrlw, v0, v5, 2*n
        PAND    v0, v0, v10
        %else
        PAND    v0, v5, v10
        %endif
        %assign b 4*i + n                       ; bit b goes to bit 2
        %if b < 2
        SHIFT   psllw, v1, v3, 2 - b
        PAND    v1, v1, v11
        %elif b == 2
        PAND    v1, v3, v11
        %else
        SHIFT   psrlw, v1, v3, b - 2
        PAND    v1, v1, v11
        %endif
        POR     v0, v0, v1
        K_ROW16 b, j, 0
        %assign n n+1
      %endrep
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        K_BLOCK16 110, 108, 2
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET

KN(dot_q2k):                                    ; value = d * scale * w - dmin * offset
        LDA     v10, [c_03]
        LDA     xmm11, [c_0f]
        ZERO    v12, v13
.block:
        LDU     xmm3, [rdi]
        SHIFT   psrlw, xmm0, xmm3, 4
        PAND    xmm3, xmm3, xmm11
        PAND    xmm0, xmm0, xmm11
        SCALES16 0, 1                           ; only for the offsets
        OP2     cvtdq2ps, v9, v9
        HALF    0, [rdi+82]
        MULSS   xmm0, xmm0, [rcx+XB_D]
        BC4R    0, 0
        FNMA3   v13, v9, v0, v1
        SCALES16 3, 0
        ZERO    v4
  %assign i 0
  %rep 2
    %assign j 0
    %rep 32/VSZ
        LDU     v5, [rdi + 16 + i*32 + j*VSZ]
      %assign n 0
      %rep 4
        %if n
        SHIFT   psrlw, v0, v5, 2*n
        PAND    v0, v0, v10
        %else
        PAND    v0, v5, v10
        %endif
        K_ROW16 4*i + n, j, 0
        %assign n n+1
      %endrep
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        K_BLOCK16 84, 80, 0
        ADDPS   v12, v12, v13
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET
