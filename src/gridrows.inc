; ======================================================================
; gridrows.inc - whole rows straight from the file, times one column, as in
;                rows.inc: the types whose weights are entries of tables,
;                IQ1 to IQ4 and MXFP4.  Included twice.
;
;   rdi = row, rcx = column (activations), edx = units, r11 = from the column
;   to its records (types with a float scale for 32 weights)  -> xmm0 = the sum
;
; Files with such weights save on everything: signs, scales and numbers of entries are spread
; over a block of 256.  What can be done for a whole block at once is done first and put on the
; stack; then come eight times 32 weights.
; ======================================================================

%ifndef DOT_GRID
%define DOT_GRID

section .rdata
        align   32, db 0
c_3fff:         times 8 dd 0x00003FFF           ; to spread four times seven bits over four bytes
c_3fff_hi:      times 8 dd 0x3FFF0000
c_7f:           times 8 dd 0x007F007F
c_7f_hi:        times 8 dd 0x7F007F00
c_odd:          times 2 db 0, 128, 128, 0, 128, 0, 0, 128, 128, 0, 0, 128, 0, 128, 128, 0       ; is the number of ones in four bits odd?
c_byte0:        times 8 db 0, -1                ; one byte as every word
c_byte1:        times 8 db 1, -1
c_byte01:       times 4 db 0, -1                ; one byte as four words, the next as four more
                times 4 db 1, -1
c_byte23:       times 4 db 2, -1
                times 4 db 3, -1
c_word01:       times 4 db 0, 1                 ; the same with words
                times 4 db 2, 3
c_word23:       times 4 db 4, 5
                times 4 db 6, 7
c_bit8:         times 2 dw 256, 128, 64, 32, 16, 8, 4, 2        ; brings bit 0, 1, 2 ... to bit 8,
c_two8:         times 4 dw 256, 64, 16, 4       ;   bits 0-1, 2-3, 4-5, 6-7 to bits 8-9,
c_two6:         times 4 dw 64, 16, 4, 1         ;   or 6-7,
c_three8:       times 4 dw 256, 32, 4, 0        ;   bits 0-2, 3-5, 6-8 to bits 8-10,
c_three9:       times 4 dw 512, 64, 8, 1        ;   with 9-11 to bits 9-11
c_w100:         times 16 dw 0x0100
c_w300:         times 16 dw 0x0300
c_w700:         times 4 dw 0x0700, 0x0700, 0x0700, 0
c_w700_4:       times 4 dw 0, 0, 0, 0x0700
c_w800:         times 16 dw 0x0800
c_w1ff:         times 16 dw 0x01FF
c_w0e:          times 16 dw 0x000E
c_w32:          times 8 dw 32
c_d1:           times 8 dd 1
section CODE

; What lies on the stack, and the registers: r8 = records of the activations, rsi = the table,
; v5 = c_bits, v11 = c_w1, v12 = the sum so far
%define G_SIGNS         rsp                     ; a bit for each of 256 weights
%define G_FACTORS       rsp+32                  ; what 32 weights are times, eight floats
%define G_INDEX         rsp+64                  ; 32 or 64 numbers of entries, words
%macro GRID_BEGIN 1                             ; the table
        SAVE    rbp
        mov     rbp, rsp
        sub     rsp, 192
        and     rsp, -64
        lea     r8, [rcx+r11]
        lea     rsi, [%1]
        LDA     v5, [c_bits]
        LDA     v11, [c_w1]
        ZERO    v12
%endmacro
%macro GRID_END 0
        HSUM    12, 13
        LDA     xmm0, xmm12
        mov     rsp, rbp
        RESTORE rbp
        VRET
%endmacro
%macro GRID_NEXT 1                              ; a float scale for every 32: the end of a block of %1 bytes
        add     rdi, %1
        add     rcx, 256
        add     r8, 64
        sub     edx, 8
        ja      .block
%endmacro

; Eight entries of four weights, their numbers in memory: address, bytes of a number.
; -> v0 (SSSE3: xmm0 and xmm1).  Changes rax, r9-r11, v1 (SSSE3: xmm2, xmm3, xmm8)
%macro FOURS 2
  %if %2 == 1
    %define NUMBER byte
  %else
    %define NUMBER word
  %endif
  %assign h 0
  %rep 2
        movzx   eax, NUMBER [%1 + (h*4)*(%2)]
        movzx   r9d, NUMBER [%1 + (h*4+1)*(%2)]
        movzx   r10d, NUMBER [%1 + (h*4+2)*(%2)]
        movzx   r11d, NUMBER [%1 + (h*4+3)*(%2)]
    %if AVX
        vmovd   xmm %+ h, [rsi+rax*4]
        vpinsrd xmm %+ h, xmm %+ h, [rsi+r9*4], 1
        vpinsrd xmm %+ h, xmm %+ h, [rsi+r10*4], 2
        vpinsrd xmm %+ h, xmm %+ h, [rsi+r11*4], 3
    %else
        movd    xmm %+ h, [rsi+rax*4]
        movd    xmm2, [rsi+r9*4]
        movd    xmm3, [rsi+r10*4]
        movd    xmm8, [rsi+r11*4]
        punpckldq xmm %+ h, xmm2
        punpckldq xmm3, xmm8
        punpcklqdq xmm %+ h, xmm3
    %endif
    %assign h h+1
  %endrep
  %if AVX
        vinserti128 ymm0, ymm0, xmm1, 1
  %endif
%endmacro

; Four entries of eight weights in the same way.  Changes rax, r9-r11, v1
%macro EIGHTS 2
  %if %2 == 1
    %define NUMBER byte
  %else
    %define NUMBER word
  %endif
        movzx   eax, NUMBER [%1]
        movzx   r9d, NUMBER [%1 + (%2)]
        movzx   r10d, NUMBER [%1 + 2*(%2)]
        movzx   r11d, NUMBER [%1 + 3*(%2)]
  %if AVX
        vmovq   xmm0, [rsi+rax*8]
        vmovhps xmm0, xmm0, [rsi+r9*8]
        vmovq   xmm1, [rsi+r10*8]
        vmovhps xmm1, xmm1, [rsi+r11*8]
        vinserti128 ymm0, ymm0, xmm1, 1
  %else
        movq    xmm0, [rsi+rax*8]
        movhps  xmm0, [rsi+r9*8]
        movq    xmm1, [rsi+r10*8]
        movhps  xmm1, [rsi+r11*8]
  %endif
%endmacro

; v0 (SSSE3: xmm0 and xmm1), the weights of unit %1 without their signs, times the activations,
; which get the signs at %2: sums of two in words.  Changes v2 (SSSE3: xmm2, xmm3, xmm8)
%macro SIGNED_TIMES 2
  %if AVX
        vpbroadcastd ymm2, [%2 + (%1)*4]
        vpshufb ymm2, ymm2, [c_bits_lo]         ; and c_bits_hi, the byte with the sign of each weight
        vpand   ymm2, ymm2, ymm5
        vpcmpeqb ymm2, ymm2, ymm5               ; -1 where it is negative
        vpxor   ymm3, ymm2, [rcx + (%1)*32]
        vpsubb  ymm2, ymm3, ymm2
        vpmaddubsw ymm0, ymm0, ymm2
  %else
        movd    xmm3, [%2 + (%1)*4]
        movdqa  xmm8, xmm3
        pshufb  xmm3, [c_bits_lo]
        pshufb  xmm8, [c_bits_hi]
        pand    xmm3, xmm5
        pand    xmm8, xmm5
        pcmpeqb xmm3, xmm5
        pcmpeqb xmm8, xmm5
        movdqa  xmm2, [rcx + (%1)*32]
        pxor    xmm2, xmm3
        psubb   xmm2, xmm3
        pmaddubsw xmm0, xmm2
        movdqa  xmm2, [rcx + (%1)*32 + 16]
        pxor    xmm2, xmm8
        psubb   xmm2, xmm8
        pmaddubsw xmm1, xmm2
  %endif
%endmacro

; Unit %1: v12 += its factor * the sum of these words (4 * 62 * 127 at most in SSSE3)
%macro GRID_UNIT 1
  %if AVX == 0
        paddw   xmm0, xmm1
  %endif
        PMADDWD v0, v0, v11
        OP2     cvtdq2ps, v0, v0
        FACTOR_TIMES %1
%endmacro
%macro FACTOR_TIMES 1                           ; v12 += the factor of unit %1 * v0
  %if AVX
        vbroadcastss ymm2, [G_FACTORS + (%1)*4]
        vfmadd231ps ymm12, ymm0, ymm2
  %else
        movss   xmm2, [G_FACTORS + (%1)*4]
        shufps  xmm2, xmm2, 0
        mulps   xmm0, xmm2
        addps   xmm12, xmm0
  %endif
%endmacro

; The scales of eight units as dwords in v1 (SSSE3: xmm1 and xmm2), times the scales of the
; activations and the float in xmm0 -> G_FACTORS.  Changes v0, v3
%macro FACTORS 0
  %if AVX
        vcvtdq2ps ymm1, ymm1
        vbroadcastss ymm0, xmm0
        vmovups ymm3, [r8]                      ; every second number of the records
        vshufps ymm3, ymm3, [r8+32], 0x88
        vpermpd ymm3, ymm3, 0xD8
        vmulps  ymm1, ymm1, ymm0
        vmulps  ymm1, ymm1, ymm3
        vmovaps [G_FACTORS], ymm1
  %else
        shufps  xmm0, xmm0, 0
    %assign h 0
    %rep 2
      %assign n h+1
        cvtdq2ps xmm %+ n, xmm %+ n
        movaps  xmm3, [r8 + h*32]
        shufps  xmm3, [r8 + h*32 + 16], 0x88
        mulps   xmm %+ n, xmm0
        mulps   xmm %+ n, xmm3
        movaps  [G_FACTORS + h*16], xmm %+ n
      %assign h h+1
    %endrep
  %endif
%endmacro

; Seven signs in every byte of %1 get the eighth, which makes their number even.  %2 and %3 are changed
%macro EIGHTH_SIGNS 3
        SHIFT   psrlw, %2, %1, 4
        PXOR    %2, %2, %1
        PAND    %2, %2, [c_0f]
        LDA     %3, [c_odd]
        PSHUFB  %3, %3, %2
        POR     %1, %1, %3
%endmacro

; The eight dwords in v0 (SSSE3: xmm0 and xmm1): four times seven signs each, and a scale of four bits
; above them -> G_SIGNS with the eighth signs, G_FACTORS.  d at [rdi], %1 = the address of its factor.
; Changes eax, r11, v0-v4
%macro SEVEN_SIGNS 1
  %assign h 0
  %rep 32/VSZ
        SHIFT   pslld, v2, v %+ h, 2
        PAND    v3, v %+ h, [c_3fff]
        PAND    v2, v2, [c_3fff_hi]
        POR     v2, v2, v3                      ; twice seven bits in every word
        SHIFT   psllw, v3, v2, 1
        PAND    v2, v2, [c_7f]
        PAND    v3, v3, [c_7f_hi]
        POR     v2, v2, v3                      ; seven in every byte
        EIGHTH_SIGNS v2, v3, v4
        STA     [G_SIGNS + h*VSZ], v2
        SHIFT   psrld, v3, v %+ h, 28
        PADDD   v3, v3, v3
        POR     v %+ h, v3, [c_d1]              ; 2 * scale + 1
    %assign h h+1
  %endrep
  %if AVX == 0
        movdqa  xmm2, xmm1
  %endif
        LDA     v1, v0
        HALF    0, [rdi]
        MULSS   xmm0, xmm0, [%1]
        FACTORS
%endmacro

; Words (or bytes with zeros between them) of 128 bits as dwords: xmm%1 -> v1 (SSSE3: xmm1 and xmm2).
; Changes xmm3
%macro WORDS_WIDE 1
  %if AVX
        vpmovsxwd ymm1, xmm%1
  %else
    %if %1 != 1
        movdqa  xmm1, xmm%1
    %endif
        movdqa  xmm2, xmm1
        punpcklwd xmm1, xmm1
        punpckhwd xmm2, xmm2
        psrad   xmm1, 16
        psrad   xmm2, 16
  %endif
%endmacro

; Eight nibbles at %1 as words in xmm1.  Changes xmm2, xmm3
%macro NIBBLE_WORDS 1
        OP2     movd, xmm1, [%1]
        SHIFT   psrlw, xmm2, xmm1, 4
        OP3     punpcklbw, 0, xmm1, xmm1, xmm2
        PAND    xmm1, xmm1, [c_0f]
        ZERO    xmm3
        OP3     punpcklbw, 0, xmm1, xmm1, xmm3
%endmacro

; The end of a block of %1 bytes with whole numbers as scales: v12 += v4 * d / 8, d is in xmm0
%macro GRID_BLOCK16 1
        MULSS   xmm0, xmm0, [c_8th]
        MULSS   xmm0, xmm0, [rcx+XB_D]
        BC4R    0, 0
        OP2     cvtdq2ps, v4, v4
        FMA3    v12, v4, v0, v1
        add     rdi, %1
        add     rcx, XB_SIZE
        dec     edx
        jnz     .block
%endmacro

; Sixteen nibbles at %1, which stand for 1, 3, 5 ..., in xmm0.  Changes xmm1
%macro ODD_NIBBLES 1
        OP2     movq, xmm0, [%1]
        SHIFT   psrlw, xmm1, xmm0, 4
        OP3     punpcklbw, 0, xmm0, xmm0, xmm1
        PAND    xmm0, xmm0, [c_0f]
        PADDB   xmm0, xmm0, xmm0
        POR     xmm0, xmm0, [c_01]
%endmacro

; The sums of two products of unit %1 in v0 (SSSE3: xmm0 and xmm1) times their scales, one for 16
; weights, v6 and v7: v4 += that
%macro GRID_TIMES16 1
  %if AVX
        K_TIMES16 %1, 0, 0, 1
  %else
        K_TIMES16 %1, 0, 0, 2
        K_TIMES16 %1, 1, 1, 2
  %endif
%endmacro

; The sixteen words in v1 (SSSE3: eight, twice) are the upper bits of the numbers of entries whose
; lower eight are at %1: number %2 of them -> G_INDEX.  Changes v0, SSSE3: xmm2
%macro INDEX_STORE 2
  %if AVX
        vpmovzxbw ymm0, [%1 + (%2)*16]
        vpor    ymm0, ymm0, ymm1
        vmovdqa [G_INDEX + (%2)*32], ymm0
  %else
        movq    xmm0, [%1 + (%2)*8]
        pxor    xmm2, xmm2
        punpcklbw xmm0, xmm2
        por     xmm0, xmm1
        movdqa  [G_INDEX + (%2)*16], xmm0
  %endif
%endmacro

; The 32 nibbles in v0 (SSSE3: xmm0 and xmm1) become what they stand for in the table v7
%macro BY_TABLE 0
  %if AVX
        vpshufb ymm0, ymm7, ymm0
  %else
        movdqa  xmm2, xmm7
        movdqa  xmm3, xmm7
        pshufb  xmm2, xmm0
        pshufb  xmm3, xmm1
        movdqa  xmm0, xmm2
        movdqa  xmm1, xmm3
  %endif
%endmacro
%endif ; DOT_GRID

; ---- a table of 16 weights ---------------------------------------------

KN(dot_iq4_nl):                                 ; d, 16 low and 16 high nibbles
        lea     r8, [rcx+r11]
        LDA     v6, [c_0f]
        LDA     v7, [c_iq4]
        LDA     v11, [c_w1]
        ZERO    v12
.block:
        NIBBLES rdi+2
        BY_TABLE
        ROW_TIMES 8, rcx
        HALF    1, [rdi]
        MULSS   xmm1, xmm1, [r8]
        BC4R    1, 1
        FMA3    v12, v0, v1, v2
        add     rdi, 18
        add     rcx, 32
        add     r8, 8
        dec     edx
        jnz     .block
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET

KN(dot_mxfp4):                                  ; the exponent of a float, nibbles
        lea     r8, [rcx+r11]
        LDA     v6, [c_0f]
        LDA     v7, [c_fp4]
        LDA     v11, [c_w1]
        ZERO    v12
.block:
        NIBBLES rdi+1
        BY_TABLE
        ROW_TIMES 8, rcx
        movzx   eax, byte [rdi]
        sub     eax, 1                          ; as in unpack_mxfp4
        adc     eax, 0
        shl     eax, 23
        OP2     movd, xmm1, eax
        MULSS   xmm1, xmm1, [r8]
        BC4R    1, 1
        FMA3    v12, v0, v1, v2
        add     rdi, 17
        add     rcx, 32
        add     r8, 8
        dec     edx
        jnz     .block
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET

; d, two bytes and four bytes with eight scales of 6 bits, their upper 2 bits first,
; and eight times 16 bytes of nibbles.  value = d * (scale - 32) * w
KN(dot_iq4_xs):
        GRID_BEGIN c_iq4
        LDA     v6, [c_0f]
        LDA     v7, [c_iq4]
.block:
        NIBBLE_WORDS rdi+4
        OP2     movd, xmm2, [rdi+2]
        PSHUFB  xmm2, xmm2, [c_byte01]
        OP3     pmullw, 1, xmm2, xmm2, [c_two6]
        SHIFT   psrlw, xmm2, xmm2, 2
        PAND    xmm2, xmm2, [c_30]
        POR     xmm1, xmm1, xmm2
        OP3     psubw, 0, xmm1, xmm1, [c_w32]
        WORDS_WIDE 1
        HALF    0, [rdi]
        FACTORS
  %assign u 0
  %rep 8
        NIBBLES rdi + 8 + u*16
        BY_TABLE
        ROW_TIMES 8, rcx + u*32
        FACTOR_TIMES u
    %assign u u+1
  %endrep
        GRID_NEXT 136
        GRID_END

; ---- entries with a float scale for 32 weights ---------------------------

KN(dot_iq2_xxs):                                ; see unpack_iq2_xxs for what is where
        GRID_BEGIN grid_2xxs
.block:
        LDU     v0, [rdi+2]                     ; every second dword
  %if AVX
        vshufps ymm0, ymm0, [rdi+34], 0xDD
        vpermpd ymm0, ymm0, 0xD8
  %else
        movups  xmm2, [rdi+18]
        shufps  xmm0, xmm2, 0xDD
        movups  xmm1, [rdi+34]
        movups  xmm2, [rdi+50]
        shufps  xmm1, xmm2, 0xDD
  %endif
        SEVEN_SIGNS c_8th
  %assign u 0
  %rep 8
        EIGHTS  rdi + 2 + u*8, 1
        SIGNED_TIMES u, G_SIGNS
        GRID_UNIT u
    %assign u u+1
  %endrep
        GRID_NEXT 66
        GRID_END

KN(dot_iq3_xxs):
        GRID_BEGIN grid_3xxs
.block:
        LDU     v0, [rdi+66]
  %if AVX == 0
        movups  xmm1, [rdi+82]
  %endif
        SEVEN_SIGNS c_4th
  %assign u 0
  %rep 8
        FOURS   rdi + 2 + u*8, 1
        SIGNED_TIMES u, G_SIGNS
        GRID_UNIT u
    %assign u u+1
  %endrep
        GRID_NEXT 98
        GRID_END

KN(dot_iq3_s):
        GRID_BEGIN grid_3s
.block:
        NIBBLE_WORDS rdi+106
        OP3     paddw, 1, xmm1, xmm1, xmm1
        POR     xmm1, xmm1, xmm11               ; 2 * scale + 1
        WORDS_WIDE 1
        HALF    0, [rdi]
        FACTORS
  %assign h 0                                   ; the numbers of the entries: a ninth bit for each
  %rep 128/VSZ
    %if AVX
        vpbroadcastw ymm1, [rdi + 66 + h*2]
        vpshufb ymm1, ymm1, [c_byte0]           ; and c_byte1
    %else
        movd    xmm1, [rdi + 66 + h]
        pshufb  xmm1, [c_byte0]
    %endif
        OP3     pmullw, 1, v1, v1, [c_bit8]
        PAND    v1, v1, [c_w100]
        INDEX_STORE rdi+2, h
    %assign h h+1
  %endrep
  %assign u 0
  %rep 8
        FOURS   G_INDEX + u*16, 2
        SIGNED_TIMES u, rdi+74
        GRID_UNIT u
    %assign u u+1
  %endrep
        GRID_NEXT 110
        GRID_END

; ---- entries with a scale for 16 weights ----------------------------------

KN(dot_iq2_s):
        GRID_BEGIN grid_2s
.block:
        ODD_NIBBLES rdi+74
        SCALES16 0, 0
  %assign h 0                                   ; two more bits for each number
  %rep 64/VSZ
    %if AVX
        vpbroadcastd ymm1, [rdi + 66 + h*4]
        vpshufb ymm1, ymm1, [c_byte01]          ; and c_byte23
    %else
        movd    xmm1, [rdi + 66 + h*2]
        pshufb  xmm1, [c_byte01]
    %endif
        OP3     pmullw, 1, v1, v1, [c_two8]
        PAND    v1, v1, [c_w300]
        INDEX_STORE rdi+2, h
    %assign h h+1
  %endrep
        ZERO    v4
  %assign u 0
  %rep 8
        EIGHTS  G_INDEX + u*8, 2
        SIGNED_TIMES u, rdi+34
        GRID_TIMES16 u
    %assign u u+1
  %endrep
        HALF    0, [rdi]
        GRID_BLOCK16 82
        GRID_END

KN(dot_iq2_xs):
        GRID_BEGIN grid_2xs
.block:
        ODD_NIBBLES rdi+66
        SCALES16 0, 0
  %assign h 0                                   ; words: nine bits for the number, seven for the signs
  %rep 32/VSZ
        LDU     v0, [rdi + 2 + h*2*VSZ]
        LDU     v1, [rdi + 2 + h*2*VSZ + VSZ]
        PAND    v2, v0, [c_w1ff]
        PAND    v3, v1, [c_w1ff]
        STA     [G_INDEX + h*2*VSZ], v2
        STA     [G_INDEX + h*2*VSZ + VSZ], v3
        SHIFT   psrlw, v0, v0, 9
        SHIFT   psrlw, v1, v1, 9
        OP3     packuswb, 0, v0, v0, v1
    %if AVX
        vpermq  ymm0, ymm0, 0xD8
    %endif
        EIGHTH_SIGNS v0, v2, v3
        STA     [G_SIGNS + h*VSZ], v0
    %assign h h+1
  %endrep
        ZERO    v4
  %assign u 0
  %rep 8
        EIGHTS  G_INDEX + u*8, 2
        SIGNED_TIMES u, G_SIGNS
        GRID_TIMES16 u
    %assign u u+1
  %endrep
        HALF    0, [rdi]
        GRID_BLOCK16 74
        GRID_END

; ---- about one and a half bits --------------------------------------------
; The table has eight times the weights and nine more, so that they are positive: nine times
; the sum of the activations has to be taken away again.

KN(dot_iq1_s):
        GRID_BEGIN grid_1
.block:
        LDU     xmm0, [rdi+34]                  ; a word for 32 weights: bits 12-14 are the scale
        SHIFT   psrlw, xmm0, xmm0, 11
        PAND    xmm0, xmm0, [c_w0e]
        POR     xmm0, xmm0, xmm11
        PMADDWD xmm10, xmm0, [rcx+XB_SUMS32]
  %if AVX
        vpermq  ymm6, ymm0, 0x44
  %else
        movdqa  xmm6, xmm0
  %endif
  %assign h 0
  %rep 64/VSZ
    %if AVX
        vpbroadcastq ymm3, [rdi + 34 + h*8]
        vpshufb ymm3, ymm3, [c_word01]          ; and c_word23
    %else
        movd    xmm3, [rdi + 34 + h*4]
        pshufb  xmm3, [c_word01]
    %endif
        OP3     pmullw, 1, v1, v3, [c_three8]   ; three bits for each of four numbers,
        SHIFT   psrlw, v2, v3, 1
        PAND    v1, v1, [c_w700]
        PAND    v2, v2, [c_w700_4]
        SHIFT   psrlw, v3, v3, 4                ;   and the last one for all four
        POR     v1, v1, v2
        PAND    v3, v3, [c_w800]
        POR     v1, v1, v3
        INDEX_STORE rdi+2, h
    %assign h h+1
  %endrep
        SHIFT   pslld, xmm3, xmm10, 3
        PADDD   xmm3, xmm3, xmm10
        ZERO    v4
        OP3     psubd, 0, v4, v4, v3            ; -9 * the sum; the upper half of ymm3 is 0
  %assign u 0
  %rep 8
        EIGHTS  G_INDEX + u*8, 2
        PMADDUBSW v0, v0, [rcx + u*32]
    %if AVX == 0
        pmaddubsw xmm1, [rcx + u*32 + 16]
        paddw   xmm0, xmm1
    %endif
        PSHUFB  v1, v6, [c_scale32 + u*32]
        PMADDWD v0, v0, v1
        PADDD   v4, v4, v0
    %assign u u+1
  %endrep
        HALF    0, [rdi]
        GRID_BLOCK16 50
        GRID_END

KN(dot_iq1_m):
        GRID_BEGIN grid_1
.block:
  %if AVX
        vpbroadcastq ymm7, [rdi+48]             ; four words: three bits for each of 16 scales, and d
        vpshufb ymm7, ymm7, [c_word01]
        vpmullw ymm7, ymm7, [c_three9]
        vpsrlw  ymm7, ymm7, 8
        vpand   ymm7, ymm7, [c_w0e]
        vpor    ymm7, ymm7, ymm11
  %else
        movq    xmm6, [rdi+48]
        movdqa  xmm7, xmm6
        pshufb  xmm6, [c_word01]
        pshufb  xmm7, [c_word23]
        pmullw  xmm6, [c_three9]
        pmullw  xmm7, [c_three9]
        psrlw   xmm6, 8
        psrlw   xmm7, 8
        pand    xmm6, [c_w0e]
        pand    xmm7, [c_w0e]
        por     xmm6, xmm11
        por     xmm7, xmm11
  %endif
        SCALE_WORDS 1
  %assign h 0                                   ; a nibble more for each number
  %rep 2
        OP2     movq, xmm1, [rdi + 32 + h*8]
        LDU     xmm0, [rdi + h*16]
        SHIFT   psrlw, xmm2, xmm1, 4
        OP3     punpcklbw, 0, xmm1, xmm1, xmm2
        PAND    xmm1, xmm1, [c_0f]
        OP3     punpckhbw, 0, xmm2, xmm0, xmm1
        OP3     punpcklbw, 0, xmm0, xmm0, xmm1
        STA     [G_INDEX + h*32], xmm0
        STA     [G_INDEX + h*32 + 16], xmm2
    %assign h h+1
  %endrep
        SHIFT   pslld, v3, v9, 3
        PADDD   v3, v3, v9
        ZERO    v4
        OP3     psubd, 0, v4, v4, v3
  %assign u 0
  %rep 8
        EIGHTS  G_INDEX + u*8, 2
        PMADDUBSW v0, v0, [rcx + u*32]
    %if AVX == 0
        pmaddubsw xmm1, [rcx + u*32 + 16]
    %endif
        GRID_TIMES16 u
    %assign u u+1
  %endrep
        mov     rax, [rdi+48]                   ; the four parts of d, together
        mov     r10, 0x000F000F000F000F
        shr     rax, 12
        and     rax, r10
        mov     r10, 0x0001001001001000
        imul    rax, r10
        shr     rax, 48
        HALF_EAX 0
        GRID_BLOCK16 56
        GRID_END

KN(dot_tq1_0):                                  ; digits of base 3, see unpack_tq1_0: 32 bytes with five,
        FEW_BEGIN                               ;   16 bytes with five, four bytes with four, d
        LDU     xmm8, [rdi]
        LDU     xmm9, [rdi+16]
        TRIT_UNIT 0, 8, 9
        NEXT_TRIT 10, 8
        NEXT_TRIT 11, 9
        TRIT_UNIT 1, 10, 11
        NEXT_TRIT 8, 10
        NEXT_TRIT 9, 11
        TRIT_UNIT 2, 8, 9
        NEXT_TRIT 10, 8
        NEXT_TRIT 11, 9
        TRIT_UNIT 3, 10, 11
        NEXT_TRIT 8, 10
        NEXT_TRIT 9, 11
        TRIT_UNIT 4, 8, 9
        LDU     xmm8, [rdi+32]
        NEXT_TRIT 9, 8
        TRIT_UNIT 5, 8, 9
        NEXT_TRIT 8, 9
        NEXT_TRIT 9, 8
        TRIT_UNIT 6, 8, 9
        NEXT_TRIT 8, 9
        OP2     movd, xmm9, [rdi+48]
        NEXT_TRIT 10, 9
        NEXT_TRIT 11, 10
        NEXT_TRIT 13, 11
        OP3     punpckldq, 0, xmm9, xmm9, xmm10
        OP3     punpckldq, 0, xmm11, xmm11, xmm13
        OP3     punpcklqdq, 0, xmm9, xmm9, xmm11
        TRIT_UNIT 7, 8, 9
        FEW_END 8, 54, 52
