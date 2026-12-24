; ======================================================================
; formats.inc - unpacks the types of weights that are met less often: IQ1
;               to IQ4, TQ1, PTQ1 and TQ2, MXFP4 and NVFP4, Q1_0 and Q2_0,
;               F8_E4M3.  Included twice, like kernels.inc.
;
; As there:  rdi = packed weights, rsi = result, rdx = scales,
;            ecx = blocks of the file, which are of 32, 64, 128 or 256 weights
; and what comes out has one of the same forms:
;   B   32 signed bytes, and a scale for them
;   K   256 bytes from 0 on, and DS_* with a scale for every 16
;   F   floats
; ======================================================================

%ifndef FORMAT_MACROS
%define FORMAT_MACROS

%macro I2F 2                                    ; the integer in a 32-bit register as a float in xmm%1
  %if AVX
        vcvtsi2ss xmm%1, xmm%1, %2
  %else
        cvtsi2ss xmm%1, %2
  %endif
%endmacro

%macro ODD_SCALE 0                              ; the scale xmm0 * (2 * ebx + 1).  Changes eax, xmm1
        lea     eax, [rbx*2+1]
        I2F     1, eax
        MULSS   xmm1, xmm1, xmm0
        STSS    [rdx], xmm1
        mov     dword [rdx+4], 0
%endmacro

%macro SAME_SCALE 1                             ; the scale in xmm5, the rest of it 0, for %1 times 32 weights
        OP3     movlhps, 0, xmm5, xmm5, xmm5
  %assign i 0
  %rep %1/2
        STA     [rdx + i*16], xmm5
    %assign i i+1
  %endrep
%endmacro

; The lowest 28 bits of ebx are four times seven signs: four bytes at %1, the
; eighth sign makes the number of negative ones even.  ebx = the four bits above.
%macro SIGNS7 1
  %assign n 0
  %rep 4
        mov     eax, ebx
        and     eax, 127
        movzx   eax, byte [r9+rax]
        mov     [%1+n], al
        shr     ebx, 7
    %assign n n+1
  %endrep
%endmacro

; Gives the 256 weights before rsi their signs, 32 bytes at %1, and adds %2, if it
; is not 0.  Changes rax, r10, v0-v2, v5, v6
%macro GRID_SIGNS 2
        LDA     v5, [c_bits]
  %ifnidn %2, 0
        LDA     v6, [%2]
  %endif
        lea     r10, [%1]
        mov     rax, -256
%%next:
  %if AVX
        vpbroadcastd ymm1, [r10]
        vpshufb ymm1, ymm1, [c_bits_lo]         ; and c_bits_hi, the byte with the sign of each weight
        vpand   ymm1, ymm1, ymm5
        vpcmpeqb ymm1, ymm1, ymm5               ; -1 where it is negative
        vpxor   ymm0, ymm1, [rsi+rax]
        vpsubb  ymm0, ymm0, ymm1
    %ifnidn %2, 0
        vpaddb  ymm0, ymm0, ymm6
    %endif
        vmovdqa [rsi+rax], ymm0
  %else
        movd    xmm1, [r10]
        movdqa  xmm2, xmm1
        pshufb  xmm1, [c_bits_lo]
        pshufb  xmm2, [c_bits_hi]
        pand    xmm1, xmm5
        pand    xmm2, xmm5
        pcmpeqb xmm1, xmm5
        pcmpeqb xmm2, xmm5
        movdqa  xmm0, [rsi+rax]
        pxor    xmm0, xmm1
        psubb   xmm0, xmm1
    %ifnidn %2, 0
        paddb   xmm0, xmm6
    %endif
        movdqa  [rsi+rax], xmm0
        movdqa  xmm0, [rsi+rax+16]
        pxor    xmm0, xmm2
        psubb   xmm0, xmm2
    %ifnidn %2, 0
        paddb   xmm0, xmm6
    %endif
        movdqa  [rsi+rax+16], xmm0
  %endif
        add     r10, 4
        add     rax, 32
        jnz     %%next
%endmacro

; The scale at %1 for the whole block, of which every weight takes an eighth, and
; times %2 what the weights have too much
%macro GRID_D 2
        HALF    0, [%1]
        MULSS   xmm0, xmm0, [c_8th]
        STSS    [rdx+DS_D], xmm0
        MULSS   xmm0, xmm0, [%2]
        STSS    [rdx+DS_DM], xmm0
%endmacro

; Sixteen scales of four bits at %1, which stand for 1, 3, 5 ...
%macro GRID_SCALES 1
        OP2     movq, xmm1, [%1]
        SHIFT   psrlw, xmm2, xmm1, 4
        PAND    xmm1, xmm1, [c_0f]
        PAND    xmm2, xmm2, [c_0f]
        OP3     punpcklbw, 0, xmm1, xmm1, xmm2
        PADDB   xmm1, xmm1, xmm1
        POR     xmm1, xmm1, [c_01]
        LDA     xmm3, xmm1
        STORE_WIDE 1, rdx+DS_SC, 2
        STORE_WIDE 3, rdx+DS_OFF, 2
%endmacro

; The 32 nibbles in v0 (and xmm1) as the weights they stand for in the table v7
%macro FROM_TABLE 0
  %if AVX
        vpshufb ymm0, ymm7, ymm0
        vmovdqa [rsi], ymm0
  %else
        movdqa  xmm2, xmm7
        movdqa  xmm3, xmm7
        pshufb  xmm2, xmm0
        pshufb  xmm3, xmm1
        movdqa  [rsi], xmm2
        movdqa  [rsi+16], xmm3
  %endif
%endmacro

; The highest digit of base 3 of the bytes in %2, which are 256ths: less 1 in %1.
; v7 = all ones.  %3 is changed
%macro TRITS 3
        PMAXUB  %1, %2, [c_86]
        PCMPEQB %1, %1, %2                      ; -1 from 1/3 on,
        PMAXUB  %3, %2, [c_171]
        PCMPEQB %3, %3, %2                      ;   and once more from 2/3 on
        PADDB   %1, %1, %3
        PXOR    %1, %1, v7                      ; -1 - that
%endmacro
%macro TIMES3 2                                 ; %1 *= 3, %2 is changed
        PADDB   %2, %1, %1
        PADDB   %1, %1, %2
%endmacro
%endif ; FORMAT_MACROS

; ---- weights that are entries of a table of 16 ------------------------

KN(unpack_iq4_nl):                              ; d, 16 low and 16 high nibbles
        LDA     v6, [c_0f]
        LDA     v7, [c_iq4]
.block:
        B_HEAD  0
        NIBBLES rdi+2
        FROM_TABLE
        add     rdi, 18
        add     rsi, 32
        add     rdx, 8
        dec     ecx
        jnz     .block
        VRET

KN(unpack_mxfp4):                               ; the exponent of a float, nibbles
        LDA     v6, [c_0f]
        LDA     v7, [c_fp4]
.block:
        movzx   eax, byte [rdi]
        sub     eax, 1                          ; half of that, since the table has twice the weights
        adc     eax, 0                          ; 0 and 1 are too small for a float
        shl     eax, 23
        mov     [rdx], eax
        mov     dword [rdx+4], 0
        NIBBLES rdi+1
        FROM_TABLE
        add     rdi, 17
        add     rsi, 32
        add     rdx, 8
        dec     ecx
        jnz     .block
        VRET

; d, two bytes and four bytes with eight scales of 6 bits, their upper 2 bits first,
; and eight times 16 bytes of nibbles.  value = d * (scale - 32) * w
KN(unpack_iq4_xs):
        LDA     v6, [c_0f]
        LDA     v7, [c_iq4]
.block:
        HALF    5, [rdi]
        movzx   r8d, word [rdi+2]
        mov     r9d, [rdi+4]
        add     rdi, 8
        mov     r10d, 8
.unit:
        mov     eax, r9d
        mov     r11d, r8d
        and     eax, 15
        and     r11d, 3
        shr     r9d, 4
        shr     r8d, 2
        shl     r11d, 4
        lea     eax, [rax+r11-32]
        I2F     1, eax
        MULSS   xmm1, xmm1, xmm5
        STSS    [rdx], xmm1
        mov     dword [rdx+4], 0
        NIBBLES rdi
        FROM_TABLE
        add     rdi, 16
        add     rsi, 32
        add     rdx, 8
        dec     r10d
        jnz     .unit
        dec     ecx
        jnz     .block
        VRET

; For every 16 weights a scale, which is a small float: four bits of exponent and three
; of mantissa.  Four of them, then four times 8 low and 8 high nibbles.
KN(unpack_nvfp4):
        LDA     xmm6, [c_0f]
        LDA     xmm7, [c_fp4]
.block:
        xor     r8d, r8d
.sixteen:
        movzx   eax, byte [rdi+r8]
        and     eax, 127
        cmp     eax, 127
        je      .none
        cmp     eax, 8
        jb      .small
        shl     eax, 20                         ; (1 + mantissa / 8) * 2^(exponent - 7), half of it
        add     eax, 119 << 23
        jmp     .scale
.none:
        xor     eax, eax
.scale:
        OP2     movd, xmm5, eax
        jmp     .weights
.small:
        I2F     5, eax
        MULSS   xmm5, xmm5, [c_2m10]
.weights:
        BC4R    5, 5
        OP2     movq, xmm0, [rdi+4+r8*8]
        SHIFT   psrlw, xmm1, xmm0, 4
        PAND    xmm0, xmm0, xmm6
        PAND    xmm1, xmm1, xmm6
        OP3     punpcklqdq, 0, xmm0, xmm0, xmm1
  %if AVX
        vpshufb xmm0, xmm7, xmm0
        vpmovsxbd ymm1, xmm0
        vpsrldq xmm0, xmm0, 8
        vpmovsxbd ymm2, xmm0
        vcvtdq2ps ymm1, ymm1
        vcvtdq2ps ymm2, ymm2
        vmulps  ymm1, ymm1, ymm5
        vmulps  ymm2, ymm2, ymm5
        vmovaps [rsi], ymm1
        vmovaps [rsi+32], ymm2
  %else
        movdqa  xmm1, xmm7
        pshufb  xmm1, xmm0
        movdqa  xmm0, xmm1
        punpcklbw xmm0, xmm0
        punpckhbw xmm1, xmm1
    %assign i 0
    %rep 2
        movdqa  xmm2, xmm %+ i
        movdqa  xmm3, xmm %+ i
        punpcklwd xmm2, xmm2
        punpckhwd xmm3, xmm3
        psrad   xmm2, 24
        psrad   xmm3, 24
        cvtdq2ps xmm2, xmm2
        cvtdq2ps xmm3, xmm3
        mulps   xmm2, xmm5
        mulps   xmm3, xmm5
        movaps  [rsi + i*32], xmm2
        movaps  [rsi + i*32 + 16], xmm3
      %assign i i+1
    %endrep
  %endif
        add     rsi, 64
        inc     r8d
        cmp     r8d, 4
        jb      .sixteen
        add     rdi, 36
        dec     ecx
        jnz     .block
        VRET

; ---- weights of one or two bits ----------------------------------------

KN(unpack_q1_0):                                ; d, and a bit for each of 128 weights: d or -d
        LDA     v4, [c_bits]
        PCMPEQB v7, v7, v7
.block:
        HALF    5, [rdi]
        SAME_SCALE 4
  %assign i 0
  %rep 4
    %if AVX
        vpbroadcastd ymm0, [rdi + 2 + i*4]
        vpshufb ymm0, ymm0, [c_bits_lo]         ; and c_bits_hi
        vpand   ymm0, ymm0, ymm4
        vpcmpeqb ymm0, ymm0, ymm4               ; -1 where the bit is set
        vpaddb  ymm0, ymm0, ymm0
        vpxor   ymm0, ymm0, ymm7                ; -1 - twice that
        vmovdqa [rsi + i*32], ymm0
    %else
        movd    xmm0, [rdi + 2 + i*4]
        movdqa  xmm1, xmm0
        pshufb  xmm0, [c_bits_lo]
        pshufb  xmm1, [c_bits_hi]
        pand    xmm0, xmm4
        pand    xmm1, xmm4
        pcmpeqb xmm0, xmm4
        pcmpeqb xmm1, xmm4
        paddb   xmm0, xmm0
        paddb   xmm1, xmm1
        pxor    xmm0, xmm7
        pxor    xmm1, xmm7
        movdqa  [rsi + i*32], xmm0
        movdqa  [rsi + i*32 + 16], xmm1
    %endif
    %assign i i+1
  %endrep
        add     rdi, 18
        add     rsi, 128
        add     rdx, 32
        dec     ecx
        jnz     .block
        VRET

%macro TWO_BITS 1                               ; d, and two bits for each of %1*64 weights: -d, 0, d, 2 d
        LDA     xmm7, [c_0f]
        LDA     xmm6, [c_03]
        LDA     xmm4, [c_01]
.block:
        HALF    5, [rdi]
        SAME_SCALE %1*2
 %assign p 0
 %rep %1
        LDU     xmm0, [rdi + 2 + p*16]
        SHIFT   psrlw, xmm1, xmm0, 4
        PAND    xmm0, xmm0, xmm7
        PAND    xmm1, xmm1, xmm7
        LDA     xmm2, xmm0
        OP3     punpcklbw, 0, xmm0, xmm0, xmm1  ; a nibble has two of them
        OP3     punpckhbw, 0, xmm2, xmm2, xmm1
  %assign i 0
  %rep 2
        SHIFT   psrlw, xmm1, xmm0, 2
        PAND    xmm0, xmm0, xmm6
        PAND    xmm1, xmm1, xmm6
        LDA     xmm3, xmm0
        OP3     punpcklbw, 0, xmm0, xmm0, xmm1
        OP3     punpckhbw, 0, xmm3, xmm3, xmm1
        PSUBB   xmm0, xmm0, xmm4
        PSUBB   xmm3, xmm3, xmm4
        STA     [rsi + p*64 + i*32], xmm0
        STA     [rsi + p*64 + i*32 + 16], xmm3
        LDA     xmm0, xmm2
    %assign i i+1
  %endrep
  %assign p p+1
 %endrep
        add     rdi, 2 + %1*16
        add     rsi, %1*64
        add     rdx, %1*16
        dec     ecx
        jnz     .block
        VRET
%endmacro

KN(unpack_q2_0):
        TWO_BITS 1
KN(unpack_pq2_0):
        TWO_BITS 2
%unmacro TWO_BITS 1

KN(unpack_tq2_0):                               ; two bits for -1, 0, 1, arranged as in Q2_K, d
        LDA     v7, [c_03]
        LDA     v6, [c_01]
.block:
        HALF    5, [rdi+64]
        SAME_SCALE 8
  %assign i 0
  %rep 2
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + i*32 + j*VSZ]
      %assign n 0
      %rep 4
        SHIFT   psrlw, v1, v0, 2*n
        PAND    v1, v1, v7
        PSUBB   v1, v1, v6
        STA     [rsi + i*128 + n*32 + j*VSZ], v1
        %assign n n+1
      %endrep
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 66
        add     rsi, 256
        add     rdx, 64
        dec     ecx
        jnz     .block
        VRET

; Five weights -1, 0 or 1 in a byte: the digits of a number of base 3, as a fraction of 1.
; 32 bytes have the first digits of 32 weights, their second ones ..., 16 bytes the next 80
; weights, and four bytes with four digits the last 16.  d
KN(unpack_tq1_0):
        PCMPEQB v7, v7, v7
.block:
        HALF    5, [rdi+52]
        SAME_SCALE 8
  %assign j 0
  %rep 32/VSZ
        LDU     v0, [rdi + j*VSZ]
    %assign n 0
    %rep 5
      %if n
        TIMES3  v0, v1
      %endif
        TRITS   v1, v0, v2
        STA     [rsi + n*32 + j*VSZ], v1
      %assign n n+1
    %endrep
    %assign j j+1
  %endrep
  %if AVX
        %define v7 xmm7
  %endif
        LDU     xmm0, [rdi+32]
  %assign n 0
  %rep 5
    %if n
        TIMES3  xmm0, xmm1
    %endif
        TRITS   xmm1, xmm0, xmm2
        STA     [rsi + 160 + n*16], xmm1
    %assign n n+1
  %endrep
        OP2     movd, xmm0, [rdi+48]
  %assign n 0
  %rep 4
    %if n
        TIMES3  xmm0, xmm1
    %endif
        TRITS   xmm1, xmm0, xmm2
        OP2     movd, [rsi + 240 + n*4], xmm1
    %assign n n+1
  %endrep
  %if AVX
        %define v7 ymm7
  %endif
        add     rdi, 54
        add     rsi, 256
        add     rdx, 64
        dec     ecx
        jnz     .block
        VRET

; The same for 128 weights: 16 bytes with five digits, 8 bytes with five, two bytes with
; four.  d
KN(unpack_ptq1_0):
  %if AVX
        %define v7 xmm7
  %endif
        PCMPEQB xmm7, xmm7, xmm7
.block:
        HALF    5, [rdi+26]
        SAME_SCALE 4
        LDU     xmm0, [rdi]
  %assign n 0
  %rep 5
    %if n
        TIMES3  xmm0, xmm1
    %endif
        TRITS   xmm1, xmm0, xmm2
        STA     [rsi + n*16], xmm1
    %assign n n+1
  %endrep
        OP2     movq, xmm0, [rdi+16]
  %assign n 0
  %rep 5
    %if n
        TIMES3  xmm0, xmm1
    %endif
        TRITS   xmm1, xmm0, xmm2
        OP2     movq, [rsi + 80 + n*8], xmm1
    %assign n n+1
  %endrep
        movzx   eax, word [rdi+24]
        OP2     movd, xmm0, eax
  %assign n 0
  %rep 4
    %if n
        TIMES3  xmm0, xmm1
    %endif
        TRITS   xmm1, xmm0, xmm2
        OP2     movd, eax, xmm1
        mov     [rsi + 120 + n*2], ax
    %assign n n+1
  %endrep
        add     rdi, 28
        add     rsi, 128
        add     rdx, 32
        dec     ecx
        jnz     .block
  %if AVX
        %define v7 ymm7
  %endif
        VRET

; ---- floats of eight bits --------------------------------------------------

; A sign, four bits of exponent, three of mantissa: (1 + m / 8) * 2^(e - 7), and m / 512 where e = 0.
; ecx = times 16
KN(unpack_f8_e4m3):
        LDA     v5, [c_e_abs]
        LDA     v6, [c_d7]
  %if AVX == 0
        pxor    xmm7, xmm7
  %endif
.unit:
  %assign i 0
  %rep 64/VSZ
    %if AVX
        vpmovzxbd ymm0, [rdi + i*8]
    %else
        movd    xmm0, [rdi + i*4]
        punpcklbw xmm0, xmm7
        punpcklwd xmm0, xmm7
    %endif
        PAND    v1, v0, v5                      ; without the sign
        PXOR    v0, v0, v1
        SHIFT   pslld, v0, v0, 24               ; which goes to its new place
        OP3     pcmpgtd, 0, v2, v1, v6          ; all ones where the exponent is not 0
        OP2     cvtdq2ps, v3, v1
        MULPS   v3, v3, [c_e_tiny]
        SHIFT   pslld, v1, v1, 20
        PADDD   v1, v1, [c_e_bias]
        PAND    v1, v1, v2
        PANDN   v2, v2, v3
        POR     v1, v1, v2
        POR     v1, v1, v0
        STA     [rsi + i*VSZ], v1
    %assign i i+1
  %endrep
        add     rdi, 16
        add     rsi, 64
        dec     ecx
        jnz     .unit
        VRET

; ---- weights that are entries of a grid (grids.asm) -----------------------

; d, and for every 32 weights: four times the number of an entry, four times seven signs,
; a scale of four bits.  value = d / 8 * (2 * scale + 1) * w
KN(unpack_iq2_xxs):
        SAVE    rbx, rbp
        sub     rsp, 32
        lea     r8, [grid_2xxs]
        lea     r9, [grid_signs]
.block:
        HALF    0, [rdi]
        MULSS   xmm0, xmm0, [c_8th]
        xor     ebp, ebp
.unit:
        mov     ebx, [rdi+6+rbp*8]
  %assign n 0
  %rep 4
        movzx   eax, byte [rdi+2+rbp*8+n]
        mov     rax, [r8+rax*8]
        mov     [rsi+n*8], rax
    %assign n n+1
  %endrep
        SIGNS7  rsp+rbp*4
        ODD_SCALE
        add     rsi, 32
        add     rdx, 8
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        GRID_SIGNS rsp, 0
        add     rdi, 66
        dec     ecx
        jnz     .block
        add     rsp, 32
        RESTORE rbx, rbp
        VRET

; d, for every 8 weights: nine bits, the number of an entry, and seven signs; for every 16
; weights a scale of four bits.
KN(unpack_iq2_xs):
        SAVE    rbp
        sub     rsp, 32
        lea     r8, [grid_2xs]
        lea     r9, [grid_signs]
.block:
        xor     ebp, ebp
.entry:
        movzx   eax, word [rdi+2+rbp*2]
        mov     r10d, eax
        and     eax, 511
        shr     r10d, 9
        mov     rax, [r8+rax*8]
        movzx   r10d, byte [r9+r10]
        mov     [rsi+rbp*8], rax
        mov     [rsp+rbp], r10b
        inc     ebp
        cmp     ebp, 32
        jb      .entry
        add     rsi, 256
        GRID_SIGNS rsp, c_43
        GRID_SCALES rdi+66
        GRID_D  rdi, c_43f
        add     rdi, 74
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        add     rsp, 32
        RESTORE rbp
        VRET

; d, for every 8 weights the number of an entry, 32 bytes of signs, for every number two
; bits more, for every 16 weights a scale.
KN(unpack_iq2_s):
        SAVE    rbp
        lea     r8, [grid_2s]
.block:
        xor     ebp, ebp
.unit:
        movzx   r10d, byte [rdi+66+rbp]
  %assign n 0
  %rep 4
        mov     eax, r10d
        movzx   r11d, byte [rdi+2+rbp*4+n]
        and     eax, 3
        shr     r10d, 2
        shl     eax, 8
        or      eax, r11d
        mov     rax, [r8+rax*8]
        mov     [rsi+n*8], rax
    %assign n n+1
  %endrep
        add     rsi, 32
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        GRID_SIGNS rdi+34, c_43
        GRID_SCALES rdi+74
        GRID_D  rdi, c_43f
        add     rdi, 82
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        RESTORE rbp
        VRET

; As IQ2_XXS, but the entries are for four weights, and come first.  value = d / 4 * ...
KN(unpack_iq3_xxs):
        SAVE    rbx, rbp
        sub     rsp, 32
        lea     r8, [grid_3xxs]
        lea     r9, [grid_signs]
.block:
        HALF    0, [rdi]
        MULSS   xmm0, xmm0, [c_4th]
        xor     ebp, ebp
.unit:
        mov     ebx, [rdi+66+rbp*4]
  %assign n 0
  %rep 8
        movzx   eax, byte [rdi+2+rbp*8+n]
        mov     eax, [r8+rax*4]
        mov     [rsi+n*4], eax
    %assign n n+1
  %endrep
        SIGNS7  rsp+rbp*4
        ODD_SCALE
        add     rsi, 32
        add     rdx, 8
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        GRID_SIGNS rsp, 0
        add     rdi, 98
        dec     ecx
        jnz     .block
        add     rsp, 32
        RESTORE rbx, rbp
        VRET

; d, for every 4 weights the number of an entry, for every number a ninth bit, 32 bytes of
; signs, for every 32 weights a scale of four bits.  value = d * (2 * scale + 1) * w
KN(unpack_iq3_s):
        SAVE    rbx, rbp
        lea     r8, [grid_3s]
.block:
        HALF    0, [rdi]
        mov     r9d, [rdi+106]                  ; the scales
        xor     ebp, ebp
.unit:
        movzx   r10d, byte [rdi+66+rbp]
  %assign n 0
  %rep 8
        shr     r10d, 1
        sbb     eax, eax
        and     eax, 256
        movzx   r11d, byte [rdi+2+rbp*8+n]
        or      eax, r11d
        mov     eax, [r8+rax*4]
        mov     [rsi+n*4], eax
    %assign n n+1
  %endrep
        mov     ebx, r9d
        and     ebx, 15
        shr     r9d, 4
        ODD_SCALE
        add     rsi, 32
        add     rdx, 8
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        GRID_SIGNS rdi+74, 0
        add     rdi, 110
        dec     ecx
        jnz     .block
        RESTORE rbx, rbp
        VRET

; d, for every 8 weights the number of an entry, for every 32 weights two bytes: three more
; bits for four numbers, a scale of three bits, and whether the weights are an eighth less
; or more than the entry says.
KN(unpack_iq1_s):
        SAVE    rbx, rbp
        lea     r8, [grid_1]
.block:
        xor     ebp, ebp
.unit:
        movzx   r10d, word [rdi+34+rbp*2]
        mov     ebx, r10d
        shr     ebx, 15
        shl     ebx, 11
  %assign n 0
  %rep 4
        mov     eax, r10d
        movzx   r11d, byte [rdi+2+rbp*4+n]
        and     eax, 7
        shr     r10d, 3
        shl     eax, 8
        or      eax, r11d
        or      eax, ebx
        mov     rax, [r8+rax*8]
        mov     [rsi+n*8], rax
    %assign n n+1
  %endrep
        and     r10d, 7
        lea     eax, [r10*2+1]
        imul    eax, eax, 0x10001               ; for both halves
        mov     [rdx+DS_SC+rbp*4], eax
        mov     [rdx+DS_OFF+rbp*4], eax
        add     rsi, 32
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        GRID_D  rdi, c_9f
        add     rdi, 50
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        RESTORE rbx, rbp
        VRET

; The same for every 8 weights: a nibble with three more bits and the eighth.  Sixteen scales
; of three bits are in four times two bytes, and in the four bits left there are the parts of d.
KN(unpack_iq1_m):
        SAVE    rbp
        lea     r8, [grid_1]
.block:
        xor     ebp, ebp
.unit:
        movzx   r10d, word [rdi+32+rbp*2]
  %assign n 0
  %rep 4
        mov     eax, r10d
        movzx   r11d, byte [rdi+rbp*4+n]
        and     eax, 15
        shr     r10d, 4
        shl     eax, 8
        or      eax, r11d
        mov     rax, [r8+rax*8]
        mov     [rsi+n*8], rax
    %assign n n+1
  %endrep
        add     rsi, 32
        inc     ebp
        cmp     ebp, 8
        jb      .unit
        xor     ebp, ebp
        xor     r9d, r9d
.scales:
        movzx   r10d, word [rdi+48+rbp*2]
  %assign n 0
  %rep 4
        mov     eax, r10d
        and     eax, 7
        shr     r10d, 3
        lea     eax, [rax*2+1]
        mov     [rdx+DS_SC+rbp*8+n*2], ax
        mov     [rdx+DS_OFF+rbp*8+n*2], ax
    %assign n n+1
  %endrep
        shl     r10d, 12
        shr     r9d, 4
        or      r9d, r10d
        inc     ebp
        cmp     ebp, 4
        jb      .scales
        mov     [rdx+DS_D], r9w
        GRID_D  rdx+DS_D, c_9f
        add     rdi, 56
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        RESTORE rbp
        VRET
