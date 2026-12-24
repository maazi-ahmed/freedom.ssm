; ======================================================================
; panels.inc - the fast way to multiply weights with many columns, for
;              reading a prompt.  Included twice, like kernels.inc.
;
; A panel holds the unpacked weights of R rows (8 for AVX2, 4 for SSSE3)
; woven together: a vector has 4 neighbouring weights of every row.  One
; vector of weights times 4 activations, repeated for every row, gives a sum
; for every row.  That is better than row by row, because
;   - up to 8 such products can be added in 16 bits before they have to be
;     scaled and widened (as many as the size of the weights allows), and
;   - the work at the end of a block is done for R rows at once.
;
; K weights: a block of 256 weights of every row, in vectors:
;   64      weights
;   8 / 16  scales, for types with a scale per 32 / 16 weights; a pair of
;           equal 16-bit numbers for every row
;   4 / 8   offsets: a pair for every row, of two neighbouring groups
;   1, 1    d, dm
; B and O weights: a block of 32 of every row:
;   8       weights, from 0 on again
;   1, 1    d, and the offsets for that
; ======================================================================

%ifndef PANEL_MACROS
%define PANEL_MACROS

PANEL_MAX       equ 90 * 32             ; bytes per block at most

; Numbers of four bytes from R rows -> v0-v3, one from every row in each.
; %1, %2 = row 0 and row 4, %3, %4 = bytes between rows and three times that,
; %5 = offset.  Changes v4-v7.
%macro WEAVE4 5
  %if AVX
        vmovdqa xmm4, [%1 + %5]
        vmovdqa xmm5, [%1 + %3 + %5]
        vmovdqa xmm6, [%1 + %3*2 + %5]
        vmovdqa xmm7, [%1 + %4 + %5]
        vinserti128 ymm4, ymm4, [%2 + %5], 1
        vinserti128 ymm5, ymm5, [%2 + %3 + %5], 1
        vinserti128 ymm6, ymm6, [%2 + %3*2 + %5], 1
        vinserti128 ymm7, ymm7, [%2 + %4 + %5], 1
        vpunpckldq ymm2, ymm4, ymm5             ; numbers 0 and 1 of rows 0 and 1 (and 4 and 5)
        vpunpckhdq ymm4, ymm4, ymm5             ;         2 and 3
        vpunpckldq ymm3, ymm6, ymm7             ; the same of rows 2 and 3 (and 6 and 7)
        vpunpckhdq ymm6, ymm6, ymm7
        vpunpcklqdq ymm0, ymm2, ymm3
        vpunpckhqdq ymm1, ymm2, ymm3
        vpunpcklqdq ymm2, ymm4, ymm6
        vpunpckhqdq ymm3, ymm4, ymm6
  %else
        movdqa  xmm0, [%1 + %5]
        movdqa  xmm5, [%1 + %3 + %5]
        movdqa  xmm6, [%1 + %3*2 + %5]
        movdqa  xmm7, [%1 + %4 + %5]
        movdqa  xmm4, xmm0
        punpckldq xmm0, xmm5
        punpckhdq xmm4, xmm5
        movdqa  xmm5, xmm6
        punpckldq xmm6, xmm7
        punpckhdq xmm5, xmm7
        movdqa  xmm1, xmm0
        punpcklqdq xmm0, xmm6
        punpckhqdq xmm1, xmm6
        movdqa  xmm2, xmm4
        movdqa  xmm3, xmm4
        punpcklqdq xmm2, xmm5
        punpckhqdq xmm3, xmm5
  %endif
%endmacro

; The same for records of two numbers: v0 = the first ones, v1 = the second ones.
%macro WEAVE2 4
        OP2     movq, xmm4, [%1]
        OP2     movq, xmm5, [%1 + %3]
        OP2     movq, xmm6, [%1 + %3*2]
        OP2     movq, xmm7, [%1 + %4]
        OP3     punpckldq, 0, xmm4, xmm4, xmm5
        OP3     punpckldq, 0, xmm6, xmm6, xmm7
  %if AVX
        vmovq   xmm0, [%2]
        vmovq   xmm1, [%2 + %3]
        vmovq   xmm2, [%2 + %3*2]
        vmovq   xmm3, [%2 + %4]
        vpunpckldq xmm0, xmm0, xmm1
        vpunpckldq xmm2, xmm2, xmm3
        vinserti128 ymm4, ymm4, xmm0, 1
        vinserti128 ymm6, ymm6, xmm2, 1
  %endif
        OP3     punpcklqdq, 0, v0, v4, v6
        OP3     punpckhqdq, 0, v1, v4, v6
%endmacro

%macro STA4 1                                   ; v0-v3 to %1, which moves on
        STA     [%1], v0
        STA     [%1 + VSZ], v1
        STA     [%1 + 2*VSZ], v2
        STA     [%1 + 3*VSZ], v3
        add     %1, 4*VSZ
%endmacro

; Makes a panel out of rows that unpack_* wrote.  %1 = weights per scale
; rdi = weights of the first row, r8 = bytes to the next row,
; rsi = its records DS_*, r9 = bytes to the next, rdx = panel, ecx = blocks
%macro PANEL 1
        SAVE    rbx, r12
        lea     r10, [r8+r8*2]
        lea     r11, [rdi+r8*4]
        lea     rbx, [r9+r9*2]
        lea     r12, [rsi+r9*4]
.block:
  %assign i 0
  %rep 16
        WEAVE4  rdi, r11, r8, r10, i*16
        STA4    rdx
    %assign i i+1
  %endrep
  %assign i 0
  %rep 2                                        ; a scale stands there for every 16 weights
        WEAVE4  rsi, r12, r9, rbx, DS_SC + i*16
    %if %1 == 32
        STA4    rdx                             ; two equal ones, just what is wanted
    %else
        LDA     v6, [c_low2]
        LDA     v7, [c_high2]
      %assign k 0
      %rep 4
        PSHUFB  v4, v %+ k, v6
        PSHUFB  v5, v %+ k, v7
        STA     [rdx + 2*k*VSZ], v4
        STA     [rdx + 2*k*VSZ + VSZ], v5
        %assign k k+1
      %endrep
        add     rdx, 8*VSZ
    %endif
    %assign i i+1
  %endrep
  %assign i 0
  %rep 2
        WEAVE4  rsi, r12, r9, rbx, DS_OFF + i*16
    %if %1 == 32                                ; of two equal ones one is enough
        SHIFT   psrld, v0, v0, 16
        SHIFT   pslld, v1, v1, 16
        SHIFT   psrld, v2, v2, 16
        SHIFT   pslld, v3, v3, 16
        POR     v0, v0, v1
        POR     v2, v2, v3
        STA     [rdx], v0
        STA     [rdx + VSZ], v2
        add     rdx, 2*VSZ
    %else
        STA4    rdx
    %endif
    %assign i i+1
  %endrep
        WEAVE4  rsi, r12, r9, rbx, DS_D         ; v0 = all d, v1 = all dm
        STA     [rdx], v0
        STA     [rdx + VSZ], v1
        add     rdx, 2*VSZ
        add     rdi, 256
        add     r11, 256
        add     rsi, DS_SIZE
        add     r12, DS_SIZE
        dec     ecx
        jnz     .block
        RESTORE rbx, r12
        VRET
%endmacro

; The same for B and O weights.  %1 = what unpack_* took away from them.
%macro PANEL_B 1
        SAVE    rbx, r12
        lea     r10, [r8+r8*2]
        lea     r11, [rdi+r8*4]
        lea     rbx, [r9+r9*2]
        lea     r12, [rsi+r9*4]
.block:
  %assign i 0
  %rep 2
        WEAVE4  rdi, r11, r8, r10, i*16
    %if %1 == 8
        LDA     v4, [c_08]
    %elif %1 == 16
        LDA     v4, [c_10]
    %else
        LDA     v4, [c_40]
    %endif
        PADDB   v0, v0, v4
        PADDB   v1, v1, v4
        PADDB   v2, v2, v4
        PADDB   v3, v3, v4
        STA4    rdx
    %assign i i+1
  %endrep
        WEAVE2  rsi, r12, r9, rbx               ; d and the offsets
        MULPS   v2, v0, [c_%1f]
        SUBPS   v1, v1, v2
        STA     [rdx], v0
        STA     [rdx + VSZ], v1
        add     rdx, 2*VSZ
        add     rdi, 32
        add     r11, 32
        add     rsi, 8
        add     r12, 8
        dec     ecx
        jnz     .block
        RESTORE rbx, r12
        VRET
%endmacro

; Four activations at %1 for every row, times the vector of weights in v0:
; register of the 16-bit sum %2, %3 = 1 when this begins the sum.  Changes v1, v2.
%macro P_MAC 3
  %if AVX
        vpbroadcastd ymm1, [%1]
    %if %3
        vpmaddubsw %2, ymm0, ymm1
    %else
        vpmaddubsw ymm1, ymm0, ymm1
        vpaddw  %2, %2, ymm1
    %endif
  %else
        movd    xmm1, [%1]
        pshufd  xmm1, xmm1, 0
    %if %3
        movdqa  %2, xmm0
        pmaddubsw %2, xmm1
    %else
        movdqa  xmm2, xmm0
        pmaddubsw xmm2, xmm1
        paddw   %2, xmm2
    %endif
  %endif
%endmacro

%macro P_OFF 3                                  ; two sums of activations at %1 times the offsets in v0
  %if AVX
        vpbroadcastd ymm1, [%1]
  %else
        movd    xmm1, [%1]
        pshufd  xmm1, xmm1, 0
  %endif
  %if %3
        PMADDWD %2, v1, v0
  %else
        PMADDWD v1, v1, v0
        PADDD   %2, %2, v1
  %endif
%endmacro

; The end of a block: number of the 16-bit sum (offsets now), of the 32-bit sum, of the total, column
%macro P_END 4
        OP2     cvtdq2ps, v%1, v%1
        OP2     cvtdq2ps, v%2, v%2
        BC4     v1, [%4 + XB_D]
  %if AVX
        vmulps  ymm%2, ymm%2, [r11]
        vfnmadd231ps ymm%2, ymm%1, [r11 + VSZ]
        vfmadd231ps ymm%3, ymm%2, ymm1
  %else
        mulps   xmm%2, [r11]
        mulps   xmm%1, [r11 + VSZ]
        subps   xmm%2, xmm%1
        mulps   xmm%2, xmm1
        addps   xmm%3, xmm%2
  %endif
        add     %4, XB_SIZE
%endmacro

; A panel times 4 or 1 columns.  %1 = columns, %2 = weights per scale,
; %3 = products that can be added in 16 bits
; rdi = panel, rsi = results (a vector for every column), edx = blocks,
; columns at rcx r8 r9 r10
%macro TILE_P 3
        ZERO    v12
  %if %1 == 4
        ZERO    v13, v14, v15
  %endif
.block:
        ZERO    v8
  %if %1 == 4
        ZERO    v9, v10, v11
  %endif
        lea     r11, [rdi + 64*VSZ]             ; the scales
        xor     eax, eax
        align   32
.group:                                         ; 32 weights of every row
  %assign j 0
  %rep 8
        LDA     v0, [rdi + rax*(VSZ/4) + j*VSZ]
    %assign first ((j % %3) == 0)
        P_MAC   rcx + rax + j*4, v4, first
    %if %1 == 4
        P_MAC   r8 + rax + j*4, v5, first
        P_MAC   r9 + rax + j*4, v6, first
        P_MAC   r10 + rax + j*4, v7, first
    %endif
    %if ((j + 1) % %3) == 0
        LDA     v0, [r11 + (j*4 / %2)*VSZ]
        PMADDWD v4, v4, v0
        PADDD   v8, v8, v4
      %if %1 == 4
        PMADDWD v5, v5, v0
        PADDD   v9, v9, v5
        PMADDWD v6, v6, v0
        PADDD   v10, v10, v6
        PMADDWD v7, v7, v0
        PADDD   v11, v11, v7
      %endif
    %endif
    %assign j j+1
  %endrep
        add     r11, 32/%2*VSZ
        add     eax, 32
        cmp     eax, 256
        jb      .group
  %if %2 == 32
    %assign sums XB_SUMS32
  %else
    %assign sums XB_SUMS
  %endif
  %assign j 0
  %rep 128/%2
        LDA     v0, [r11 + j*VSZ]
    %assign first (j == 0)
        P_OFF   rcx + sums + j*4, v4, first
    %if %1 == 4
        P_OFF   r8 + sums + j*4, v5, first
        P_OFF   r9 + sums + j*4, v6, first
        P_OFF   r10 + sums + j*4, v7, first
    %endif
    %assign j j+1
  %endrep
        add     r11, 128/%2*VSZ                 ; d and dm
        P_END   4, 8, 12, rcx
  %if %1 == 4
        P_END   5, 9, 13, r8
        P_END   6, 10, 14, r9
        P_END   7, 11, 15, r10
  %endif
        lea     rdi, [r11 + 2*VSZ]
        dec     edx
        jnz     .block
        P_STORE %1
%endmacro

%macro P_STORE 1
        STA     [rsi], v12
  %if %1 == 4
        STA     [rsi + VSZ], v13
        STA     [rsi + 2*VSZ], v14
        STA     [rsi + 3*VSZ], v15
  %endif
        VRET
%endmacro

; The end of a block of 32: number of the sum, of the total, column
%macro PB_END 3
        OP2     cvtdq2ps, v%1, v%1
        BC4     v1, [%3 + r11]                  ; scale of the activations
        MULPS   v1, v1, [rdi + 8*VSZ]
        FMA3    v%2, v%1, v1, v2
        BC4     v1, [%3 + r11 + 4]              ; their sum
        FMA3    v%2, v1, [rdi + 9*VSZ], v2
        add     %3, 32
%endmacro

; TILE_P for B and O weights.  %1 = columns, %2 = products that can be added in 16 bits
; as TILE_P, and r11 = distance from the bytes of a column to its records
%macro TILE_PB 2
        ZERO    v12
  %if %1 == 4
        ZERO    v13, v14, v15
  %endif
        LDA     v3, [c_w1]
        align   32
.block:
  %assign j 0
  %rep 8
        LDA     v0, [rdi + j*VSZ]
    %assign first ((j % %2) == 0)
        P_MAC   rcx + j*4, v4, first
    %if %1 == 4
        P_MAC   r8 + j*4, v5, first
        P_MAC   r9 + j*4, v6, first
        P_MAC   r10 + j*4, v7, first
    %endif
    %if ((j + 1) % %2) == 0
        PMADDWD v4, v4, v3
      %if %1 == 4
        PMADDWD v5, v5, v3
        PMADDWD v6, v6, v3
        PMADDWD v7, v7, v3
      %endif
      %if j < %2
        LDA     v8, v4
        %if %1 == 4
        LDA     v9, v5
        LDA     v10, v6
        LDA     v11, v7
        %endif
      %else
        PADDD   v8, v8, v4
        %if %1 == 4
        PADDD   v9, v9, v5
        PADDD   v10, v10, v6
        PADDD   v11, v11, v7
        %endif
      %endif
    %endif
    %assign j j+1
  %endrep
        PB_END  8, 12, rcx
  %if %1 == 4
        PB_END  9, 13, r8
        PB_END  10, 14, r9
        PB_END  11, 15, r10
  %endif
        add     rdi, 10*VSZ
        sub     r11, 24
        dec     edx
        jnz     .block
        P_STORE %1
%endmacro

%endif ; PANEL_MACROS

KN(panel_16):
        PANEL   16
KN(panel_32):
        PANEL   32
KN(ptile2_4):                                   ; Q2_K, Q3_K, IQ1_S and IQ1_M: weights up to 7, up to 18
        TILE_P  4, 16, 4
KN(ptile2_1):
        TILE_P  1, 16, 4
KN(ptile4_4):                                   ; Q4_K: up to 15
        TILE_P  4, 32, 8
KN(ptile4_1):
        TILE_P  1, 32, 8
KN(ptile5_4):                                   ; Q5_K: up to 31
        TILE_P  4, 32, 4
KN(ptile5_1):
        TILE_P  1, 32, 4
KN(ptile6_4):                                   ; Q6_K: up to 63
        TILE_P  4, 16, 2
KN(ptile6_1):
        TILE_P  1, 16, 2
KN(ptile7_4):                                   ; IQ2_XS and IQ2_S: up to 86
        TILE_P  4, 16, 1
KN(ptile7_1):
        TILE_P  1, 16, 1
KN(panel_b8):                                   ; Q4_0 and Q4_1, Q1_0, Q2_0, TQ1_0, TQ2_0
        PANEL_B 8
KN(ptile4b_4):
        TILE_PB 4, 8
KN(ptile4b_1):
        TILE_PB 1, 8
KN(panel_b16):                                  ; Q5_0 and Q5_1, MXFP4, IQ3_S
        PANEL_B 16
KN(ptile5b_4):
        TILE_PB 4, 4
KN(ptile5b_1):
        TILE_PB 1, 4
KN(panel_b64):                                  ; IQ2_XXS, IQ3_XXS
        PANEL_B 64
KN(ptile7b_4):
        TILE_PB 4, 1
KN(ptile7b_1):
        TILE_PB 1, 1
