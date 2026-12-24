; ======================================================================
; kmacros.inc - pieces of the kernels that expand differently for AVX2 and
;               SSSE3 (see simd.inc)
; ======================================================================

; Q4_K and Q5_K keep eight 6-bit scales and eight 6-bit offsets in 12 bytes
; at [rdi+4].  Every one belongs to 32 weights, so it is written twice.
%macro K_SCALES 0
        mov     eax, [rdi+4]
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
        or      rax, r10                        ; the scales
        mov     r10d, r8d
        shr     r10d, 2
        and     r10d, 0x30303030
        shr     r9d, 4
        and     r9d, 0x0F0F0F0F
        or      r10d, r9d
        and     r8d, 0x3F3F3F3F
        shl     r10, 32
        or      r8, r10                         ; the offsets
  %if AVX
        vmovq   xmm0, rax
        vmovq   xmm1, r8
        vpunpcklbw xmm0, xmm0, xmm0
        vpunpcklbw xmm1, xmm1, xmm1
        vpmovzxbw ymm0, xmm0
        vpmovzxbw ymm1, xmm1
        vmovdqa [rdx+DS_SC], ymm0
        vmovdqa [rdx+DS_OFF], ymm1
        vmovd   xmm0, [rdi]
        vcvtph2ps xmm0, xmm0
        vmovlps [rdx+DS_D], xmm0                ; d and dm
  %else
        movq    xmm0, rax
        movq    xmm1, r8
        pxor    xmm2, xmm2
        punpcklbw xmm0, xmm0
        punpcklbw xmm1, xmm1
        movdqa  xmm3, xmm0
        movdqa  xmm4, xmm1
        punpcklbw xmm0, xmm2
        punpckhbw xmm3, xmm2
        punpcklbw xmm1, xmm2
        punpckhbw xmm4, xmm2
        movdqa  [rdx+DS_SC], xmm0
        movdqa  [rdx+DS_SC+16], xmm3
        movdqa  [rdx+DS_OFF], xmm1
        movdqa  [rdx+DS_OFF+16], xmm4
        movzx   eax, word [rdi]
        H2F     xmm0, eax
        movss   [rdx+DS_D], xmm0
        movzx   eax, word [rdi+2]
        H2F     xmm0, eax
        movss   [rdx+DS_DM], xmm0
  %endif
%endmacro

; Q3_K: the sixteen scales of 6 bits in 12 bytes at [rdi+96], less 32, as bytes in xmm0.  Changes
; rax, r8-r11, xmm1
%macro Q3_SCALES 0
        mov     rax, [rdi+96]                   ; the lower 4 bits of scales 0-7, and of 8-15
        mov     r8d, [rdi+104]                  ; their upper 2 bits: of scales 0-3, 4-7, ...
        mov     r10, 0x0F0F0F0F0F0F0F0F
        mov     r9, rax
        shr     r9, 4
        and     rax, r10
        and     r9, r10
        mov     r10d, r8d
        and     r10d, 0x03030303
        shl     r10d, 4
        mov     r11d, r8d
        shr     r11d, 2
        and     r11d, 0x03030303
        shl     r11, 36
        or      rax, r10
        or      rax, r11
        mov     r10d, r8d
        shr     r10d, 4
        and     r10d, 0x03030303
        shl     r10d, 4
        shr     r8d, 6
        and     r8d, 0x03030303
        shl     r8, 36
        or      r9, r10
        or      r9, r8
  %if AVX
        vmovq   xmm0, rax
        vmovq   xmm1, r9
        vpunpcklqdq xmm0, xmm0, xmm1
  %else
        movq    xmm0, rax
        movq    xmm1, r9
        punpcklqdq xmm0, xmm1
  %endif
        PSUBB   xmm0, xmm0, [c_20]
%endmacro

; VSZ floats at [rdi+rax*4], times v6, rounded to bytes at [rsi+rax]; eax moves
; on.  Changes v0-v3.  AVX2: ymm5 = c_packd
%macro F2B 0
  %if AVX
        vmulps  ymm0, ymm6, [rdi+rax*4]
        vmulps  ymm1, ymm6, [rdi+rax*4+32]
        vmulps  ymm2, ymm6, [rdi+rax*4+64]
        vmulps  ymm3, ymm6, [rdi+rax*4+96]
        vcvtps2dq ymm0, ymm0
        vcvtps2dq ymm1, ymm1
        vcvtps2dq ymm2, ymm2
        vcvtps2dq ymm3, ymm3
        vpackssdw ymm0, ymm0, ymm1
        vpackssdw ymm2, ymm2, ymm3
        vpacksswb ymm0, ymm0, ymm2
        vpermd  ymm0, ymm5, ymm0
        vmovdqa [rsi+rax], ymm0
  %else
        movaps  xmm0, [rdi+rax*4]
        movaps  xmm1, [rdi+rax*4+16]
        movaps  xmm2, [rdi+rax*4+32]
        movaps  xmm3, [rdi+rax*4+48]
        mulps   xmm0, xmm6
        mulps   xmm1, xmm6
        mulps   xmm2, xmm6
        mulps   xmm3, xmm6
        cvtps2dq xmm0, xmm0
        cvtps2dq xmm1, xmm1
        cvtps2dq xmm2, xmm2
        cvtps2dq xmm3, xmm3
        packssdw xmm0, xmm1
        packssdw xmm2, xmm3
        packsswb xmm0, xmm2
        movdqa  [rsi+rax], xmm0
  %endif
        add     eax, VSZ
%endmacro

; The half-precision number at an address as a float in xmm%1.  Changes eax, r11.
%macro HALF 2
        movzx   eax, word %2
        HALF_EAX %1
%endmacro
%macro HALF_EAX 1                               ; the one in eax
  %if AVX
        vmovd   xmm%1, eax
        vcvtph2ps xmm%1, xmm%1
  %else
        H2F     xmm%1, eax
  %endif
%endmacro

; The 16 signed bytes in xmm%1 as 16-bit numbers at %2.  SSSE3: xmm%3 is changed.
%macro STORE_WIDE 3
  %if AVX
        vpmovsxbw ymm%1, xmm%1
        vmovdqa [%2], ymm%1
  %else
        movdqa  xmm%3, xmm%1
        punpcklbw xmm%1, xmm%1
        punpckhbw xmm%3, xmm%3
        psraw   xmm%1, 8
        psraw   xmm%3, 8
        movdqa  [%2], xmm%1
        movdqa  [%2+16], xmm%3
  %endif
%endmacro

; The head of a block of 32 weights at rdi as its record at rdx: the scale d, and
; the offset.  %1 = 0: there is none.  Otherwise the file has a minimum m for
; weights from 0 on; ours are %1 less, so the offset is m + %1 * d.
%macro B_HEAD 1
  %if AVX
        vmovd   xmm0, [rdi]                     ; d, and m or something else
        vcvtph2ps xmm0, xmm0
        vmovss  [rdx], xmm0
  %else
        HALF    0, [rdi]
        movss   [rdx], xmm0
  %endif
  %if %1
    %if AVX
        vmovshdup xmm1, xmm0
        vfmadd231ss xmm1, xmm0, [c_%1f]
        vmovss  [rdx+4], xmm1
    %else
        HALF    1, [rdi+2]
        mulss   xmm0, [c_%1f]
        addss   xmm0, xmm1
        movss   [rdx+4], xmm0
    %endif
    %assign HEAD 4
  %else
        mov     dword [rdx+4], 0
    %assign HEAD 2
  %endif
%endmacro

; The 32 nibbles at an address, the low ones first, in v0 (SSSE3: xmm0 and xmm1).
; v6 = c_0f
%macro NIBBLES 1
        LDU     xmm0, [%1]
        SHIFT   psrlw, xmm1, xmm0, 4
  %if AVX
        vinserti128 ymm0, ymm0, xmm1, 1
        vpand   ymm0, ymm0, ymm6
  %else
        pand    xmm0, xmm6
        pand    xmm1, xmm6
  %endif
%endmacro

%macro UNPACK_4 1                               ; head, 16 low and 16 high nibbles
        LDA     v6, [c_0f]
        LDA     v7, [c_08]
.block:
        B_HEAD  %1
        NIBBLES rdi+HEAD
        PSUBB   v0, v0, v7                      ; minus 8
        STA     [rsi], v0
  %if AVX == 0
        psubb   xmm1, xmm7
        movdqa  [rsi+16], xmm1
  %endif
        add     rdi, HEAD+16
        add     rsi, 32
        add     rdx, 8
        dec     ecx
        jnz     .block
        VRET
%endmacro

%macro UNPACK_5 1                               ; head, 32 fifth bits, nibbles
        LDA     v6, [c_0f]
        LDA     v7, [c_f0]
        LDA     v5, [c_bits]
.block:
        B_HEAD  %1
        NIBBLES rdi+HEAD+4
  %if AVX
        vpbroadcastd ymm2, [rdi+HEAD]
        vpshufb ymm2, ymm2, [c_bits_lo]         ; and c_bits_hi, the byte with the bit of each weight
  %else
        movd    xmm2, [rdi+HEAD]
        movdqa  xmm3, xmm2
        pshufb  xmm2, [c_bits_lo]
        pshufb  xmm3, [c_bits_hi]
        pand    xmm3, xmm5
        pcmpeqb xmm3, xmm5
        pandn   xmm3, xmm7
        por     xmm1, xmm3
        movdqa  [rsi+16], xmm1
  %endif
        PAND    v2, v2, v5
        PCMPEQB v2, v2, v5                      ; all ones where the fifth bit is set
        PANDN   v2, v2, v7                      ; without it the number is negative: minus 16
        POR     v0, v0, v2
        STA     [rsi], v0
        add     rdi, HEAD+20
        add     rsi, 32
        add     rdx, 8
        dec     ecx
        jnz     .block
        VRET
%endmacro

%macro K_MAC 3                                  ; sum += weights * column, scaled: sum, column, step
        PMADDUBSW v10, v8, [%2 + (%3)*VSZ]
        PMADDWD v10, v10, v9
        PADDD   %1, %1, v10
%endmacro

%macro K_END 3                                  ; end of a block: number of the sum, of the total, column
  %if AVX
        vpmaddwd ymm4, ymm8, [%3 + XB_SUMS]
        vcvtdq2ps ymm4, ymm4
        vcvtdq2ps ymm%1, ymm%1
        vmulps  ymm%1, ymm%1, ymm9
        vfnmadd231ps ymm%1, ymm4, ymm10
        vbroadcastss ymm5, [%3 + XB_D]
        vfmadd231ps ymm%2, ymm%1, ymm5
  %else
        movdqa  xmm4, xmm8
        pmaddwd xmm4, [%3 + XB_SUMS]
        movdqa  xmm5, xmm7
        pmaddwd xmm5, [%3 + XB_SUMS + 16]
        paddd   xmm4, xmm5
        cvtdq2ps xmm4, xmm4
        cvtdq2ps xmm%1, xmm%1
        mulps   xmm%1, xmm9
        mulps   xmm4, xmm10
        subps   xmm%1, xmm4
        movss   xmm5, [%3 + XB_D]
        shufps  xmm5, xmm5, 0
        mulps   xmm%1, xmm5
        addps   xmm%2, xmm%1
  %endif
        add     %3, XB_SIZE
%endmacro

%macro TILE_K 1
        ZERO    v12
  %if %1 == 4
        ZERO    v13, v14, v15
  %endif
        lea     r11, [KN(sc_shuf)]
        align   32
.block:
        ZERO    v0
  %if %1 == 4
        ZERO    v1, v2, v3
  %endif
  %assign i 0
  %rep 256/VSZ
        LDA     v8, [rdi + i*VSZ]
    %if AVX
      %if (i & 3) == 0
        vbroadcasti128 ymm7, [rsi + DS_SC + (i/4)*16]
      %endif
        vpshufb ymm9, ymm7, [r11 + (i & 3)*32]
    %else
      %if (i & 7) == 0
        movdqa  xmm7, [rsi + DS_SC + (i/8)*16]
      %endif
        movdqa  xmm9, xmm7
        pshufb  xmm9, [r11 + (i & 7)*16]
    %endif
        K_MAC   v0, rcx, i
    %if %1 == 4
        K_MAC   v1, r8, i
        K_MAC   v2, r9, i
        K_MAC   v3, r10, i
    %endif
    %assign i i+1
  %endrep
        LDA     v8, [rsi+DS_OFF]
  %if AVX == 0
        movdqa  xmm7, [rsi+DS_OFF+16]
  %endif
        BC4     v9, [rsi+DS_D]
        BC4     v10, [rsi+DS_DM]
        K_END   0, 12, rcx
  %if %1 == 4
        K_END   1, 13, r8
        K_END   2, 14, r9
        K_END   3, 15, r10
  %endif
        add     rdi, 256
        add     rsi, DS_SIZE
        dec     edx
        jnz     .block
  %if %1 == 4
        HSUM4   12, 13, 14, 15
  %else
        HSUM    12, 13
  %endif
        LDA     xmm0, xmm12
        VRET
%endmacro

; One block of 32 signed weights with one column: column, sum, 1 = with offsets,
; their sum, number of the block.  The weights are made positive and their signs
; given to the activations, for pmaddubsw.
%macro B_MAC 5
  %if AVX
        vmovdqa ymm4, [%1 + 32*%5]
        vpsignb ymm4, ymm4, ymm8
        vpmaddubsw ymm4, ymm9, ymm4
        vpmaddwd ymm4, ymm4, ymm11
        vcvtdq2ps ymm4, ymm4
        vbroadcastss ymm5, [%1 + r11 + 8*%5]
        vmulps  ymm5, ymm5, ymm10
        vfmadd231ps %2, ymm4, ymm5
    %if %3
        vfmadd231ss %4, xmm7, [%1 + r11 + 8*%5 + 4]
    %endif
  %else
        movdqa  xmm3, [%1 + 32*%5]
        psignb  xmm3, xmm8
        movdqa  xmm4, xmm9
        pmaddubsw xmm4, xmm3
        pmaddwd xmm4, xmm11
        movdqa  xmm3, [%1 + 32*%5 + 16]
        psignb  xmm3, xmm7
        movdqa  xmm5, xmm6
        pmaddubsw xmm5, xmm3
        pmaddwd xmm5, xmm11
        paddd   xmm4, xmm5
        cvtdq2ps xmm4, xmm4
        movss   xmm5, [%1 + r11 + 8*%5]
        mulss   xmm5, xmm10
        shufps  xmm5, xmm5, 0
        mulps   xmm4, xmm5
        addps   %2, xmm4
    %if %3
        movss   xmm4, [%1 + r11 + 8*%5 + 4]
        mulss   xmm4, xmm2
        addss   %2, xmm4
    %endif
  %endif
%endmacro

; A block of weights, ready for B_MAC: number of the block, 1 = with offsets
%macro B_WEIGHTS 2
        LDA     v8, [rdi + 32*%1]
        OP2     pabsb, v9, v8
  %if AVX == 0
        movdqa  xmm7, [rdi + 32*%1 + 16]
        pabsb   xmm6, xmm7
  %endif
        BC4     v10, [rsi + 8*%1]
  %if %2
    %if AVX
        vmovss  xmm7, [rsi + 8*%1 + 4]
    %else
        movss   xmm2, [rsi + 8*%1 + 4]
    %endif
  %endif
%endmacro

%macro TILE_B 2                                 ; columns, 1 = with offsets
        ZERO    v12, v13
  %if %1 == 4
        ZERO    v14, v15
  %endif
  %if AVX && %2
        ZERO    xmm0, xmm1, xmm2, xmm3
  %endif
        LDA     v11, [c_w1]
  %if %1 == 1                                   ; two blocks at a time, with a sum for each, because
        test    edx, 1                          ; an addition has to wait for the one before it
        jz      .block
        B_WEIGHTS 0, %2
        B_MAC   rcx, v12, %2, xmm0, 0
        add     rcx, 32
        add     rdi, 32
        add     rsi, 8
        sub     r11, 24
        dec     edx
        jz      .end
  %endif
        align   32
.block:
        B_WEIGHTS 0, %2
        B_MAC   rcx, v12, %2, xmm0, 0
  %if %1 == 4
        B_MAC   r8, v13, %2, xmm1, 0
        B_MAC   r9, v14, %2, xmm2, 0
        B_MAC   r10, v15, %2, xmm3, 0
        add     rcx, 32
        add     r8, 32
        add     r9, 32
        add     r10, 32
        add     rdi, 32
        add     rsi, 8
        sub     r11, 24                         ; the columns moved 32 bytes, their records only 8
        dec     edx
        jnz     .block
        HSUM4   12, 13, 14, 15
    %if AVX && %2
        vunpcklps xmm0, xmm0, xmm1
        vunpcklps xmm2, xmm2, xmm3
        vmovlhps xmm0, xmm0, xmm2
        vaddps  xmm12, xmm12, xmm0
    %endif
  %else
        B_WEIGHTS 1, %2
        B_MAC   rcx, v13, %2, xmm1, 1
        add     rcx, 64
        add     rdi, 64
        add     rsi, 16
        sub     r11, 48
        sub     edx, 2
        jnz     .block
.end:
        ADDPS   v12, v12, v13
        HSUM    12, 13
    %if AVX && %2
        vaddss  xmm12, xmm12, xmm0
        vaddss  xmm12, xmm12, xmm1
    %endif
  %endif
        LDA     xmm0, xmm12
        VRET
%endmacro

%macro TILE_F 1
        ZERO    v0, v1
  %if %1 == 4
        ZERO    v2, v3, v4, v5, v6, v7
  %endif
        align   32
.block:
  %assign i 0
  %rep 32/VSZ
        LDA     v8, [rdi + i]
        LDA     v9, [rdi + i+VSZ]
        FMA3    v0, v8, [rcx + i], v10
        FMA3    v1, v9, [rcx + i+VSZ], v11
    %if %1 == 4
        FMA3    v2, v8, [r8 + i], v10
        FMA3    v3, v9, [r8 + i+VSZ], v11
        FMA3    v4, v8, [r9 + i], v10
        FMA3    v5, v9, [r9 + i+VSZ], v11
        FMA3    v6, v8, [r10 + i], v10
        FMA3    v7, v9, [r10 + i+VSZ], v11
    %endif
    %assign i i+2*VSZ
  %endrep
        add     rdi, 64
        add     rcx, 64
  %if %1 == 4
        add     r8, 64
        add     r9, 64
        add     r10, 64
  %endif
        dec     edx
        jnz     .block
        ADDPS   v0, v0, v1
  %if %1 == 4
        ADDPS   v2, v2, v3
        ADDPS   v4, v4, v5
        ADDPS   v6, v6, v7
        HSUM4   0, 2, 4, 6
  %else
        HSUM    0, 1
  %endif
        VRET
%endmacro

; ---- whole rows of blocks of 32, straight from the file (rows.inc) ----
; The weights stay as they are in the file, from 0 on: value = d * w + m, where
; the file has m, or it is -8 d or -16 d.  The sum over a block is then
;   d * dx * sum(w * x)  +  m * dx * sum(x)
; and the records of a column hold dx and dx * sum(x).

; The weights of the block at %3 as bytes in v0 (SSSE3: xmm0 and xmm1).
; bits, bytes of its head, address.   v6 = c_0f, v7 = c_10, v8 = c_bits
%macro ROW_WEIGHTS 3
  %if %1 == 4
        NIBBLES %3 + %2
  %elif %1 == 5
        NIBBLES %3 + %2 + 4
    %if AVX
        vpbroadcastd ymm2, [%3 + %2]
        vpshufb ymm2, ymm2, [c_bits_lo]         ; and c_bits_hi
    %else
        movd    xmm2, [%3 + %2]
        movdqa  xmm3, xmm2
        pshufb  xmm2, [c_bits_lo]
        pshufb  xmm3, [c_bits_hi]
        pand    xmm3, xmm8
        pcmpeqb xmm3, xmm8
        pand    xmm3, xmm7
        por     xmm1, xmm3
    %endif
        PAND    v2, v2, v8
        PCMPEQB v2, v2, v8
        PAND    v2, v2, v7                      ; 16 where the fifth bit is set
        POR     v0, v0, v2
  %else
        LDU     v0, [%3 + %2]
    %if AVX == 0
        movdqu  xmm1, [%3 + %2 + 16]
    %endif
  %endif
%endmacro

; These weights times the 32 activations at %2, added up to floats in v0.
; bits, address.   v11 = c_w1
%macro ROW_TIMES 2
  %if %1 == 8                                   ; signed: the signs go to the activations
    %if AVX
        vmovdqa ymm2, [%2]
        vpsignb ymm2, ymm2, ymm0
        vpabsb  ymm0, ymm0
        vpmaddubsw ymm0, ymm0, ymm2
        vpmaddwd ymm0, ymm0, ymm11
    %else
        movdqa  xmm2, [%2]
        movdqa  xmm3, [%2 + 16]
        psignb  xmm2, xmm0
        psignb  xmm3, xmm1
        pabsb   xmm0, xmm0
        pabsb   xmm1, xmm1
        pmaddubsw xmm0, xmm2
        pmaddubsw xmm1, xmm3
        pmaddwd xmm0, xmm11
        pmaddwd xmm1, xmm11
        paddd   xmm0, xmm1
    %endif
  %else
    %if AVX
        vpmaddubsw ymm0, ymm0, [%2]
    %else
        pmaddubsw xmm0, [%2]
        pmaddubsw xmm1, [%2 + 16]
        paddw   xmm0, xmm1                      ; four products of 31 * 127 at most
    %endif
        PMADDWD v0, v0, v11
  %endif
        OP2     cvtdq2ps, v0, v0
%endmacro

; bits, bytes of a block, 1 = the file has m, and if not: how much a weight has too much
%macro DOT_ROW 4
  %assign HEAD 2 + 2*%3
        lea     r8, [rcx + r11]                 ; the records
        LDA     v6, [c_0f]
        LDA     v7, [c_10]
        LDA     v8, [c_bits]
        LDA     v11, [c_w1]
        ZERO    v12, v13, xmm14
  %if AVX
        ; Two blocks at a time.  Their scales become the lanes d0 m0 d1 m1 (or d0 d0 d1 d1),
        ; and times both records the factors of the products and of what has to be added.
        vbroadcastss ymm15, [c_two]
        test    edx, 1
        jz      .pair
        vmovd   xmm5, [rdi]
        vcvtph2ps xmm5, xmm5
    %if %3 == 0
        vmovsldup xmm5, xmm5
    %endif
        vmovsd  xmm4, [r8]
        vmulps  xmm5, xmm5, xmm4
        vaddps  xmm14, xmm14, xmm5
        vbroadcastss ymm3, xmm5
        ROW_WEIGHTS %1, HEAD, rdi
        ROW_TIMES %1, rcx
        vfmadd231ps ymm12, ymm0, ymm3
        add     rdi, %2
        add     rcx, 32
        add     r8, 8
        dec     edx
        jz      .end
        align   32
.pair:
        vmovd   xmm5, [rdi]
    %if %3
        vpinsrd xmm5, xmm5, [rdi + %2], 1
        vcvtph2ps xmm5, xmm5
    %else
        vpinsrw xmm5, xmm5, [rdi + %2], 1
        vcvtph2ps xmm5, xmm5
        vunpcklps xmm5, xmm5, xmm5
    %endif
        vmulps  xmm5, xmm5, [r8]
    %if %1 != 8
        vaddps  xmm14, xmm14, xmm5
    %endif
        vbroadcastss ymm3, xmm5
        vpermps ymm4, ymm15, ymm5
        ROW_WEIGHTS %1, HEAD, rdi
        ROW_TIMES %1, rcx
        vfmadd231ps ymm12, ymm0, ymm3
        ROW_WEIGHTS %1, HEAD, rdi + %2
        ROW_TIMES %1, rcx + 32
        vfmadd231ps ymm13, ymm0, ymm4
        add     rdi, 2*%2
        add     rcx, 64
        add     r8, 16
        sub     edx, 2
        jnz     .pair
.end:
        vaddps  ymm12, ymm12, ymm13
        HSUM    12, 13
    %if %1 != 8
        vmovshdup xmm1, xmm14                   ; lanes 1 and 3
        vmovhlps xmm2, xmm1, xmm1
        vaddss  xmm1, xmm1, xmm2
      %if %3 == 0
        vmulss  xmm1, xmm1, [c_%4f]
        vsubss  xmm12, xmm12, xmm1
      %else
        vaddss  xmm12, xmm12, xmm1
      %endif
    %endif
  %else
.block:
        ROW_WEIGHTS %1, HEAD, rdi
        ROW_TIMES %1, rcx
        HALF    5, [rdi]
        movss   xmm4, [r8]
        mulss   xmm4, xmm5
        shufps  xmm4, xmm4, 0
        mulps   xmm0, xmm4
        addps   xmm12, xmm0
    %if %1 != 8
      %if %3
        HALF    5, [rdi+2]
      %endif
        mulss   xmm5, [r8+4]
        addss   xmm14, xmm5
    %endif
        add     rdi, %2
        add     rcx, 32
        add     r8, 8
        dec     edx
        jnz     .block
        HSUM    12, 13
    %if %1 != 8
      %if %3 == 0
        mulss   xmm14, [c_%4f]
        subss   xmm12, xmm14
      %else
        addss   xmm12, xmm14
      %endif
    %endif
  %endif
        LDA     xmm0, xmm12
        VRET
%endmacro
