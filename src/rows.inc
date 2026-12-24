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

; ---- blocks of 256 ---------------------------------------------------
; Q4_K: value = d * scale * w - dmin * offset, with one 6-bit scale and offset for
; every 32 weights, see K_SCALES in kmacros.inc.

KN(dot_q4k):
        LDA     v7, [c_0f]
        ZERO    v12, v13
        lea     rsi, [c_scale32]
.block:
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
        ZERO    v4
  %assign i 0
  %rep 4                                        ; 64 weights: 32 low nibbles, then 32 high ones
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 16 + i*32 + j*VSZ]
        SHIFT   psrlw, v1, v0, 4
        PAND    v0, v0, v7
        PAND    v1, v1, v7
        PMADDUBSW v0, v0, [rcx + i*64 + j*VSZ]
        PMADDUBSW v1, v1, [rcx + i*64 + 32 + j*VSZ]
      %if j == 0
        PSHUFB  v2, v6, [rsi + i*64]
        PSHUFB  v3, v6, [rsi + i*64 + 32]
      %endif
        PMADDWD v0, v0, v2
        PMADDWD v1, v1, v3
        PADDD   v4, v4, v0
        PADDD   v4, v4, v1
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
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
        add     rdi, 144
        add     rcx, XB_SIZE
        dec     edx
        jnz     .block
        ADDPS   v12, v12, v13
        HSUM    12, 13
        LDA     xmm0, xmm12
        VRET
