; ======================================================================
; kernels.inc - the inner loops.  Included twice, after SIMD avx2 and
;               after SIMD ssse3; every name gets that ending.
;
; Multiplying a weight matrix with activations happens in three steps:
;   quant_*    turns a column of activations into 8-bit integers
;   unpack_*   turns a row of packed weights into bytes, and their scales
;              into the form of DS_* (see defs.inc)
;   tile_*     multiplies one unpacked row with 1 or 4 columns
; ======================================================================

; ---- vectors of floats -----------------------------------------------

; rdi = result, rsi = vector, rdx = weights, ecx = n (multiple of 16), xmm0 = epsilon
; result = vector / root of (mean square + epsilon) * weights
KN(rmsnorm):
        OP2     movaps, xmm6, xmm0
        ZERO    v0, v1
        mov     eax, ecx
        mov     r8, rsi
.sum:
        LDA     v2, [r8]
        LDA     v3, [r8+VSZ]
        FMA3    v0, v2, v2, v4
        FMA3    v1, v3, v3, v5
        add     r8, 2*VSZ
        sub     eax, 2*VFL
        ja      .sum
        ADDPS   v0, v0, v1
        HSUM    0, 1
  %if AVX
        vxorps  xmm1, xmm1, xmm1
        vcvtsi2ss xmm1, xmm1, ecx
  %else
        cvtsi2ss xmm1, ecx
  %endif
        DIVSS   xmm0, xmm0, xmm1
        ADDSS   xmm0, xmm0, xmm6
  %if AVX
        vsqrtss xmm0, xmm0, xmm0
  %else
        sqrtss  xmm0, xmm0
  %endif
        LDSS    xmm1, [c_one]
        DIVSS   xmm1, xmm1, xmm0
        BC4R    2, 1
.mul:
        LDU     v0, [rdx]
        MULPS   v1, v2, [rsi]
        MULPS   v0, v0, v1
        STA     [rdi], v0
        LDU     v0, [rdx+VSZ]
        MULPS   v1, v2, [rsi+VSZ]
        MULPS   v0, v0, v1
        STA     [rdi+VSZ], v0
        add     rsi, 2*VSZ
        add     rdx, 2*VSZ
        add     rdi, 2*VSZ
        sub     ecx, 2*VFL
        ja      .mul
        VRET

; rdi += rsi, ecx = n (multiple of 8)
KN(addto):
        LDA     v0, [rdi]
        ADDPS   v0, v0, [rsi]
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      KN(addto)
        VRET

; rdi *= xmm0, esi = n (multiple of 8)
KN(scale):
        BC4R    1, 0
.next:
        MULPS   v0, v1, [rdi]
        STA     [rdi], v0
        add     rdi, VSZ
        sub     esi, VFL
        ja      .next
        VRET

; Rotary position: rdi = vector, rsi = cosines, rdx = sines, ecx = pairs (multiple of 8).
; Pair i is made of elements i and pairs+i.
KN(rope):
        shl     rcx, 2
        lea     r8, [rdi+rcx]
        xor     eax, eax
.next:
        LDA     v0, [rdi+rax]
        LDA     v1, [r8+rax]
        LDA     v2, [rsi+rax]
        LDA     v3, [rdx+rax]
        MULPS   v4, v0, v2
        FNMA3   v4, v1, v3, v6
        MULPS   v5, v0, v3
        FMA3    v5, v1, v2, v6
        STA     [rdi+rax], v4
        STA     [r8+rax], v5
        add     rax, VSZ
        cmp     rax, rcx
        jb      .next
        VRET

; rdi = gelu(rdi) * rsi, ecx = n (multiple of 8)
; gelu(x) = x/2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))  =  x / (1 + e^-2y)
KN(gelu_mul):
        LDA     v4, [rdi]
        MULPS   v0, v4, v4
        MULPS   v0, v0, [c_gelu_b]
        ADDPS   v0, v0, [c_gelu_a]
        MULPS   v0, v0, v4
        XORPS   v0, v0, [c_sign]
        EXPV    v0, v1, v2, v3
        ADDPS   v0, v0, [c_one]
        DIVPS   v4, v4, v0
        MULPS   v4, v4, [rsi]
        STA     [rdi], v4
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      KN(gelu_mul)
        VRET

; rdi = numbers, turned into probabilities in place; esi = n.
; The array has room up to the next multiple of 8.
KN(softmax):
        mov     eax, esi
.pad:
        test    eax, 7
        jz      .padded
        mov     dword [rdi+rax*4], 0xFF7FFFFF
        inc     eax
        jmp     .pad
.padded:
        lea     r8, [rax*4]                     ; bytes
        BC4     v0, [c_lowest]
        xor     ecx, ecx
.max:
        MAXPS   v0, v0, [rdi+rcx]
        add     rcx, VSZ
        cmp     rcx, r8
        jb      .max
        HMAX    0, 1
        BC4R    4, 0
        ZERO    v5
        xor     ecx, ecx
.exp:
        LDA     v0, [rdi+rcx]
        SUBPS   v0, v0, v4
        EXPV    v0, v1, v2, v3
        STA     [rdi+rcx], v0
        ADDPS   v5, v5, v0
        add     rcx, VSZ
        cmp     rcx, r8
        jb      .exp
        HSUM    5, 1
        LDSS    xmm0, [c_one]
        DIVSS   xmm0, xmm0, xmm5
        BC4R    4, 0
        xor     ecx, ecx
.scale:
        MULPS   v0, v4, [rdi+rcx]
        STA     [rdi+rcx], v0
        add     rcx, VSZ
        cmp     rcx, r8
        jb      .scale
        VRET

; ---- attention -------------------------------------------------------

; Products of a query with many keys that follow each other in memory.
; rdi = query, rsi = keys, edx = how many, rcx = results, r8d = n (multiple of 16)
KN(dots):
        shl     r8, 2
        sub     edx, 4
        jb      .rest
.four:
        lea     r9, [rsi+r8]
        lea     r10, [r9+r8]
        lea     r11, [r10+r8]
        ZERO    v0, v1, v2, v3, v4, v5, v6, v7
        xor     eax, eax
.four_next:
        LDA     v8, [rdi+rax]
        LDA     v9, [rdi+rax+VSZ]
        FMA3    v0, v8, [rsi+rax], v10
        FMA3    v1, v9, [rsi+rax+VSZ], v11
        FMA3    v2, v8, [r9+rax], v10
        FMA3    v3, v9, [r9+rax+VSZ], v11
        FMA3    v4, v8, [r10+rax], v10
        FMA3    v5, v9, [r10+rax+VSZ], v11
        FMA3    v6, v8, [r11+rax], v10
        FMA3    v7, v9, [r11+rax+VSZ], v11
        add     rax, 2*VSZ
        cmp     rax, r8
        jb      .four_next
        ADDPS   v0, v0, v1
        ADDPS   v2, v2, v3
        ADDPS   v4, v4, v5
        ADDPS   v6, v6, v7
        HSUM4   0, 2, 4, 6
        STU     [rcx], xmm0
        add     rcx, 16
        lea     rsi, [r11+r8]
        sub     edx, 4
        jae     .four
.rest:
        add     edx, 4
        jz      .done
.one:
        ZERO    v0, v1
        xor     eax, eax
.one_next:
        LDA     v8, [rdi+rax]
        LDA     v9, [rdi+rax+VSZ]
        FMA3    v0, v8, [rsi+rax], v10
        FMA3    v1, v9, [rsi+rax+VSZ], v11
        add     rax, 2*VSZ
        cmp     rax, r8
        jb      .one_next
        ADDPS   v0, v0, v1
        HSUM    0, 1
        STSS    [rcx], xmm0
        add     rcx, 4
        add     rsi, r8
        dec     edx
        jnz     .one
.done:
        VRET

; Weighted sum of rows that follow each other in memory, added to rdi.
; rdi = sum, rsi = rows, edx = how many, rcx = weights, r8d = n (multiple of 8)
KN(wsum):
        shl     r8, 2
        sub     edx, 4
        jb      .rest
.four:
        lea     r9, [rsi+r8]
        lea     r10, [r9+r8]
        lea     r11, [r10+r8]
        BC4     v0, [rcx]
        BC4     v1, [rcx+4]
        BC4     v2, [rcx+8]
        BC4     v3, [rcx+12]
        xor     eax, eax
.four_next:
        LDA     v4, [rdi+rax]
        FMA3    v4, v0, [rsi+rax], v5
        FMA3    v4, v1, [r9+rax], v6
        FMA3    v4, v2, [r10+rax], v7
        FMA3    v4, v3, [r11+rax], v8
        STA     [rdi+rax], v4
        add     rax, VSZ
        cmp     rax, r8
        jb      .four_next
        add     rcx, 16
        lea     rsi, [r11+r8]
        sub     edx, 4
        jae     .four
.rest:
        add     edx, 4
        jz      .done
.one:
        BC4     v0, [rcx]
        xor     eax, eax
.one_next:
        LDA     v4, [rdi+rax]
        FMA3    v4, v0, [rsi+rax], v5
        STA     [rdi+rax], v4
        add     rax, VSZ
        cmp     rax, r8
        jb      .one_next
        add     rcx, 4
        add     rsi, r8
        dec     edx
        jnz     .one
.done:
        VRET

; The same two for keys and values kept as BF16, which is the upper half of a
; float.  Unpacking 256 bits at once gives the numbers in another order, so the
; query (and the sum) has to be in that order too: weave does it and undoes it.

; rdi = BF16 numbers, rsi = floats, ecx = n (multiple of 16)
KN(store_b):
        LDA     v7, [c_8000]                    ; to the nearest
.next:
        PADDD   v0, v7, [rsi]
        PADDD   v1, v7, [rsi+VSZ]
        SHIFT   psrad, v0, v0, 16
        SHIFT   psrad, v1, v1, 16
        OP3     packssdw, 0, v0, v0, v1
  %if AVX
        vpermq  ymm0, ymm0, 0xD8
  %endif
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, 2*VSZ
        sub     ecx, VSZ/2
        ja      .next
        VRET

; rdi = floats, ecx = n (multiple of 16)
KN(weave):
  %if AVX
        vmovaps ymm0, [rdi]
        vmovaps ymm1, [rdi+32]
        vperm2f128 ymm2, ymm0, ymm1, 0x20
        vperm2f128 ymm3, ymm0, ymm1, 0x31
        vmovaps [rdi], ymm2
        vmovaps [rdi+32], ymm3
        add     rdi, 64
        sub     ecx, 16
        ja      KN(weave)
        vzeroupper
  %endif
        ret

; As dots: rdi = woven query, rsi = BF16 keys, edx = how many, rcx = results, r8d = n
KN(dots_b):
        add     r8, r8
        ZERO    v15
        sub     edx, 4
        jb      .rest
.four:
        lea     r9, [rsi+r8]
        lea     r10, [r9+r8]
        lea     r11, [r10+r8]
        ZERO    v0, v1, v2, v3, v4, v5, v6, v7
        xor     eax, eax
.four_next:
        LDA     v8, [rdi+rax*2]
        LDA     v9, [rdi+rax*2+VSZ]
        WIDEN   v10, v11, [rsi+rax], v15
        FMA3    v0, v8, v10, v10
        FMA3    v1, v9, v11, v11
        WIDEN   v10, v11, [r9+rax], v15
        FMA3    v2, v8, v10, v10
        FMA3    v3, v9, v11, v11
        WIDEN   v10, v11, [r10+rax], v15
        FMA3    v4, v8, v10, v10
        FMA3    v5, v9, v11, v11
        WIDEN   v10, v11, [r11+rax], v15
        FMA3    v6, v8, v10, v10
        FMA3    v7, v9, v11, v11
        add     rax, VSZ
        cmp     rax, r8
        jb      .four_next
        ADDPS   v0, v0, v1
        ADDPS   v2, v2, v3
        ADDPS   v4, v4, v5
        ADDPS   v6, v6, v7
        HSUM4   0, 2, 4, 6
        STU     [rcx], xmm0
        add     rcx, 16
        lea     rsi, [r11+r8]
        sub     edx, 4
        jae     .four
.rest:
        add     edx, 4
        jz      .done
.one:
        ZERO    v0, v1
        xor     eax, eax
.one_next:
        LDA     v8, [rdi+rax*2]
        LDA     v9, [rdi+rax*2+VSZ]
        WIDEN   v10, v11, [rsi+rax], v15
        FMA3    v0, v8, v10, v10
        FMA3    v1, v9, v11, v11
        add     rax, VSZ
        cmp     rax, r8
        jb      .one_next
        ADDPS   v0, v0, v1
        HSUM    0, 1
        STSS    [rcx], xmm0
        add     rcx, 4
        add     rsi, r8
        dec     edx
        jnz     .one
.done:
        VRET

; As wsum: rdi = woven sum, rsi = BF16 rows, edx = how many, rcx = weights, r8d = n
KN(wsum_b):
        add     r8, r8
        ZERO    v15
        sub     edx, 4
        jb      .rest
.four:
        lea     r9, [rsi+r8]
        lea     r10, [r9+r8]
        lea     r11, [r10+r8]
        BC4     v0, [rcx]
        BC4     v1, [rcx+4]
        BC4     v2, [rcx+8]
        BC4     v3, [rcx+12]
        xor     eax, eax
.four_next:
        LDA     v4, [rdi+rax*2]
        LDA     v5, [rdi+rax*2+VSZ]
        WIDEN   v10, v11, [rsi+rax], v15
        FMA3    v4, v0, v10, v10
        FMA3    v5, v0, v11, v11
        WIDEN   v10, v11, [r9+rax], v15
        FMA3    v4, v1, v10, v10
        FMA3    v5, v1, v11, v11
        WIDEN   v10, v11, [r10+rax], v15
        FMA3    v4, v2, v10, v10
        FMA3    v5, v2, v11, v11
        WIDEN   v10, v11, [r11+rax], v15
        FMA3    v4, v3, v10, v10
        FMA3    v5, v3, v11, v11
        STA     [rdi+rax*2], v4
        STA     [rdi+rax*2+VSZ], v5
        add     rax, VSZ
        cmp     rax, r8
        jb      .four_next
        add     rcx, 16
        lea     rsi, [r11+r8]
        sub     edx, 4
        jae     .four
.rest:
        add     edx, 4
        jz      .done
.one:
        BC4     v0, [rcx]
        xor     eax, eax
.one_next:
        LDA     v4, [rdi+rax*2]
        LDA     v5, [rdi+rax*2+VSZ]
        WIDEN   v10, v11, [rsi+rax], v15
        FMA3    v4, v0, v10, v10
        FMA3    v5, v0, v11, v11
        STA     [rdi+rax*2], v4
        STA     [rdi+rax*2+VSZ], v5
        add     rax, VSZ
        cmp     rax, r8
        jb      .one_next
        add     rcx, 4
        add     rsi, r8
        dec     edx
        jnz     .one
.done:
        VRET

; ---- activations to 8 bits -------------------------------------------

; For K weights: blocks of 256 with one scale.
; rdi = floats, rsi = blocks XB_*, ecx = n (multiple of 256)
KN(quant_k):
.block:
        LDA     v7, [c_abs]
        ZERO    v0, v1
        xor     eax, eax
.max:
        ANDPS   v2, v7, [rdi+rax]
        ANDPS   v3, v7, [rdi+rax+VSZ]
        MAXPS   v0, v0, v2
        MAXPS   v1, v1, v3
        add     eax, 2*VSZ
        cmp     eax, 1024
        jb      .max
        MAXPS   v0, v0, v1
        HMAX    0, 1
        ZERO    xmm1
        OP2     ucomiss, xmm0, xmm1
        ja      .scaled
        ZERO    v0                              ; nothing but zeros
        xor     eax, eax
.clear:
        STA     [rsi+rax], v0
        add     eax, VSZ
        cmp     eax, XB_SIZE
        jb      .clear
        jmp     .next
.scaled:
        LDSS    xmm1, [c_127]
        DIVSS   xmm1, xmm1, xmm0                ; 127 / largest
        LDSS    xmm2, [c_one]
        DIVSS   xmm2, xmm2, xmm1
        STSS    [rsi+XB_D], xmm2
        BC4R    6, 1
        xor     eax, eax
  %if AVX
        vmovdqa ymm5, [c_packd]
  %endif
.convert:
        F2B
        cmp     eax, 256
        jb      .convert
        ; sums of 16: made unsigned, psadbw against zero adds eight bytes
        ZERO    xmm5
        LDA     xmm4, [c_80]
        xor     eax, eax
.sums:
        PXOR    xmm0, xmm4, [rsi+rax*8]
        PSADBW  xmm0, xmm0, xmm5
        PSHUFD  xmm1, xmm0, 0x4E
        PADDD   xmm0, xmm0, xmm1
        OP2     movd, edx, xmm0
        sub     edx, 16*128
        mov     [rsi+rax+XB_SUMS], dx
        add     eax, 2
        cmp     eax, 32
        jb      .sums
        LDA     xmm0, [rsi+XB_SUMS]
        OP3     phaddw, 0, xmm0, xmm0, [rsi+XB_SUMS+16]
        STA     [rsi+XB_SUMS32], xmm0
.next:
        add     rdi, 1024
        add     rsi, XB_SIZE
        sub     ecx, 256
        ja      .block
        VRET

; For B and O weights: every 32 have a scale of their own, and their sum.
; rdi = floats, rsi = bytes, rdx = records, ecx = n (multiple of 32)
KN(quant_b):
        LDA     v7, [c_abs]
  %if AVX
        vmovdqa ymm5, [c_packd]
  %endif
.block:
        ZERO    v0
  %assign i 0
  %rep 128/VSZ
        ANDPS   v2, v7, [rdi + i]
        MAXPS   v0, v0, v2
    %assign i i+VSZ
  %endrep
        HMAX    0, 1
        ZERO    v1
        xor     eax, eax
        OP2     ucomiss, xmm0, xmm1
        ja      .scaled
        mov     [rdx], rax                      ; nothing but zeros
        STA     [rsi], v1
        STA     [rsi+32-VSZ], v1
        jmp     .next
.scaled:
        LDSS    xmm1, [c_127]
        DIVSS   xmm1, xmm1, xmm0
        LDSS    xmm2, [c_one]
        DIVSS   xmm2, xmm2, xmm1
        STSS    [rdx], xmm2
        BC4R    6, 1
.convert:
        F2B
        cmp     eax, 32
        jb      .convert
        LDA     v0, [c_01]
  %if AVX
        vpmaddubsw ymm0, ymm0, [rsi]
  %else
        movdqa  xmm1, xmm0
        pmaddubsw xmm0, [rsi]
        pmaddubsw xmm1, [rsi+16]
        paddw   xmm0, xmm1
  %endif
        PMADDWD v0, v0, [c_w1]
        OP2     cvtdq2ps, v0, v0
        HSUM    0, 1
        MULSS   xmm0, xmm0, [rdx]
        STSS    [rdx+4], xmm0
.next:
        add     rdi, 128
        add     rsi, 32
        add     rdx, 8
        sub     ecx, 32
        ja      .block
        VRET

; ---- packed weights to bytes or floats ---------------------------------
; rdi = packed weights, rsi = result, rdx = scales, ecx = units
; A unit of K weights: a block of 256 -> 256 bytes and DS_*
;           B, O weights: a block of 32 -> 32 signed bytes, and d and the offset
;           F weights: 16 numbers     -> 16 floats

KN(unpack_q4k):                                 ; d, dmin, 12 bytes of scales, 128 bytes of nibbles
.block:
        K_SCALES
        LDA     v7, [c_0f]
  %assign i 0
  %rep 4                                        ; 64 weights: 32 low nibbles, then 32 high ones
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 16 + i*32 + j*VSZ]
        SHIFT   psrlw, v1, v0, 4
        PAND    v0, v0, v7
        PAND    v1, v1, v7
        STA     [rsi + i*64 + j*VSZ], v0
        STA     [rsi + i*64 + 32 + j*VSZ], v1
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 144
        add     rsi, 256
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        VRET

KN(unpack_q5k):                                 ; as Q4_K, with 32 bytes of fifth bits before the nibbles
.block:
        K_SCALES
        LDA     v7, [c_0f]
        LDA     v6, [c_10]
  %assign i 0
  %rep 4
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 48 + i*32 + j*VSZ]
        LDU     v2, [rdi + 16 + j*VSZ]          ; bits 2i and 2i+1 of these bytes
        SHIFT   psrlw, v1, v0, 4
        PAND    v0, v0, v7
        PAND    v1, v1, v7
      %if i < 2                                 ; bit 2i to bit 4
        SHIFT   psllw, v3, v2, 4 - 2*i
      %elif i == 2
        LDA     v3, v2
      %else
        SHIFT   psrlw, v3, v2, 2*i - 4
      %endif
      %if i < 2                                 ; bit 2i+1 to bit 4
        SHIFT   psllw, v2, v2, 3 - 2*i
      %else
        SHIFT   psrlw, v2, v2, 2*i - 3
      %endif
        PAND    v3, v3, v6
        PAND    v2, v2, v6
        POR     v0, v0, v3
        POR     v1, v1, v2
        STA     [rsi + i*64 + j*VSZ], v0
        STA     [rsi + i*64 + 32 + j*VSZ], v1
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 176
        add     rsi, 256
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        VRET

; Q2_K: sixteen 4-bit scales, each with a 4-bit offset above it, 64 bytes of bit
; pairs, d, dmin.
KN(unpack_q2k):
.block:
        LDU     xmm0, [rdi]
        SHIFT   psrlw, xmm1, xmm0, 4
        PAND    xmm0, xmm0, [c_0f]
        PAND    xmm1, xmm1, [c_0f]
        STORE_WIDE 0, rdx+DS_SC, 2
        STORE_WIDE 1, rdx+DS_OFF, 2
        HALF    0, [rdi+80]
        STSS    [rdx+DS_D], xmm0
        HALF    0, [rdi+82]
        STSS    [rdx+DS_DM], xmm0
        LDA     v7, [c_03]
  %assign i 0
  %rep 2                                        ; 128 weights: bits 0-1 of 32 bytes, then bits 2-3 ...
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 16 + i*32 + j*VSZ]
      %assign n 0
      %rep 4
        SHIFT   psrlw, v1, v0, 2*n
        PAND    v1, v1, v7
        STA     [rsi + i*128 + n*32 + j*VSZ], v1
        %assign n n+1
      %endrep
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 84
        add     rsi, 256
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        VRET

; Q3_K: 32 bytes of third bits, 64 bytes of bit pairs, sixteen 6-bit scales in 12
; bytes, d.  value = d * (scale - 32) * (w - 4), so off = scale - 32 and dm = 4 d.
KN(unpack_q3k):
.block:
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
        LDA     xmm1, xmm0
        STORE_WIDE 0, rdx+DS_SC, 2
        STORE_WIDE 1, rdx+DS_OFF, 2
        HALF    0, [rdi+108]
        STSS    [rdx+DS_D], xmm0
        MULSS   xmm0, xmm0, [c_4f]
        STSS    [rdx+DS_DM], xmm0
        LDA     v7, [c_03]
        LDA     v6, [c_04]
  %assign i 0
  %rep 2
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + 32 + i*32 + j*VSZ]
        LDU     v2, [rdi + j*VSZ]
      %assign n 0
      %rep 4
        SHIFT   psrlw, v1, v0, 2*n
        PAND    v1, v1, v7
        %assign b 4*i + n                       ; bit b goes to bit 2
        %if b < 2
        SHIFT   psllw, v3, v2, 2 - b
        %else
        SHIFT   psrlw, v3, v2, b - 2
        %endif
        PAND    v3, v3, v6
        POR     v1, v1, v3
        STA     [rsi + i*128 + n*32 + j*VSZ], v1
        %assign n n+1
      %endrep
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 110
        add     rsi, 256
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        VRET

; Q6_K: 128 bytes of low nibbles, 64 bytes of upper bit pairs, sixteen 8-bit
; scales, d.  value = d * scale * (w - 32), so off = scale and dm = 32 d.
KN(unpack_q6k):
.block:
        LDU     xmm0, [rdi+192]
        LDA     xmm1, xmm0
        STORE_WIDE 0, rdx+DS_SC, 2
        STORE_WIDE 1, rdx+DS_OFF, 2
        HALF    0, [rdi+208]
        STSS    [rdx+DS_D], xmm0
        MULSS   xmm0, xmm0, [c_32f]
        STSS    [rdx+DS_DM], xmm0
        LDA     v7, [c_0f]
        LDA     v6, [c_30]
  %assign i 0
  %rep 2                                        ; 128 weights
    %assign j 0
    %rep 32/VSZ
        LDU     v0, [rdi + i*64 + j*VSZ]
        LDU     v1, [rdi + i*64 + 32 + j*VSZ]
        LDU     v2, [rdi + 128 + i*32 + j*VSZ]
        PAND    v3, v0, v7
        SHIFT   psllw, v4, v2, 4
        PAND    v4, v4, v6
        POR     v3, v3, v4
        STA     [rsi + i*128 + j*VSZ], v3
        PAND    v3, v1, v7
        SHIFT   psllw, v4, v2, 2
        PAND    v4, v4, v6
        POR     v3, v3, v4
        STA     [rsi + i*128 + 32 + j*VSZ], v3
        SHIFT   psrlw, v0, v0, 4
        PAND    v0, v0, v7
        PAND    v4, v2, v6
        POR     v0, v0, v4
        STA     [rsi + i*128 + 64 + j*VSZ], v0
        SHIFT   psrlw, v1, v1, 4
        PAND    v1, v1, v7
        SHIFT   psrlw, v2, v2, 2
        PAND    v2, v2, v6
        POR     v1, v1, v2
        STA     [rsi + i*128 + 96 + j*VSZ], v1
      %assign j j+1
    %endrep
    %assign i i+1
  %endrep
        add     rdi, 210
        add     rsi, 256
        add     rdx, DS_SIZE
        dec     ecx
        jnz     .block
        VRET

KN(unpack_q8_0):                                ; d, 32 signed bytes
.block:
        B_HEAD  0
        LDU     xmm0, [rdi+2]
        LDU     xmm1, [rdi+18]
        STA     [rsi], xmm0
        STA     [rsi+16], xmm1
        add     rdi, 34
        add     rsi, 32
        add     rdx, 8
        dec     ecx
        jnz     .block
        VRET

KN(unpack_q4_0):                                ; value = d * w
        UNPACK_4 0
KN(unpack_q4_1):                                ; value = d * w + m
        UNPACK_4 8
KN(unpack_q5_0):
        UNPACK_5 0
KN(unpack_q5_1):
        UNPACK_5 16

KN(unpack_f32):
.unit:
  %assign i 0
  %rep 64/VSZ
        LDU     v0, [rdi + i]
        STA     [rsi + i], v0
    %assign i i+VSZ
  %endrep
        add     rdi, 64
        add     rsi, 64
        dec     ecx
        jnz     .unit
        VRET

KN(unpack_bf16):                                ; the upper half of a float
  %if AVX == 0
        pxor    xmm2, xmm2
  %endif
.unit:
  %if AVX
        vpmovzxwd ymm0, [rdi]
        vpmovzxwd ymm1, [rdi+16]
        vpslld  ymm0, ymm0, 16
        vpslld  ymm1, ymm1, 16
        vmovdqa [rsi], ymm0
        vmovdqa [rsi+32], ymm1
  %else
    %assign i 0
    %rep 2
        movdqu  xmm0, [rdi + i]
        movdqa  xmm1, xmm2
        movdqa  xmm3, xmm2
        punpcklwd xmm1, xmm0
        punpckhwd xmm3, xmm0
        movdqa  [rsi + 2*i], xmm1
        movdqa  [rsi + 2*i + 16], xmm3
      %assign i i+16
    %endrep
  %endif
        add     rdi, 32
        add     rsi, 64
        dec     ecx
        jnz     .unit
        VRET

KN(unpack_f16):
  %if AVX == 0
        movdqa  xmm7, [c_h_abs]
        movdqa  xmm6, [c_h_exp]
        pxor    xmm5, xmm5
  %endif
.unit:
  %if AVX
        vcvtph2ps ymm0, [rdi]
        vcvtph2ps ymm1, [rdi+16]
        vmovaps [rsi], ymm0
        vmovaps [rsi+32], ymm1
  %else                                         ; as H2F, four at a time
    %assign i 0
    %rep 4
        movq    xmm0, [rdi + i]
        punpcklwd xmm0, xmm5
        movdqa  xmm1, xmm0
        pand    xmm0, xmm7                      ; without the sign
        pxor    xmm1, xmm0
        pslld   xmm1, 16                        ; the sign in its new place
        movdqa  xmm2, xmm0
        pand    xmm2, xmm6
        pcmpeqd xmm2, xmm5                      ; all ones where the exponent is 0
        cvtdq2ps xmm3, xmm0
        mulps   xmm3, [c_h_tiny]
        pslld   xmm0, 13
        paddd   xmm0, [c_h_bias]
        pand    xmm3, xmm2
        pandn   xmm2, xmm0
        por     xmm2, xmm3
        por     xmm2, xmm1
        movdqa  [rsi + 2*i], xmm2
      %assign i i+8
    %endrep
  %endif
        add     rdi, 32
        add     rsi, 64
        dec     ecx
        jnz     .unit
        VRET

; ---- one row of weights times 4 or 1 columns --------------------------
; rdi = unpacked weights, rsi = their scales, edx = units, columns at rcx r8 r9 r10
; (K: blocks XB_*, F: floats, B and O: bytes, with r11 = distance to their records)
; -> xmm0 = the products (four, or one)

section .rdata
        align   32, db 0
KN(sc_shuf):                                    ; picks the scale of each group of 16 weights
  %if AVX
    %assign i 0
    %rep 4
        times 8 db 4*i, 4*i+1
        times 8 db 4*i+2, 4*i+3
      %assign i i+1
    %endrep
  %else
    %assign i 0
    %rep 8
        times 8 db 2*i, 2*i+1
      %assign i i+1
    %endrep
  %endif
section .text

KN(tile_k4):
        TILE_K  4
KN(tile_k1):
        TILE_K  1
KN(tile_b4):
        TILE_B  4, 0
KN(tile_b1):
        TILE_B  1, 0
KN(tile_o4):
        TILE_B  4, 1
KN(tile_o1):
        TILE_B  1, 1
KN(tile_f4):
        TILE_F  4
KN(tile_f1):
        TILE_F  1
