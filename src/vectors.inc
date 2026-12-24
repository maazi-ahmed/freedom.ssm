; ======================================================================
; vectors.inc - simple loops over vectors of floats, for both kinds of
;               processor.  n is rounded up: a vector has room up to the
;               next multiple of 16, and what is beyond n does not matter.
; ======================================================================

; rdi = vector, ecx = n -> xmm0 = the sum of its squares; needs zeros beyond n
KN(sumsq):
        ZERO    v0, v1
.next:
        LDA     v2, [rdi]
        LDA     v3, [rdi+VSZ]
        FMA3    v0, v2, v2, v4
        FMA3    v1, v3, v3, v5
        add     rdi, 2*VSZ
        sub     ecx, 2*VFL
        ja      .next
        ADDPS   v0, v0, v1
        HSUM    0, 1
        VRET

; rdi = vector, ecx = n -> xmm0 = the sum; needs zeros beyond n
KN(total):
        ZERO    v0
.next:
        ADDPS   v0, v0, [rdi]
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        HSUM    0, 1
        VRET

; rdi = (rsi + xmm1) * xmm0, ecx = n
KN(shifted):
        BC4R    2, 0
        BC4R    3, 1
.next:
        ADDPS   v0, v3, [rsi]
        MULPS   v0, v0, v2
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; rdi *= rsi (any address), ecx = n
KN(mulv):
        LDU     v0, [rsi]
        MULPS   v0, v0, [rdi]
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      KN(mulv)
        VRET

; rdi = H (rsi * rdx), ecx = n: H is the transform of Walsh and Hadamard, without its scale, of
; every r8d numbers; r8d is a power of 2, and n a multiple of it.  rsi: any address, may be rdi
KN(fold):
        push    rdi
        mov     eax, ecx
.next:
        LDU     v0, [rsi]
        MULPS   v0, v0, [rdx]
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        add     rdx, VSZ
        sub     eax, VFL
        ja      .next
        pop     rdi

; rdi = H rdi, ecx = n, r8d as above.  Every step makes a + b and a - b of all pairs of numbers
; at one distance: 1, 2, 4 ...
KN(fwht):
        cmp     r8d, 2
        jb      .ret
        xor     eax, eax
.step1:
        PSHUFD  v0, [rdi+rax*4], 0xA0
        PSHUFD  v1, [rdi+rax*4], 0xF5
        XORPS   v1, v1, [c_minus1]
        ADDPS   v0, v0, v1
        STA     [rdi+rax*4], v0
        add     eax, VFL
        cmp     eax, ecx
        jb      .step1
        cmp     r8d, 4
        jb      .ret
        xor     eax, eax
.step2:
        PSHUFD  v0, [rdi+rax*4], 0x44
        PSHUFD  v1, [rdi+rax*4], 0xEE
        XORPS   v1, v1, [c_minus2]
        ADDPS   v0, v0, v1
        STA     [rdi+rax*4], v0
        add     eax, VFL
        cmp     eax, ecx
        jb      .step2
  %if AVX
        cmp     r8d, 8
        jb      .ret
        xor     eax, eax
.step4:
        vbroadcastf128 ymm0, [rdi+rax*4]
        vbroadcastf128 ymm1, [rdi+rax*4+16]
        vxorps  ymm1, ymm1, [c_minus4]
        vaddps  ymm0, ymm0, ymm1
        vmovaps [rdi+rax*4], ymm0
        add     eax, 8
        cmp     eax, ecx
        jb      .step4
  %endif
        mov     r9d, VFL                        ; the distance, from here on whole vectors
.step:
        cmp     r9d, r8d
        jae     .ret
        lea     r10, [r9*4]
        mov     rsi, rdi
        mov     eax, ecx
.pairs:
        mov     r11d, r9d
.pair:
        LDA     v0, [rsi]
        LDA     v1, [rsi+r10]
        SUBPS   v2, v0, v1
        ADDPS   v0, v0, v1
        STA     [rsi], v0
        STA     [rsi+r10], v2
        add     rsi, VSZ
        sub     r11d, VFL
        ja      .pair
        add     rsi, r10
        sub     eax, r9d
        sub     eax, r9d
        ja      .pairs
        add     r9d, r9d
        jmp     .step
.ret:
        VRET

; rdi += rsi (any address), ecx = n
KN(addv):
        LDU     v0, [rsi]
        ADDPS   v0, v0, [rdi]
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      KN(addv)
        VRET

; rdi += rsi * xmm0, ecx = n
KN(axpy):
        BC4R    2, 0
.next:
        LDA     v0, [rdi]
        FMA3    v0, v2, [rsi], v1
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; rdi += rsi * rdx, ecx = n
KN(madd3):
        LDA     v0, [rdi]
        LDA     v1, [rsi]
        FMA3    v0, v1, [rdx], v2
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        add     rdx, VSZ
        sub     ecx, VFL
        ja      KN(madd3)
        VRET

; A row of the matrix of a gated delta net:  s = s * r8;  s += rsi * ((xmm1 - s rsi) * xmm2)
; rdi = s, rsi = key, rdx = query, r8 = decay, ecx = n (multiple of 16) -> xmm0 = s rdx
KN(delta):
        ZERO    v3, v4
        xor     eax, eax
        shl     ecx, 2
.decay:
        LDA     v5, [rdi+rax]
        LDA     v6, [rdi+rax+VSZ]
        MULPS   v5, v5, [r8+rax]
        MULPS   v6, v6, [r8+rax+VSZ]
        STA     [rdi+rax], v5
        STA     [rdi+rax+VSZ], v6
        FMA3    v3, v5, [rsi+rax], v7
        FMA3    v4, v6, [rsi+rax+VSZ], v7
        add     eax, 2*VSZ
        cmp     eax, ecx
        jb      .decay
        ADDPS   v3, v3, v4
        HSUM    3, 4
        SUBSS   xmm1, xmm1, xmm3
        MULSS   xmm1, xmm1, xmm2
        BC4R    2, 1
        ZERO    v0, v1
        xor     eax, eax
.learn:
        LDA     v5, [rdi+rax]
        LDA     v6, [rdi+rax+VSZ]
        FMA3    v5, v2, [rsi+rax], v7
        FMA3    v6, v2, [rsi+rax+VSZ], v7
        STA     [rdi+rax], v5
        STA     [rdi+rax+VSZ], v6
        FMA3    v0, v5, [rdx+rax], v7
        FMA3    v1, v6, [rdx+rax+VSZ], v7
        add     eax, 2*VSZ
        cmp     eax, ecx
        jb      .learn
        ADDPS   v0, v0, v1
        HSUM    0, 1
        VRET

; The state of a channel of a Mamba layer:  s = s * xmm1 + rsi * xmm2
; rdi = s, rdx = c, ecx = n (multiple of 16) -> xmm0 = s c
KN(scan):
        BC4R    3, 1
        BC4R    4, 2
        ZERO    v0, v1
.next:
        LDA     v5, [rdi]
        LDA     v6, [rdi+VSZ]
        MULPS   v5, v5, v3
        MULPS   v6, v6, v3
        FMA3    v5, v4, [rsi], v7
        FMA3    v6, v4, [rsi+VSZ], v7
        STA     [rdi], v5
        STA     [rdi+VSZ], v6
        FMA3    v0, v5, [rdx], v7
        FMA3    v1, v6, [rdx+VSZ], v7
        add     rdi, 2*VSZ
        add     rsi, 2*VSZ
        add     rdx, 2*VSZ
        sub     ecx, 2*VFL
        ja      .next
        ADDPS   v0, v0, v1
        HSUM    0, 1
        VRET

; The older kind, where every float decays by itself:  s = s * e^(xmm1 * r8) + rsi * xmm2
; r8 = any address
KN(scan1):
        BC4R    5, 1
        BC4R    6, 2
        ZERO    v0
.next:
        LDU     v7, [r8]
        MULPS   v7, v7, v5
        EXPV    v7, v1, v2, v3
        MULPS   v7, v7, [rdi]
        FMA3    v7, v6, [rsi], v1
        STA     [rdi], v7
        FMA3    v0, v7, [rdx], v1
        add     rdi, VSZ
        add     rsi, VSZ
        add     rdx, VSZ
        add     r8, VSZ
        sub     ecx, VFL
        ja      .next
        HSUM    0, 1
        VRET

; rdi is held between xmm0 and xmm1, ecx = n
KN(clamp):
        BC4R    2, 0
        BC4R    3, 1
.next:
        MAXPS   v0, v2, [rdi]
        MINPS   v0, v0, v3
        STA     [rdi], v0
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; rdi[i] += xmm0 + i * xmm1, ecx = n
KN(ramp):
        BC4R    2, 0
        BC4R    3, 1
        MULPS   v0, v3, [c_0to7]
        ADDPS   v2, v2, v0
  %if AVX
        MULPS   v3, v3, [c_8f]
  %else
        MULPS   v3, v3, [c_4v]
  %endif
.next:
        ADDPS   v0, v2, [rdi]
        STA     [rdi], v0
        ADDPS   v2, v2, v3
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; rdi[i] -= xmm1 * |xmm0 + i|, ecx = n
KN(tent):
        BC4R    2, 0
        BC4R    3, 1
        ADDPS   v2, v2, [c_0to7]
.next:
        ANDPS   v0, v2, [c_abs]
        MULPS   v0, v0, v3
        LDA     v1, [rdi]
        SUBPS   v1, v1, v0
        STA     [rdi], v1
  %if AVX
        ADDPS   v2, v2, [c_8f]
  %else
        ADDPS   v2, v2, [c_4v]
  %endif
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; Rotary position for neighbours: pair i is made of elements 2i and 2i+1.
; rdi = vector, rsi = cosines, each twice; rdx = sines, each twice, the first
; one with a minus; ecx = n (multiple of 8)
KN(rope2):
        LDA     v0, [rdi]
        PSHUFD  v1, v0, 0xB1
        MULPS   v0, v0, [rsi]
        FMA3    v0, v1, [rdx], v2
        STA     [rdi], v0
        add     rdi, VSZ
        add     rsi, VSZ
        add     rdx, VSZ
        sub     ecx, VFL
        ja      KN(rope2)
        VRET

; ---- activations: rdi in place, ecx = n --------------------------------

%macro ACT 2                            ; name, 1 = the result is multiplied with rsi
KN(%1):
        LDA     v4, [rdi]
        ACT_BODY
  %if %2
        MULPS   v4, v4, [rsi]
  %endif
        STA     [rdi], v4
        add     rdi, VSZ
  %if %2
        add     rsi, VSZ
  %endif
        sub     ecx, VFL
        ja      KN(%1)
        VRET
%endmacro

%macro ACT_BODY 0                       ; x / (1 + e^-x)
        XORPS   v0, v4, [c_sign]
        EXPV    v0, v1, v2, v3
        ADDPS   v0, v0, [c_one]
        DIVPS   v4, v4, v0
%endmacro
        ACT     silu, 0
        ACT     silu_mul, 1
%unmacro ACT_BODY 0
%macro ACT_BODY 0                       ; as gelu_mul
        MULPS   v0, v4, v4
        MULPS   v0, v0, [c_gelu_b]
        ADDPS   v0, v0, [c_gelu_a]
        MULPS   v0, v0, v4
        XORPS   v0, v0, [c_sign]
        EXPV    v0, v1, v2, v3
        ADDPS   v0, v0, [c_one]
        DIVPS   v4, v4, v0
%endmacro
        ACT     gelu, 0
%unmacro ACT_BODY 0
%macro ACT_BODY 0                       ; the exact one: max(x, 0) - |x|/2 erfc(|x| / sqrt(2)), where
        MULPS   v0, v4, v4              ; erfc(z) = e^(-z^2) (c1 t + ... + c5 t^5) and t = 1 / (1 + p z)
        MULPS   v0, v0, [c_half_neg]
        EXPV    v0, v1, v2, v3
        ANDPS   v5, v4, [c_abs]
        MULPS   v0, v0, v5
        MULPS   v1, v5, [c_erf_p]
        ADDPS   v1, v1, [c_one]
        LDA     v2, [c_one]
        DIVPS   v2, v2, v1
        MULPS   v0, v0, v2
        LDA     v1, [c_erf5]
        HORNER  v1, v2, [c_erf4]
        HORNER  v1, v2, [c_erf3]
        HORNER  v1, v2, [c_erf2]
        HORNER  v1, v2, [c_erf1]
        MULPS   v0, v0, v1
        ZERO    v3
        MAXPS   v4, v4, v3
        SUBPS   v4, v4, v0
%endmacro
        ACT     gelu_erf, 0
%unmacro ACT_BODY 0
%macro ACT_BODY 0
        ZERO    v0
        MAXPS   v4, v4, v0
%endmacro
        ACT     relu, 0
        ACT     relu_mul, 1
%unmacro ACT_BODY 0
%macro ACT_BODY 0
        ZERO    v0
        MAXPS   v4, v4, v0
        MULPS   v4, v4, v4
%endmacro
        ACT     relu2, 0
%unmacro ACT_BODY 0
%macro ACT_BODY 0                       ; 1 / (1 + e^-x)
        XORPS   v0, v4, [c_sign]
        EXPV    v0, v1, v2, v3
        ADDPS   v0, v0, [c_one]
        LDA     v4, [c_one]
        DIVPS   v4, v4, v0
%endmacro
        ACT     sigmoid, 0
%unmacro ACT_BODY 0
%macro ACT_BODY 0
        EXPV    v4, v1, v2, v3
%endmacro
        ACT     exp, 0
%unmacro ACT_BODY 0
%macro ACT_BODY 0                       ; log(1 + e^x) = max(x, 0) + log(1 + e^-|x|)
        ANDPS   v0, v4, [c_abs]
        XORPS   v0, v0, [c_sign]
        EXPV    v0, v1, v2, v3
        ZERO    v5
        MAXPS   v5, v5, v4
        ; log(1+z) for z in 0..1 = 2 atanh(z / (2 + z))
        ADDPS   v1, v0, [c_two_f]
        DIVPS   v0, v0, v1
        MULPS   v1, v0, v0
        LDA     v2, [c_at4]
        HORNER  v2, v1, [c_at3]
        HORNER  v2, v1, [c_at2]
        HORNER  v2, v1, [c_at1]
        HORNER  v2, v1, [c_two_f]
        MULPS   v0, v0, v2
        ADDPS   v4, v0, v5
%endmacro
        ACT     softplus, 0
%unmacro ACT_BODY 0
%unmacro ACT 2

; rdi = xmm0 * tanh(rdi * xmm1), ecx = n
KN(tanhs):
        BC4R    6, 0
        BC4R    7, 1
.next:
        MULPS   v4, v7, [rdi]
        ADDPS   v0, v4, v4                      ; tanh x = 1 - 2 / (e^2x + 1)
        EXPV    v0, v1, v2, v3
        ADDPS   v0, v0, [c_one]
        LDA     v1, [c_two_f]
        DIVPS   v1, v1, v0
        LDA     v0, [c_one]
        SUBPS   v0, v0, v1
        MULPS   v0, v0, v6
        STA     [rdi], v0
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET

; xIELU: rdi in place, ecx = n, rsi = its four numbers: alpha for x < 0, alpha for x > 0, beta, -eps
KN(xielu):
        BC4     v6, [rsi+8]
.next:
        LDA     v4, [rdi]
        BC4     v0, [rsi+12]
        MINPS   v0, v0, v4
        EXPV    v0, v1, v2, v3
        SUBPS   v0, v0, [c_one]
        SUBPS   v0, v0, v4                      ; e^x - 1 - x
        BC4     v1, [rsi]
        MULPS   v0, v0, v1
        BC4     v1, [rsi+4]
        MULPS   v1, v1, v4
        MULPS   v1, v1, v4                      ; for x > 0: alpha x^2
        ZERO    v2
  %if AVX
        vcmpps  ymm2, ymm2, ymm4, 1             ; ones where 0 < x
        vblendvps ymm0, ymm0, ymm1, ymm2
  %else
        cmpps   xmm2, xmm4, 1
        andps   xmm1, xmm2
        andnps  xmm2, xmm0
        movaps  xmm0, xmm2
        orps    xmm0, xmm1
  %endif
        FMA3    v0, v4, v6, v1
        STA     [rdi], v0
        add     rdi, VSZ
        sub     ecx, VFL
        ja      .next
        VRET
