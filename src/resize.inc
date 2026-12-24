; ======================================================================
; resize.inc - the size a model wants, as part of image.asm: Pillow's
;              resampling (bilinear and bicubic, whole numbers with 22
;              bits behind the point), padding, and the pixels as floats.
;              The same numbers as llama.cpp's tools/mtmd makes.
; ======================================================================

RS_BILINEAR     equ 0
RS_BICUBIC      equ 1
RS_TORCH        equ 4                   ; with it: weights of 16 bits, as torchvision has them
RS_BITS         equ 22

PAD_NONE        equ 0                   ; the picture takes the whole size
PAD_CEIL        equ 1                   ; it keeps its proportions, rounded up, in the middle
PAD_NEAREST     equ 2                   ; ... rounded to the nearest

section .rdata
        align   8, db 0
rs_half:        dq 0.5
rs_one:         dq 1.0
rs_two:         dq 2.0
rs_cubic_a:     dq 1.5
rs_cubic_b:     dq 2.5
rs_five:        dq 5.0
rs_eight:       dq 8.0
rs_four:        dq 4.0
rs_minus_half:  dq -0.5
rs_nan_off:     dq 0x7FFFFFFFFFFFFFFF
rs_f255:        dd 255.0
rs_fhalf:       dd 0.5
rs_zero_f:      dd 0.0

section CODE

; rs_filter: xmm0 = distance, edi = RS_* -> xmm0 = weight.  Changes xmm1
rs_filter:
        movq    rax, xmm0
        btr     rax, 63
        movq    xmm0, rax               ; |x|
        test    edi, 3
        jnz     .cubic
        comisd  xmm0, [rs_one]
        jae     .none
        movsd   xmm1, [rs_one]
        subsd   xmm1, xmm0
        movsd   xmm0, xmm1
        ret
.cubic:                                 ; with a = -0.5
        comisd  xmm0, [rs_one]
        jae     .outer
        movsd   xmm1, [rs_cubic_a]
        mulsd   xmm1, xmm0
        subsd   xmm1, [rs_cubic_b]
        mulsd   xmm1, xmm0
        mulsd   xmm1, xmm0
        addsd   xmm1, [rs_one]
        movsd   xmm0, xmm1
        ret
.outer:
        comisd  xmm0, [rs_two]
        jae     .none
        movsd   xmm1, xmm0
        subsd   xmm1, [rs_five]
        mulsd   xmm1, xmm0
        addsd   xmm1, [rs_eight]
        mulsd   xmm1, xmm0
        subsd   xmm1, [rs_four]
        mulsd   xmm1, [rs_minus_half]
        movsd   xmm0, xmm1
        ret
.none:
        xorps   xmm0, xmm0
        ret

struc RW                                ; the weights of one direction
  .ksize        resd 1
  .out          resd 1
  .bounds       resq 1                  ; for every result: first sample, how many
  .weights      resq 1                  ; ksize for every result
endstruc

; edi = samples there are, esi = wanted, edx = RS_*, rcx = RW to fill
rs_weights:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 64
        ; [rsp] scale, [rsp+8] filterscale, [rsp+16] support, [rsp+24] doubles, [rsp+32] sum,
        ; [rsp+40] center, [rsp+48] step of the filter
        mov     r12d, edi               ; in
        mov     r13d, esi               ; out
        mov     r14d, edx
        mov     r15, rcx
        cvtsi2sd xmm0, r12
        cvtsi2sd xmm1, r13
        divsd   xmm0, xmm1
        movsd   [rsp], xmm0
        maxsd   xmm0, [rs_one]
        movsd   [rsp+8], xmm0
        test    r14d, 3
        jz      .support
        addsd   xmm0, xmm0
.support:
        movsd   [rsp+16], xmm0
        cvttsd2si eax, xmm0
        cvtsi2sd xmm1, eax
        comisd  xmm1, xmm0
        jae     .ceiled
        inc     eax
.ceiled:
        lea     ebx, [rax*2+1]          ; weights for a result
        mov     [r15+RW.ksize], ebx
        mov     [r15+RW.out], r13d
        mov     edi, r13d
        shl     rdi, 3
        call    plat_alloc
        mov     [r15+RW.bounds], rax
        mov     eax, ebx
        imul    rax, r13
        mov     rdi, rax
        shl     rdi, 2
        add     rdi, 64
        call    plat_alloc
        mov     [r15+RW.weights], rax
        mov     eax, ebx
        imul    rax, r13
        mov     rdi, rax
        shl     rdi, 3
        call    plat_alloc
        mov     [rsp+24], rax

        xor     ebp, ebp                ; result
.result:
        cvtsi2sd xmm0, rbp
        addsd   xmm0, [rs_half]
        mulsd   xmm0, [rsp]
        movsd   [rsp+40], xmm0
        movsd   xmm1, [rs_one]
        divsd   xmm1, [rsp+8]
        movsd   [rsp+48], xmm1
        movsd   xmm1, xmm0
        subsd   xmm1, [rsp+16]
        addsd   xmm1, [rs_half]
        cvttsd2si r8d, xmm1             ; first sample
        xor     eax, eax
        test    r8d, r8d
        cmovs   r8d, eax
        addsd   xmm0, [rsp+16]
        addsd   xmm0, [rs_half]
        cvttsd2si r9d, xmm0
        cmp     r9d, r12d
        cmovg   r9d, r12d
        sub     r9d, r8d                ; how many
        mov     rax, [r15+RW.bounds]
        mov     [rax+rbp*8], r8d
        mov     [rax+rbp*8+4], r9d
        mov     eax, ebx
        imul    rax, rbp
        mov     rsi, [rsp+24]
        lea     rsi, [rsi+rax*8]        ; its weights
        xorps   xmm2, xmm2
        movsd   [rsp+32], xmm2
        xor     ecx, ecx
.sample:
        cmp     ecx, r9d
        jge     .summed
        lea     eax, [rcx+r8]
        cvtsi2sd xmm0, eax
        subsd   xmm0, [rsp+40]
        addsd   xmm0, [rs_half]
        mulsd   xmm0, [rsp+48]
        mov     edi, r14d
        call    rs_filter
        movsd   [rsi+rcx*8], xmm0
        addsd   xmm0, [rsp+32]
        movsd   [rsp+32], xmm0
        inc     ecx
        jmp     .sample
.summed:
        movsd   xmm0, [rsp+32]
        xorps   xmm1, xmm1
        ucomisd xmm0, xmm1
        je      .result_next
        xor     ecx, ecx
.share:
        cmp     ecx, r9d
        jge     .result_next
        movsd   xmm1, [rsi+rcx*8]
        divsd   xmm1, xmm0
        movsd   [rsi+rcx*8], xmm1
        inc     ecx
        jmp     .share
.result_next:
        inc     ebp
        cmp     ebp, r13d
        jb      .result

        ; ---- to whole numbers: with RS_BITS behind the point, or as many as 16 bits hold
        mov     eax, ebx
        imul    rax, r13
        mov     r8, rax                 ; all weights
        mov     r9d, RS_BITS
        test    r14d, RS_TORCH
        jz      .precision
        mov     rsi, [rsp+24]
        xorps   xmm0, xmm0              ; the largest
        xor     ecx, ecx
.largest:
        maxsd   xmm0, [rsi+rcx*8]
        inc     rcx
        cmp     rcx, r8
        jb      .largest
        xor     r9d, r9d
.more_bits:
        cmp     r9d, RS_BITS
        jae     .precision
        lea     ecx, [r9+1]
        mov     eax, 1
        shl     eax, cl
        cvtsi2sd xmm1, eax
        mulsd   xmm1, xmm0
        addsd   xmm1, [rs_half]
        cvttsd2si eax, xmm1
        cmp     eax, 1 << 15
        jge     .precision
        inc     r9d
        jmp     .more_bits
.precision:
        mov     ecx, r9d
        mov     eax, 1
        shl     eax, cl
        cvtsi2sd xmm2, eax              ; one
        mov     ecx, RS_BITS
        sub     ecx, r9d                ; back to RS_BITS
        mov     rsi, [rsp+24]
        mov     rdi, [r15+RW.weights]
        xor     edx, edx
.whole:
        movsd   xmm0, [rsi+rdx*8]
        movsd   xmm1, [rs_half]
        xorps   xmm3, xmm3
        comisd  xmm0, xmm3
        jae     .plus
        movsd   xmm1, [rs_minus_half]
.plus:
        mulsd   xmm0, xmm2
        addsd   xmm0, xmm1
        cvttsd2si eax, xmm0
        shl     eax, cl
        mov     [rdi+rdx*4], eax
        inc     rdx
        cmp     rdx, r8
        jb      .whole
        mov     rdi, [rsp+24]
        call    plat_free
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

rs_weights_free:                        ; rdi = RW
        push    rbx
        mov     rbx, rdi
        mov     rdi, [rbx+RW.bounds]
        call    plat_free
        mov     rdi, [rbx+RW.weights]
        call    plat_free
        pop     rbx
        ret

%macro RS_CLIP 1                        ; a sum with its half -> a byte in %1
        sar     %1, RS_BITS
        cmp     %1, 255
        jbe     %%ok
        sar     %1, 31
        not     %1
        and     %1, 255
  %%ok:
%endmacro

; rdi = result, rsi = samples, rdx = RW, ecx = rows, r8d = samples of a row (pixels)
rs_across:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, rdx
        imul    r8d, r8d, 3             ; bytes of a row
.row:
        push    rcx
        xor     r13d, r13d              ; result
.result:
        mov     rax, [r15+RW.bounds]
        mov     r9d, [rax+r13*8]        ; first
        mov     r10d, [rax+r13*8+4]     ; how many
        mov     eax, [r15+RW.ksize]
        imul    rax, r13
        mov     r11, [r15+RW.weights]
        lea     r11, [r11+rax*4]
        lea     r9d, [r9+r9*2]
        add     r9, rsi
        mov     ebx, 1 << (RS_BITS-1)
        mov     ebp, ebx
        mov     r12d, ebx
        xor     ecx, ecx
.sample:
        cmp     ecx, r10d
        jge     .done
        mov     r14d, [r11+rcx*4]
        movzx   eax, byte [r9]
        imul    eax, r14d
        add     ebx, eax
        movzx   eax, byte [r9+1]
        imul    eax, r14d
        add     ebp, eax
        movzx   eax, byte [r9+2]
        imul    eax, r14d
        add     r12d, eax
        add     r9, 3
        inc     ecx
        jmp     .sample
.done:
        RS_CLIP ebx
        RS_CLIP ebp
        RS_CLIP r12d
        mov     [rdi], bl
        mov     [rdi+1], bpl
        mov     [rdi+2], r12b
        add     rdi, 3
        inc     r13d
        cmp     r13d, [r15+RW.out]
        jb      .result
        add     rsi, r8
        pop     rcx
        dec     ecx
        jnz     .row
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = result, rsi = samples, rdx = RW, ecx = bytes of a row
rs_down:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, rdx
        mov     r14d, ecx
        mov     r12, rdi
        mov     r13, rsi
        lea     edi, [rcx*4+64]
        call    plat_alloc
        mov     rbp, rax                ; sums of a row
        xor     ebx, ebx                ; result row
.result:
        mov     rdi, rbp
        mov     eax, 1 << (RS_BITS-1)
        mov     ecx, r14d
        rep     stosd
        mov     rax, [r15+RW.bounds]
        mov     r9d, [rax+rbx*8]        ; first row
        mov     r10d, [rax+rbx*8+4]     ; how many
        mov     eax, [r15+RW.ksize]
        imul    rax, rbx
        mov     r11, [r15+RW.weights]
        lea     r11, [r11+rax*4]
        imul    r9, r14
        add     r9, r13                 ; the first row
        xor     ecx, ecx
.row:
        cmp     ecx, r10d
        jge     .summed
        mov     r8d, [r11+rcx*4]
        xor     edx, edx
.add:
        movzx   eax, byte [r9+rdx]
        imul    eax, r8d
        add     [rbp+rdx*4], eax
        inc     edx
        cmp     edx, r14d
        jb      .add
        add     r9, r14
        inc     ecx
        jmp     .row
.summed:
        xor     edx, edx
.byte:
        mov     eax, [rbp+rdx*4]
        RS_CLIP eax
        mov     [r12+rdx], al
        inc     edx
        cmp     edx, r14d
        jb      .byte
        add     r12, r14
        inc     ebx
        cmp     ebx, [r15+RW.out]
        jb      .result
        mov     rdi, rbp
        call    plat_free
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = PIC, rsi = result PIC with its w and h set (pix is made here), edx = RS_*
pic_resize:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 64
        ; [rsp] RW, [rsp+32] the picture between the two directions
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, edx
        mov     eax, [r13+PIC.w]
        mov     ecx, [r13+PIC.h]
        imul    rax, rcx
        lea     rdi, [rax+rax*2+64]
        call    plat_alloc
        mov     [r13+PIC.pix], rax
        mov     rbx, [r12+PIC.pix]      ; what the second direction reads
        mov     qword [rsp+32], 0
        mov     eax, [r12+PIC.w]
        cmp     eax, [r13+PIC.w]
        je      .high
        mov     edi, eax
        mov     esi, [r13+PIC.w]
        mov     edx, r14d
        mov     rcx, rsp
        call    rs_weights
        mov     rbp, [r13+PIC.pix]      ; straight to the end if that is all
        mov     eax, [r12+PIC.h]
        cmp     eax, [r13+PIC.h]
        je      .across
        mov     eax, [r13+PIC.w]
        mov     ecx, [r12+PIC.h]
        imul    rax, rcx
        lea     rdi, [rax+rax*2+64]
        call    plat_alloc
        mov     [rsp+32], rax
        mov     rbp, rax
.across:
        mov     rdi, rbp
        mov     rsi, rbx
        mov     rdx, rsp
        mov     ecx, [r12+PIC.h]
        mov     r8d, [r12+PIC.w]
        call    rs_across
        mov     rbx, rbp
        mov     rdi, rsp
        call    rs_weights_free
.high:
        mov     eax, [r12+PIC.h]
        cmp     eax, [r13+PIC.h]
        je      .same_height
        mov     edi, eax
        mov     esi, [r13+PIC.h]
        mov     edx, r14d
        mov     rcx, rsp
        call    rs_weights
        mov     rdi, [r13+PIC.pix]
        mov     rsi, rbx
        mov     rdx, rsp
        mov     ecx, [r13+PIC.w]
        lea     ecx, [rcx+rcx*2]
        call    rs_down
        mov     rdi, rsp
        call    rs_weights_free
        jmp     .done
.same_height:
        cmp     rbx, [r13+PIC.pix]
        je      .done
        cmp     qword [rsp+32], 0
        jne     .done                   ; (cannot be: the first direction wrote to the end then)
        mov     eax, [r13+PIC.w]
        mov     ecx, [r13+PIC.h]
        imul    rax, rcx
        lea     rcx, [rax+rax*2]
        mov     rdi, [r13+PIC.pix]
        mov     rsi, rbx
        rep     movsb
.done:
        mov     rdi, [rsp+32]
        test    rdi, rdi
        jz      .ret
        call    plat_free
.ret:
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14
        ret

; rdi = PIC, rsi = result PIC with its w and h set, edx = RS_*, ecx = PAD_*, r8d = the colour of the
; padding (red in the lowest byte)
pic_fit:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 32
        ; [rsp] a PIC for the resized picture
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, edx
        mov     ebx, ecx
        mov     r15d, r8d
        test    ebx, ebx
        jz      .direct
        mov     eax, [r13+PIC.w]        ; the same size stays as it is
        cmp     eax, [r12+PIC.w]
        jne     .padded
        mov     eax, [r13+PIC.h]
        cmp     eax, [r12+PIC.h]
        je      .direct
.padded:
        ; the scale is the smaller of the two, both as floats
        cvtsi2ss xmm0, dword [r13+PIC.w]
        cvtsi2ss xmm1, dword [r12+PIC.w]
        divss   xmm0, xmm1
        cvtsi2ss xmm2, dword [r13+PIC.h]
        cvtsi2ss xmm1, dword [r12+PIC.h]
        divss   xmm2, xmm1
        minss   xmm0, xmm2
        cvtsi2ss xmm1, dword [r12+PIC.w]
        mulss   xmm1, xmm0
        call    .whole
        cmp     eax, [r13+PIC.w]
        cmovg   eax, [r13+PIC.w]
        mov     [rsp+PIC.w], eax
        cvtsi2ss xmm1, dword [r12+PIC.h]
        mulss   xmm1, xmm0
        call    .whole
        cmp     eax, [r13+PIC.h]
        cmovg   eax, [r13+PIC.h]
        mov     [rsp+PIC.h], eax
        cmp     dword [rsp+PIC.w], 1    ; a very long picture would have no height left
        jl      .none
        cmp     dword [rsp+PIC.h], 1
        jl      .none
        mov     rdi, r12
        mov     rsi, rsp
        mov     edx, r14d
        call    pic_resize
        ; the whole size in the colour, then the picture into its middle
        mov     eax, [r13+PIC.w]
        mov     ecx, [r13+PIC.h]
        imul    rax, rcx
        mov     rbp, rax
        lea     rdi, [rax+rax*2+64]
        call    plat_alloc
        mov     [r13+PIC.pix], rax
        mov     rdi, rax
        mov     eax, r15d
        shr     eax, 16
.fill:
        mov     [rdi], r15w
        mov     [rdi+2], al
        add     rdi, 3
        dec     rbp
        jnz     .fill
        mov     eax, [r13+PIC.w]        ; where it goes: offset to the right
        sub     eax, [rsp+PIC.w]
        call    .half
        mov     r14d, eax
        mov     eax, [r13+PIC.h]        ; and down
        sub     eax, [rsp+PIC.h]
        call    .half
        mov     ecx, [r13+PIC.w]
        imul    rax, rcx
        add     rax, r14
        lea     rdi, [rax+rax*2]
        add     rdi, [r13+PIC.pix]
        mov     rsi, [rsp+PIC.pix]
        mov     edx, [rsp+PIC.h]
.copy:
        mov     ecx, [rsp+PIC.w]
        lea     ecx, [rcx+rcx*2]
        mov     rax, rdi
        rep     movsb
        mov     ecx, [r13+PIC.w]
        lea     ecx, [rcx+rcx*2]
        lea     rdi, [rax+rcx]
        dec     edx
        jnz     .copy
        mov     rdi, rsp
        call    pic_free
        jmp     .ret
.none:                                  ; nothing of the picture would be left: only the colour
        mov     eax, [r13+PIC.w]
        mov     ecx, [r13+PIC.h]
        imul    rax, rcx
        lea     rdi, [rax+rax*2+64]
        call    plat_alloc
        mov     [r13+PIC.pix], rax
        jmp     .ret
.direct:
        mov     rdi, r12
        mov     rsi, r13
        mov     edx, r14d
        call    pic_resize
.ret:
        add     rsp, 32
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.half:                                  ; eax / 2 as the padding asks
        cmp     ebx, PAD_NEAREST
        jne     .down
        inc     eax
.down:
        sar     eax, 1
        ret
.whole:                                 ; xmm1 rounded as the padding asks -> eax
        cvttss2si eax, xmm1
        cvtsi2ss xmm2, eax
        subss   xmm1, xmm2
        cmp     ebx, PAD_NEAREST
        je      .nearest
        comiss  xmm1, [rs_zero_f]
        jbe     .whole_done
        inc     eax
.whole_done:
        ret
.nearest:
        comiss  xmm1, [rs_fhalf]
        jb      .whole_done
        inc     eax
        ret

; The size of llama.cpp's "smart resize": both sides a multiple of the step, the number of pixels
; between the two limits, the proportions about kept.
; edi = width, esi = height, edx = step, ecx = fewest pixels (0 = no limit), r8d = most (0 = none),
; r9d = halves to the even number -> eax = width, edx = height
pic_size:
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebx, edi                ; width
        mov     ebp, esi                ; height
        mov     r12d, edx               ; step
        mov     r13d, ecx               ; fewest
        mov     r14d, r8d               ; most
        ; round both to the step first
        cvtsi2ss xmm0, ebx
        call    .round
        mov     r10d, eax               ; new width
        cvtsi2ss xmm0, ebp
        call    .round
        mov     r11d, eax               ; new height
        test    r14d, r14d
        jle     .not_over
        mov     eax, r11d
        imul    eax, r10d
        cmp     eax, r14d
        jle     .not_over
        cvtsi2ss xmm1, ebp              ; beta = root of height * width / most
        cvtsi2ss xmm2, ebx
        mulss   xmm1, xmm2
        cvtsi2ss xmm2, r14d
        divss   xmm1, xmm2
        sqrtss  xmm1, xmm1
        cvtsi2ss xmm0, ebp
        divss   xmm0, xmm1
        call    .floor
        mov     r11d, eax
        cvtsi2ss xmm0, ebx
        divss   xmm0, xmm1
        call    .floor
        mov     r10d, eax
        jmp     .limit
.not_over:
        test    r13d, r13d
        jle     .limit
        mov     eax, r11d
        imul    eax, r10d
        cmp     eax, r13d
        jge     .limit
        cvtsi2ss xmm2, ebp              ; beta = root of fewest / (height * width)
        cvtsi2ss xmm3, ebx
        mulss   xmm2, xmm3
        cvtsi2ss xmm1, r13d
        divss   xmm1, xmm2
        sqrtss  xmm1, xmm1
        cvtsi2ss xmm0, ebp
        mulss   xmm0, xmm1
        call    .ceil
        mov     r11d, eax
        cvtsi2ss xmm0, ebx
        mulss   xmm0, xmm1
        call    .ceil
        mov     r10d, eax
.limit:                                 ; the longer side gives way if both together are still too much
        test    r14d, r14d
        jle     .done
        movsxd  rax, r10d
        movsxd  rcx, r11d
        imul    rax, rcx
        movsxd  rcx, r14d
        cmp     rax, rcx
        jle     .done
        mov     ecx, r11d               ; the short one
        cmp     r10d, r11d
        jg      .wide
        mov     ecx, r10d
.wide:
        mov     eax, r14d
        xor     edx, edx
        div     ecx
        xor     edx, edx
        div     r12d
        imul    eax, r12d
        cmp     eax, r12d
        cmovl   eax, r12d
        cmp     r10d, r11d
        jg      .set_width
        mov     r11d, eax
        jmp     .done
.set_width:
        mov     r10d, eax
.done:
        mov     eax, r10d
        mov     edx, r11d
        RESTORE rbx, rbp, r12, r13, r14
        ret
.round:                                 ; xmm0 to a multiple of the step, one step at least -> eax
        cvtsi2ss xmm4, r12d
        divss   xmm0, xmm4
        test    r9d, r9d
        jz      .away
        cvtss2si eax, xmm0              ; to even
        jmp     .times
.away:
        cvttss2si eax, xmm0
        cvtsi2ss xmm4, eax
        subss   xmm0, xmm4
        comiss  xmm0, [rs_fhalf]
        jb      .times
        inc     eax
.times:
        imul    eax, r12d
        cmp     eax, r12d
        cmovl   eax, r12d
        ret
.floor:                                 ; -> eax, one step at least
        cvtsi2ss xmm4, r12d
        divss   xmm0, xmm4
        cvttss2si eax, xmm0
        imul    eax, r12d
        cmp     eax, r12d
        cmovl   eax, r12d
        ret
.ceil:
        cvtsi2ss xmm4, r12d
        divss   xmm0, xmm4
        cvttss2si eax, xmm0
        cvtsi2ss xmm4, eax
        comiss  xmm0, xmm4
        jbe     .ceiled
        inc     eax
.ceiled:
        imul    eax, r12d
        ret

; The pixels as floats, one colour after the other: (byte / 255 - mean) / deviation
; rdi = result (3 * w * h), rsi = PIC, rdx = 3 means, rcx = 3 deviations
pic_floats:
        SAVE    rbx, rbp, r12
        mov     r12, rdi
        mov     eax, [rsi+PIC.w]
        mov     ebx, [rsi+PIC.h]
        imul    rbx, rax                ; pixels
        mov     rbp, [rsi+PIC.pix]
        xor     r8d, r8d                ; colour
.colour:
        xor     r9d, r9d                ; pixel
        lea     r10, [rbp+r8]
.pixel:
        movzx   eax, byte [r10]
        cvtsi2ss xmm0, eax
        divss   xmm0, [rs_f255]
        subss   xmm0, [rdx+r8*4]
        divss   xmm0, [rcx+r8*4]
        movss   [r12+r9*4], xmm0
        add     r10, 3
        inc     r9
        cmp     r9, rbx
        jb      .pixel
        lea     r12, [r12+rbx*4]
        inc     r8d
        cmp     r8d, 3
        jb      .colour
        RESTORE rbx, rbp, r12
        ret
