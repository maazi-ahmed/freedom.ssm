; ======================================================================
; bmp.inc - Windows bitmaps, as part of image.asm: 1, 4, 8, 16, 24 and 32
;           bits, with a palette, with masks, and the run-length kinds.
; ======================================================================

section CODE

b_bad:
        PIC_BAIL "the BMP is damaged, or of a kind that is not read"
b_short:
        PIC_BAIL "the BMP is cut short"

bmp_read:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 64
        ; [rsp] red, green and blue mask, [rsp+12] bits, [rsp+16] packing, [rsp+20] top first,
        ; [rsp+24] bytes of a row in the file, [rsp+28] column, [rsp+32] line
        mov     r12, [r15+IC.data]
        mov     r13, [r15+IC.end]
        sub     r13, r12                ; bytes of the file
        cmp     r13, 26
        jb      b_short
        mov     ebx, [r12+14]           ; the header that describes the picture
        cmp     ebx, 12
        je      .core
        cmp     ebx, 40
        je      .info
        cmp     ebx, 52
        je      .info
        cmp     ebx, 56
        je      .info
        cmp     ebx, 108
        je      .info
        cmp     ebx, 124
        jne     b_bad
.info:
        lea     rax, [rbx+14]
        cmp     rax, r13
        ja      b_short
        mov     ecx, [r12+18]
        mov     edx, [r12+22]
        movzx   eax, word [r12+28]
        mov     [rsp+12], eax
        mov     eax, [r12+30]
        mov     [rsp+16], eax
        mov     ebp, [r12+46]           ; colours in the palette
        jmp     .sizes
.core:
        movzx   ecx, word [r12+18]
        movzx   edx, word [r12+20]
        movzx   eax, word [r12+24]
        mov     [rsp+12], eax
        mov     dword [rsp+16], 0
        xor     ebp, ebp
.sizes:
        mov     dword [rsp+20], 0
        test    edx, edx
        jns     .bottom_up
        neg     edx
        js      b_bad
        mov     dword [rsp+20], 1
.bottom_up:
        mov     eax, [rsp+12]
        cmp     eax, 32
        ja      b_bad
        mov     r8, 0x100000000 | 1<<24 | 1<<16 | 1<<8 | 1<<4 | 1<<1
        bt      r8, rax
        jnc     b_bad
        mov     r8d, [rsp+16]
        test    r8d, r8d
        jz      .packing_ok
        cmp     r8d, 3
        je      .masked
        ja      b_bad
        cmp     dword [rsp+20], 0       ; runs go from the bottom only
        jne     b_bad
        mov     r9d, 8
        cmp     r8d, 1
        je      .run_bits
        mov     r9d, 4
.run_bits:
        cmp     eax, r9d
        jne     b_bad
        jmp     .packing_ok
.masked:
        cmp     eax, 16
        je      .packing_ok
        cmp     eax, 32
        jne     b_bad
.packing_ok:
        call    pic_sized

        ; ---- masks of 16 and 32 bits
        mov     dword [rsp], 0x7C00
        mov     dword [rsp+4], 0x03E0
        mov     dword [rsp+8], 0x001F
        cmp     dword [rsp+12], 32
        jne     .defaults
        mov     dword [rsp], 0xFF0000
        mov     dword [rsp+4], 0x00FF00
        mov     dword [rsp+8], 0x0000FF
.defaults:
        lea     r14d, [rbx+14]          ; where the palette begins
        cmp     dword [rsp+16], 3
        jne     .masks_done
        cmp     r13, 14+40+12
        jb      b_short
        mov     eax, [r12+14+40]
        mov     [rsp], eax
        mov     eax, [r12+14+44]
        mov     [rsp+4], eax
        mov     eax, [r12+14+48]
        mov     [rsp+8], eax
        cmp     ebx, 40
        jne     .masks_done
        add     r14d, 12
.masks_done:
        ; ---- the palette, kept as red green blue
        cmp     dword [rsp+12], 8
        ja      .no_palette
        mov     eax, ebp
        test    eax, eax
        jnz     .counted
        mov     ecx, [rsp+12]
        mov     eax, 1
        shl     eax, cl
.counted:
        cmp     eax, 256
        jbe     .few
        mov     eax, 256
.few:
        mov     esi, 4                  ; bytes of an entry
        cmp     ebx, 12
        jne     .entry
        mov     esi, 3
.entry:
        xor     ecx, ecx
.colour:
        cmp     ecx, eax
        jae     .colours
        mov     edx, ecx
        imul    edx, esi
        add     edx, r14d               ; place of the entry
        lea     r8d, [rdx+3]
        mov     r9d, [r12+10]           ; the pixels begin here
        cmp     r8, r9
        ja      .colours
        cmp     r8, r13
        ja      .colours
        lea     r8d, [rcx+rcx*2]
        mov     r9b, [r12+rdx+2]
        mov     [r15+r8+IC.pal], r9b
        mov     r9b, [r12+rdx+1]
        mov     [r15+r8+IC.pal+1], r9b
        mov     r9b, [r12+rdx]
        mov     [r15+r8+IC.pal+2], r9b
        inc     ecx
        jmp     .colour
.colours:
        mov     [r15+IC.npal], ecx
.no_palette:
        mov     r14d, [r12+10]
        cmp     r14, r13
        ja      b_short
        cmp     dword [rsp+16], 1
        je      .runs
        cmp     dword [rsp+16], 2
        je      .runs

        ; ---- rows of pixels as they are
        mov     eax, [r15+IC.w]
        imul    eax, [rsp+12]
        lea     ecx, [rax+31]
        shr     ecx, 5
        shl     ecx, 2
        mov     [rsp+24], ecx
        add     eax, 7
        shr     eax, 3                  ; bytes of the last row that are needed
        mov     edx, [r15+IC.h]
        dec     edx
        imul    rdx, rcx
        add     rdx, rax
        add     rdx, r14
        cmp     rdx, r13
        ja      b_short
        xor     ebp, ebp                ; row of the file
.row:
        mov     eax, ebp
        cmp     dword [rsp+20], 0
        jne     .placed
        mov     eax, [r15+IC.h]
        dec     eax
        sub     eax, ebp
.placed:
        mov     ecx, [r15+IC.w]
        imul    rax, rcx
        lea     rdi, [rax+rax*2]
        mov     rax, [r15+IC.pic]
        add     rdi, [rax+PIC.pix]
        mov     eax, [rsp+24]
        imul    rax, rbp
        add     rax, r14
        lea     rsi, [r12+rax]
        xor     ebx, ebx                ; column
.pixel:
        mov     ecx, [rsp+12]
        cmp     ecx, 24
        je      .bgr
        cmp     ecx, 16
        je      .two_bytes
        cmp     ecx, 32
        je      .four_bytes
        ; an index, the first one in the highest bits
        mov     eax, ebx
        imul    eax, ecx
        mov     edx, eax
        shr     eax, 3
        movzx   eax, byte [rsi+rax]
        and     edx, 7
        add     edx, ecx
        neg     edx
        add     edx, 8
        mov     ecx, edx
        shr     eax, cl
        mov     ecx, [rsp+12]
        mov     edx, 1
        shl     edx, cl
        dec     edx
        and     eax, edx
        call    b_colour
        jmp     .next
.bgr:
        lea     eax, [rbx+rbx*2]
        mov     cl, [rsi+rax+2]
        mov     [rdi], cl
        mov     cl, [rsi+rax+1]
        mov     [rdi+1], cl
        mov     cl, [rsi+rax]
        mov     [rdi+2], cl
        jmp     .next
.two_bytes:
        movzx   eax, word [rsi+rbx*2]
        jmp     .split
.four_bytes:
        mov     eax, [rsi+rbx*4]
.split:
        mov     r8d, eax
        mov     edx, [rsp]
        call    b_part
        mov     [rdi], al
        mov     eax, r8d
        mov     edx, [rsp+4]
        call    b_part
        mov     [rdi+1], al
        mov     eax, r8d
        mov     edx, [rsp+8]
        call    b_part
        mov     [rdi+2], al
.next:
        add     rdi, 3
        inc     ebx
        cmp     ebx, [r15+IC.w]
        jb      .pixel
        inc     ebp
        cmp     ebp, [r15+IC.h]
        jb      .row
        jmp     .done

        ; ---- runs: pixels that no run sets stay black.  What is refused is what Wuffs refuses: no
        ; end of the picture, a jump or a line past the edge, single pixels of 8 bits that do not fit.
        ; A jump downwards leaves the rest of its line unset; Wuffs has whatever was in memory there.
.runs:
        lea     rsi, [r12+r14]          ; place in the file
        lea     r13, [r12+r13]          ; its end
        xor     eax, eax
        mov     [rsp+28], eax           ; column
        mov     [rsp+32], eax           ; line, from the bottom
.run:
        lea     rax, [rsi+2]
        cmp     rax, r13
        ja      b_short
        movzx   ebx, byte [rsi]         ; how many
        movzx   ebp, byte [rsi+1]       ; what
        add     rsi, 2
        test    ebx, ebx
        jz      .escape
        xor     r14d, r14d              ; number in the run
.same:
        mov     eax, ebp
        cmp     dword [rsp+16], 1
        je      .same_put
        test    r14d, 1
        jnz     .same_low
        shr     eax, 4
.same_low:
        and     eax, 15
.same_put:
        call    .put
        inc     r14d
        cmp     r14d, ebx
        jb      .same
        jmp     .run
.escape:
        cmp     ebp, 1
        jb      .line_end
        je      .done                   ; end of the picture
        cmp     ebp, 2
        je      .move
        ; this many pixels, one by one, and then to an even place
        mov     ebx, ebp                ; bytes of 8 bits
        cmp     dword [rsp+16], 1
        jne     .words
        mov     eax, [r15+IC.h]
        cmp     [rsp+32], eax
        jae     b_bad
        mov     eax, [rsp+28]
        add     eax, ebp
        cmp     eax, [r15+IC.w]
        ja      b_bad
        jmp     .padded
.words:                                 ; words of four pixels
        add     ebx, 3
        shr     ebx, 2
        add     ebx, ebx
.padded:
        mov     eax, ebx
        inc     eax
        and     eax, -2
        lea     rax, [rsi+rax]
        cmp     rax, r13
        ja      b_short
        xor     r14d, r14d
.literal:
        cmp     dword [rsp+16], 1
        je      .literal_byte
        mov     eax, r14d
        shr     eax, 1
        movzx   eax, byte [rsi+rax]
        test    r14d, 1
        jnz     .literal_low
        shr     eax, 4
.literal_low:
        and     eax, 15
        jmp     .literal_put
.literal_byte:
        movzx   eax, byte [rsi+r14]
.literal_put:
        call    .put
        inc     r14d
        cmp     r14d, ebp
        jb      .literal
        inc     ebx
        and     ebx, -2
        add     rsi, rbx
        jmp     .run
.line_end:
        mov     eax, [r15+IC.h]
        cmp     [rsp+32], eax
        jae     b_bad
        mov     dword [rsp+28], 0
        inc     dword [rsp+32]
        jmp     .run
.move:
        lea     rax, [rsi+2]
        cmp     rax, r13
        ja      b_short
        movzx   eax, byte [rsi]         ; right
        test    eax, eax
        jz      .down
        add     eax, [rsp+28]
        cmp     eax, [r15+IC.w]
        ja      b_bad
        mov     [rsp+28], eax
.down:
        movzx   eax, byte [rsi+1]
        add     rsi, 2
        test    eax, eax
        jz      .run
        add     eax, [rsp+32]
        cmp     eax, [r15+IC.h]
        jae     b_bad
        mov     [rsp+32], eax
        jmp     .run
.put:                                   ; the colour eax to the place, which then moves on
        mov     ecx, [rsp+28+8]
        mov     edx, [rsp+32+8]
        cmp     ecx, PIC_SIDE
        ja      .outside                ; far off: it need not count further
        inc     dword [rsp+28+8]
        cmp     ecx, [r15+IC.w]
        jae     .outside
        cmp     edx, [r15+IC.h]
        jae     .outside
        mov     edi, [r15+IC.h]
        dec     edi
        sub     edi, edx
        mov     edx, [r15+IC.w]
        imul    rdi, rdx
        add     rdi, rcx
        lea     rdi, [rdi+rdi*2]
        mov     rcx, [r15+IC.pic]
        add     rdi, [rcx+PIC.pix]
        call    b_colour
.outside:
        ret
.done:
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14
        ret

b_colour:                               ; the palette's colour eax to rdi; changes rax rcx
        cmp     eax, [r15+IC.npal]
        jae     .none
        lea     eax, [rax+rax*2]
        movzx   ecx, word [r15+rax+IC.pal]
        mov     [rdi], cx
        mov     cl, [r15+rax+IC.pal+2]
        mov     [rdi+2], cl
        ret
.none:
        mov     word [rdi], 0
        mov     byte [rdi+2], 0
        ret

; eax = a pixel, edx = the mask of a colour -> al = it in 8 bits: the upper ones of more, fewer
; repeated.  Changes rax rcx rdx r9
b_part:
        and     eax, edx
        test    edx, edx
        jz      .ret
        bsf     ecx, edx
        shr     eax, cl
        shr     edx, cl                 ; ones from the lowest bit
        xor     ecx, ecx                ; how many
.count:
        inc     ecx
        shr     edx, 1
        jnz     .count
        cmp     ecx, 8
        jb      .few
        sub     ecx, 8
        shr     eax, cl
        and     eax, 255
        ret
.few:
        mov     r9d, ecx                ; bits that are there
        neg     ecx
        add     ecx, 8
        shl     eax, cl
.repeat:
        mov     edx, eax
        mov     ecx, r9d
        shr     edx, cl
        or      eax, edx
        add     r9d, r9d
        cmp     r9d, 8
        jb      .repeat
        and     eax, 255
.ret:
        ret
