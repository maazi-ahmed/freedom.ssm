; ======================================================================
; image.asm - pictures: reads PNG, JPEG (baseline and progressive) and
;             BMP files and makes of them what a model's encoder is fed.
;
; What llama.cpp sees of a file is what Wuffs, its decoder, makes of it,
; so that is done here to the last bit: the integer transform of JPEG, its
; "triangle" enlargement of the colour parts, transparent colours that
; become black, 16-bit samples cut to their high byte.  The resizing is
; Pillow's, in fixed point with 22 bits.
;
; Pictures come from strangers.  Every size that a file gives is checked
; before memory is taken or anything is read; a file that is wrong in any
; way ends in a message.  A picture has at most PIC_SIDE pixels to a side
; and PIC_AREA pixels, whatever the file says.
;
; While a file is read, r15 points to an IC with everything that belongs
; to it; that is why the functions here are not called from elsewhere.
; ======================================================================

PIC_SIDE        equ 32768
PIC_AREA        equ 1 << 26             ; 67 million pixels: 8192 x 8192
IC_BLOCKS       equ 16

struc PIC                               ; a picture: RGB bytes, the top row first
  .pix          resq 1                  ; from plat_alloc
  .w            resd 1
  .h            resd 1
endstruc

struc ZH                                ; a Huffman code of deflate
  .fast         resw 1024               ; by the next 10 bits: length << 9 | symbol, 0 = longer or none
  .count        resw 16                 ; codes of every length
  .sym          resw 288                ; the symbols, sorted by their codes
endstruc

struc JH                                ; a Huffman code of JPEG
  .look         resw 512                ; by the next 9 bits: length << 8 | value, 0 = longer
  .maxcode      resd 18                 ; the largest code of each length, -1 = none
  .delta        resd 18                 ; where its values are, less the code
  .vals         resb 256
  .set          resd 1
endstruc

struc JC                                ; a part (colour) of a JPEG
  .id           resd 1
  .h            resd 1                  ; blocks of it in a unit of the picture
  .v            resd 1
  .tq           resd 1                  ; its table of the steps
  .bw           resd 1                  ; its blocks when it stands alone in a scan
  .bh           resd 1
  .aw           resd 1                  ; blocks that there is room for
  .ah           resd 1
  .pred         resd 1                  ; the last mean value
  .td           resd 1                  ; codes of the scan
  .ta           resd 1
  .inh          resd 1                  ; pixels of the picture for one of its own
  .inv          resd 1
  .kind         resd 1                  ; how it is enlarged
  .seen         resd 1                  ; it was in a scan
  .latched      resd 1                  ; qt holds its steps
  .coef         resq 1                  ; 64 numbers of 16 bits for every block
  .plane        resq 1                  ; its pixels
  .row          resq 1                  ; a row of the picture, enlarged
  .al           resb 16                 ; bits still missing of the first ten numbers
  .qt           resw 64
endstruc

struc IC
  .rsp          resq 1                  ; for giving up
  .data         resq 1                  ; the file
  .end          resq 1
  .pic          resq 1                  ; the result
  .blocks       resq IC_BLOCKS          ; memory to give back
  .nblocks      resd 1
  .w            resd 1
  .h            resd 1
  ; PNG
  .depth        resd 1
  .ctype        resd 1
  .inter        resd 1
  .npal         resd 1
  .keyed        resd 1
  .key          resw 4
  .pal          resb 768
  .zbegin       resq 1                  ; where the inflated bytes go
  .zend         resq 1
  ; JPEG
  .ncomp        resd 1
  .hmax         resd 1
  .vmax         resd 1
  .mcux         resd 1
  .mcuy         resd 1
  .progressive  resd 1
  .restart      resd 1
  .framed       resd 1                  ; the frame was read
  .scans        resd 1
  .jfif         resd 1
  .adobe        resd 1                  ; 0 none, 1 transform 0, 2 another one
  .fake         resd 1                  ; bits behind the end that are in the buffer
  .eobrun       resd 1
  .ns           resd 1                  ; the scan: its parts
  .sc           resd 4
  .ss           resd 1
  .se           resd 1
  .ah           resd 1
  .al           resd 1
  .qt_set       resd 4
  .qt           resw 4*64
  .lencode      resb ZH_size            ; deflate's codes
  .distcode     resb ZH_size
  .lens         resb 320
  .jh           resb 8*JH_size          ; four for the mean values, four for the others
  .comp         resb 4*JC_size
endstruc

%macro PIC_BAIL 1                       ; give up, with this to say
        [section .rdata]
  %%s:  db      %1, 0
        __SECT__
        lea     rax, [%%s]
        jmp     pic_fail
%endmacro

section .mbss
        alignb  8
opt_picture_test resq 1                 ; --picture-test LIST, for tests/images.py

section .rdata
p_magic:        db 0x89, "PNG", 13, 10, 26, 10
; the passes of an interlaced PNG: first column, first row, step of columns and rows
adam7:          db 0, 0, 8, 8,   4, 0, 8, 8,   0, 4, 4, 8,   2, 0, 4, 4
                db 0, 2, 2, 4,   1, 0, 2, 2,   0, 1, 1, 2
whole_pass:     db 0, 0, 1, 1
png_channels:   db 1, 0, 3, 1, 2, 0, 4
        align   4, db 0
png_depths:     dd 0x10116, 0, 0x10100, 0x00116, 0x10100, 0, 0x10100    ; a bit for every depth a type may have
len_base:       dw 3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
len_extra:      db 0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
dist_base:      dw 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
dist_extra:     db 0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
codelen_order:  db 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
; where the numbers of a JPEG block stand, in the order they are written
zigzag:         db 0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28
                db 35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63
; what a sample of the inverse transform becomes: around 128, held between 0 and 255
jclamp:
%assign i 0
%rep 1024
  %if i < 128
        db      128 + i
  %elif i < 512
        db      255
  %elif i < 896
        db      0
  %else
        db      i - 896
  %endif
  %assign i i+1
%endrep

section CODE

; ---- reading a file ---------------------------------------------------
; rdi = the file, rsi = its bytes, rdx = PIC -> rax = 0, or what is wrong (a text; the PIC is empty then)
pic_read:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13, rsi
        mov     r14, rdx
        mov     edi, IC_size
        call    plat_alloc
        mov     r15, rax
        mov     [r15+IC.data], r12
        add     r13, r12
        mov     [r15+IC.end], r13
        mov     [r15+IC.pic], r14
        xor     eax, eax
        mov     [r14+PIC.pix], rax
        mov     [r14+PIC.w], rax
        push    rbp                     ; (the stack at 16 for what is called)
        mov     [r15+IC.rsp], rsp
        mov     rax, r13
        sub     rax, r12
        cmp     rax, 26
        jb      .unknown
        mov     rax, [r12]
        cmp     rax, [p_magic]
        je      .png
        cmp     word [r12], 0xD8FF
        je      .jpeg
        cmp     word [r12], 'BM'
        je      .bmp
.unknown:
        PIC_BAIL "this is not a picture that is understood (PNG, JPEG and BMP are)"
.png:
        call    png_read
        jmp     .done
.jpeg:
        call    jpeg_read
        jmp     .done
.bmp:
        call    bmp_read
.done:
        xor     ebx, ebx
        jmp     pic_leave

; rax = what is wrong
pic_fail:
        mov     rbx, rax
        mov     rsp, [r15+IC.rsp]
        mov     r12, [r15+IC.pic]
        mov     rdi, [r12+PIC.pix]
        test    rdi, rdi
        jz      pic_leave
        call    plat_free
        xor     eax, eax
        mov     [r12+PIC.pix], rax
        mov     [r12+PIC.w], rax

pic_leave:                              ; rbx = the result
        xor     r12d, r12d
.free:
        cmp     r12d, [r15+IC.nblocks]
        jae     .freed
        mov     rdi, [r15+IC.blocks+r12*8]
        call    plat_free
        inc     r12d
        jmp     .free
.freed:
        mov     rdi, r15
        call    plat_free
        pop     rbp
        mov     rax, rbx
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

pic_alloc:                              ; rdi = bytes -> rax = zeroed memory, gone when the file is read
        cmp     dword [r15+IC.nblocks], IC_BLOCKS
        jae     .many
        push    rbx
        call    plat_alloc
        mov     ebx, [r15+IC.nblocks]
        mov     [r15+IC.blocks+rbx*8], rax
        inc     dword [r15+IC.nblocks]
        pop     rbx
        ret
.many:
        PIC_BAIL "the picture needs too many pieces of memory"

; The size is known: ecx = width, edx = height, both unchecked.  Makes room for the result
pic_sized:
        test    ecx, ecx
        jle     .bad
        test    edx, edx
        jle     .bad
        cmp     ecx, PIC_SIDE
        ja      .big
        cmp     edx, PIC_SIDE
        ja      .big
        mov     eax, ecx
        imul    rax, rdx
        cmp     rax, PIC_AREA
        ja      .big
        mov     [r15+IC.w], ecx
        mov     [r15+IC.h], edx
        push    rbx
        mov     rbx, [r15+IC.pic]
        mov     [rbx+PIC.w], ecx
        mov     [rbx+PIC.h], edx
        lea     rdi, [rax+rax*2+64]
        call    plat_alloc
        mov     [rbx+PIC.pix], rax
        pop     rbx
        ret
.bad:
        PIC_BAIL "the picture has no size"
.big:
        PIC_BAIL "the picture is too large (at most 32768 pixels to a side and 67 million pixels)"

pic_free:                               ; rdi = PIC
        push    rbx
        mov     rbx, rdi
        mov     rdi, [rbx+PIC.pix]
        test    rdi, rdi
        jz      .ret
        call    plat_free
        xor     eax, eax
        mov     [rbx+PIC.pix], rax
.ret:
        pop     rbx
        ret

; ---- deflate (the packing of PNG) -------------------------------------
; While it runs: r12 = the next byte, r13 = end of the bytes, rbx = bits read ahead (the next one is the
; lowest), ebp = how many, r14 = where the next byte goes

zfill:                                  ; reads ahead; changes rax rcx
        cmp     ebp, 56
        ja      .ret
        cmp     r12, r13
        jae     .ret
        movzx   eax, byte [r12]
        mov     ecx, ebp
        shl     rax, cl
        or      rbx, rax
        inc     r12
        add     ebp, 8
        jmp     zfill
.ret:
        ret

zbits:                                  ; edx = how many (0..16) -> eax; changes rcx r8
        call    zfill
        mov     ecx, edx
        mov     r8d, 1
        shl     r8d, cl
        dec     r8d
        mov     eax, ebx
        and     eax, r8d
        shr     rbx, cl
        sub     ebp, edx
        js      z_short
        ret

z_short:
        PIC_BAIL "the PNG is cut short"
z_bad:
        PIC_BAIL "the PNG is damaged (its packed data)"

; A code of its lengths.  rsi = ZH, rdi = lengths (bytes, 0 = no code), ecx = symbols.  Changes rax rcx rdx r8-r11
zbuild:
        SAVE    rbx, rbp
        sub     rsp, 64                 ; where the symbols of each length go
        mov     r10d, ecx
        xor     eax, eax
        lea     rdx, [rsi+ZH.fast]
        mov     ecx, (ZH.sym - ZH.fast) / 4
.clear:
        mov     [rdx], eax
        add     rdx, 4
        dec     ecx
        jnz     .clear
        xor     ecx, ecx
.count:
        cmp     ecx, r10d
        jae     .counted
        movzx   eax, byte [rdi+rcx]
        inc     word [rsi+rax*2+ZH.count]
        inc     ecx
        jmp     .count
.counted:
        mov     word [rsi+ZH.count], 0
        mov     eax, 1                  ; codes left
        xor     ecx, ecx                ; symbols before this length
        mov     edx, 1
.left:
        add     eax, eax
        movzx   r8d, word [rsi+rdx*2+ZH.count]
        mov     [rsp+rdx*4], ecx
        add     ecx, r8d
        sub     eax, r8d
        js      z_bad                   ; more codes than there can be
        inc     edx
        cmp     edx, 16
        jb      .left
        xor     ecx, ecx
.sort:
        cmp     ecx, r10d
        jae     .sorted
        movzx   eax, byte [rdi+rcx]
        test    eax, eax
        jz      .none
        mov     edx, [rsp+rax*4]
        inc     dword [rsp+rax*4]
        mov     [rsi+rdx*2+ZH.sym], cx
.none:
        inc     ecx
        jmp     .sort
.sorted:
        xor     r8d, r8d                ; the code, its highest bit first
        xor     r9d, r9d                ; the place among the sorted symbols
        mov     r10d, 1                 ; the length
.length:
        movzx   r11d, word [rsi+r10*2+ZH.count]
.code:
        test    r11d, r11d
        jz      .next
        movzx   eax, word [rsi+r9*2+ZH.sym]
        mov     edx, r10d
        shl     edx, 9
        or      edx, eax                ; the entry
        xor     eax, eax                ; the code, its lowest bit first: as it comes from the file
        mov     ebx, r8d
        mov     ebp, r10d
.turn:
        shr     ebx, 1
        adc     eax, eax
        dec     ebp
        jnz     .turn
        mov     ecx, r10d
        mov     ebx, 1
        shl     ebx, cl
.fill:
        mov     [rsi+rax*2+ZH.fast], dx
        add     eax, ebx
        cmp     eax, 1024
        jb      .fill
        inc     r8d
        inc     r9d
        dec     r11d
        jmp     .code
.next:
        add     r8d, r8d
        inc     r10d
        cmp     r10d, 10
        jbe     .length
        add     rsp, 64
        RESTORE rbx, rbp
        ret

zsym:                                   ; rsi = ZH -> eax = the next symbol; changes rcx rdx r8-r10
        cmp     ebp, 32
        jae     .full
        call    zfill
.full:
        mov     eax, ebx
        and     eax, 1023
        movzx   eax, word [rsi+rax*2+ZH.fast]
        test    eax, eax
        jz      .long
        mov     ecx, eax
        shr     ecx, 9
        shr     rbx, cl
        sub     ebp, ecx
        js      z_short
        and     eax, 511
        ret
.long:                                  ; bit by bit
        xor     eax, eax                ; the code
        xor     r8d, r8d                ; the first code of this length
        xor     r9d, r9d                ; the place of its symbol
        mov     edx, 1
        mov     r10, rbx
.bit:
        mov     ecx, r10d
        and     ecx, 1
        shr     r10, 1
        or      eax, ecx
        movzx   ecx, word [rsi+rdx*2+ZH.count]
        sub     eax, r8d
        cmp     eax, ecx
        jb      .found
        add     r9d, ecx
        add     eax, r8d
        add     r8d, ecx
        add     r8d, r8d
        add     eax, eax
        inc     edx
        cmp     edx, 16
        jb      .bit
        jmp     z_bad
.found:
        add     eax, r9d
        movzx   eax, word [rsi+rax*2+ZH.sym]
        mov     ecx, edx
        shr     rbx, cl
        sub     ebp, edx
        js      z_short
        ret

; rdi = the packed bytes, rsi = how many, rdx = where the result goes, rcx = how long it has to be
inflate:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 16                 ; [rsp] = last block, [rsp+4] = symbols of the first code
        mov     r12, rdi
        lea     r13, [rdi+rsi]
        mov     r14, rdx
        mov     [r15+IC.zbegin], rdx
        add     rcx, rdx
        mov     [r15+IC.zend], rcx
        xor     ebx, ebx
        xor     ebp, ebp
        cmp     rsi, 2
        jb      z_short
        movzx   eax, byte [r12]
        mov     ecx, eax
        and     ecx, 15
        cmp     ecx, 8
        jne     z_bad
        shl     eax, 8
        movzx   ecx, byte [r12+1]
        test    ecx, 32                 ; a dictionary of its own
        jnz     z_bad
        or      eax, ecx
        xor     edx, edx
        mov     ecx, 31
        div     ecx
        test    edx, edx
        jnz     z_bad
        add     r12, 2
.block:
        mov     edx, 1
        call    zbits
        mov     [rsp], eax
        mov     edx, 2
        call    zbits
        cmp     eax, 1
        jb      .stored
        je      .fixed
        cmp     eax, 2
        je      .own
        jmp     z_bad
.stored:
        mov     ecx, ebp
        and     ecx, 7
        shr     rbx, cl
        sub     ebp, ecx
        mov     edx, 16
        call    zbits
        mov     r9d, eax                ; bytes
        mov     edx, 16
        call    zbits
        xor     eax, 0xFFFF
        cmp     eax, r9d
        jne     z_bad
.copy:
        test    r9d, r9d
        jz      .end_of_block
        mov     edx, 8
        call    zbits
        cmp     r14, [r15+IC.zend]
        jae     .too_much
        mov     [r14], al
        inc     r14
        dec     r9d
        jmp     .copy
.fixed:                                 ; the codes that the format gives
        lea     rdi, [r15+IC.lens]
        mov     ecx, 144
        mov     al, 8
        rep     stosb
        mov     ecx, 112
        mov     al, 9
        rep     stosb
        mov     ecx, 24
        mov     al, 7
        rep     stosb
        mov     ecx, 8
        mov     al, 8
        rep     stosb
        lea     rsi, [r15+IC.lencode]
        lea     rdi, [r15+IC.lens]
        mov     ecx, 288
        call    zbuild
        lea     rdi, [r15+IC.lens]
        mov     ecx, 32
        mov     al, 5
        rep     stosb
        lea     rsi, [r15+IC.distcode]
        lea     rdi, [r15+IC.lens]
        mov     ecx, 32
        call    zbuild
        jmp     .symbols
.own:
        mov     edx, 5
        call    zbits
        add     eax, 257
        mov     [rsp+4], eax
        mov     edx, 5
        call    zbits
        lea     r11d, [rax+1]           ; symbols of the second code
        mov     edx, 4
        call    zbits
        lea     r9d, [rax+4]            ; symbols of the code of the lengths
        lea     rdi, [r15+IC.lens]
        mov     ecx, 19
        xor     eax, eax
        rep     stosb
        xor     r10d, r10d
.codelen:
        mov     edx, 3
        call    zbits
        lea     rdx, [codelen_order]
        movzx   edx, byte [rdx+r10]
        mov     [r15+IC.lens+rdx], al
        inc     r10d
        cmp     r10d, r9d
        jb      .codelen
        lea     rsi, [r15+IC.distcode]
        lea     rdi, [r15+IC.lens]
        mov     ecx, 19
        push    r11
        push    r11
        call    zbuild
        pop     r11
        pop     r11
        add     r11d, [rsp+4]           ; all lengths
        cmp     r11d, 320
        ja      z_bad
        xor     edi, edi                ; how many are done
.lengths:
        cmp     edi, r11d
        jae     .lengths_done
        lea     rsi, [r15+IC.distcode]
        call    zsym
        cmp     eax, 16
        jae     .repeat
        mov     [r15+IC.lens+rdi], al
        inc     edi
        jmp     .lengths
.repeat:
        ja      .zeros
        test    edi, edi
        jz      z_bad
        movzx   r9d, byte [r15+IC.lens+rdi-1]
        mov     edx, 2
        call    zbits
        add     eax, 3
        jmp     .put
.zeros:
        xor     r9d, r9d
        cmp     eax, 17
        ja      .many_zeros
        mov     edx, 3
        call    zbits
        add     eax, 3
        jmp     .put
.many_zeros:
        mov     edx, 7
        call    zbits
        add     eax, 11
.put:
        lea     ecx, [rdi+rax]
        cmp     ecx, r11d
        ja      z_bad
.put_one:
        mov     [r15+IC.lens+rdi], r9b
        inc     edi
        dec     eax
        jnz     .put_one
        jmp     .lengths
.lengths_done:
        cmp     byte [r15+IC.lens+256], 0       ; the end of the block has no code
        je      z_bad
        lea     rsi, [r15+IC.lencode]
        lea     rdi, [r15+IC.lens]
        mov     ecx, [rsp+4]
        push    r11
        push    r11
        call    zbuild
        pop     r11
        pop     r11
        lea     rsi, [r15+IC.distcode]
        mov     eax, [rsp+4]
        lea     rdi, [r15+rax+IC.lens]
        mov     ecx, r11d
        sub     ecx, eax
        call    zbuild

.symbols:
        lea     rsi, [r15+IC.lencode]
        call    zsym
        cmp     eax, 256
        ja      .match
        je      .end_of_block
        cmp     r14, [r15+IC.zend]
        jae     .too_much
        mov     [r14], al
        inc     r14
        jmp     .symbols
.match:
        sub     eax, 257
        cmp     eax, 29
        jae     z_bad
        mov     r11d, eax
        lea     rdx, [len_extra]
        movzx   edx, byte [rdx+r11]
        call    zbits
        lea     rdx, [len_base]
        movzx   edx, word [rdx+r11*2]
        add     eax, edx
        mov     r11d, eax               ; length
        lea     rsi, [r15+IC.distcode]
        call    zsym
        cmp     eax, 30
        jae     z_bad
        mov     edi, eax
        lea     rdx, [dist_extra]
        movzx   edx, byte [rdx+rdi]
        call    zbits
        lea     rdx, [dist_base]
        movzx   edx, word [rdx+rdi*2]
        add     eax, edx                ; how far back
        mov     rdx, r14
        sub     rdx, rax
        cmp     rdx, [r15+IC.zbegin]
        jb      z_bad
        lea     rax, [r14+r11]
        cmp     rax, [r15+IC.zend]
        ja      .too_much
.byte:
        mov     al, [rdx]
        mov     [r14], al
        inc     rdx
        inc     r14
        dec     r11d
        jnz     .byte
        jmp     .symbols
.end_of_block:
        cmp     dword [rsp], 0
        je      .block
        cmp     r14, [r15+IC.zend]
        jne     z_short
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13, r14
        ret
.too_much:
        PIC_BAIL "the PNG holds more than its size says"

; ---- PNG --------------------------------------------------------------

png_read:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 64
        ; [rsp] the packed bytes, [rsp+8] how many, [rsp+16] the inflated ones, [rsp+24] a row of zeros,
        ; [rsp+32] the longest row, [rsp+36] bits of a pixel
        mov     r12, [r15+IC.data]
        add     r12, 8
        mov     r13, [r15+IC.end]
        mov     rdi, r13
        sub     rdi, r12
        add     rdi, 16
        call    pic_alloc
        mov     [rsp], rax
        mov     qword [rsp+8], 0
        xor     r14d, r14d              ; IHDR was seen
.chunk:
        mov     rax, r13
        sub     rax, r12
        cmp     rax, 8
        jb      .parsed
        mov     eax, [r12]
        bswap   eax
        mov     ebx, eax                ; bytes
        mov     ebp, [r12+4]            ; name
        add     r12, 8
        mov     rax, r13
        sub     rax, r12
        cmp     rbx, rax
        jbe     .whole
        mov     ebx, eax                ; cut short: what there is, then no more
        cmp     ebp, 'IDAT'
        jne     .parsed
.whole:
        test    r14d, r14d
        jnz     .known
        cmp     ebp, 'IHDR'
        jne     .bad
        cmp     ebx, 13
        jne     .bad
        inc     r14d
        mov     ecx, [r12]
        bswap   ecx
        mov     edx, [r12+4]
        bswap   edx
        movzx   eax, byte [r12+8]
        cmp     eax, 16
        ja      .bad
        mov     [r15+IC.depth], eax
        movzx   r8d, byte [r12+9]
        cmp     r8d, 6
        ja      .bad
        mov     [r15+IC.ctype], r8d
        lea     r9, [png_depths]
        mov     r9d, [r9+r8*4]
        bt      r9d, eax
        jnc     .bad
        cmp     word [r12+10], 0        ; packing and filters
        jne     .bad
        movzx   eax, byte [r12+12]
        cmp     eax, 1
        ja      .bad
        mov     [r15+IC.inter], eax
        call    pic_sized
        jmp     .skip
.known:
        cmp     ebp, 'IDAT'
        je      .idat
        cmp     ebp, 'PLTE'
        je      .plte
        cmp     ebp, 'tRNS'
        je      .trns
        cmp     ebp, 'IEND'
        je      .parsed
        jmp     .skip
.idat:
        mov     rdi, [rsp]
        add     rdi, [rsp+8]
        mov     rsi, r12
        mov     ecx, ebx
        rep     movsb
        add     [rsp+8], rbx
        jmp     .skip
.plte:
        cmp     ebx, 768
        ja      .bad
        mov     eax, ebx
        xor     edx, edx
        mov     ecx, 3
        div     ecx
        test    edx, edx
        jnz     .bad
        mov     [r15+IC.npal], eax
        lea     rdi, [r15+IC.pal]
        mov     rsi, r12
        mov     ecx, ebx
        rep     movsb
        jmp     .skip
.trns:                                  ; a colour that shows what is behind: it becomes black
        cmp     dword [r15+IC.ctype], 0
        jne     .trns_rgb
        cmp     ebx, 2
        jb      .skip
        mov     ax, [r12]
        bswap     eax
        shr     eax, 16
        mov     [r15+IC.key], ax
        mov     dword [r15+IC.keyed], 1
        jmp     .skip
.trns_rgb:
        cmp     dword [r15+IC.ctype], 2
        jne     .skip                   ; for a palette it changes nothing that stays
        cmp     ebx, 6
        jb      .skip
        mov     ax, [r12]
        bswap     eax
        shr     eax, 16
        mov     [r15+IC.key], ax
        mov     ax, [r12+2]
        bswap     eax
        shr     eax, 16
        mov     [r15+IC.key+2], ax
        mov     ax, [r12+4]
        bswap     eax
        shr     eax, 16
        mov     [r15+IC.key+4], ax
        mov     dword [r15+IC.keyed], 1
.skip:
        add     r12, rbx
        add     r12, 4                  ; the check sum
        cmp     r12, r13
        jbe     .chunk
.parsed:
        test    r14d, r14d
        jz      .bad
        cmp     qword [rsp+8], 0
        je      z_short

        ; ---- the sizes of the rows
        mov     eax, [r15+IC.ctype]
        lea     rcx, [png_channels]
        movzx   eax, byte [rcx+rax]
        imul    eax, [r15+IC.depth]
        mov     [rsp+36], eax
        xor     r14d, r14d              ; bytes of all rows
        xor     ebx, ebx                ; pass
.size:
        call    png_pass
        test    ecx, ecx
        jz      .size_next
        test    edx, edx
        jz      .size_next
        mov     eax, ecx
        imul    eax, [rsp+36]
        add     eax, 7
        shr     eax, 3
        inc     eax                     ; the filter
        imul    rax, rdx
        add     r14, rax
.size_next:
        inc     ebx
        cmp     ebx, 1
        je      .size_more
        cmp     ebx, 7
        jb      .size
        jmp     .size_done
.size_more:
        cmp     dword [r15+IC.inter], 0
        jne     .size
.size_done:
        mov     rdi, r14
        add     rdi, 64
        call    pic_alloc
        mov     [rsp+16], rax
        mov     edi, [r15+IC.w]
        imul    edi, [rsp+36]
        add     edi, 7
        shr     edi, 3
        add     edi, 64
        call    pic_alloc
        mov     [rsp+24], rax
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, [rsp+16]
        mov     rcx, r14
        call    inflate

        ; ---- filters off, then the pixels to their places
        mov     r14, [rsp+16]
        xor     ebx, ebx
.pass:
        call    png_pass
        test    ecx, ecx
        jz      .pass_next
        test    edx, edx
        jz      .pass_next
        mov     eax, ecx
        imul    eax, [rsp+36]
        add     eax, 7
        shr     eax, 3
        mov     [rsp+32], eax           ; bytes of a row
        mov     r13, [rsp+24]           ; the row above: zeros for the first
        xor     r12d, r12d              ; row
.row:
        movzx   eax, byte [r14]
        inc     r14
        cmp     eax, 4
        ja      .bad
        mov     rdi, r14
        mov     rsi, r13
        mov     ecx, [rsp+32]
        mov     edx, [rsp+36]
        add     edx, 7
        shr     edx, 3                  ; bytes of a pixel, 1 at least
        call    png_unfilter
        mov     r13, r14
        mov     edi, r12d
        call    png_row
        mov     eax, [rsp+32]
        add     r14, rax
        inc     r12d
        call    png_pass
        cmp     r12d, edx
        jb      .row
        ; the row of zeros is only read, so it is still zero for the next pass
.pass_next:
        inc     ebx
        cmp     ebx, 1
        je      .pass_more
        cmp     ebx, 7
        jb      .pass
        jmp     .passed
.pass_more:
        cmp     dword [r15+IC.inter], 0
        jne     .pass
.passed:
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14
        ret
.bad:
        PIC_BAIL "the PNG is damaged, or of a kind that does not exist"

; ebx = pass -> ecx = its columns, edx = its rows, rbp = its entry in the table; changes rax
png_pass:
        lea     rbp, [whole_pass]
        cmp     dword [r15+IC.inter], 0
        je      .table
        lea     rbp, [adam7]
        lea     rbp, [rbp+rbx*4]
.table:
        movzx   eax, byte [rbp]         ; first column
        movzx   ecx, byte [rbp+2]       ; step
        mov     edx, [r15+IC.w]
        sub     edx, eax
        jg      .wide
        xor     edx, edx
        jmp     .columns
.wide:
        lea     eax, [rdx+rcx-1]
        xor     edx, edx
        div     ecx
        mov     edx, eax
.columns:
        push    rdx
        movzx   eax, byte [rbp+1]
        movzx   ecx, byte [rbp+3]
        mov     edx, [r15+IC.h]
        sub     edx, eax
        jg      .high
        xor     eax, eax
        jmp     .rows
.high:
        lea     eax, [rdx+rcx-1]
        xor     edx, edx
        div     ecx
.rows:
        mov     edx, eax
        pop     rcx
        ret

; rdi = the row, rsi = the one above, ecx = bytes, edx = bytes of a pixel, eax = the filter
png_unfilter:
        SAVE    rbx, rbp, r12
        mov     r8d, ecx
        xor     ecx, ecx                ; place
        cmp     eax, 1
        jb      .ret
        je      .sub
        cmp     eax, 3
        jb      .up
        je      .average
.paeth:                                 ; the one of left, above and corner that is nearest left + above - corner
        cmp     ecx, r8d
        jae     .ret
        xor     r9d, r9d                ; left
        xor     r11d, r11d              ; corner
        cmp     ecx, edx
        jb      .first
        mov     eax, ecx
        sub     eax, edx
        movzx   r9d, byte [rdi+rax]
        movzx   r11d, byte [rsi+rax]
.first:
        movzx   r10d, byte [rsi+rcx]    ; above
        mov     eax, r10d
        sub     eax, r11d               ; how far left is from it: above - corner
        mov     ebx, r9d
        sub     ebx, r11d               ; above: left - corner
        lea     ebp, [rax+rbx]          ; the corner: left + above - 2 corner
        mov     r12d, eax
        sar     r12d, 31
        xor     eax, r12d
        sub     eax, r12d
        mov     r12d, ebx
        sar     r12d, 31
        xor     ebx, r12d
        sub     ebx, r12d
        mov     r12d, ebp
        sar     r12d, 31
        xor     ebp, r12d
        sub     ebp, r12d
        cmp     eax, ebx
        ja      .not_left
        cmp     eax, ebp
        ja      .not_left
        add     [rdi+rcx], r9b
        inc     ecx
        jmp     .paeth
.not_left:
        cmp     ebx, ebp
        cmova   r10d, r11d
        add     [rdi+rcx], r10b
        inc     ecx
        jmp     .paeth
.sub:
        mov     ecx, edx
.sub_next:
        cmp     ecx, r8d
        jae     .ret
        mov     eax, ecx
        sub     eax, edx
        mov     al, [rdi+rax]
        add     [rdi+rcx], al
        inc     ecx
        jmp     .sub_next
.up:
        cmp     ecx, r8d
        jae     .ret
        mov     al, [rsi+rcx]
        add     [rdi+rcx], al
        inc     ecx
        jmp     .up
.average:
        cmp     ecx, r8d
        jae     .ret
        movzx   eax, byte [rsi+rcx]
        cmp     ecx, edx
        jb      .half
        mov     r9d, ecx
        sub     r9d, edx
        movzx   r9d, byte [rdi+r9]
        add     eax, r9d
.half:
        shr     eax, 1
        add     [rdi+rcx], al
        inc     ecx
        jmp     .average
.ret:
        RESTORE rbx, rbp, r12
        ret

; The pixels of a row.  r14 = the row, edi = its number in the pass, rbp = the pass
png_row:
        SAVE    rbx, rbp, r12, r13
        movzx   eax, byte [rbp+3]
        imul    edi, eax
        movzx   eax, byte [rbp+1]
        add     edi, eax                ; row of the picture
        mov     eax, [r15+IC.w]
        imul    rdi, rax
        movzx   eax, byte [rbp]
        add     rdi, rax
        lea     rdi, [rdi+rdi*2]
        mov     rax, [r15+IC.pic]
        add     rdi, [rax+PIC.pix]      ; the first pixel
        movzx   r13d, byte [rbp+2]
        lea     r13, [r13+r13*2]        ; bytes to the next one
        ; columns of the pass
        movzx   eax, byte [rbp]
        movzx   ecx, byte [rbp+2]
        mov     r12d, [r15+IC.w]
        sub     r12d, eax
        lea     eax, [r12+rcx-1]
        xor     edx, edx
        div     ecx
        mov     r12d, eax
        mov     ebx, [r15+IC.ctype]
        mov     ebp, [r15+IC.depth]
        xor     esi, esi                ; column
.pixel:
        cmp     ebx, 2
        je      .rgb
        cmp     ebx, 6
        je      .rgba
        cmp     ebx, 4
        je      .gray_alpha
        ; one sample for a pixel: gray or a palette
        cmp     ebp, 8
        jb      .packed
        ja      .wide_one
        movzx   eax, byte [r14+rsi]
        jmp     .one
.wide_one:
        movzx   eax, word [r14+rsi*2]
        bswap     eax
        shr     eax, 16
        jmp     .one
.packed:
        mov     eax, esi
        imul    eax, ebp                ; bit of the row
        mov     ecx, eax
        shr     eax, 3
        movzx   eax, byte [r14+rax]
        and     ecx, 7
        add     ecx, ebp
        neg     ecx
        add     ecx, 8
        shr     eax, cl
        mov     ecx, ebp
        mov     edx, 1
        shl     edx, cl
        dec     edx
        and     eax, edx
.one:
        cmp     ebx, 3
        je      .palette
        cmp     dword [r15+IC.keyed], 0
        je      .gray
        cmp     ax, [r15+IC.key]
        je      .black
.gray:
        cmp     ebp, 16
        jne     .gray_scale
        shr     eax, 8
        jmp     .gray_put
.gray_scale:
        mov     ecx, 255
        cmp     ebp, 1
        je      .scaled
        mov     ecx, 85
        cmp     ebp, 2
        je      .scaled
        mov     ecx, 17
        cmp     ebp, 4
        je      .scaled
        mov     ecx, 1
.scaled:
        imul    eax, ecx
.gray_put:
        mov     [rdi], al
        mov     [rdi+1], al
        mov     [rdi+2], al
        jmp     .next
.palette:
        cmp     eax, [r15+IC.npal]
        jae     .black
        lea     eax, [rax+rax*2]
        movzx   ecx, word [r15+rax+IC.pal]
        mov     [rdi], cx
        mov     cl, [r15+rax+IC.pal+2]
        mov     [rdi+2], cl
        jmp     .next
.black:
        mov     word [rdi], 0
        mov     byte [rdi+2], 0
        jmp     .next
.gray_alpha:
        mov     eax, esi
        imul    eax, ebp
        shr     eax, 2                  ; two samples of depth/8 bytes: their high byte is the first
        movzx   eax, byte [r14+rax]
        jmp     .gray_put
.rgba:
        mov     eax, esi
        imul    eax, ebp
        shr     eax, 1                  ; 4 or 8 bytes a pixel
        jmp     .colour
.rgb:
        cmp     ebp, 8
        jne     .rgb16
        lea     eax, [rsi+rsi*2]
        cmp     dword [r15+IC.keyed], 0
        je      .colour
        movzx   ecx, byte [r14+rax]
        cmp     cx, [r15+IC.key]
        jne     .colour
        movzx   ecx, byte [r14+rax+1]
        cmp     cx, [r15+IC.key+2]
        jne     .colour
        movzx   ecx, byte [r14+rax+2]
        cmp     cx, [r15+IC.key+4]
        je      .black
        jmp     .colour
.rgb16:
        imul    eax, esi, 6
        cmp     dword [r15+IC.keyed], 0
        je      .colour
        movzx   ecx, word [r14+rax]
        bswap     ecx
        shr     ecx, 16
        cmp     cx, [r15+IC.key]
        jne     .colour
        movzx   ecx, word [r14+rax+2]
        bswap     ecx
        shr     ecx, 16
        cmp     cx, [r15+IC.key+2]
        jne     .colour
        movzx   ecx, word [r14+rax+4]
        bswap     ecx
        shr     ecx, 16
        cmp     cx, [r15+IC.key+4]
        je      .black
.colour:                                ; at r14+rax, samples of 1 or 2 bytes, the high one first
        mov     ecx, ebp
        shr     ecx, 3
        mov     dl, [r14+rax]
        mov     [rdi], dl
        add     eax, ecx
        mov     dl, [r14+rax]
        mov     [rdi+1], dl
        add     eax, ecx
        mov     dl, [r14+rax]
        mov     [rdi+2], dl
.next:
        add     rdi, r13
        inc     esi
        cmp     esi, r12d
        jb      .pixel
        RESTORE rbx, rbp, r12, r13
        ret

; ---- the check of the decoders (tests/images.py) ----------------------
; The list has a line for every picture: IN OUT, or IN OUT WIDTH HEIGHT FILTER PADDING COLOUR.  Into OUT go
; the width, the height and the pixels, or two zeros and what is wrong.
pic_test:                               ; ends the program
        and     rsp, -16
        sub     rsp, 2048+128
        ; [rsp] the line, [rsp+2048] the words of it (7), [rsp+2104] the picture, [rsp+2120] the fitted one,
        ; [rsp+2136] the file, [rsp+2144] its size
        mov     rdi, [opt_picture_test]
        call    plat_map_file
        test    rax, rax
        jz      .no_list
        mov     r12, rax
        lea     r13, [rax+rdx]
.line:
        cmp     r12, r13
        jae     .done
        xor     ecx, ecx                ; bytes of the line
        xor     ebx, ebx                ; words
        mov     r8d, 1                  ; a word begins with the next letter
.letter:
        cmp     r12, r13
        jae     .ended
        movzx   eax, byte [r12]
        inc     r12
        cmp     al, 10
        je      .ended
        cmp     al, 13
        je      .letter
        cmp     al, ' '
        jne     .part
        mov     byte [rsp+rcx], 0
        mov     r8d, 1
        jmp     .kept
.part:
        test    r8d, r8d
        jz      .store
        cmp     ebx, 7
        jae     .store
        lea     rdx, [rsp+rcx]
        mov     [rsp+2048+rbx*8], rdx
        inc     ebx
        xor     r8d, r8d
.store:
        mov     [rsp+rcx], al
.kept:
        inc     ecx
        cmp     ecx, 2040
        jb      .letter
.ended:
        mov     byte [rsp+rcx], 0
        cmp     ebx, 2
        jb      .line
        mov     rdi, [rsp+2048]
        call    plat_map_file
        test    rax, rax
        jz      .line
        mov     [rsp+2136], rax
        mov     [rsp+2144], rdx
        mov     rdi, rax
        mov     rsi, rdx
        lea     rdx, [rsp+2104]
        call    pic_read
        mov     r14, rax                ; what is wrong
        xor     eax, eax
        mov     [rsp+2120], rax
        test    r14, r14
        jnz     .write
        cmp     ebx, 7
        jb      .write
        ; fit it
        xor     r15d, r15d              ; the numbers, packed: width, height, filter, padding, colour
.number:
        mov     rsi, [rsp+2048+16+r15*8]
        xor     eax, eax
.digit:
        movzx   ecx, byte [rsi]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .counted
        imul    eax, eax, 10
        add     eax, ecx
        inc     rsi
        jmp     .digit
.counted:
        mov     [rsp+2048+16+r15*8], rax
        inc     r15d
        cmp     r15d, 5
        jb      .number
        mov     eax, [rsp+2048+16]
        mov     [rsp+2120+PIC.w], eax
        mov     eax, [rsp+2048+24]
        mov     [rsp+2120+PIC.h], eax
        lea     rdi, [rsp+2104]
        lea     rsi, [rsp+2120]
        mov     edx, [rsp+2048+32]
        mov     ecx, [rsp+2048+40]
        mov     r8d, [rsp+2048+48]
        call    pic_fit
        lea     rdi, [rsp+2104]
        call    pic_free
        mov     rax, [rsp+2120]
        mov     [rsp+2104], rax
        mov     rax, [rsp+2128]
        mov     [rsp+2112], rax
.write:
        mov     rdi, [rsp+2048+8]
        xor     esi, esi
        call    plat_open_write
        cmp     rax, -1
        je      .next
        mov     r15, rax
        mov     rdi, rax
        lea     rsi, [rsp+2104+PIC.w]
        mov     edx, 8
        test    r14, r14
        jz      .size
        mov     qword [rsp+2104+PIC.w], 0
.size:
        call    plat_write_file
        test    r14, r14
        jz      .pixels
        mov     rdi, r14
        xor     edx, edx
.length:
        cmp     byte [rdi+rdx], 0
        je      .say
        inc     edx
        jmp     .length
.say:
        mov     rsi, r14
        mov     rdi, r15
        call    plat_write_file
        jmp     .close
.pixels:
        mov     eax, [rsp+2104+PIC.w]
        mov     edx, [rsp+2104+PIC.h]
        imul    rdx, rax
        lea     rdx, [rdx+rdx*2]
        mov     rsi, [rsp+2104+PIC.pix]
        mov     rdi, r15
        call    plat_write_file
.close:
        mov     rdi, r15
        call    plat_close
.next:
        lea     rdi, [rsp+2104]
        call    pic_free
        mov     rdi, [rsp+2136]
        mov     rsi, [rsp+2144]
        call    plat_unmap
        jmp     .line
.done:
        xor     edi, edi
        jmp     plat_exit
.no_list:
        DIE     "cannot open the list of --picture-test"

%include "jpeg.inc"
%include "bmp.inc"
%include "resize.inc"
