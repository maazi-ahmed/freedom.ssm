; ======================================================================
; jpeg.inc - JPEG, as part of image.asm: baseline, extended and
;            progressive files with Huffman codes and 8-bit samples.
;
; All numbers of all blocks are read first, then transformed back (the
; integer transform of libjpeg, which Wuffs has too), and the colour parts
; are enlarged and mixed row by row.  A progressive file whose scans do not
; bring the first ten numbers of every block to their full precision would
; be smoothed by Wuffs; such a file is refused here.
;
; While a scan is read: r12 = the next byte, r13 = end of the file,
; rbx = bits read ahead (the next one is the highest), ebp = how many.
; ======================================================================

section CODE

j_short:
        PIC_BAIL "the JPEG is cut short"
j_bad:
        PIC_BAIL "the JPEG is damaged"
j_kind:
        PIC_BAIL "this kind of JPEG is not read (only Huffman codes and 8 bits, and the parts must fit evenly)"

; ---- bits -------------------------------------------------------------

jfill:                                  ; reads ahead; zeros behind a marker or the end, and counts those
        cmp     ebp, 56
        ja      .ret
        cmp     r12, r13
        jae     .fake
        movzx   eax, byte [r12]
        cmp     al, 0xFF
        jne     .put
        lea     rcx, [r12+1]
        cmp     rcx, r13
        jae     .fake
        cmp     byte [rcx], 0           ; FF 00 stands for FF, anything else is a marker
        jne     .fake
        inc     r12
.put:
        inc     r12
        mov     ecx, 56
        sub     ecx, ebp
        shl     rax, cl
        or      rbx, rax
        add     ebp, 8
        jmp     jfill
.fake:
        add     ebp, 8
        add     dword [r15+IC.fake], 8
        jmp     jfill
.ret:
        ret

jget:                                   ; ecx = how many (0..16) -> eax; changes rcx rdx
        mov     edx, ecx
        cmp     ebp, 32
        jge     .full
        call    jfill
.full:
        xor     eax, eax
        test    edx, edx
        jz      .ret
        mov     ecx, 64
        sub     ecx, edx
        mov     rax, rbx
        shr     rax, cl
        mov     ecx, edx
        shl     rbx, cl
        sub     ebp, edx
.ret:
        ret

jsym:                                   ; rsi = JH -> eax = the next value; changes rcx rdx
        cmp     ebp, 32
        jge     .full
        call    jfill
.full:
        mov     rax, rbx
        shr     rax, 55
        movzx   eax, word [rsi+rax*2+JH.look]
        test    eax, eax
        jz      .long
        mov     ecx, eax
        shr     ecx, 8
        shl     rbx, cl
        sub     ebp, ecx
        and     eax, 255
        ret
.long:
        mov     edx, 10
.length:
        mov     ecx, 64
        sub     ecx, edx
        mov     rax, rbx
        shr     rax, cl
        cmp     eax, [rsi+rdx*4+JH.maxcode]
        jle     .found
        inc     edx
        cmp     edx, 16
        jbe     .length
        jmp     j_bad
.found:
        add     eax, [rsi+rdx*4+JH.delta]
        cmp     eax, 255
        ja      j_bad
        mov     ecx, edx
        shl     rbx, cl
        sub     ebp, edx
        movzx   eax, byte [rsi+rax+JH.vals]
        ret

jvalue:                                 ; edx = bits (0..15) -> eax = the number they stand for; changes rcx rdx r8
        mov     r8d, edx
        mov     ecx, edx
        call    jget
        test    r8d, r8d
        jz      .ret
        lea     ecx, [r8-1]
        bt      eax, ecx                ; the upper half stands for itself
        jc      .ret
        mov     ecx, r8d
        mov     edx, -1
        shl     edx, cl
        lea     eax, [rax+rdx+1]
.ret:
        ret

; ---- one block: rdi = its 64 numbers, r14 = the JC; change rax rcx rdx rsi r8-r11 ------------

jblock_whole:                           ; baseline: all of it
        mov     eax, [r14+JC.td]
        imul    esi, eax, JH_size
        lea     rsi, [r15+rsi+IC.jh]
        call    jsym
        cmp     eax, 15
        ja      j_bad
        mov     edx, eax
        call    jvalue
        add     eax, [r14+JC.pred]
        mov     [r14+JC.pred], eax
        mov     [rdi], ax
        imul    esi, [r14+JC.ta], JH_size
        lea     rsi, [r15+rsi+IC.jh+4*JH_size]
        mov     r10d, 1
.next:
        call    jsym
        mov     r9d, eax
        shr     eax, 4                  ; zeros before the number
        and     r9d, 15                 ; its bits
        jnz     .number
        cmp     eax, 15
        jne     .ret                    ; the rest is zero
        add     r10d, 16
        cmp     r10d, 64
        jb      .next
        ret
.number:
        add     r10d, eax
        cmp     r10d, 63
        ja      j_bad
        mov     edx, r9d
        call    jvalue
        lea     rcx, [zigzag]
        movzx   ecx, byte [rcx+r10]
        mov     [rdi+rcx*2], ax
        inc     r10d
        cmp     r10d, 64
        jb      .next
.ret:
        ret

jblock_dc_first:                        ; progressive: the mean value, without its lowest bits
        imul    esi, [r14+JC.td], JH_size
        lea     rsi, [r15+rsi+IC.jh]
        call    jsym
        cmp     eax, 15
        ja      j_bad
        mov     edx, eax
        call    jvalue
        add     eax, [r14+JC.pred]
        mov     [r14+JC.pred], eax
        mov     ecx, [r15+IC.al]
        shl     eax, cl
        mov     [rdi], ax
        ret

jblock_dc_next:                         ; one more bit of it
        mov     ecx, 1
        call    jget
        mov     ecx, [r15+IC.al]
        shl     eax, cl
        or      [rdi], ax
        ret

jblock_ac_first:                        ; some of the other numbers, without their lowest bits
        cmp     dword [r15+IC.eobrun], 0
        je      .read
        dec     dword [r15+IC.eobrun]
        ret
.read:
        imul    esi, [r14+JC.ta], JH_size
        lea     rsi, [r15+rsi+IC.jh+4*JH_size]
        mov     r10d, [r15+IC.ss]
.next:
        cmp     r10d, [r15+IC.se]
        ja      .ret
        call    jsym
        mov     r9d, eax
        shr     eax, 4
        and     r9d, 15
        jnz     .number
        cmp     eax, 15
        jne     .end_run
        add     r10d, 16
        jmp     .next
.end_run:                               ; this block and more are done
        mov     r11d, eax
        mov     ecx, eax
        call    jget
        mov     ecx, r11d
        mov     edx, 1
        shl     edx, cl
        lea     eax, [rax+rdx-1]
        mov     [r15+IC.eobrun], eax
        ret
.number:
        add     r10d, eax
        cmp     r10d, [r15+IC.se]
        ja      j_bad
        mov     edx, r9d
        call    jvalue
        mov     ecx, [r15+IC.al]
        shl     eax, cl
        lea     rcx, [zigzag]
        movzx   ecx, byte [rcx+r10]
        mov     [rdi+rcx*2], ax
        inc     r10d
        jmp     .next
.ret:
        ret

; One more bit of numbers that are there already, and numbers that appear only now
jblock_ac_next:
        mov     r10d, [r15+IC.ss]
        cmp     dword [r15+IC.eobrun], 0
        jne     .run
        imul    esi, [r14+JC.ta], JH_size
        lea     rsi, [r15+rsi+IC.jh+4*JH_size]
.next:
        cmp     r10d, [r15+IC.se]
        ja      .run
        call    jsym
        mov     r11d, eax
        shr     r11d, 4                 ; zeros to pass over
        and     eax, 15
        jz      .zero
        cmp     eax, 1
        jne     j_bad
        mov     ecx, 1
        call    jget
        mov     ecx, [r15+IC.al]
        mov     r9d, 1
        shl     r9d, cl
        mov     r8d, r9d
        neg     r8d
        test    eax, eax
        cmovz   r9d, r8d                ; the new number
        jmp     .pass
.zero:
        xor     r9d, r9d
        cmp     r11d, 15
        je      .pass
        mov     ecx, r11d
        call    jget
        mov     ecx, r11d
        mov     edx, 1
        shl     edx, cl
        add     eax, edx
        mov     [r15+IC.eobrun], eax
        jmp     .run
.pass:                                  ; over r11d zeros; what is not zero gets its bit on the way
        lea     rcx, [zigzag]
        movzx   r8d, byte [rcx+r10]
        cmp     word [rdi+r8*2], 0
        je      .over
        call    .more
        jmp     .passed
.over:
        dec     r11d
        js      .place
.passed:
        inc     r10d
        cmp     r10d, [r15+IC.se]
        jbe     .pass
.place:
        test    r9d, r9d
        jz      .after
        cmp     r10d, [r15+IC.se]
        ja      j_bad
        lea     rcx, [zigzag]
        movzx   ecx, byte [rcx+r10]
        mov     [rdi+rcx*2], r9w
.after:
        inc     r10d
        jmp     .next
.run:                                   ; the rest of a block in a run: only the bits of what is there
        cmp     dword [r15+IC.eobrun], 0
        je      .ret
.rest:
        cmp     r10d, [r15+IC.se]
        ja      .run_done
        lea     rcx, [zigzag]
        movzx   r8d, byte [rcx+r10]
        cmp     word [rdi+r8*2], 0
        je      .rest_next
        call    .more
.rest_next:
        inc     r10d
        jmp     .rest
.run_done:
        dec     dword [r15+IC.eobrun]
.ret:
        ret
.more:                                  ; the number at r8 takes one more bit
        mov     ecx, 1
        call    jget
        test    eax, eax
        jz      .kept
        mov     ecx, [r15+IC.al]
        mov     eax, 1
        shl     eax, cl
        movsx   edx, word [rdi+r8*2]
        test    edx, eax
        jnz     .kept
        mov     ecx, eax
        neg     ecx
        test    edx, edx
        cmovs   eax, ecx
        add     [rdi+r8*2], ax
.kept:
        ret

; ---- a scan -----------------------------------------------------------
; The header is read: IC.ns parts, IC.sc their JC.  r12 = the first byte of the data.
jscan:
        SAVE    r14
        sub     rsp, 48
        ; [rsp] what reads a block, [rsp+8] units until the next restart, [rsp+12] unit row,
        ; [rsp+16] unit column, [rsp+20] part of the unit, [rsp+24] its rows, [rsp+28] its columns
        lea     rax, [jblock_whole]
        cmp     dword [r15+IC.progressive], 0
        je      .chosen
        cmp     dword [r15+IC.ss], 0
        jne     .ac
        lea     rax, [jblock_dc_first]
        cmp     dword [r15+IC.ah], 0
        je      .chosen
        lea     rax, [jblock_dc_next]
        jmp     .chosen
.ac:
        lea     rax, [jblock_ac_first]
        cmp     dword [r15+IC.ah], 0
        je      .chosen
        lea     rax, [jblock_ac_next]
.chosen:
        mov     [rsp], rax
        xor     ebx, ebx
        xor     ebp, ebp
        xor     eax, eax
        mov     [r15+IC.fake], eax
        mov     [r15+IC.eobrun], eax
        xor     ecx, ecx
.reset:
        imul    edx, ecx, JC_size
        mov     [r15+rdx+IC.comp+JC.pred], eax
        inc     ecx
        cmp     ecx, 4
        jb      .reset
        mov     eax, [r15+IC.restart]
        mov     [rsp+8], eax
        xor     eax, eax
        mov     [rsp+12], eax
        mov     [rsp+16], eax
.unit:
        cmp     dword [r15+IC.restart], 0
        je      .no_restart
        cmp     dword [rsp+8], 0
        jne     .count
        call    jrestart
        mov     eax, [r15+IC.restart]
        mov     [rsp+8], eax
.count:
        dec     dword [rsp+8]
.no_restart:
        cmp     dword [r15+IC.ns], 1
        jne     .many
        ; one part alone: its blocks, one by one
        imul    eax, [r15+IC.sc], JC_size
        lea     r14, [r15+rax+IC.comp]
        mov     eax, [rsp+12]
        imul    eax, [r14+JC.aw]
        add     eax, [rsp+16]
        shl     rax, 7
        add     rax, [r14+JC.coef]
        mov     rdi, rax
        call    [rsp]
        cmp     ebp, [r15+IC.fake]
        jl      j_short
        mov     eax, [rsp+16]
        inc     eax
        cmp     eax, [r14+JC.bw]
        jb      .column
        xor     eax, eax
        mov     ecx, [rsp+12]
        inc     ecx
        mov     [rsp+12], ecx
        cmp     ecx, [r14+JC.bh]
        jae     .done
.column:
        mov     [rsp+16], eax
        jmp     .unit
.many:                                  ; a unit has blocks of every part
        mov     dword [rsp+20], 0
.part:
        mov     eax, [rsp+20]
        imul    eax, [r15+rax*4+IC.sc], JC_size
        lea     r14, [r15+rax+IC.comp]
        mov     dword [rsp+24], 0
.v:
        mov     dword [rsp+28], 0
.h:
        mov     eax, [rsp+12]
        imul    eax, [r14+JC.v]
        add     eax, [rsp+24]
        imul    eax, [r14+JC.aw]
        mov     ecx, [rsp+16]
        imul    ecx, [r14+JC.h]
        add     eax, ecx
        add     eax, [rsp+28]
        shl     rax, 7
        add     rax, [r14+JC.coef]
        mov     rdi, rax
        call    [rsp]
        cmp     ebp, [r15+IC.fake]
        jl      j_short
        mov     eax, [rsp+28]
        inc     eax
        mov     [rsp+28], eax
        cmp     eax, [r14+JC.h]
        jb      .h
        mov     eax, [rsp+24]
        inc     eax
        mov     [rsp+24], eax
        cmp     eax, [r14+JC.v]
        jb      .v
        mov     eax, [rsp+20]
        inc     eax
        mov     [rsp+20], eax
        cmp     eax, [r15+IC.ns]
        jb      .part
        mov     eax, [rsp+16]
        inc     eax
        cmp     eax, [r15+IC.mcux]
        jb      .column
        xor     eax, eax
        mov     [rsp+16], eax
        mov     ecx, [rsp+12]
        inc     ecx
        mov     [rsp+12], ecx
        cmp     ecx, [r15+IC.mcuy]
        jb      .unit
.done:
        add     rsp, 48
        RESTORE r14
        ret

jrestart:                               ; the bits that are left go, a marker FF Dn follows
        xor     ebx, ebx
        xor     ebp, ebp
        xor     eax, eax
        mov     [r15+IC.fake], eax
        mov     [r15+IC.eobrun], eax
        xor     ecx, ecx
.reset:
        imul    edx, ecx, JC_size
        mov     [r15+rdx+IC.comp+JC.pred], eax
        inc     ecx
        cmp     ecx, 4
        jb      .reset
.seek:
        lea     rax, [r12+1]
        cmp     rax, r13
        jae     j_short
        cmp     byte [r12], 0xFF
        jne     .on
        movzx   eax, byte [r12+1]
        cmp     al, 0xFF
        je      .on
        cmp     al, 0
        je      .on
        and     al, 0xF8
        cmp     al, 0xD0
        jne     j_bad
        add     r12, 2
        ret
.on:
        inc     r12
        jmp     .seek

; ---- the inverse transform --------------------------------------------
; 8 numbers at %1, %2 bytes apart, to 8 sums left in: eax ecx r8d r9d r10d r11d ebp ebx = out 0..7
; (before rounding).  [rsp] 32 bytes of scratch memory
%macro IDCT8 2
        ; the even ones
        mov     r8d, [%1+2*%2]
        mov     r9d, [%1+6*%2]
        lea     r10d, [r8+r9]
        imul    r10d, r10d, 4433
        imul    r8d, r8d, 6270
        add     r8d, r10d               ; cb2
        imul    r9d, r9d, -15137
        add     r9d, r10d               ; cb6
        mov     r10d, [%1]
        mov     r11d, [%1+4*%2]
        lea     eax, [r10+r11]
        shl     eax, 13                 ; sum
        sub     r10d, r11d
        shl     r10d, 13                ; difference
        lea     ecx, [rax+r8]
        mov     [rsp], ecx              ; cd0
        sub     eax, r8d
        mov     [rsp+12], eax           ; cd3
        lea     ecx, [r10+r9]
        mov     [rsp+4], ecx            ; cd1
        sub     r10d, r9d
        mov     [rsp+8], r10d           ; cd2
        ; the odd ones
        mov     r8d, [%1+1*%2]
        mov     r9d, [%1+3*%2]
        mov     r10d, [%1+5*%2]
        mov     r11d, [%1+7*%2]
        lea     ebp, [r11+r9]           ; 7 + 3
        lea     ebx, [r10+r8]           ; 5 + 1
        lea     eax, [rbp+rbx]
        imul    eax, eax, 9633
        imul    ebp, ebp, -16069
        add     ebp, eax                ; cl73
        imul    ebx, ebx, -3196
        add     ebx, eax                ; cl51
        lea     eax, [r11+r8]
        imul    eax, eax, -7373         ; ci71
        lea     ecx, [r10+r9]
        imul    ecx, ecx, -20995        ; ci53
        imul    r8d, r8d, 12299
        add     r8d, eax
        add     r8d, ebx                ; ck1
        imul    r9d, r9d, 25172
        add     r9d, ecx
        add     r9d, ebp                ; ck3
        imul    r10d, r10d, 16819
        add     r10d, ecx
        add     r10d, ebx               ; ck5
        imul    r11d, r11d, 2446
        add     r11d, eax
        add     r11d, ebp               ; ck7
        ; the eight results
        mov     ebx, [rsp]
        mov     eax, ebx
        add     eax, r8d                ; 0
        sub     ebx, r8d                ; 7
        mov     ecx, [rsp+4]
        mov     ebp, ecx
        add     ecx, r9d                ; 1
        sub     ebp, r9d                ; 6
        mov     r8d, [rsp+8]
        mov     [rsp+16], r8d
        add     r8d, r10d               ; 2
        sub     [rsp+16], r10d          ; 5
        mov     r9d, [rsp+12]
        mov     [rsp+20], r9d
        add     r9d, r11d               ; 3
        sub     [rsp+20], r11d          ; 4
        mov     r10d, [rsp+20]          ; 4
        mov     r11d, [rsp+16]          ; 5
%endmacro

%macro ICOL 2                           ; result %1 into row %2 of the columns' workspace
        add     %1, 1024
        sar     %1, 11
        mov     [rdi+%2*32], %1
%endmacro

%macro IROW 4                           ; result %1 (%2 in 64 bits, %3 its byte) to the byte %4 of the row
        add     %1, 131072
        shr     %1, 18
        and     %1, 1023
        movzx   %1, byte [rsi+%2]
        mov     [rdx+%4], %3
%endmacro

; rsi = 64 numbers, rdi = their steps, rdx = where the block goes, rcx = bytes of a row there
jidct:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 32+256+256+16
        mov     r14, rdx
        mov     r15, rcx
        ; most blocks of smooth pictures have nothing but their mean value
        movzx   eax, word [rsi+2]
        mov     ecx, 2
.any:
        or      ax, [rsi+rcx*2]
        inc     ecx
        cmp     ecx, 64
        jb      .any
        test    eax, eax
        jnz     .whole
        movsx   eax, word [rsi]
        movzx   ecx, word [rdi]
        imul    eax, ecx
        shl     eax, 2
        add     eax, 16
        shr     eax, 5
        and     eax, 1023
        lea     rcx, [jclamp]
        movzx   eax, byte [rcx+rax]
        mov     rcx, 0x0101010101010101
        imul    rax, rcx
        mov     ecx, 8
.flat:
        mov     [r14], rax
        add     r14, r15
        dec     ecx
        jnz     .flat
        jmp     .ret
.whole:
        xor     ecx, ecx
.dequantize:
        movsx   eax, word [rsi+rcx*2]
        movzx   edx, word [rdi+rcx*2]
        imul    eax, edx
        mov     [rsp+32+rcx*4], eax
        inc     ecx
        cmp     ecx, 64
        jb      .dequantize
        lea     r12, [rsp+32]           ; the numbers
        lea     rdi, [rsp+32+256]       ; after the columns
        xor     r13d, r13d
.column:
        IDCT8   r12, 32
        ICOL    eax, 0
        ICOL    ecx, 1
        ICOL    r8d, 2
        ICOL    r9d, 3
        ICOL    r10d, 4
        ICOL    r11d, 5
        ICOL    ebp, 6
        ICOL    ebx, 7
        add     r12, 4
        add     rdi, 4
        inc     r13d
        cmp     r13d, 8
        jb      .column
        lea     r12, [rsp+32+256]
        lea     rsi, [jclamp]
        mov     rdx, r14
        xor     r13d, r13d
.row:
        IDCT8   r12, 4
        IROW    eax, rax, al, 0
        IROW    ecx, rcx, cl, 1
        IROW    r8d, r8, r8b, 2
        IROW    r9d, r9, r9b, 3
        IROW    r10d, r10, r10b, 4
        IROW    r11d, r11, r11b, 5
        IROW    ebp, rbp, bpl, 6
        IROW    ebx, rbx, bl, 7
        add     rdx, r15
        add     r12, 32
        inc     r13d
        cmp     r13d, 8
        jb      .row
.ret:
        add     rsp, 32+256+256+16
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- the file ---------------------------------------------------------

jpeg_read:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [r15+IC.data]
        add     r12, 2
        mov     r13, [r15+IC.end]
.marker:
        cmp     r12, r13
        jae     .ended
        cmp     byte [r12], 0xFF
        jne     .stray
.fill:
        inc     r12
        cmp     r12, r13
        jae     .ended
        cmp     byte [r12], 0xFF
        je      .fill
        movzx   ebx, byte [r12]
        inc     r12
        test    ebx, ebx
        jz      .marker
        cmp     ebx, 0xD9
        je      .ended
        cmp     ebx, 0x01
        je      .marker
        mov     eax, ebx
        and     eax, 0xF8
        cmp     eax, 0xD0
        je      .marker
        ; everything else has a length
        lea     rax, [r12+2]
        cmp     rax, r13
        ja      j_short
        movzx   eax, word [r12]
        bswap     eax
        shr     eax, 16
        cmp     eax, 2
        jb      j_bad
        lea     r14, [r12+rax]          ; what follows
        cmp     r14, r13
        ja      j_short
        lea     ecx, [rax-2]            ; bytes of the segment
        add     r12, 2
        cmp     ebx, 0xC0
        je      .sof
        cmp     ebx, 0xC1
        je      .sof
        cmp     ebx, 0xC2
        je      .sof
        cmp     ebx, 0xC4
        je      .dht
        cmp     ebx, 0xDB
        je      .dqt
        cmp     ebx, 0xDD
        je      .dri
        cmp     ebx, 0xDA
        je      .sos
        cmp     ebx, 0xE0
        je      .app0
        cmp     ebx, 0xEE
        je      .app14
        cmp     ebx, 0xDC
        je      j_kind
        cmp     ebx, 0xC3
        jb      .skip
        cmp     ebx, 0xCF
        jbe     j_kind                  ; lossless, arithmetic codes and the like
.skip:
        mov     r12, r14
        jmp     .marker
.stray:
        inc     r12
        jmp     .marker
.app0:
        cmp     ecx, 5
        jb      .skip
        cmp     dword [r12], 'JFIF'
        jne     .skip
        cmp     byte [r12+4], 0
        jne     .skip
        mov     dword [r15+IC.jfif], 1
        jmp     .skip
.app14:
        cmp     ecx, 12
        jb      .skip
        cmp     dword [r12], 'Adob'
        jne     .skip
        cmp     byte [r12+4], 'e'
        jne     .skip
        mov     eax, 1
        cmp     byte [r12+11], 0
        je      .adobe
        mov     eax, 2
.adobe:
        mov     [r15+IC.adobe], eax
        jmp     .skip
.dri:
        cmp     ecx, 2
        jb      j_bad
        movzx   eax, word [r12]
        bswap     eax
        shr     eax, 16
        mov     [r15+IC.restart], eax
        jmp     .skip
.dqt:
        cmp     r12, r14
        jae     .skip
        movzx   eax, byte [r12]
        inc     r12
        mov     ebx, eax
        and     ebx, 15                 ; which table
        shr     eax, 4                  ; 1 = two bytes a step
        cmp     ebx, 3
        ja      j_bad
        cmp     eax, 1
        ja      j_bad
        mov     ebp, eax
        lea     ecx, [rax+1]
        shl     ecx, 6
        mov     rax, r14
        sub     rax, r12
        cmp     rax, rcx
        jb      j_bad
        mov     dword [r15+rbx*4+IC.qt_set], 1
        shl     ebx, 7                  ; bytes of a table
        lea     rdi, [r15+rbx+IC.qt]
        xor     ecx, ecx
.step:
        movzx   eax, byte [r12]
        inc     r12
        test    ebp, ebp
        jz      .one_byte
        shl     eax, 8
        mov     al, [r12]
        inc     r12
.one_byte:
        lea     rdx, [zigzag]
        movzx   edx, byte [rdx+rcx]
        mov     [rdi+rdx*2], ax
        inc     ecx
        cmp     ecx, 64
        jb      .step
        jmp     .dqt
.dht:
        cmp     r12, r14
        jae     .skip
        mov     rax, r14
        sub     rax, r12
        cmp     rax, 17
        jb      j_bad
        movzx   eax, byte [r12]
        inc     r12
        mov     ebx, eax
        and     ebx, 15
        shr     eax, 4                  ; 0 = mean values, 1 = the others
        cmp     ebx, 3
        ja      j_bad
        cmp     eax, 1
        ja      j_bad
        lea     eax, [rbx+rax*4]
        imul    eax, eax, JH_size
        lea     rdi, [r15+rax+IC.jh]
        call    jtable
        jmp     .dht
.sof:
        cmp     dword [r15+IC.framed], 0
        jne     j_bad
        cmp     ecx, 6
        jb      j_bad
        cmp     byte [r12], 8
        jne     j_kind
        xor     eax, eax
        cmp     ebx, 0xC2
        sete    al
        mov     [r15+IC.progressive], eax
        movzx   ebp, byte [r12+5]       ; parts
        cmp     ebp, 1
        je      .parts
        cmp     ebp, 3
        je      .parts
        cmp     ebp, 4
        jne     j_kind
.parts:
        mov     [r15+IC.ncomp], ebp
        lea     eax, [rbp+rbp*2+6]
        cmp     ecx, eax
        jb      j_bad
        movzx   ecx, word [r12+3]
        bswap     ecx
        shr     ecx, 16
        movzx   edx, word [r12+1]
        bswap     edx
        shr     edx, 16
        call    pic_sized
        xor     ebx, ebx
.part_in:
        imul    edi, ebx, JC_size
        lea     rdi, [r15+rdi+IC.comp]
        lea     eax, [rbx+rbx*2+6]
        movzx   ecx, byte [r12+rax]
        mov     [rdi+JC.id], ecx
        movzx   ecx, byte [r12+rax+1]
        mov     edx, ecx
        shr     edx, 4
        and     ecx, 15
        cmp     ebp, 1                  ; alone, a part has blocks of its own size
        jne     .factors
        mov     edx, 1
        mov     ecx, 1
.factors:
        cmp     edx, 1
        jb      j_bad
        cmp     edx, 4
        ja      j_bad
        cmp     ecx, 1
        jb      j_bad
        cmp     ecx, 4
        ja      j_bad
        mov     [rdi+JC.h], edx
        mov     [rdi+JC.v], ecx
        cmp     edx, [r15+IC.hmax]
        jbe     .h_kept
        mov     [r15+IC.hmax], edx
.h_kept:
        cmp     ecx, [r15+IC.vmax]
        jbe     .v_kept
        mov     [r15+IC.vmax], ecx
.v_kept:
        movzx   ecx, byte [r12+rax+2]
        cmp     ecx, 3
        ja      j_bad
        mov     [rdi+JC.tq], ecx
        inc     ebx
        cmp     ebx, ebp
        jb      .part_in
        ; units of the picture
        mov     ecx, [r15+IC.hmax]
        shl     ecx, 3
        mov     eax, [r15+IC.w]
        lea     eax, [rax+rcx-1]
        xor     edx, edx
        div     ecx
        mov     [r15+IC.mcux], eax
        mov     ecx, [r15+IC.vmax]
        shl     ecx, 3
        mov     eax, [r15+IC.h]
        lea     eax, [rax+rcx-1]
        xor     edx, edx
        div     ecx
        mov     [r15+IC.mcuy], eax
        xor     ebx, ebx
.part_size:
        imul    edi, ebx, JC_size
        lea     rdi, [r15+rdi+IC.comp]
        mov     eax, [r15+IC.hmax]
        xor     edx, edx
        div     dword [rdi+JC.h]
        test    edx, edx
        jnz     j_kind
        mov     [rdi+JC.inh], eax
        mov     eax, [r15+IC.vmax]
        xor     edx, edx
        div     dword [rdi+JC.v]
        test    edx, edx
        jnz     j_kind
        mov     [rdi+JC.inv], eax
        mov     eax, [r15+IC.mcux]
        imul    eax, [rdi+JC.h]
        mov     [rdi+JC.aw], eax
        mov     eax, [r15+IC.mcuy]
        imul    eax, [rdi+JC.v]
        mov     [rdi+JC.ah], eax
        ; its own pixels, rounded up, then its blocks
        mov     eax, [r15+IC.w]
        add     eax, [rdi+JC.inh]
        dec     eax
        xor     edx, edx
        div     dword [rdi+JC.inh]
        add     eax, 7
        shr     eax, 3
        mov     [rdi+JC.bw], eax
        mov     eax, [r15+IC.h]
        add     eax, [rdi+JC.inv]
        dec     eax
        xor     edx, edx
        div     dword [rdi+JC.inv]
        add     eax, 7
        shr     eax, 3
        mov     [rdi+JC.bh], eax
        push    rdi
        push    rdi
        mov     eax, [rdi+JC.aw]
        imul    eax, [rdi+JC.ah]
        mov     edi, eax
        shl     rdi, 7
        add     rdi, 64
        call    pic_alloc
        pop     rdi
        pop     rdi
        mov     [rdi+JC.coef], rax
        mov     rax, -1
        mov     [rdi+JC.al], rax
        mov     [rdi+JC.al+8], rax
        inc     ebx
        cmp     ebx, ebp
        jb      .part_size
        mov     dword [r15+IC.framed], 1
        jmp     .skip
.sos:
        cmp     dword [r15+IC.framed], 0
        je      j_bad
        cmp     ecx, 6
        jb      j_bad
        movzx   ebp, byte [r12]
        cmp     ebp, 1
        jb      j_bad
        cmp     ebp, [r15+IC.ncomp]
        ja      j_bad
        lea     eax, [rbp*2+4]
        cmp     ecx, eax
        jb      j_bad
        mov     [r15+IC.ns], ebp
        movzx   eax, byte [r12+rbp*2+1]
        mov     [r15+IC.ss], eax
        movzx   eax, byte [r12+rbp*2+2]
        mov     [r15+IC.se], eax
        movzx   eax, byte [r12+rbp*2+3]
        mov     ecx, eax
        shr     eax, 4
        and     ecx, 15
        mov     [r15+IC.ah], eax
        mov     [r15+IC.al], ecx
        cmp     dword [r15+IC.progressive], 0
        je      .baseline
        mov     eax, [r15+IC.se]
        cmp     eax, 63
        ja      j_bad
        cmp     [r15+IC.ss], eax
        ja      j_bad
        cmp     dword [r15+IC.ss], 0
        jne     .only_ac
        test    eax, eax
        jnz     j_bad
        jmp     .bits
.only_ac:
        cmp     ebp, 1
        jne     j_bad
.bits:
        cmp     dword [r15+IC.al], 13
        ja      j_bad
        mov     eax, [r15+IC.ah]
        test    eax, eax
        jz      .parts_of
        dec     eax
        cmp     eax, [r15+IC.al]
        jne     j_bad
        jmp     .parts_of
.baseline:
        xor     eax, eax
        mov     [r15+IC.ss], eax
        mov     [r15+IC.ah], eax
        mov     [r15+IC.al], eax
        mov     dword [r15+IC.se], 63
.parts_of:
        xor     ebx, ebx
.named:
        movzx   eax, byte [r12+rbx*2+1]
        xor     ecx, ecx
.find:
        imul    edx, ecx, JC_size
        cmp     eax, [r15+rdx+IC.comp+JC.id]
        je      .found
        inc     ecx
        cmp     ecx, [r15+IC.ncomp]
        jb      .find
        jmp     j_bad
.found:
        mov     [r15+rbx*4+IC.sc], ecx
        lea     rdi, [r15+rdx+IC.comp]
        movzx   eax, byte [r12+rbx*2+2]
        mov     ecx, eax
        shr     eax, 4
        and     ecx, 15
        cmp     eax, 3
        ja      j_bad
        cmp     ecx, 3
        ja      j_bad
        mov     [rdi+JC.td], eax
        mov     [rdi+JC.ta], ecx
        mov     dword [rdi+JC.seen], 1
        ; the codes this scan needs must be there
        cmp     dword [r15+IC.progressive], 0
        je      .need_dc
        cmp     dword [r15+IC.ss], 0
        jne     .need_ac
        cmp     dword [r15+IC.ah], 0
        jne     .steps_of
.need_dc:
        imul    eax, [rdi+JC.td], JH_size
        cmp     dword [r15+rax+IC.jh+JH.set], 0
        je      j_bad
        cmp     dword [r15+IC.progressive], 0
        jne     .steps_of
.need_ac:
        imul    eax, [rdi+JC.ta], JH_size
        cmp     dword [r15+rax+IC.jh+4*JH_size+JH.set], 0
        je      j_bad
.steps_of:                              ; its steps are those that hold when it comes first
        cmp     dword [rdi+JC.latched], 0
        jne     .latched
        mov     eax, [rdi+JC.tq]
        cmp     dword [r15+rax*4+IC.qt_set], 0
        je      j_bad
        shl     eax, 7
        lea     rsi, [r15+rax+IC.qt]
        push    rdi
        lea     rdi, [rdi+JC.qt]
        mov     ecx, 32
        rep     movsd
        pop     rdi
        mov     dword [rdi+JC.latched], 1
.latched:
        cmp     dword [r15+IC.progressive], 0
        je      .named_next
        mov     ecx, [r15+IC.ss]        ; how precise the first ten numbers are now
        mov     eax, [r15+IC.al]
.precise:
        cmp     ecx, 9
        ja      .named_next
        cmp     ecx, [r15+IC.se]
        ja      .named_next
        mov     [rdi+rcx+JC.al], al
        inc     ecx
        jmp     .precise
.named_next:
        inc     ebx
        cmp     ebx, ebp
        jb      .named
        cmp     ebp, 1                  ; a unit of several parts holds 10 blocks at most
        je      .unit_fits
        xor     eax, eax
        xor     ecx, ecx
.blocks:
        imul    edx, [r15+rcx*4+IC.sc], JC_size
        mov     esi, [r15+rdx+IC.comp+JC.h]
        imul    esi, [r15+rdx+IC.comp+JC.v]
        add     eax, esi
        inc     ecx
        cmp     ecx, ebp
        jb      .blocks
        cmp     eax, 10
        ja      j_kind
.unit_fits:
        mov     r12, r14
        inc     dword [r15+IC.scans]
        cmp     dword [r15+IC.scans], 1024
        ja      j_bad
        call    jscan
        jmp     .marker

.ended:
        cmp     dword [r15+IC.scans], 0
        je      j_short
        xor     ebx, ebx
.complete:
        imul    edi, ebx, JC_size
        lea     rdi, [r15+rdi+IC.comp]
        cmp     dword [rdi+JC.seen], 0
        je      j_short
        cmp     dword [r15+IC.progressive], 0
        je      .complete_next
        cmp     qword [rdi+JC.al], 0
        jne     j_short
        cmp     word [rdi+JC.al+8], 0
        jne     j_short
.complete_next:
        inc     ebx
        cmp     ebx, [r15+IC.ncomp]
        jb      .complete

        ; ---- blocks to pixels
        xor     ebx, ebx
.plane:
        imul    ebp, ebx, JC_size
        lea     rbp, [r15+rbp+IC.comp]
        mov     eax, [rbp+JC.aw]
        imul    eax, [rbp+JC.ah]
        mov     edi, eax
        shl     rdi, 6
        add     rdi, 64
        call    pic_alloc
        mov     [rbp+JC.plane], rax
        xor     r12d, r12d              ; block row
.block_row:
        xor     r13d, r13d              ; block column
.block:
        mov     eax, r12d
        imul    eax, [rbp+JC.aw]
        add     eax, r13d
        shl     rax, 7
        add     rax, [rbp+JC.coef]
        mov     rsi, rax
        lea     rdi, [rbp+JC.qt]
        mov     ecx, [rbp+JC.aw]
        shl     ecx, 3                  ; bytes of a row of pixels
        mov     eax, r12d
        imul    eax, ecx
        add     eax, r13d
        shl     rax, 3
        add     rax, [rbp+JC.plane]
        mov     rdx, rax
        call    jidct
        inc     r13d
        cmp     r13d, [rbp+JC.aw]
        jb      .block
        inc     r12d
        cmp     r12d, [rbp+JC.ah]
        jb      .block_row
        inc     ebx
        cmp     ebx, [r15+IC.ncomp]
        jb      .plane
        call    jcolour
        RESTORE rbx, rbp, r12, r13, r14
        ret

; A table of codes: r12 = 16 counts and the values, r14 = end of the segment, rdi = JH.  Moves r12 behind them
jtable:
        SAVE    rbx, rbp
        mov     rbx, rdi
        xor     eax, eax
        mov     rdi, rbx
        mov     ecx, JH_size / 4
        rep     stosd
        xor     ebp, ebp                ; values altogether
        xor     ecx, ecx
.count:
        movzx   eax, byte [r12+rcx]
        add     ebp, eax
        inc     ecx
        cmp     ecx, 16
        jb      .count
        cmp     ebp, 256
        ja      j_bad
        mov     rax, r14
        sub     rax, r12
        sub     rax, 16
        cmp     rax, rbp
        jl      j_bad
        lea     rdi, [rbx+JH.vals]
        lea     rsi, [r12+16]
        mov     ecx, ebp
        rep     movsb
        xor     r8d, r8d                ; code
        xor     r9d, r9d                ; place of the value
        mov     r10d, 1                 ; length
.length:
        mov     eax, r9d
        sub     eax, r8d
        mov     [rbx+r10*4+JH.delta], eax
        movzx   r11d, byte [r12+r10-1]  ; codes of this length
        mov     dword [rbx+r10*4+JH.maxcode], -1
        test    r11d, r11d
        jz      .none
        lea     eax, [r8+r11]
        mov     ecx, r10d
        mov     edx, 1
        shl     edx, cl
        cmp     eax, edx
        ja      j_bad
        dec     eax
        mov     [rbx+r10*4+JH.maxcode], eax
        cmp     r10d, 9
        ja      .long
.short:                                 ; every 9 bits that begin with this code
        mov     ecx, 9
        sub     ecx, r10d
        mov     eax, r8d
        shl     eax, cl
        mov     edx, 1
        shl     edx, cl
        movzx   ecx, byte [rbx+r9+JH.vals]
        mov     esi, r10d
        shl     esi, 8
        or      ecx, esi
.fill:
        mov     [rbx+rax*2+JH.look], cx
        inc     eax
        dec     edx
        jnz     .fill
        inc     r8d
        inc     r9d
        dec     r11d
        jnz     .short
        jmp     .none
.long:
        add     r8d, r11d
        add     r9d, r11d
.none:
        add     r8d, r8d
        inc     r10d
        cmp     r10d, 16
        jbe     .length
        mov     dword [rbx+JH.set], 1
        lea     r12, [r12+rbp+16]
        RESTORE rbx, rbp
        ret

; ---- the parts to RGB -------------------------------------------------
; How a part is made as wide as the picture
UP_DIRECT       equ 0
UP_BOX          equ 1
UP_H1V2         equ 2                   ; the "triangle" ones: 3 parts of the near sample and 1 of the far one
UP_H2V1         equ 3
UP_H2V2         equ 4

jcolour:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 80
        ; [rsp] the four rows, [rsp+32] pixel, [rsp+40] row, [rsp+44] triangles, [rsp+48] mixing
        ; triangles are used if any part is halved
        xor     eax, eax
        xor     ebx, ebx
.halved:
        imul    edx, ebx, JC_size
        mov     ecx, [r15+rdx+IC.comp+JC.inh]
        mov     esi, [r15+rdx+IC.comp+JC.inv]
        cmp     ecx, 2
        ja      .halved_next
        cmp     esi, 2
        ja      .halved_next
        cmp     ecx, 1
        jne     .yes
        cmp     esi, 1
        je      .halved_next
.yes:
        mov     eax, 1
.halved_next:
        inc     ebx
        cmp     ebx, [r15+IC.ncomp]
        jb      .halved
        mov     [rsp+44], eax
        xor     ebx, ebx
.kind:
        imul    ebp, ebx, JC_size
        lea     rbp, [r15+rbp+IC.comp]
        mov     ecx, [rbp+JC.inh]
        mov     edx, [rbp+JC.inv]
        mov     eax, UP_DIRECT
        cmp     ecx, 1
        je      .box_chosen
        mov     eax, UP_BOX
.box_chosen:
        cmp     dword [rsp+44], 0
        je      .chosen
        cmp     ecx, 1
        jne     .two
        cmp     edx, 2
        jne     .chosen
        mov     eax, UP_H1V2
        jmp     .chosen
.two:
        cmp     ecx, 2
        jne     .chosen
        cmp     edx, 1
        jne     .two_two
        mov     eax, UP_H2V1
        jmp     .chosen
.two_two:
        cmp     edx, 2
        jne     .chosen
        mov     eax, UP_H2V2
.chosen:
        mov     [rbp+JC.kind], eax
        mov     edi, [r15+IC.w]
        add     edi, 16
        call    pic_alloc
        mov     [rbp+JC.row], rax
        inc     ebx
        cmp     ebx, [r15+IC.ncomp]
        jb      .kind

        ; how the parts are mixed: 0 gray, 1 YCbCr, 2 RGB, 3 CMYK, 4 YCCK
        xor     eax, eax
        cmp     dword [r15+IC.ncomp], 1
        je      .mixing
        cmp     dword [r15+IC.ncomp], 4
        jne     .three
        mov     eax, 3
        cmp     dword [r15+IC.adobe], 2
        jne     .mixing
        mov     eax, 4
        jmp     .mixing
.three:
        mov     eax, 1
        cmp     dword [r15+IC.jfif], 0
        jne     .mixing
        cmp     dword [r15+IC.adobe], 1
        je      .is_rgb
        cmp     dword [r15+IC.adobe], 0
        jne     .mixing
        cmp     dword [r15+IC.comp+JC.id], 'R'
        jne     .mixing
        cmp     dword [r15+JC_size+IC.comp+JC.id], 'G'
        jne     .mixing
        cmp     dword [r15+2*JC_size+IC.comp+JC.id], 'B'
        jne     .mixing
.is_rgb:
        mov     eax, 2
.mixing:
        mov     [rsp+48], eax
        mov     rax, [r15+IC.pic]
        mov     rax, [rax+PIC.pix]
        mov     [rsp+32], rax
        mov     dword [rsp+40], 0
.row:
        xor     ebx, ebx
.wide:
        imul    ebp, ebx, JC_size
        lea     rbp, [r15+rbp+IC.comp]
        mov     eax, [rsp+40]
        xor     edx, edx
        div     dword [rbp+JC.inv]
        mov     ecx, [rbp+JC.aw]
        shl     ecx, 3
        mov     edx, ecx                ; bytes of a row of the part
        imul    rax, rcx
        add     rax, [rbp+JC.plane]
        mov     rsi, rax                ; the near row
        mov     rdi, rax                ; the far one
        cmp     dword [rsp+44], 0
        je      .far
        cmp     dword [rbp+JC.inv], 2
        jne     .far
        mov     eax, [rsp+40]
        test    eax, eax
        jz      .far
        mov     ecx, [r15+IC.h]
        dec     ecx
        cmp     eax, ecx
        jne     .middle
        test    ecx, 1                  ; the last row of an even height has nothing below
        jnz     .far
.middle:
        sub     rdi, rdx
        test    eax, 1
        jz      .far
        lea     rdi, [rsi+rdx]
.far:
        mov     eax, [r15+IC.w]
        add     eax, [rbp+JC.inh]
        dec     eax
        xor     edx, edx
        div     dword [rbp+JC.inh]
        mov     ecx, eax                ; samples of the row
        mov     rdx, [rbp+JC.row]
        mov     r8d, [rsp+40]
        and     r8d, 1
        inc     r8d
        mov     eax, [rbp+JC.kind]
        cmp     eax, UP_DIRECT
        jne     .enlarge
        mov     [rsp+rbx*8], rsi
        jmp     .wide_next
.enlarge:
        mov     [rsp+rbx*8], rdx
        mov     r9d, [rbp+JC.inh]
        call    jup
.wide_next:
        inc     ebx
        cmp     ebx, [r15+IC.ncomp]
        jb      .wide
        mov     rdi, [rsp+32]
        mov     rsi, [rsp]
        mov     rbx, [rsp+8]
        mov     rbp, [rsp+16]
        mov     r12, [rsp+24]
        mov     r13d, [r15+IC.w]
        mov     r14d, [rsp+48]
        call    jmix
        mov     [rsp+32], rdi
        inc     dword [rsp+40]
        mov     eax, [rsp+40]
        cmp     eax, [r15+IC.h]
        jb      .row
        add     rsp, 80
        RESTORE rbx, rbp, r12, r13, r14
        ret

; eax = how, rsi = the near row, rdi = the far one, rdx = result, ecx = samples, r8d = 1 or 2 (rounding
; of UP_H1V2), r9d = pixels for a sample (UP_BOX).  Changes rax rcx rdx rsi rdi r8-r11
jup:
        cmp     eax, UP_H1V2
        jb      .box
        je      .h1v2
        cmp     eax, UP_H2V1
        je      .h2v1
.h2v2:                                  ; a column of the two rows is 3 near + far, then the same along the row
        movzx   eax, byte [rsi]
        movzx   r10d, byte [rdi]
        lea     r10d, [r10+rax*2]
        add     r10d, eax               ; this column
        mov     r11d, r10d              ; the one before: itself at the edge
.h2v2_next:
        mov     r9d, r10d               ; the one after: itself at the other
        cmp     ecx, 1
        je      .h2v2_after
        movzx   eax, byte [rsi+1]
        movzx   r9d, byte [rdi+1]
        lea     r9d, [r9+rax*2]
        add     r9d, eax
.h2v2_after:
        lea     eax, [r10+r10*2]
        lea     r8d, [rax+r11+8]
        shr     r8d, 4
        mov     [rdx], r8b
        lea     r8d, [rax+r9+7]
        shr     r8d, 4
        mov     [rdx+1], r8b
        add     rdx, 2
        mov     r11d, r10d
        mov     r10d, r9d
        inc     rsi
        inc     rdi
        dec     ecx
        jnz     .h2v2_next
        ret
.h2v1:
        movzx   r10d, byte [rsi]
        mov     r11d, -1                ; there is none before
.h2v1_next:
        cmp     r11d, -1
        jne     .h2v1_before
        mov     [rdx], r10b             ; the first pixel is the first sample
        jmp     .h2v1_right
.h2v1_before:
        lea     eax, [r10+r10*2]
        lea     eax, [rax+r11+1]
        shr     eax, 2
        mov     [rdx], al
.h2v1_right:
        cmp     ecx, 1
        je      .h2v1_last
        movzx   r9d, byte [rsi+1]
        lea     eax, [r10+r10*2]
        lea     eax, [rax+r9+2]
        shr     eax, 2
        mov     [rdx+1], al
        add     rdx, 2
        mov     r11d, r10d
        mov     r10d, r9d
        inc     rsi
        dec     ecx
        jmp     .h2v1_next
.h2v1_last:
        mov     [rdx+1], r10b           ; and the last one the last sample
        ret
.h1v2:
        mov     eax, [r15+IC.w]
        mov     r9d, eax
.h1v2_next:
        movzx   eax, byte [rsi]
        lea     eax, [rax+rax*2]
        movzx   ecx, byte [rdi]
        add     eax, ecx
        add     eax, r8d
        shr     eax, 2
        mov     [rdx], al
        inc     rsi
        inc     rdi
        inc     rdx
        dec     r9d
        jnz     .h1v2_next
        ret
.box:
        mov     al, [rsi]
        inc     rsi
        mov     r8d, r9d
.box_same:
        mov     [rdx], al
        inc     rdx
        dec     r8d
        jnz     .box_same
        dec     ecx
        jnz     .box
        ret

; rdi = pixels, rsi rbx rbp r12 = rows of the parts, r13d = width, r14d = how to mix.  Moves rdi behind the row
jmix:
        xor     r8d, r8d                ; column
.pixel:
        movzx   eax, byte [rsi+r8]
        test    r14d, r14d
        jz      .gray
        movzx   ecx, byte [rbx+r8]
        movzx   edx, byte [rbp+r8]
        cmp     r14d, 2
        je      .rgb
        cmp     r14d, 3
        je      .cmyk
        ; YCbCr, in 16.16 with the factors of JFIF
        shl     eax, 16
        add     eax, 32768
        sub     ecx, 128
        sub     edx, 128
        imul    r9d, edx, 91881
        add     r9d, eax                ; red
        imul    edx, edx, -46802
        add     edx, eax
        imul    r10d, ecx, -22554
        add     r10d, edx               ; green
        imul    ecx, ecx, 116130
        add     ecx, eax                ; blue
        sar     r9d, 16
        sar     r10d, 16
        sar     ecx, 16
        mov     eax, r9d
        call    .hold
        mov     r9d, eax
        mov     eax, r10d
        call    .hold
        mov     r10d, eax
        mov     eax, ecx
        call    .hold
        cmp     r14d, 4
        je      .ycck
        mov     [rdi], r9b
        mov     [rdi+1], r10b
        mov     [rdi+2], al
        jmp     .next
.ycck:                                  ; the three are ink: turned round, then all darkened by the fourth
        mov     ecx, 255
        sub     ecx, r10d
        mov     edx, 255
        sub     edx, eax
        mov     eax, 255
        sub     eax, r9d
        jmp     .cmyk
.gray:
        mov     [rdi], al
        mov     [rdi+1], al
        mov     [rdi+2], al
        jmp     .next
.rgb:
        mov     [rdi], al
        mov     [rdi+1], cl
        mov     [rdi+2], dl
        jmp     .next
.cmyk:                                  ; eax ecx edx, all times the fourth / 255
        movzx   r9d, byte [r12+r8]
        imul    eax, r9d
        imul    ecx, r9d
        imul    edx, r9d
        push    rdx
        add     eax, 127
        add     ecx, 127
        mov     r10d, 255
        xor     edx, edx
        div     r10d
        mov     [rdi], al
        mov     eax, ecx
        xor     edx, edx
        div     r10d
        mov     [rdi+1], al
        pop     rax
        add     eax, 127
        xor     edx, edx
        div     r10d
        mov     [rdi+2], al
.next:
        add     rdi, 3
        inc     r8d
        cmp     r8d, r13d
        jb      .pixel
        ret
.hold:                                  ; eax between 0 and 255
        cmp     eax, 255
        jbe     .held
        sar     eax, 31
        not     eax
        and     eax, 255
.held:
        ret
