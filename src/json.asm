; ======================================================================
; json.asm - values: numbers, texts, lists and objects; JSON in and out
; ======================================================================
;
; A value is 16 bytes and travels in two registers:
;     rax (as an argument rsi, then rcx)   type, and above bit 32 a length
;     rdx (as an argument rdx, then r8)    the number, or an address
; Everything they need lies in an arena, which is given back as a whole.

V_UNDEF         equ 0                   ; what does not exist
V_NONE          equ 1
V_BOOL          equ 2                   ; 0 or 1
V_INT           equ 3                   ; signed 64 bits
V_FLOAT         equ 4                   ; a double
V_STR           equ 5                   ; length = bytes; the text need not end in 0
V_LIST          equ 6                   ; -> LS, items are values; length 1 = a tuple
V_DICT          equ 7                   ; -> LS, items are pairs of values; length 1 = a namespace
V_FN            equ 8                   ; something to call (jinja.asm)
V_LOOP          equ 9                   ; the variable "loop" (jinja.asm)
V_BAD           equ -1                  ; json_read: this is no JSON

struc VAL
  .type         resd 1
  .len          resd 1
  .v            resq 1
endstruc
struc LS                                ; a list or an object
  .n            resd 1
  .room         resd 1
  .at           resq 1
endstruc
struc AR                                ; an arena: pieces of memory, each with the address of the
  .piece        resq 1                  ; one before in its first 8 bytes
  .at           resq 1                  ; free from here
  .end          resq 1
endstruc
AR_PIECE        equ 1 << 18

JSON_DEEP       equ 200                 ; lists inside of lists

section .bss
        alignb  8
ar_now          resq 1                  ; the arena in use
sb_ptr          resq 1                  ; the text that is being written
sb_n            resq 1
sb_room         resq 1
js_indent       resd 1                  ; json_put: blanks per level, -1 = all in one line
js_ascii        resd 1                  ; 1 = write only ASCII
js_sort         resd 1                  ; 1 = keys in alphabetical order
js_level        resd 1
js_comma        resq 2                  ; what stands between items: a text value
js_colon        resq 2
fl_ten          resw 1                  ; x87 control word
fl_tmp          resq 2

section CODE

; VTEXT ptr, "text"    a text value in rax and rdx
%macro VTEXT 1+
        [section .rdata]
  %%s:  db      %1
  %%e:
        __SECT__
        mov     rax, ((%%e - %%s) << 32) | V_STR
        lea     rdx, [%%s]
%endmacro

; VTEXT_IN rcx, r8, "text"   the same in other registers
%macro VTEXT_IN 3+
        [section .rdata]
  %%s:  db      %3
  %%e:
        __SECT__
        mov     %1, ((%%e - %%s) << 32) | V_STR
        lea     %2, [%%s]
%endmacro

; PUT "text"           into the text that is being written
%macro PUT 1+
        LSTR    rdi, esi, %1
        call    put
%endmacro

; What is written between SB_BEGIN and SB_END becomes a value in rax and rdx
%macro SB_BEGIN 0
        push    qword [sb_ptr]
        push    qword [sb_n]
        push    qword [sb_room]
        call    sb_new
%endmacro
%macro SB_END 0
        call    sb_value
        pop     qword [sb_room]
        pop     qword [sb_n]
        pop     qword [sb_ptr]
%endmacro

; ---- memory ----------------------------------------------------------

ar_alloc:                               ; rdi = bytes -> rax = zeroed memory; changes only rcx and rdi
        add     rdi, 15
        and     rdi, -16
        mov     rcx, [ar_now]
        mov     rax, [rcx+AR.at]
        add     rdi, rax
        cmp     rdi, [rcx+AR.end]
        ja      .piece
        mov     [rcx+AR.at], rdi
        ret
.piece:
        SAVE    rbx, rsi, rdx, r8, r9, r10, r11, r12
        mov     rbx, rcx
        sub     rdi, rax
        mov     r12, rdi
        add     rdi, 16
        mov     eax, AR_PIECE
        cmp     rdi, rax
        cmovb   rdi, rax
        push    rdi
        call    plat_alloc
        pop     rdi
        add     rdi, rax
        mov     rcx, [rbx+AR.piece]
        mov     [rax], rcx
        mov     [rbx+AR.piece], rax
        mov     [rbx+AR.end], rdi
        add     rax, 16
        add     r12, rax
        mov     [rbx+AR.at], r12
        RESTORE rbx, rsi, rdx, r8, r9, r10, r11, r12
        ret

ar_free:                                ; rdi = arena: gives all of it back
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     rdi, [rbx+AR.piece]
.next:
        test    rdi, rdi
        jz      .done
        mov     r12, [rdi]
        call    plat_free
        mov     rdi, r12
        jmp     .next
.done:
        xor     eax, eax
        mov     [rbx+AR.piece], rax
        mov     [rbx+AR.at], rax
        mov     [rbx+AR.end], rax
        RESTORE rbx, r12
        ret

ar_reset:                               ; rdi = arena: empties it too, but keeps memory for the next time
        mov     rax, [rdi+AR.piece]
        test    rax, rax
        jz      .ret
        cmp     qword [rax], 0          ; more than one piece
        jne     ar_free
        lea     rdx, [rax+16]
        mov     rcx, [rdi+AR.at]
        mov     [rdi+AR.at], rdx
        sub     rcx, rdx
        mov     rdi, rdx
        xor     eax, eax
        rep     stosb
.ret:
        ret

; ---- writing a text --------------------------------------------------

sb_new:
        push    rdi
        mov     edi, 64
        mov     [sb_room], rdi
        mov     qword [sb_n], 0
        call    ar_alloc
        mov     [sb_ptr], rax
        pop     rdi
        ret

sb_value:                               ; -> the text as a value
        mov     rax, [sb_n]
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, [sb_ptr]
        ret

put_char:                               ; dil = character
        mov     rax, [sb_n]
        cmp     rax, [sb_room]
        jae     .grow
        mov     rcx, [sb_ptr]
        mov     [rcx+rax], dil
        inc     qword [sb_n]
        ret
.grow:
        push    rdi
        mov     rdi, rsp
        mov     esi, 1
        call    put
        pop     rdi
        ret

put:                                    ; rdi = text, rsi = bytes
        mov     rcx, [sb_n]
        lea     rax, [rcx+rsi]
        cmp     rax, [sb_room]
        ja      .grow
.fits:
        mov     [sb_n], rax
        mov     rdx, rdi
        mov     rdi, [sb_ptr]
        add     rdi, rcx
        mov     rcx, rsi
        mov     rsi, rdx
        rep     movsb
        ret
.grow:
        SAVE    rdi, rsi
        lea     rdi, [rax*2]
        mov     [sb_room], rdi
        call    ar_alloc
        mov     rdi, rax
        mov     rsi, [sb_ptr]
        mov     rcx, [sb_n]
        mov     [sb_ptr], rax
        rep     movsb
        RESTORE rdi, rsi
        mov     rcx, [sb_n]
        lea     rax, [rcx+rsi]
        jmp     .fits

put_val:                                ; rsi, rdx = a text value
        mov     rdi, rdx
        shr     rsi, 32
        jmp     put

put_int:                                ; rdi = signed number
        mov     rax, rdi
        test    rax, rax
        jns     .digits
        push    rax
        mov     dil, '-'
        call    put_char
        pop     rax
        neg     rax
.digits:
        sub     rsp, 32
        lea     rdi, [rsp+32]
        mov     ecx, 10
.digit:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        test    rax, rax
        jnz     .digit
        lea     rsi, [rsp+32]
        sub     rsi, rdi
        call    put
        add     rsp, 32
        ret

; ---- floating point numbers as text ----------------------------------

ten_power:                              ; st0 = 10 to the power of ecx (0 or more); changes ecx
        fld1
        fld     qword [d_ten]
.bit:
        test    ecx, ecx
        jz      .done
        test    ecx, 1
        jz      .square
        fmul    st1, st0
.square:
        fmul    st0, st0
        shr     ecx, 1
        jmp     .bit
.done:
        fstp    st0
        ret

section .rdata
        align   8, db 0
d_ten:          dq 10.0
section CODE

; rdi = text, rsi = its end -> rax, rdx = the number (V_BAD: there is none), rdi moves on
read_number:
        SAVE    rbx, rbp, r12, r13
        xor     ebp, ebp                ; 1 = negative
        cmp     rdi, rsi
        jae     .bad
        cmp     byte [rdi], '-'
        jne     .begin
        inc     ebp
        inc     rdi
.begin:
        xor     rax, rax                ; the digits as one number
        xor     ebx, ebx                ; how many of them
        xor     r12d, r12d              ; power of ten
        xor     r13d, r13d              ; 1 = a point was there, 2 = an exponent
.digit:
        cmp     rdi, rsi
        jae     .digits
        movzx   ecx, byte [rdi]
        cmp     cl, '.'
        je      .point
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .digits
        inc     rdi
        inc     ebx
        mov     rdx, 922337203685477579 ; more digits would not fit
        cmp     rax, rdx
        jae     .too_many
        lea     rax, [rax+rax*4]
        lea     rax, [rcx+rax*2]
        sub     r12d, r13d
        jmp     .digit
.too_many:
        test    r13d, r13d
        jnz     .digit
        inc     r12d
        jmp     .digit
.point:
        test    r13d, r13d
        jnz     .digits
        test    ebx, ebx
        jz      .digits
        inc     r13d
        inc     rdi
        jmp     .digit
.digits:
        test    ebx, ebx
        jz      .bad
        cmp     rdi, rsi
        jae     .number
        mov     cl, [rdi]
        or      cl, 0x20
        cmp     cl, 'e'
        jne     .number
        lea     r8, [rdi+1]
        xor     r9d, r9d                ; sign of the exponent
        cmp     r8, rsi
        jae     .number
        cmp     byte [r8], '+'
        je      .signed
        cmp     byte [r8], '-'
        jne     .exponent
        inc     r9d
.signed:
        inc     r8
.exponent:
        xor     r10d, r10d
        xor     edx, edx
.exp_digit:
        cmp     r8, rsi
        jae     .exp_done
        movzx   ecx, byte [r8]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .exp_done
        inc     r8
        inc     edx
        cmp     r10d, 10000
        jae     .exp_digit
        imul    r10d, r10d, 10
        add     r10d, ecx
        jmp     .exp_digit
.exp_done:
        test    edx, edx
        jz      .number
        mov     rdi, r8
        or      r13d, 2
        test    r9d, r9d
        jz      .exp_plus
        neg     r10d
.exp_plus:
        add     r12d, r10d
.number:
        test    r13d, r13d
        jnz     .float
        test    r12d, r12d
        jnz     .float
        mov     rdx, rax
        test    ebp, ebp
        jz      .int
        neg     rdx
.int:
        mov     eax, V_INT
        jmp     .ret
.float:
        fninit
        mov     [fl_tmp], rax
        fild    qword [fl_tmp]
        mov     ecx, r12d
        test    ecx, ecx
        jz      .scaled
        js      .down
        call    ten_power
        fmulp   st1, st0
        jmp     .scaled
.down:
        neg     ecx
        call    ten_power
        fdivp   st1, st0
.scaled:
        test    ebp, ebp
        jz      .positive
        fchs
.positive:
        fstp    qword [fl_tmp]
        mov     rdx, [fl_tmp]
        mov     eax, V_FLOAT
        jmp     .ret
.bad:
        mov     eax, V_BAD
        xor     edx, edx
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

; The shortest text that is read back as the same number, in the way of Python
put_float:                              ; rdi = the bits of a double
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, rdi
        btr     r12, 63
        jnc     .positive
        mov     dil, '-'
        call    put_char
.positive:
        mov     [fl_tmp], r12
        test    r12, r12
        jnz     .not_zero
        PUT     "0.0"
        jmp     .ret
.not_zero:
        mov     rax, 0x7FF0000000000000
        cmp     r12, rax
        jb      .finite
        jne     .nan
        PUT     "Infinity"
        jmp     .ret
.nan:
        PUT     "NaN"
        jmp     .ret
.finite:
        fninit
        fldlg2
        fld     qword [fl_tmp]
        fyl2x                           ; its logarithm
        fnstcw  [fl_ten]
        or      word [fl_ten], 0x0400   ; round down
        fldcw   [fl_ten]
        frndint
        fistp   dword [fl_tmp+8]
        mov     ebp, [fl_tmp+8]         ; power of ten of the first digit
        fninit
        mov     ebx, 1                  ; digits
.try:
        fld     qword [fl_tmp]          ; as a whole number of ebx digits
        mov     ecx, ebx
        dec     ecx
        sub     ecx, ebp
        call    .scale
        fistp   qword [fl_tmp+8]
        mov     r13, [fl_tmp+8]
        ; back again
        fild    qword [fl_tmp+8]
        mov     ecx, ebp
        inc     ecx
        sub     ecx, ebx
        call    .scale
        fstp    qword [fl_tmp+8]
        cmp     [fl_tmp+8], r12
        je      .found
        inc     ebx
        cmp     ebx, 17
        jbe     .try
        dec     ebx
.found:
        ; the digits; rounding may have made one more of them
        sub     rsp, 32
        lea     r14, [rsp+24]
        mov     rax, r13
        mov     ecx, 10
        xor     r8d, r8d
.digit:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     r14
        mov     [r14], dl
        inc     r8d
        test    rax, rax
        jnz     .digit
        mov     eax, r8d
        sub     eax, ebx
        add     ebp, eax
        mov     ebx, r8d
.zeros:                                 ; no zeros at the end
        cmp     ebx, 1
        je      .place
        cmp     byte [r14+rbx-1], '0'
        jne     .place
        dec     ebx
        jmp     .zeros
.place:
        cmp     ebp, -4
        jl      .science
        cmp     ebp, 16
        jge     .science
        test    ebp, ebp
        js      .below_one
        ; digits before the point, with zeros where there are none
        xor     r13d, r13d
.before:
        mov     dil, '0'
        cmp     r13d, ebx
        jae     .before_put
        mov     dil, [r14+r13]
.before_put:
        call    put_char
        inc     r13d
        cmp     r13d, ebp
        jbe     .before
        mov     dil, '.'
        call    put_char
        cmp     r13d, ebx
        jb      .rest
        mov     dil, '0'
        call    put_char
        jmp     .done
.rest:
        lea     rdi, [r14+r13]
        mov     esi, ebx
        sub     esi, r13d
        call    put
        jmp     .done
.below_one:
        PUT     "0."
.below_zero:
        inc     ebp
        jz      .below_digits
        mov     dil, '0'
        call    put_char
        jmp     .below_zero
.below_digits:
        mov     rdi, r14
        mov     esi, ebx
        call    put
        jmp     .done
.science:                               ; 1.5e-07
        mov     dil, [r14]
        call    put_char
        cmp     ebx, 1
        je      .science_e
        mov     dil, '.'
        call    put_char
        lea     rdi, [r14+1]
        lea     esi, [rbx-1]
        call    put
.science_e:
        mov     dil, 'e'
        call    put_char
        mov     dil, '+'
        test    ebp, ebp
        jns     .science_sign
        mov     dil, '-'
        neg     ebp
.science_sign:
        call    put_char
        cmp     ebp, 10
        jae     .science_n
        mov     dil, '0'
        call    put_char
.science_n:
        mov     edi, ebp
        call    put_int
.done:
        add     rsp, 32
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.scale:                                 ; st0 times 10 to the power of ecx
        test    ecx, ecx
        jz      .scale_ret
        js      .scale_down
        call    ten_power
        fmulp   st1, st0
.scale_ret:
        ret
.scale_down:
        neg     ecx
        call    ten_power
        fdivp   st1, st0
        ret

; ---- lists and objects -----------------------------------------------

list_new:                               ; -> an empty list
        push    rdi
        mov     edi, LS_size
        call    ar_alloc
        pop     rdi
        mov     rdx, rax
        mov     eax, V_LIST
        ret
dict_new:                               ; -> an empty object
        call    list_new
        mov     eax, V_DICT
        ret

; Makes room for one item more.  rdi = LS, ecx = log2 of the bytes per item
; -> rax = address of the new item; it counts from now on.  rsi, rdx, r8-r11 kept
ls_grow:
        mov     eax, [rdi+LS.n]
        cmp     eax, [rdi+LS.room]
        jae     .more
.fits:
        inc     dword [rdi+LS.n]
        shl     rax, cl
        add     rax, [rdi+LS.at]
        ret
.more:
        SAVE    rbx, rsi, rdi, r12
        mov     rbx, rdi
        mov     r12d, ecx
        lea     edi, [rax*2+4]
        mov     [rbx+LS.room], edi
        shl     rdi, cl
        call    ar_alloc
        mov     rdi, rax
        mov     rsi, [rbx+LS.at]
        mov     [rbx+LS.at], rax
        mov     eax, [rbx+LS.n]
        mov     ecx, r12d
        shl     rax, cl
        mov     rcx, rax
        rep     movsb
        mov     eax, [rbx+LS.n]
        mov     ecx, r12d
        RESTORE rbx, rsi, rdi, r12
        jmp     .fits

list_add:                               ; rdi = LS, rsi, rdx = value
        mov     ecx, 4
        call    ls_grow
        mov     [rax], rsi
        mov     [rax+8], rdx
        ret

same_text:                              ; rsi, rdx and rcx, r8 = text values -> ZF set when equal; changes rax, r9
        mov     rax, rsi
        xor     rax, rcx
        shr     rax, 32
        jnz     .ret
        mov     rax, rsi
        shr     rax, 32
        jz      .ret
.byte:
        mov     r9b, [rdx+rax-1]
        cmp     r9b, [r8+rax-1]
        jne     .ret
        dec     rax
        jnz     .byte
.ret:
        ret

dict_find:                              ; rdi = LS, rsi, rdx = key -> rax = its pair or 0; rsi, rdx, rdi kept
        SAVE    rbx, r12
        mov     r12d, [rdi+LS.n]
        mov     rbx, [rdi+LS.at]
.next:
        test    r12d, r12d
        jz      .none
        mov     rcx, [rbx]
        cmp     ecx, esi
        jne     .other
        mov     r8, [rbx+8]
        cmp     esi, V_STR
        jne     .number
        call    same_text
        jne     .other
.found:
        mov     rax, rbx
        jmp     .ret
.number:
        cmp     r8, rdx
        je      .found
.other:
        add     rbx, 32
        dec     r12d
        jmp     .next
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, r12
        ret

dict_set:                               ; rdi = LS, rsi, rdx = key, rcx, r8 = value
        SAVE    rcx, r8
        call    dict_find
        test    rax, rax
        jnz     .place
        mov     ecx, 5
        call    ls_grow
        mov     [rax], rsi
        mov     [rax+8], rdx
.place:
        RESTORE rcx, r8
        mov     [rax+16], rcx
        mov     [rax+24], r8
        ret

dict_drop:                              ; rdi = LS, rsi, rdx = key: takes it out
        call    dict_find
        test    rax, rax
        jz      .ret
        mov     ecx, [rdi+LS.n]
        dec     ecx
        mov     [rdi+LS.n], ecx
        shl     rcx, 5
        add     rcx, [rdi+LS.at]
        sub     rcx, rax                ; bytes of the pairs after it
        mov     rdi, rax
        lea     rsi, [rax+32]
        rep     movsb
.ret:
        ret

dict_get:                               ; rdi = LS, rsi, rdx = key -> its value, V_UNDEF = none
        call    dict_find
        test    rax, rax
        jz      .none
        mov     rdx, [rax+24]
        mov     rax, [rax+16]
        ret
.none:
        xor     edx, edx
        ret

; A member of an object.  rsi, rdx = the object (or anything else), rdi, ecx = name
; -> its value, V_UNDEF when there is none
member:
        cmp     esi, V_DICT
        jne     .none
        mov     rax, rdx
        mov     rdx, rdi
        mov     rdi, rax
        mov     esi, ecx
        shl     rsi, 32
        or      rsi, V_STR
        jmp     dict_get
.none:
        xor     eax, eax
        xor     edx, edx
        ret

; FIELD "name"         of the object in rsi, rdx -> rax, rdx
%macro FIELD 1+
        LSTR    rdi, ecx, %1
        call    member
%endmacro
; TEXT_FIELD "name"      the same, but always a text: "" when there is none
%macro TEXT_FIELD 1+
        LSTR    rdi, ecx, %1
        call    text_or_none
%endmacro
text_or_none:
        call    member
        cmp     eax, V_STR
        je      .ret
        mov     eax, V_STR
.ret:
        ret
; IS "text"      rsi, rdx = a text value -> ZF set: it says this; rsi, rdx kept
%macro IS 1+
        VTEXT_IN rcx, r8, %1
        call    same_text
%endmacro
; DICT_SET ls, "name"  sets a member to the value in rcx, r8
%macro DICT_SET 2+
  %ifnidni %1, rdi
        mov     rdi, %1
  %endif
        [section .rdata]
  %%s:  db      %2
  %%e:
        __SECT__
        mov     rsi, ((%%e - %%s) << 32) | V_STR
        lea     rdx, [%%s]
        call    dict_set
%endmacro

; DICT_DROP ls, "name"  takes a member out
%macro DICT_DROP 2+
        mov     rdi, %1
        VTEXT_IN rsi, rdx, %2
        call    dict_drop
%endmacro

; ---- reading JSON ----------------------------------------------------

json_read:                              ; rdi = text, rsi = bytes -> a value; eax = V_BAD: this is no JSON
        SAVE    rbx, rbp, r12, r13      ; texts without backslashes stay where they are
        mov     r12, rdi
        lea     r13, [rdi+rsi]
        xor     ebp, ebp
        call    .value
        cmp     eax, V_BAD
        je      .ret
        SAVE    rax, rdx
        call    .space
        RESTORE rax, rdx
        cmp     r12, r13                ; nothing may follow
        je      .ret
        mov     eax, V_BAD
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

.space:                                 ; -> al = the next character, 0 at the end
        cmp     r12, r13
        jae     .space_end
        mov     al, [r12]
        cmp     al, ' '
        ja      .space_ret
        inc     r12
        jmp     .space
.space_end:
        xor     eax, eax
.space_ret:
        ret

.value:
        call    .space
        cmp     al, '"'
        je      .text
        cmp     al, '{'
        je      .object
        cmp     al, '['
        je      .list
        cmp     al, 't'
        je      .true
        cmp     al, 'f'
        je      .false
        cmp     al, 'n'
        je      .null
        mov     rdi, r12
        mov     rsi, r13
        call    read_number
        mov     r12, rdi
        ret
.bad:
        mov     eax, V_BAD
        ret
.true:
        LSTR    rdx, ecx, "true"
        call    .word
        jne     .bad
        mov     eax, V_BOOL
        mov     edx, 1
        ret
.false:
        LSTR    rdx, ecx, "false"
        call    .word
        jne     .bad
        mov     eax, V_BOOL
        xor     edx, edx
        ret
.null:
        LSTR    rdx, ecx, "null"
        call    .word
        jne     .bad
        mov     eax, V_NONE
        xor     edx, edx
        ret
.word:                                  ; rdx, ecx = the word that must be here -> ZF; r12 moves on
        mov     rax, r13
        sub     rax, r12
        cmp     rax, rcx
        jb      .no_word
        mov     rdi, r12
        mov     esi, ecx
        add     r12, rcx
        jmp     str_eq
.no_word:
        or      eax, 1
        ret

.text:
        inc     r12
        mov     rbx, r12
.scan:
        cmp     r12, r13
        jae     .bad
        mov     al, [r12]
        inc     r12
        cmp     al, '\'
        je      .escaped
        cmp     al, '"'
        jne     .scan
        lea     rax, [r12-1]
        sub     rax, rbx
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, rbx
        ret
.escaped:                               ; a copy is needed; it is never longer
        push    r12
        inc     r12
.find_end:
        cmp     r12, r13
        jae     .no_end
        mov     al, [r12]
        inc     r12
        cmp     al, '"'
        je      .copy
        cmp     al, '\'
        jne     .find_end
        inc     r12
        jmp     .find_end
.no_end:
        pop     rax
        jmp     .bad
.copy:
        mov     rdi, r12
        sub     rdi, rbx
        call    ar_alloc
        mov     r12, rbx                ; reads here, writes at rbx
        mov     rbx, rax
        pop     rcx
        push    rax
.copy_next:
        mov     al, [r12]
        inc     r12
        cmp     al, '"'
        je      .copied
        cmp     al, '\'
        je      .special
        mov     [rbx], al
        inc     rbx
        jmp     .copy_next
.special:
        mov     al, [r12]
        inc     r12
        cmp     al, 'n'
        je      .newline
        cmp     al, 't'
        je      .tab
        cmp     al, 'r'
        je      .return
        cmp     al, 'b'
        je      .back
        cmp     al, 'f'
        je      .feed
        cmp     al, 'u'
        je      .unicode
        cmp     al, '"'
        je      .put
        cmp     al, '\'
        je      .put
        cmp     al, '/'
        jne     .bad_copy
.put:
        mov     [rbx], al
        inc     rbx
        jmp     .copy_next
.newline:
        mov     al, 10
        jmp     .put
.tab:
        mov     al, 9
        jmp     .put
.return:
        mov     al, 13
        jmp     .put
.back:
        mov     al, 8
        jmp     .put
.feed:
        mov     al, 12
        jmp     .put
.unicode:
        call    .hex4
        js      .bad_copy
        mov     r8d, eax
        and     eax, 0xFC00
        cmp     eax, 0xD800
        jne     .one
        cmp     word [r12], '\u'        ; the second half of a character
        jne     .lost
        add     r12, 2
        push    r8
        call    .hex4
        pop     r8
        js      .bad_copy
        mov     ecx, eax
        and     ecx, 0xFC00
        cmp     ecx, 0xDC00
        jne     .alone
        and     eax, 0x3FF
        and     r8d, 0x3FF
        shl     r8d, 10
        lea     r8d, [r8+rax+0x10000]
        jmp     .write
.one:
        cmp     eax, 0xDC00
        je      .lost
        jmp     .write
.alone:
        sub     r12, 6                  ; what follows is a character of its own
.lost:
        mov     r8d, 0xFFFD
.write:
        mov     eax, r8d
        mov     rdi, rbx
        call    utf8_put
        mov     rbx, rdi
        jmp     .copy_next
.copied:
        pop     rdx
        mov     rax, rbx
        sub     rax, rdx
        shl     rax, 32
        or      rax, V_STR
        ret
.bad_copy:
        pop     rax
        jmp     .bad
.hex4:                                  ; -> eax = number, SF set: these are no four digits
        xor     eax, eax
        mov     edx, 4
.hex_digit:
        movzx   ecx, byte [r12]
        inc     r12
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .hex_ok
        or      ecx, 0x20
        sub     ecx, 'a'-'0'
        cmp     ecx, 5
        ja      .hex_bad
        add     ecx, 10
.hex_ok:
        shl     eax, 4
        or      eax, ecx
        dec     edx
        jnz     .hex_digit
        test    eax, eax
        ret
.hex_bad:
        or      eax, -1
        ret

.list:
        inc     r12
        inc     ebp
        cmp     ebp, JSON_DEEP
        ja      .bad
        call    list_new
        push    rdx
        call    .space
        cmp     al, ']'
        je      .list_end
.item:
        call    .value
        cmp     eax, V_BAD
        je      .bad_pop
        mov     rsi, rax
        mov     rdi, [rsp]
        call    list_add
        call    .space
        cmp     al, ']'
        je      .list_end
        cmp     al, ','
        jne     .bad_pop
        inc     r12
        jmp     .item
.list_end:
        inc     r12
        dec     ebp
        pop     rdx
        mov     eax, V_LIST
        ret
.bad_pop:
        pop     rax
        jmp     .bad

.object:
        inc     r12
        inc     ebp
        cmp     ebp, JSON_DEEP
        ja      .bad
        call    dict_new
        push    rdx
        call    .space
        cmp     al, '}'
        je      .object_end
.pair:
        call    .space
        cmp     al, '"'
        jne     .bad_pop
        call    .text
        cmp     eax, V_BAD
        je      .bad_pop
        SAVE    rax, rdx
        call    .space
        inc     r12
        cmp     al, ':'
        jne     .bad_pair
        call    .value
        cmp     eax, V_BAD
        je      .bad_pair
        mov     rcx, rax
        mov     r8, rdx
        RESTORE rsi, rdx
        mov     rdi, [rsp]
        call    dict_set
        call    .space
        cmp     al, '}'
        je      .object_end
        cmp     al, ','
        jne     .bad_pop
        inc     r12
        jmp     .pair
.bad_pair:
        add     rsp, 16
        jmp     .bad_pop
.object_end:
        inc     r12
        dec     ebp
        pop     rdx
        mov     eax, V_DICT
        ret

; ---- writing JSON ----------------------------------------------------

json_plain:                             ; settings: one line, "a": 1, "b": 2
        mov     dword [js_indent], -1
        mov     dword [js_ascii], 0
        mov     dword [js_sort], 0
        mov     dword [js_level], 0
        SAVE    rax, rdx
        VTEXT   ", "
        mov     [js_comma], rax
        mov     [js_comma+8], rdx
        VTEXT   ": "
        mov     [js_colon], rax
        mov     [js_colon+8], rdx
        RESTORE rax, rdx
        ret

json_compact:                           ; settings: "a":1,"b":2
        call    json_plain
        SAVE    rax, rdx
        VTEXT   ","
        mov     [js_comma], rax
        mov     [js_comma+8], rdx
        VTEXT   ":"
        mov     [js_colon], rax
        mov     [js_colon+8], rdx
        RESTORE rax, rdx
        ret

json_put:                               ; rsi, rdx = value
        cmp     esi, V_STR
        je      json_text
        cmp     esi, V_INT
        je      .int
        cmp     esi, V_FLOAT
        je      .float
        cmp     esi, V_BOOL
        je      .bool
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_DICT
        je      .dict
        PUT     "null"
        ret
.int:
        mov     rdi, rdx
        jmp     put_int
.float:
        mov     rdi, rdx
        jmp     put_float
.bool:
        test    edx, edx
        jz      .false
        PUT     "true"
        ret
.false:
        PUT     "false"
        ret
.list:
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        mov     dil, '['
        call    put_char
        test    r12d, r12d
        jz      .list_end
        inc     dword [js_level]
        xor     r13d, r13d
.item:
        call    .between
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    json_put
        add     rbx, 16
        inc     r13d
        cmp     r13d, r12d
        jb      .item
        dec     dword [js_level]
        call    .line
.list_end:
        mov     dil, ']'
        call    put_char
        RESTORE rbx, r12, r13
        ret
.dict:
        SAVE    rbx, r12, r13
        mov     r12d, [rdx+LS.n]
        mov     rbx, [rdx+LS.at]
        cmp     dword [js_sort], 0
        je      .dict_order
        call    dict_sorted
        mov     rbx, rax
.dict_order:
        mov     dil, '{'
        call    put_char
        test    r12d, r12d
        jz      .dict_end
        inc     dword [js_level]
        xor     r13d, r13d
.pair:
        call    .between
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        cmp     esi, V_STR
        je      .key
        mov     dil, '"'                ; keys are always texts
        call    put_char
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    json_put
        mov     dil, '"'
        call    put_char
        jmp     .colon
.key:
        call    json_text
.colon:
        mov     rsi, [js_colon]
        mov     rdx, [js_colon+8]
        call    put_val
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        call    json_put
        add     rbx, 32
        inc     r13d
        cmp     r13d, r12d
        jb      .pair
        dec     dword [js_level]
        call    .line
.dict_end:
        mov     dil, '}'
        call    put_char
        RESTORE rbx, r12, r13
        ret
.between:                               ; what stands before item number r13
        test    r13d, r13d
        jz      .line
        mov     rsi, [js_comma]
        mov     rdx, [js_comma+8]
        call    put_val
.line:                                  ; a new line, if they are wanted
        cmp     dword [js_indent], 0
        jl      .line_ret
        mov     dil, 10
        call    put_char
        push    rbx
        mov     ebx, [js_indent]
        imul    ebx, [js_level]
.blank:
        dec     ebx
        js      .blank_done
        mov     dil, ' '
        call    put_char
        jmp     .blank
.blank_done:
        pop     rbx
.line_ret:
        ret

json_text:                              ; rsi, rdx = a text value, written with quotes
        SAVE    rbx, r12, r13
        mov     dil, '"'
        call    .begin
        mov     dil, '"'
        call    put_char
        RESTORE rbx, r12, r13
        ret
.begin:
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
        call    put_char
.run:                                   ; as much as can be written as it is
        mov     r13, rbx
.next:
        cmp     rbx, r12
        jae     .flush
        movzx   eax, byte [rbx]
        cmp     al, ' '
        jb      .flush
        cmp     al, '"'
        je      .flush
        cmp     al, '\'
        je      .flush
        cmp     al, 0x80
        jae     .wide
        inc     rbx
        jmp     .next
.wide:
        cmp     dword [js_ascii], 0
        jne     .flush
        inc     rbx
        jmp     .next
.flush:
        mov     rdi, r13
        mov     rsi, rbx
        sub     rsi, r13
        call    put
        cmp     rbx, r12
        jae     .ret
        movzx   eax, byte [rbx]
        cmp     al, 0x80
        jae     .code
        inc     rbx
        mov     cl, 'n'
        cmp     al, 10
        je      .short
        mov     cl, 't'
        cmp     al, 9
        je      .short
        mov     cl, 'r'
        cmp     al, 13
        je      .short
        mov     cl, 'b'
        cmp     al, 8
        je      .short
        mov     cl, 'f'
        cmp     al, 12
        je      .short
        mov     cl, al
        cmp     al, ' '
        jae     .short
        mov     edi, eax
        call    .unicode
        jmp     .run
.short:
        mov     ch, cl
        mov     cl, '\'
        push    rcx
        mov     rdi, rsp
        mov     esi, 2
        call    put
        pop     rcx
        jmp     .run
.code:
        mov     rsi, rbx
        mov     rdx, r12
        call    utf8_next
        mov     rbx, rsi
        mov     edi, eax
        cmp     eax, 0x10000
        jb      .half
        sub     eax, 0x10000
        push    rax
        shr     eax, 10
        lea     edi, [rax+0xD800]
        call    .unicode
        pop     rax
        and     eax, 0x3FF
        lea     edi, [rax+0xDC00]
.half:
        call    .unicode
        jmp     .run
.ret:
        ret
.unicode:                               ; \u and edi as four digits
        sub     rsp, 8
        mov     word [rsp], '\u'
        mov     ecx, 5
.digit:
        mov     eax, edi
        and     eax, 15
        cmp     al, 10
        jb      .number
        add     al, 'a'-'0'-10
.number:
        add     al, '0'
        mov     [rsp+rcx], al
        shr     edi, 4
        dec     ecx
        cmp     ecx, 2
        jae     .digit
        mov     rdi, rsp
        mov     esi, 6
        call    put
        add     rsp, 8
        ret

; ---- order -----------------------------------------------------------

text_order:                             ; rsi, rdx and rcx, r8 = text values -> flags as after cmp; changes rax, r9-r11
        mov     r9, rsi
        shr     r9, 32
        mov     r10, rcx
        shr     r10, 32
        xor     r11d, r11d
.byte:
        cmp     r11, r9
        jae     .end
        cmp     r11, r10
        jae     .end
        mov     al, [rdx+r11]
        cmp     al, [r8+r11]
        jne     .ret
        inc     r11
        jmp     .byte
.end:
        cmp     r9, r10
.ret:
        ret

dict_sorted:                            ; rdx = LS of an object -> rax = its pairs in the order of the keys
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12d, [rdx+LS.n]
        mov     r14, [rdx+LS.at]
        mov     edi, r12d
        shl     rdi, 5
        call    ar_alloc
        mov     rbx, rax
        xor     r13d, r13d
.next:                                  ; one after the other to its place
        cmp     r13d, r12d
        jae     .done
        mov     ebp, r13d
        shl     rbp, 5
        add     rbp, rbx
.up:
        cmp     rbp, rbx
        je      .place
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        mov     rcx, [rbp-32]
        mov     r8, [rbp-24]
        cmp     esi, V_STR
        jne     .place
        cmp     ecx, V_STR
        jne     .place
        call    text_order
        jae     .place
        movups  xmm0, [rbp-32]
        movups  xmm1, [rbp-16]
        movups  [rbp], xmm0
        movups  [rbp+16], xmm1
        sub     rbp, 32
        jmp     .up
.place:
        movups  xmm0, [r14]
        movups  xmm1, [r14+16]
        movups  [rbp], xmm0
        movups  [rbp+16], xmm1
        add     r14, 32
        inc     r13d
        jmp     .next
.done:
        mov     rax, rbx
        RESTORE rbx, rbp, r12, r13, r14
        ret
