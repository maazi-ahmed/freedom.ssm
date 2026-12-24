; ======================================================================
; jinja.asm - chat templates: an interpreter for the Jinja language
; ======================================================================
;
; A model file says in this language how a conversation is written down for the
; model.  jinja_parse turns the template into a tree, jinja_run walks through
; it.  The settings are those everybody uses for chat templates: trim_blocks,
; lstrip_blocks, break and continue, and JSON without escaped characters.
; Filters, tests and methods are in jfuncs.asm.

struc ND                                ; a node of the tree
  .kind         resd 1
  .at           resd 1                  ; where in the template
  .next         resq 1                  ; the statement after this one
  .a            resq 1
  .b            resq 1
  .c            resq 1
  .d            resq 1
  .e            resq 1
endstruc

; expressions                             a, b, c, d
%assign n_kinds 0
%macro NODE 2                           ; name, what evaluates it or carries it out
%1      equ     n_kinds
%assign n_kinds n_kinds+1
  %xdefine NODE_CODE NODE_CODE, %2
%endmacro
%define NODE_CODE 0
        NODE N_CONST,   ev_const        ; the value (a, b)
        NODE N_NAME,    ev_name         ; symbol
        NODE N_LIST,    ev_list         ; list of nodes; b = 1: a tuple
        NODE N_DICT,    ev_dict         ; pairs of nodes
        NODE N_ATTR,    ev_attr         ; object, name (b, c)
        NODE N_ITEM,    ev_item         ; object, index
        NODE N_SLICE,   ev_slice        ; object, start, stop, step; 0 = not given
        NODE N_CALL,    ev_call         ; what, arguments, arguments with names
        NODE N_FILTER,  ev_filter       ; input, arguments, arguments with names, function
        NODE N_TEST,    ev_test         ; the same
        NODE N_NOT,     ev_not
        NODE N_NEG,     ev_neg
        NODE N_PLUS,    ev_plus
        NODE N_AND,     ev_and
        NODE N_OR,      ev_or
        NODE N_IF,      ev_if           ; condition, value, other value or 0
        NODE N_CMP,     ev_cmp          ; left, right, operator
        NODE N_IN,      ev_in
        NODE N_NOTIN,   ev_notin
        NODE N_ADD,     ev_add
        NODE N_SUB,     ev_sub
        NODE N_MUL,     ev_mul
        NODE N_DIV,     ev_div
        NODE N_FDIV,    ev_fdiv
        NODE N_MOD,     ev_mod
        NODE N_POW,     ev_pow
        NODE N_CAT,     ev_cat
        NODE N_HOLE,    ev_hole         ; the text of a block, for its filters
; statements; they give 0, or LOOP_BREAK, or LOOP_NEXT
        NODE S_TEXT,    st_text         ; address, bytes
        NODE S_OUT,     st_out          ; expression
        NODE S_IF,      st_if           ; condition, body, other body
        NODE S_FOR,     st_for          ; target, list, body, body if empty, condition
        NODE S_SET,     st_set          ; target, expression
        NODE S_SETBLOCK,st_setblock     ; target, body, filters
        NODE S_MACRO,   st_macro        ; symbol, parameters, body
        NODE S_CALLBLOCK,st_callblock   ; call, parameters, body
        NODE S_FILTER,  st_filter       ; filters, body
        NODE S_BREAK,   st_break
        NODE S_CONTINUE,st_continue
        NODE S_DO,      st_do           ; expression

LOOP_BREAK      equ 1
LOOP_NEXT       equ 2

; pieces of the language; single characters stand for themselves
JT_NAME         equ 256
JT_CONST        equ 257                 ; a text or a number
JT_EQ           equ 258                 ; ==
JT_NE           equ 259
JT_LE           equ 260
JT_GE           equ 261
JT_FDIV         equ 262                 ; //
JT_POW          equ 263                 ; **
JT_VEND         equ 264                 ; }}
JT_BEND         equ 265                 ; %}
JT_AND          equ 266                 ; these words, too, are names elsewhere
JT_OR           equ 267
JT_NOT          equ 268
JT_IN           equ 269
JT_IS           equ 270
JT_IF           equ 271
JT_ELSE         equ 272

struc FR                                ; where variables live
  .vars         resq 1                  ; list of VR
  .up           resq 1                  ; what can be seen from here, 0 = nothing
endstruc
struc VR
  .next         resq 1
  .sym          resq 1
  .val          resb VAL_size
endstruc
struc MC                                ; a macro
  .params       resq 1                  ; LS: symbol, node of the default or 0
  .body         resq 1
  .frame        resq 1                  ; where it was made
endstruc
struc LP                                ; "loop"
  .index        resq 1                  ; from 0
  .n            resq 1
  .items        resq 1
  .seen         resb VAL_size           ; for loop.changed
endstruc

FN_MACRO        equ 0                   ; V_FN, length: the address is that of an MC
FN_CODE         equ 1                   ; ... that of a function in jfuncs.asm

JINJA_DEEP      equ 300                 ; macros calling macros

section .bss
        alignb  8
jx_text         resq 1                  ; the template
jx_size         resq 1
jx_tree         resq 1
jx_context      resq 1                  ; LS: the variables from outside
jx_frame        resq 1
jx_hole         resb VAL_size
jx_deep         resd 1
jx_where        resd 1
jl_at           resq 1                  ; the reader: next character
jl_end          resq 1
jl_symbols      resq 1                  ; LS: name -> symbol
jl_v            resb VAL_size           ; name, text or number that was read
jl_text_at      resq 1                  ; text in front of a tag
jl_text_n       resq 1
jl_t            resd 1                  ; what was read last
jl_from         resd 1                  ; where it begins
jl_deep         resd 1                  ; open brackets
jl_new_line     resd 1                  ; 1 = the text begins at the beginning of a line

section .text

; ---- errors ----------------------------------------------------------

; JDIE "text"          an error in the template, with the line
%macro JDIE 1+
        LSTR    rdi, esi, %1
        jmp     jinja_error
%endmacro

jinja_error:                            ; rdi, esi = what is wrong
        SAVE    rdi, rsi
        call    fail_begin
        PRINT   "chat template, line "
        mov     rcx, [jx_text]
        mov     edx, [jx_where]
        mov     edi, 1
.line:
        dec     edx
        js      .counted
        xor     eax, eax
        cmp     byte [rcx+rdx], 10
        sete    al
        add     edi, eax
        jmp     .line
.counted:
        call    out_dec
        PRINT   ": "
        RESTORE rdi, rsi
        call    out_str
        jmp     fail_end

; ---- reading the template --------------------------------------------

; To the next tag.  -> eax = 0: there is none, '{': {{ value }}, '%': {% word %}
; [jl_text_at], [jl_text_n] = the text up to it, blanks removed as the tag wants
jl_text:
        SAVE    rbx, r12
        mov     rbx, [jl_at]
        mov     [jl_text_at], rbx
        mov     r12, [jl_end]
.look:
        lea     rax, [rbx+1]
        cmp     rax, r12
        jae     .end
        cmp     byte [rbx], '{'
        jne     .next
        movzx   eax, byte [rbx+1]
        cmp     al, '{'
        je      .tag
        cmp     al, '%'
        je      .tag
        cmp     al, '#'
        je      .tag
.next:
        inc     rbx
        jmp     .look
.end:
        mov     [jl_at], r12
        mov     rbx, r12
        sub     rbx, [jl_text_at]
        mov     [jl_text_n], rbx
        xor     eax, eax
        jmp     .ret
.tag:
        lea     rcx, [rbx+2]            ; behind the tag
        mov     rdx, rbx                ; end of the text
        mov     r8, [jl_text_at]
        cmp     rcx, r12
        jae     .no_sign
        cmp     byte [rcx], '-'
        je      .strip
        cmp     byte [rcx], '+'
        jne     .no_sign
        inc     rcx
        jmp     .cut
.strip:                                 ; all white space in front of it
        inc     rcx
.strip_next:
        cmp     rdx, r8
        jbe     .cut
        movzx   r9d, byte [rdx-1]
        call    .is_space
        jne     .cut
        dec     rdx
        jmp     .strip_next
.no_sign:
        cmp     al, '{'
        je      .cut
        mov     r10, rdx                ; blanks between the beginning of the line and a block
.line:
        cmp     r10, r8
        jbe     .line_text
        movzx   r9d, byte [r10-1]
        cmp     r9b, 10
        je      .line_found
        call    .is_space
        jne     .cut
        dec     r10
        jmp     .line
.line_text:
        cmp     dword [jl_new_line], 0
        je      .cut
.line_found:
        mov     rdx, r10
.cut:
        mov     [jl_at], rcx
        sub     rdx, r8
        mov     [jl_text_n], rdx
        mov     dword [jl_deep], 0
        cmp     al, '#'
        jne     .ret
        ; a comment: over it, and the text in front of it comes first
        mov     rbx, rcx
.comment:
        lea     rax, [rbx+1]
        cmp     rax, r12
        jae     .no_comment_end
        cmp     word [rbx], '#}'
        je      .comment_end
        inc     rbx
        jmp     .comment
.no_comment_end:
        mov     rbx, r12
        jmp     .comment_done
.comment_end:
        movzx   ecx, byte [rbx-1]
        add     rbx, 2
        call    jl_after
.comment_done:
        mov     [jl_at], rbx
        mov     eax, '#'
.ret:
        RESTORE rbx, r12
        ret
.is_space:                              ; r9b -> ZF set for white space
        cmp     r9b, ' '
        je      .space_ret
        cmp     r9b, 9
        jb      .space_ret
        cmp     r9b, 13
        ja      .space_ret
        cmp     r9b, r9b
.space_ret:
        ret

; Behind the end of a block: rbx = next character, r12 = end of the template, cl = the
; character before the end mark.  "-" takes all white space away, otherwise one newline goes
jl_after:
        mov     dword [jl_new_line], 0
        cmp     cl, '-'
        je      jl_strip
        cmp     cl, '+'
        je      .ret
        cmp     rbx, r12
        jae     .ret
        cmp     byte [rbx], 10
        jne     .ret
        inc     rbx
        mov     dword [jl_new_line], 1
.ret:
        ret
jl_strip:
        mov     dword [jl_new_line], 0
.next:
        cmp     rbx, r12
        jae     .ret
        movzx   r9d, byte [rbx]
        call    jl_text.is_space
        jne     .ret
        inc     rbx
        xor     eax, eax
        cmp     r9b, 10
        sete    al
        mov     [jl_new_line], eax
        jmp     .next
.ret:
        ret

; The next piece inside of a tag -> [jl_t], [jl_v]
jl_next:
        SAVE    rbx, r12
        mov     rbx, [jl_at]
        mov     r12, [jl_end]
.space:
        cmp     rbx, r12
        jae     .open_end
        movzx   eax, byte [rbx]
        cmp     al, ' '
        ja      .begin
        inc     rbx
        jmp     .space
.open_end:
        JDIE    "a tag has no end"
.begin:
        mov     rcx, rbx
        sub     rcx, [jx_text]
        mov     [jl_from], ecx
        mov     [jx_where], ecx
        mov     dl, [rbx+1]             ; there is always a zero behind the text
        ; the end of the tag?
        cmp     dword [jl_deep], 0
        jne     .no_end
        mov     rcx, rbx
        cmp     al, '-'
        je      .signed_end
        cmp     al, '+'
        jne     .plain_end
.signed_end:
        inc     rcx
.plain_end:
        cmp     word [rcx], '}}'
        je      .value_end
        cmp     word [rcx], '%}'
        jne     .no_end
        lea     rbx, [rcx+2]
        mov     cl, al
        call    jl_after
        mov     dword [jl_t], JT_BEND
        jmp     .done
.value_end:
        lea     rbx, [rcx+2]
        mov     dword [jl_new_line], 0
        cmp     al, '-'
        jne     .value_done
        call    jl_strip
.value_done:
        mov     dword [jl_t], JT_VEND
        jmp     .done
.no_end:
        cmp     al, '"'
        je      .text
        cmp     al, "'"
        je      .text
        mov     ecx, eax
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .number
        call    .is_letter
        je      .name
        ; operators
        inc     rbx
        mov     ecx, JT_EQ
        cmp     ax, '='
        jne     .not_equal
        cmp     dl, '='
        je      .two
        jmp     .one
.not_equal:
        mov     ecx, JT_NE
        cmp     al, '!'
        jne     .less
        cmp     dl, '='
        je      .two
        JDIE    "there is a ! that means nothing"
.less:
        mov     ecx, JT_LE
        cmp     al, '<'
        jne     .greater
        cmp     dl, '='
        je      .two
        jmp     .one
.greater:
        mov     ecx, JT_GE
        cmp     al, '>'
        jne     .slash
        cmp     dl, '='
        je      .two
        jmp     .one
.slash:
        mov     ecx, JT_FDIV
        cmp     al, '/'
        jne     .star
        cmp     dl, '/'
        je      .two
        jmp     .one
.star:
        mov     ecx, JT_POW
        cmp     al, '*'
        jne     .bracket
        cmp     dl, '*'
        je      .two
        jmp     .one
.two:
        inc     rbx
        mov     [jl_t], ecx
        jmp     .done
.bracket:
        cmp     al, '('
        je      .opens
        cmp     al, '['
        je      .opens
        cmp     al, '{'
        je      .opens
        cmp     al, ')'
        je      .closes
        cmp     al, ']'
        je      .closes
        cmp     al, '}'
        jne     .one
.closes:
        dec     dword [jl_deep]
        jns     .one
        JDIE    "a bracket is closed that was never opened"
.opens:
        inc     dword [jl_deep]
.one:
        mov     [jl_t], eax
        jmp     .done

.number:
        mov     rdi, rbx
        mov     rsi, r12
        call    read_number
        cmp     byte [rdi-1], '.'       ; 1.x: the point does not belong to it
        jne     .number_ok
        dec     rdi
.number_ok:
        mov     rbx, rdi
        mov     [jl_v], rax
        mov     [jl_v+8], rdx
        mov     dword [jl_t], JT_CONST
        jmp     .done

.name:
        mov     rcx, rbx
.name_next:
        inc     rbx
        mov     al, [rbx]
        call    .is_letter
        je      .name_next
        sub     al, '0'
        cmp     al, 9
        jbe     .name_next
        mov     rax, rbx
        sub     rax, rcx
        shl     rax, 32
        or      rax, V_STR
        mov     [jl_v], rax
        mov     [jl_v+8], rcx
        mov     dword [jl_t], JT_NAME
        mov     rsi, rax
        mov     rdx, rcx
        lea     rdi, [jl_words]
        call    fn_find
        test    eax, eax
        jz      .done
        mov     [jl_t], eax
.done:
        mov     [jl_at], rbx
        RESTORE rbx, r12
        ret
.is_letter:                             ; al -> ZF set for letters and _
        cmp     al, '_'
        je      .letter_ret
        mov     ah, al
        or      ah, 0x20
        sub     ah, 'a'
        cmp     ah, 25
        ja      .no_letter
        cmp     al, al
.no_letter:
        mov     ah, 0
.letter_ret:
        ret

.text:                                  ; 'text' or "text", with escapes like in Python
        mov     [jl_at], rbx
        call    jl_string
        mov     [jl_v], rax
        mov     [jl_v+8], rdx
        mov     dword [jl_t], JT_CONST
        RESTORE rbx, r12
        ret

jl_string:                              ; the text at [jl_at] -> a value
        SAVE    rbx, r12, r13, r14
        mov     rbx, [jl_at]
        mov     r12, [jl_end]
        mov     r13b, [rbx]             ; the quote
        inc     rbx
        mov     r14, rbx
.scan:
        cmp     rbx, r12
        jae     .open
        mov     al, [rbx]
        inc     rbx
        cmp     al, '\'
        je      .escaped
        cmp     al, r13b
        jne     .scan
        mov     [jl_at], rbx
        lea     rax, [rbx-1]
        sub     rax, r14
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, r14
        jmp     .ret
.open:
        JDIE    "a text has no end"
.escaped:
        mov     rbx, r14
        SB_BEGIN
.next:
        cmp     rbx, r12
        jae     .open
        mov     al, [rbx]
        inc     rbx
        cmp     al, r13b
        je      .closed
        cmp     al, '\'
        je      .special
.plain:
        mov     dil, al
        call    put_char
        jmp     .next
.special:
        mov     al, [rbx]
        inc     rbx
        lea     rdx, [escapes]
.find:
        cmp     byte [rdx], 0
        je      .other
        cmp     al, [rdx]
        je      .found
        add     rdx, 2
        jmp     .find
.found:
        mov     al, [rdx+1]
        jmp     .plain
.other:
        cmp     al, 10                  ; the text goes on in the next line
        je      .next
        mov     ecx, 2
        cmp     al, 'x'
        je      .code
        mov     ecx, 4
        cmp     al, 'u'
        je      .code
        mov     ecx, 8
        cmp     al, 'U'
        je      .code
        mov     dil, '\'
        push    rax
        call    put_char
        pop     rax
        jmp     .plain
.code:
        xor     r8d, r8d
.hex:
        movzx   eax, byte [rbx]
        sub     eax, '0'
        cmp     eax, 9
        jbe     .hex_ok
        or      eax, 0x20
        sub     eax, 'a'-'0'
        cmp     eax, 5
        ja      .hex_bad
        add     eax, 10
.hex_ok:
        inc     rbx
        shl     r8d, 4
        or      r8d, eax
        dec     ecx
        jnz     .hex
        mov     eax, r8d
        call    put_code
        jmp     .next
.hex_bad:
        JDIE    "a \x or \u needs more digits"
.closed:
        mov     [jl_at], rbx
        SB_END
.ret:
        RESTORE rbx, r12, r13, r14
        ret

put_code:                               ; eax = character
        sub     rsp, 8
        mov     rdi, rsp
        call    utf8_put
        mov     rsi, rdi
        sub     rsi, rsp
        mov     rdi, rsp
        call    put
        add     rsp, 8
        ret

section .rdata
escapes:        db "n", 10, "t", 9, "r", 13, "\\", "''", '""', "a", 7, "b", 8, "f", 12, "v", 11, "0", 0, 0, 0

; tables of names: length, name, number (4 bytes); a zero ends them
%macro FN 2
    %strlen name_len %1
        db      name_len, %1
        dd      %2
%endmacro
jl_words:       FN "and", JT_AND
                FN "or", JT_OR
                FN "not", JT_NOT
                FN "in", JT_IN
                FN "is", JT_IS
                FN "if", JT_IF
                FN "else", JT_ELSE
                db 0
section .text

fn_find:                                ; rdi = table, rsi, rdx = name -> eax = its number, 0 = not there
        mov     r8, rsi
        shr     r8, 32
.next:
        movzx   ecx, byte [rdi]
        inc     rdi
        test    ecx, ecx
        jz      .none
        lea     r9, [rdi+rcx]           ; the number
        cmp     ecx, r8d
        jne     .skip
.byte:
        mov     al, [rdi+rcx-1]
        cmp     al, [rdx+rcx-1]
        jne     .skip
        dec     ecx
        jnz     .byte
        mov     eax, [r9]
        ret
.skip:
        lea     rdi, [r9+4]
        jmp     .next
.none:
        xor     eax, eax
        ret

symbol:                                 ; rsi, rdx = name -> rax = its symbol; the same name, the same symbol
        SAVE    rbx, rsi, rdx
        mov     rdi, [jl_symbols]
        call    dict_get
        cmp     eax, V_UNDEF
        jne     .known
        mov     edi, VAL_size
        call    ar_alloc
        mov     rbx, rax
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        mov     [rbx], rsi
        mov     [rbx+8], rdx
        mov     ecx, V_INT
        mov     r8, rbx
        mov     rdi, [jl_symbols]
        call    dict_set
        mov     rdx, rbx
.known:
        mov     rax, rdx
        RESTORE rbx, rsi, rdx
        ret

; ---- expressions to nodes --------------------------------------------

node_new:                               ; edi = kind -> rax = node; all but rax, rcx, rdi kept
        push    rdi
        mov     edi, ND_size
        call    ar_alloc
        pop     rcx
        mov     [rax+ND.kind], ecx
        mov     ecx, [jl_from]
        mov     [rax+ND.at], ecx
        ret

need:                                   ; edi = what must come now; goes on to the next piece
        cmp     [jl_t], edi
        jne     .other
        jmp     jl_next
.other:
        jmp     unexpected

unexpected:
        cmp     dword [jl_t], JT_NAME
        jb      .sign
        cmp     dword [jl_t], JT_CONST
        je      .value
        cmp     dword [jl_t], JT_AND
        jae     .word
        cmp     dword [jl_t], JT_NAME
        je      .word
        cmp     dword [jl_t], JT_VEND
        jae     .end
        JDIE    "an operator stands at the wrong place"
.end:
        JDIE    "the tag ends too early"
.value:
        JDIE    "a value stands at the wrong place"
.sign:
        SB_BEGIN
        PUT     "unexpected character "
        mov     edi, [jl_t]
        call    put_char
        SB_END
        jmp     .tell
.word:
        SB_BEGIN
        PUT     "unexpected word "
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    put_val
        SB_END
.tell:
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        jmp     jinja_error

px_expr:                                ; -> rax = node, like all px_ functions: value if condition else value
        SAVE    rbx, r12
        call    px_or
        mov     rbx, rax
.next:
        cmp     dword [jl_t], JT_IF
        jne     .ret
        call    jl_next
        call    px_or
        mov     r12, rax
        mov     edi, N_IF
        call    node_new
        mov     [rax+ND.a], r12
        mov     [rax+ND.b], rbx
        mov     rbx, rax
        cmp     dword [jl_t], JT_ELSE
        jne     .next
        call    jl_next
        call    px_expr
        mov     [rbx+ND.c], rax
        jmp     .next
.ret:
        mov     rax, rbx
        RESTORE rbx, r12
        ret

; Operators of the same rank, from left to right
section .rdata
        align   4, db 0
lv_or:          dd px_and,     JT_OR, N_OR, 0
lv_and:         dd px_not,     JT_AND, N_AND, 0
lv_sum:         dd px_concat,  '+', N_ADD, '-', N_SUB, 0
lv_concat:      dd px_product, '~', N_CAT, 0
lv_product:     dd px_power,   '*', N_MUL, '/', N_DIV, JT_FDIV, N_FDIV, '%', N_MOD, 0
lv_power:       dd px_unary,   JT_POW, N_POW, 0
section .text
px_or:
        lea     rdi, [lv_or]
        jmp     px_level
px_and:
        lea     rdi, [lv_and]
        jmp     px_level
px_sum:
        lea     rdi, [lv_sum]
        jmp     px_level
px_concat:
        lea     rdi, [lv_concat]
        jmp     px_level
px_product:
        lea     rdi, [lv_product]
        jmp     px_level
px_power:
        lea     rdi, [lv_power]
px_level:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        call    .part
        mov     rbx, rax
.next:
        lea     r13, [r12+4]
.look:
        mov     eax, [r13]
        test    eax, eax
        jz      .ret
        cmp     eax, [jl_t]
        je      .operator
        add     r13, 8
        jmp     .look
.operator:
        call    jl_next
        call    .part
        mov     rdx, rax
        mov     edi, [r13+4]
        call    node_new
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], rdx
        mov     rbx, rax
        jmp     .next
.ret:
        mov     rax, rbx
        RESTORE rbx, r12, r13
        ret
.part:
        mov     eax, [r12]
        lea     rcx, [image_base]
        add     rax, rcx
        jmp     rax

px_not:
        cmp     dword [jl_t], JT_NOT
        jne     px_compare
        call    jl_next
        call    px_not
        mov     edi, N_NOT
px_wrap:                                ; edi = kind, rax = the only operand
        push    rax
        call    node_new
        pop     rcx
        mov     [rax+ND.a], rcx
        ret

px_compare:                             ; a < b < c means a < b and b < c
        SAVE    rbx, r12, r13, r14, r15
        call    px_sum
        mov     rbx, rax                ; left
        xor     r12d, r12d              ; everything so far
.next:
        mov     r13d, [jl_t]
        mov     r14d, N_CMP
        cmp     r13d, '<'
        je      .operator
        cmp     r13d, '>'
        je      .operator
        cmp     r13d, JT_EQ
        jb      .done
        cmp     r13d, JT_GE
        jbe     .operator
        mov     r14d, N_IN
        cmp     r13d, JT_IN
        je      .operator
        cmp     r13d, JT_NOT
        jne     .done
        call    jl_next
        cmp     dword [jl_t], JT_IN
        jne     unexpected
        mov     r14d, N_NOTIN
.operator:
        call    jl_next
        call    px_sum
        mov     r15, rax
        mov     edi, r14d
        call    node_new
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], r15
        mov     [rax+ND.c], r13
        mov     rbx, r15
        test    r12, r12
        jz      .first
        mov     r13, rax
        mov     edi, N_AND
        call    node_new
        mov     [rax+ND.a], r12
        mov     [rax+ND.b], r13
.first:
        mov     r12, rax
        jmp     .next
.done:
        mov     rax, r12
        test    rax, rax
        cmovz   rax, rbx
        RESTORE rbx, r12, r13, r14, r15
        ret

px_unary:
        call    px_signed
        jmp     px_filters
px_signed:                              ; without filters: -x|abs is -(x|abs) for nobody
        mov     eax, [jl_t]
        cmp     eax, '-'
        je      .minus
        cmp     eax, '+'
        je      .plus
        call    px_primary
        jmp     px_postfix
.minus:
        call    jl_next
        call    px_signed
        mov     edi, N_NEG
        call    px_wrap
        jmp     px_postfix
.plus:
        call    jl_next
        call    px_signed
        mov     edi, N_PLUS
        call    px_wrap
        jmp     px_postfix

px_const:                               ; rax, rdx = value -> its node
        SAVE    rax, rdx
        mov     edi, N_CONST
        call    node_new
        pop     rdx
        pop     rcx
        mov     [rax+ND.a], rcx
        mov     [rax+ND.b], rdx
        ret

px_primary:
        mov     eax, [jl_t]
        cmp     eax, JT_NAME
        je      .name
        cmp     eax, JT_CONST
        je      .const
        cmp     eax, '('
        je      .paren
        cmp     eax, '['
        je      .list
        cmp     eax, '{'
        je      .dict
        jmp     unexpected
.const:
        mov     rax, [jl_v]
        mov     rdx, [jl_v+8]
        call    px_const
        push    rax
        call    jl_next
        pop     rax
        cmp     dword [rax+ND.a], V_STR
        jne     .const_ret
.more_text:                             ; 'a' 'b' is one text
        cmp     dword [jl_t], JT_CONST
        jne     .const_ret
        push    rax
        SB_BEGIN
        mov     rax, [rsp+24]
        mov     rsi, [rax+ND.a]
        mov     rdx, [rax+ND.b]
        call    put_val
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    put_val
        SB_END
        pop     rcx
        mov     [rcx+ND.a], rax
        mov     [rcx+ND.b], rdx
        push    rcx
        call    jl_next
        pop     rax
        jmp     .more_text
.const_ret:
        ret
.name:
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        lea     rdi, [px_constants]
        call    fn_find
        test    eax, eax
        jz      .variable
        movzx   edx, ah                 ; type, value << 8
        movzx   eax, al
        call    px_const
        jmp     .next
.variable:
        call    symbol
        push    rax
        mov     edi, N_NAME
        call    node_new
        pop     rcx
        mov     [rax+ND.a], rcx
.next:
        push    rax
        call    jl_next
        pop     rax
        ret
.paren:
        call    jl_next
        cmp     dword [jl_t], ')'
        jne     .inside
        mov     edi, N_LIST             ; () is an empty tuple
        call    node_new
        push    rax
        call    list_new
        pop     rax
        mov     [rax+ND.a], rdx
        mov     dword [rax+ND.b], 1
        jmp     .next
.inside:
        call    px_tuple
        push    rax
        mov     edi, ')'
        call    need
        pop     rax
        ret
.list:
        SAVE    rbx
        call    list_new
        mov     rbx, rdx
        call    jl_next
.item:
        cmp     dword [jl_t], ']'
        je      .list_end
        call    px_expr
        mov     rsi, rax
        mov     rdi, rbx
        call    list_add
        cmp     dword [jl_t], ','
        jne     .list_end
        call    jl_next
        jmp     .item
.list_end:
        mov     edi, ']'
        call    need
        mov     edi, N_LIST
        call    node_new
        mov     [rax+ND.a], rbx
        RESTORE rbx
        ret
.dict:
        SAVE    rbx, r12
        call    list_new
        mov     rbx, rdx
        call    jl_next
.pair:
        cmp     dword [jl_t], '}'
        je      .dict_end
        call    px_expr
        mov     rsi, rax
        mov     rdi, rbx
        call    list_add
        mov     edi, ':'
        call    need
        call    px_expr
        mov     rsi, rax
        mov     rdi, rbx
        call    list_add
        cmp     dword [jl_t], ','
        jne     .dict_end
        call    jl_next
        jmp     .pair
.dict_end:
        mov     edi, '}'
        call    need
        mov     edi, N_DICT
        call    node_new
        mov     [rax+ND.a], rbx
        RESTORE rbx, r12
        ret

section .rdata
px_constants:   FN "true", V_BOOL | 1 << 8
                FN "True", V_BOOL | 1 << 8
                FN "false", V_BOOL
                FN "False", V_BOOL
                FN "none", V_NONE
                FN "None", V_NONE
                db 0
section .text

px_tuple:                               ; expressions with commas between them make a tuple
        lea     rcx, [px_expr]
        jmp     px_tuple_of
px_plain_tuple:                         ; the same where "if" means something else
        lea     rcx, [px_or]
px_tuple_of:                            ; rcx = how the parts are read
        SAVE    rbx, r12, r13
        mov     r13, rcx
        call    r13
        cmp     dword [jl_t], ','
        jne     .ret
        mov     r12, rax
        call    list_new
        mov     rbx, rdx
        mov     rax, r12
.add:
        mov     rsi, rax
        mov     rdi, rbx
        call    list_add
        cmp     dword [jl_t], ','
        jne     .end
        call    jl_next
        mov     eax, [jl_t]             ; a comma may be the last thing
        cmp     eax, ')'
        je      .end
        cmp     eax, JT_VEND
        je      .end
        cmp     eax, JT_BEND
        je      .end
        call    r13
        jmp     .add
.end:
        mov     edi, N_LIST
        call    node_new
        mov     [rax+ND.a], rbx
        mov     dword [rax+ND.b], 1
.ret:
        RESTORE rbx, r12, r13
        ret

px_postfix:                             ; rax = node -> with .name, [index] and (arguments)
        SAVE    rbx
        mov     rbx, rax
.next:
        mov     eax, [jl_t]
        cmp     eax, '.'
        je      .attribute
        cmp     eax, '['
        je      .index
        cmp     eax, '('
        je      .call
        mov     rax, rbx
        RESTORE rbx
        ret
.attribute:
        call    jl_next
        cmp     dword [jl_t], JT_CONST
        je      .number
        cmp     dword [jl_t], JT_NAME
        je      .attr_name
        cmp     dword [jl_t], JT_AND
        jb      unexpected
.attr_name:
        mov     edi, N_ATTR
        call    node_new
        mov     [rax+ND.a], rbx
        mov     rcx, [jl_v]
        mov     [rax+ND.b], rcx
        mov     rcx, [jl_v+8]
        mov     [rax+ND.c], rcx
        mov     rbx, rax
        call    jl_next
        jmp     .next
.number:                                ; x.0
        mov     rax, [jl_v]
        mov     rdx, [jl_v+8]
        call    px_const
        push    rax
        call    jl_next
        pop     rdx
        jmp     .item
.index:
        call    jl_next
        call    px_index
        cmp     eax, N_SLICE            ; edx is no node then
        je      .slice
        jmp     .item
.slice:
        mov     [rdx+ND.a], rbx
        mov     rbx, rdx
        jmp     .next
.item:                                  ; rdx = node of the index
        push    rdx
        mov     edi, N_ITEM
        call    node_new
        pop     rdx
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], rdx
        mov     rbx, rax
        jmp     .next
.call:
        call    px_arguments
        push    rax
        push    rdx
        mov     edi, N_CALL
        call    node_new
        pop     rdx
        pop     rcx
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], rcx
        mov     [rax+ND.c], rdx
        mov     rbx, rax
        jmp     .next

px_index:                               ; after a [  -> rdx = node, eax = N_SLICE when it is a slice
        SAVE    rbx, r12, r13
        xor     ebx, ebx
        cmp     dword [jl_t], ':'
        je      .slice
        call    px_tuple
        mov     rbx, rax
        cmp     dword [jl_t], ':'
        je      .slice
        mov     edi, ']'
        call    need
        mov     rdx, rbx
        xor     eax, eax
        jmp     .ret
.slice:
        mov     edi, N_SLICE
        call    node_new
        mov     r12, rax
        mov     [r12+ND.b], rbx
        lea     r13, [r12+ND.c]
.part:
        cmp     dword [jl_t], ':'
        jne     .end
        call    jl_next
        cmp     dword [jl_t], ':'
        je      .none
        cmp     dword [jl_t], ']'
        je      .none
        call    px_expr
        mov     [r13], rax
.none:
        add     r13, 8
        lea     rax, [r12+ND.e]
        cmp     r13, rax
        jbe     .part
        jmp     unexpected
.end:
        mov     edi, ']'
        call    need
        mov     rdx, r12
        mov     eax, N_SLICE
.ret:
        RESTORE rbx, r12, r13
        ret

px_arguments:                           ; at a (  -> rax = LS of nodes, rdx = LS of names and nodes
        SAVE    rbx, r12, r13
        call    list_new
        mov     rbx, rdx
        call    list_new
        mov     r12, rdx
        call    jl_next
.next:
        cmp     dword [jl_t], ')'
        je      .end
        cmp     dword [jl_t], JT_POW
        je      .all_names
        cmp     dword [jl_t], JT_NAME
        jne     .plain
        mov     rcx, [jl_at]            ; name = value ?
.blank:
        mov     al, [rcx]
        inc     rcx
        cmp     al, ' '
        je      .blank
        cmp     al, 10
        je      .blank
        cmp     al, '='
        jne     .plain
        cmp     byte [rcx], '='
        je      .plain
        push    qword [jl_v]
        push    qword [jl_v+8]
        call    jl_next
        jmp     .named
.all_names:                             ; ** object: kept under the name "", which nobody has
        xor     eax, eax
        push    rax
        push    rax
.named:
        call    jl_next
        call    px_expr
        mov     r13, rax
        mov     rdi, r12
        mov     ecx, 5
        call    ls_grow
        pop     rdx
        pop     rcx
        mov     [rax], rcx
        mov     [rax+8], rdx
        mov     [rax+16], r13
        jmp     .comma
.plain:
        call    px_expr
        mov     rsi, rax
        mov     rdi, rbx
        call    list_add
.comma:
        cmp     dword [jl_t], ','
        jne     .end
        call    jl_next
        jmp     .next
.end:
        mov     edi, ')'
        call    need
        mov     rax, rbx
        mov     rdx, r12
        RESTORE rbx, r12, r13
        ret

px_filters:                             ; rax = node -> with | filters and "is" tests
        SAVE    rbx, r12, r13, r14
        mov     rbx, rax
.next:
        mov     eax, [jl_t]
        cmp     eax, '|'
        je      .filter
        cmp     eax, JT_IS
        je      .test
        cmp     eax, '('
        je      .call
        mov     rax, rbx
        RESTORE rbx, r12, r13, r14
        ret
.call:
        mov     rax, rbx
        call    px_postfix
        mov     rbx, rax
        jmp     .next
.filter:
        call    jl_next
        lea     rdi, [filters]
        call    .function
        test    eax, eax
        jnz     .filter_known
        SB_BEGIN
        PUT     "unknown filter "
        jmp     .unknown
.filter_known:
        mov     r12d, eax
        xor     eax, eax
        xor     edx, edx
        cmp     dword [jl_t], '('
        jne     .filter_done
        call    px_arguments
.filter_done:
        mov     r13d, N_FILTER
.make:                                  ; r13d = kind, r12d = function, rax, rdx = arguments
        SAVE    rax, rdx
        mov     edi, r13d
        call    node_new
        RESTORE rcx, rdx
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], rcx
        mov     [rax+ND.c], rdx
        mov     [rax+ND.d], r12
        mov     rbx, rax
        jmp     .next
.test:
        call    jl_next
        xor     r14d, r14d
        cmp     dword [jl_t], JT_NOT
        jne     .test_name
        inc     r14d
        call    jl_next
.test_name:
        lea     rdi, [tests]
        call    .function
        test    eax, eax
        jnz     .test_known
        SB_BEGIN
        PUT     "unknown test "
.unknown:
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    put_val
        SB_END
        jmp     unexpected.tell
.test_known:
        mov     r12d, eax
        mov     r13d, [jl_t]
        cmp     r13d, '('
        je      .test_args
        cmp     r13d, JT_NAME           ; "is divisibleby 3": one argument without brackets
        je      .test_arg
        cmp     r13d, JT_CONST
        je      .test_arg
        cmp     r13d, '['
        je      .test_arg
        cmp     r13d, '{'
        je      .test_arg
        xor     eax, eax
        xor     edx, edx
        jmp     .test_done
.test_args:
        call    px_arguments
        jmp     .test_done
.test_arg:
        call    list_new
        mov     r13, rdx
        call    px_primary
        call    px_postfix
        mov     rsi, rax
        mov     rdi, r13
        call    list_add
        mov     rax, r13
        xor     edx, edx
.test_done:
        SAVE    rax, rdx
        mov     edi, N_TEST
        call    node_new
        RESTORE rcx, rdx
        mov     [rax+ND.a], rbx
        mov     [rax+ND.b], rcx
        mov     [rax+ND.c], rdx
        mov     [rax+ND.d], r12
        mov     rbx, rax
        test    r14d, r14d
        jz      .next
        mov     edi, N_NOT
        call    px_wrap
        mov     rbx, rax
        jmp     .next
.function:                              ; rdi = table -> eax = the function with the name that comes now
        cmp     dword [jl_t], JT_NAME
        je      .function_name
        cmp     dword [jl_t], JT_AND
        jb      unexpected
.function_name:
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    fn_find
        test    eax, eax
        jz      .function_ret
        push    rax
        call    jl_next
        pop     rax
.function_ret:
        ret

; ---- statements to nodes ---------------------------------------------

section .rdata
st_words:       FN "if", ps_if
                FN "for", ps_for
                FN "set", ps_set
                FN "macro", ps_macro
                FN "call", ps_call
                FN "filter", ps_filter
                FN "break", ps_break
                FN "continue", ps_continue
                FN "do", ps_do
                FN "generation", ps_generation
                FN "raw", ps_raw
                db 0
end_words:      FN "elif", 1
                FN "else", 1
                FN "endif", 1
                FN "endfor", 1
                FN "endset", 1
                FN "endmacro", 1
                FN "endcall", 1
                FN "endfilter", 1
                FN "endgeneration", 1
                db 0
section .text

; Statements up to a tag that ends them; its word was read last ([jl_t] = 0 at the end of the text)
ps_body:                                ; -> rax = the first of them, 0 = none
        SAVE    rbx, r12, r13
        xor     r12d, r12d              ; first
        xor     ebx, ebx                ; last
.piece:
        call    jl_text
        mov     r13d, eax
        cmp     qword [jl_text_n], 0
        je      .tag
        mov     edi, S_TEXT
        call    node_new
        mov     rcx, [jl_text_at]
        mov     [rax+ND.a], rcx
        mov     rcx, [jl_text_n]
        mov     [rax+ND.b], rcx
        call    .add
.tag:
        cmp     r13d, '{'
        je      .value
        cmp     r13d, '%'
        je      .block
        cmp     r13d, '#'
        je      .piece
        mov     dword [jl_t], 0
.end:
        mov     rax, r12
        RESTORE rbx, r12, r13
        ret
.value:
        call    jl_next
        call    px_tuple
        cmp     dword [jl_t], JT_VEND
        jne     unexpected
        push    rax
        mov     edi, S_OUT
        call    node_new
        pop     rcx
        mov     [rax+ND.a], rcx
        call    .add
        jmp     .piece
.block:
        call    jl_next
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        cmp     dword [jl_t], JT_NAME
        jb      unexpected
        cmp     dword [jl_t], JT_CONST
        je      unexpected
        lea     rdi, [end_words]
        call    fn_find
        test    eax, eax
        jnz     .end
        lea     rdi, [st_words]
        call    fn_find
        test    eax, eax
        jz      unexpected
        lea     rcx, [image_base]
        add     rax, rcx
        call    rax                     ; -> rax = node, 0 = nothing to do
        test    rax, rax
        jz      .piece
        call    .add
        jmp     .piece
.add:                                   ; rax = node, or the first of several
        test    r12, r12
        jnz     .append
        mov     r12, rax
        jmp     .to_last
.append:
        mov     [rbx+ND.next], rax
.to_last:
        mov     rbx, rax
        mov     rax, [rbx+ND.next]
        test    rax, rax
        jnz     .to_last
        ret

; WORD "text", label   jumps when this word was read last
%macro WORD 2
        LSTR    rdx, ecx, %1
        mov     rdi, [jl_v+8]
        mov     esi, [jl_v+4]
        call    str_eq
        je      %2
%endmacro
; CLOSE "text"         the block must end with this word
%macro CLOSE 1
        cmp     dword [jl_t], 0
        je      ps_open
        WORD    %1, %%ok
        jmp     unexpected
  %%ok:
        call    jl_next
        call    ps_tag_end
%endmacro

ps_open:
        JDIE    "a block has no end"

ps_tag_end:
        cmp     dword [jl_t], JT_BEND
        jne     unexpected
        ret

ps_if:
        SAVE    rbx
        call    jl_next
        call    px_plain_tuple
        call    ps_tag_end
        mov     edi, S_IF
        push    rax
        call    node_new
        pop     rcx
        mov     rbx, rax
        mov     [rbx+ND.a], rcx
        call    ps_body
        mov     [rbx+ND.b], rax
        cmp     dword [jl_t], 0
        je      ps_open
        WORD    "elif", .elif
        WORD    "else", .else
        jmp     .close
.elif:
        call    ps_if                   ; it reads the "endif", too
        mov     [rbx+ND.c], rax
        jmp     .ret
.else:
        call    jl_next
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.c], rax
.close:
        CLOSE   "endif"
.ret:
        mov     rax, rbx
        RESTORE rbx
        ret

ps_target:                              ; -> rax = N_NAME, N_ATTR or a list of them
        SAVE    rbx, r12, r13
        xor     r13d, r13d
        cmp     dword [jl_t], '('
        jne     .first
        inc     r13d
        call    jl_next
.first:
        call    .one
        mov     rbx, rax
        cmp     dword [jl_t], ','
        jne     .close
        call    list_new
        mov     r12, rdx
        mov     rdi, r12
        mov     rsi, rbx
        call    list_add
.next:
        call    jl_next
        call    .one
        mov     rdi, r12
        mov     rsi, rax
        call    list_add
        cmp     dword [jl_t], ','
        je      .next
        mov     edi, N_LIST
        call    node_new
        mov     [rax+ND.a], r12
        mov     rbx, rax
.close:
        test    r13d, r13d
        jz      .ret
        mov     edi, ')'
        call    need
.ret:
        mov     rax, rbx
        RESTORE rbx, r12, r13
        ret
.one:
        cmp     dword [jl_t], JT_NAME
        jne     unexpected
        call    px_primary
        cmp     dword [jl_t], '.'
        je      px_postfix
        ret

ps_for:
        SAVE    rbx
        mov     edi, S_FOR
        call    node_new
        mov     rbx, rax
        call    jl_next
        call    ps_target
        mov     [rbx+ND.a], rax
        mov     edi, JT_IN
        call    need
        call    px_plain_tuple
        mov     [rbx+ND.b], rax
        cmp     dword [jl_t], JT_IF
        jne     .no_condition
        call    jl_next
        call    px_expr
        mov     [rbx+ND.e], rax
.no_condition:
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.c], rax
        cmp     dword [jl_t], 0
        je      ps_open
        WORD    "else", .else
        jmp     .close
.else:
        call    jl_next
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.d], rax
.close:
        CLOSE   "endfor"
        mov     rax, rbx
        RESTORE rbx
        ret

ps_set:
        SAVE    rbx, r12
        call    jl_next
        call    ps_target
        mov     r12, rax
        cmp     dword [jl_t], '='
        jne     .block
        mov     edi, S_SET
        call    node_new
        mov     rbx, rax
        call    jl_next
        call    px_tuple
        mov     [rbx+ND.b], rax
        call    ps_tag_end
        jmp     .ret
.block:                                 ; {% set x %}text{% endset %}
        mov     edi, S_SETBLOCK
        call    node_new
        mov     rbx, rax
        mov     edi, N_HOLE
        call    node_new
        call    px_filters
        mov     [rbx+ND.c], rax
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.b], rax
        CLOSE   "endset"
.ret:
        mov     [rbx+ND.a], r12
        mov     rax, rbx
        RESTORE rbx, r12
        ret

ps_params:                              ; at a (  -> rax = LS: symbol, node of the default or 0
        SAVE    rbx, r12
        call    list_new
        mov     rbx, rdx
        call    jl_next
.next:
        cmp     dword [jl_t], ')'
        je      .end
        cmp     dword [jl_t], JT_NAME
        jne     unexpected
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    symbol
        mov     r12, rax
        call    jl_next
        xor     eax, eax
        cmp     dword [jl_t], '='
        jne     .add
        call    jl_next
        call    px_expr
.add:
        mov     rdx, rax
        mov     rsi, r12
        mov     rdi, rbx
        call    list_add
        cmp     dword [jl_t], ','
        jne     .end
        call    jl_next
        jmp     .next
.end:
        mov     edi, ')'
        call    need
        mov     rax, rbx
        RESTORE rbx, r12
        ret

ps_macro:
        SAVE    rbx
        mov     edi, S_MACRO
        call    node_new
        mov     rbx, rax
        call    jl_next
        cmp     dword [jl_t], JT_NAME
        jne     unexpected
        mov     rsi, [jl_v]
        mov     rdx, [jl_v+8]
        call    symbol
        mov     [rbx+ND.a], rax
        call    jl_next
        cmp     dword [jl_t], '('
        jne     unexpected
        call    ps_params
        mov     [rbx+ND.b], rax
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.c], rax
        CLOSE   "endmacro"
        mov     rax, rbx
        RESTORE rbx
        ret

ps_call:                                ; {% call(x) name(...) %}: the body is what name calls "caller"
        SAVE    rbx
        mov     edi, S_CALLBLOCK
        call    node_new
        mov     rbx, rax
        call    jl_next
        cmp     dword [jl_t], '('
        jne     .no_params
        call    ps_params
        mov     [rbx+ND.b], rax
.no_params:
        call    px_expr
        cmp     dword [rax+ND.kind], N_CALL
        jne     unexpected
        mov     [rbx+ND.a], rax
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.c], rax
        CLOSE   "endcall"
        mov     rax, rbx
        RESTORE rbx
        ret

ps_filter:                              ; {% filter trim %}text{% endfilter %}
        SAVE    rbx
        mov     edi, S_FILTER
        call    node_new
        mov     rbx, rax
        mov     edi, N_HOLE
        call    node_new
        mov     dword [jl_t], '|'       ; its name begins like a filter
        call    px_filters
        mov     [rbx+ND.a], rax
        call    ps_tag_end
        call    ps_body
        mov     [rbx+ND.b], rax
        CLOSE   "endfilter"
        mov     rax, rbx
        RESTORE rbx
        ret

ps_break:
        mov     edi, S_BREAK
        jmp     ps_single
ps_continue:
        mov     edi, S_CONTINUE
ps_single:
        call    node_new
        push    rax
        call    jl_next
        call    ps_tag_end
        pop     rax
        ret

ps_do:
        call    jl_next
        call    px_tuple
        call    ps_tag_end
        mov     edi, S_DO
        jmp     px_wrap

ps_generation:                          ; marks what the model wrote; that matters only for training
        call    jl_next
        call    ps_tag_end
        call    ps_body
        push    rax
        CLOSE   "endgeneration"
        pop     rax
        ret

ps_raw:                                 ; text up to {% endraw %}
        SAVE    rbx, r12, r13
        call    jl_next
        call    ps_tag_end
        mov     rbx, [jl_at]
        mov     r13, rbx
        mov     r12, [jl_end]
.look:
        cmp     rbx, r12
        jae     ps_open
        cmp     word [rbx], '{%'
        jne     .next
        push    rbx
        lea     rax, [rbx+2]
        cmp     byte [rax], '-'
        jne     .no_sign
        inc     rax
.no_sign:
        mov     [jl_at], rax
        mov     dword [jl_deep], 0
        call    jl_next
        pop     rbx
        cmp     dword [jl_t], JT_NAME
        jne     .next
        WORD    "endraw", .found
.next:
        inc     rbx
        jmp     .look
.found:
        call    jl_next
        call    ps_tag_end
        mov     edi, S_TEXT
        call    node_new
        mov     [rax+ND.a], r13
        sub     rbx, r13
        mov     [rax+ND.b], rbx
        RESTORE rbx, r12, r13
        ret

; ---- the whole template ----------------------------------------------

; rdi = template, rsi = bytes.  The tree belongs to the arena at hand
jinja_parse:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        lea     r13, [rdi+rsi]
        lea     rdi, [rsi+16]
        call    ar_alloc
        mov     [jx_text], rax
        mov     [jl_at], rax
.copy:                                  ; line ends of Windows become ordinary ones
        cmp     r12, r13
        jae     .copied
        mov     cl, [r12]
        inc     r12
        cmp     cl, 13
        jne     .put
        mov     cl, 10
        cmp     r12, r13
        jae     .put
        cmp     byte [r12], 10
        jne     .put
        inc     r12
.put:
        mov     [rax], cl
        inc     rax
        jmp     .copy
.copied:
        cmp     rax, [jx_text]          ; one newline at the end does not count
        je      .size
        cmp     byte [rax-1], 10
        jne     .size
        dec     rax
        mov     byte [rax], 0
.size:
        mov     [jl_end], rax
        sub     rax, [jx_text]
        mov     [jx_size], rax
        mov     dword [jl_new_line], 1
        call    dict_new
        mov     [jl_symbols], rdx
        mov     qword [jx_tree], 0
        call    ps_body
        cmp     dword [jl_t], 0         ; an end without a beginning
        jne     unexpected
        mov     [jx_tree], rax
        RESTORE rbx, r12, r13
        ret

; rdi = the variables (LS of an object) -> rax, rdx = the text
jinja_run:
        SAVE    rbx
        mov     [jx_context], rdi
        mov     dword [jx_deep], 0
        mov     edi, FR_size
        call    ar_alloc
        mov     [jx_frame], rax
        SB_BEGIN
        mov     rdi, [jx_tree]
        call    run
        SB_END
        RESTORE rbx
        ret

; ---- carrying it out -------------------------------------------------

section .rdata
        align   4, db 0
node_code:      dd NODE_CODE            ; one zero in front
section .text

run:                                    ; rdi = first statement -> eax = 0, LOOP_BREAK or LOOP_NEXT
        SAVE    rbx
        mov     rbx, rdi
.next:
        xor     eax, eax
        test    rbx, rbx
        jz      .ret
        mov     eax, [rbx+ND.at]
        mov     [jx_where], eax
        mov     rdi, rbx
        call    ev
        test    eax, eax
        jnz     .ret
        mov     rbx, [rbx+ND.next]
        jmp     .next
.ret:
        RESTORE rbx
        ret

ev:                                     ; rdi = node -> rax, rdx = its value (statements: eax = what to do next)
        mov     eax, [rdi+ND.kind]
        lea     rcx, [node_code+4]
        mov     eax, [rcx+rax*4]
        lea     rcx, [image_base]
        add     rax, rcx
        jmp     rax

ev_true:                                ; rdi = node -> ZF clear when its value counts as true
        call    ev
truth:                                  ; rax, rdx = value
        cmp     eax, V_BOOL
        jb      .no
        cmp     eax, V_INT
        jbe     .number
        cmp     eax, V_FLOAT
        je      .float
        cmp     eax, V_STR
        je      .length
        cmp     eax, V_DICT
        ja      .yes
        jne     .list
        mov     rcx, rax
        shr     rcx, 32                 ; a namespace
        jnz     .yes
.list:
        cmp     dword [rdx+LS.n], 0
        ret
.length:
        shr     rax, 32
        ret
.number:
        test    rdx, rdx
        ret
.float:
        add     rdx, rdx                ; without the sign
        ret
.no:
        xor     eax, eax
        ret
.yes:
        or      eax, 1
        ret

ev_const:
        mov     rax, [rdi+ND.a]
        mov     rdx, [rdi+ND.b]
        ret

ev_hole:
        mov     rax, [jx_hole]
        mov     rdx, [jx_hole+8]
        ret

ev_name:
        mov     rdi, [rdi+ND.a]
        mov     rcx, [jx_frame]
.frame:
        mov     rdx, [rcx+FR.vars]
.var:
        test    rdx, rdx
        jz      .up
        cmp     [rdx+VR.sym], rdi
        je      .found
        mov     rdx, [rdx+VR.next]
        jmp     .var
.up:
        mov     rcx, [rcx+FR.up]
        test    rcx, rcx
        jnz     .frame
        mov     rsi, [rdi]              ; from outside
        mov     rdx, [rdi+8]
        mov     rdi, [jx_context]
        SAVE    rsi, rdx
        call    dict_get
        RESTORE rsi, rcx
        cmp     eax, V_UNDEF
        jne     .ret
        mov     rdx, rcx
        lea     rdi, [functions]
        call    fn_find
        mov     edx, eax
        test    eax, eax
        jz      .ret
        mov     rax, FN_CODE << 32 | V_FN
.ret:
        ret
.found:
        mov     rax, [rdx+VR.val]
        mov     rdx, [rdx+VR.val+8]
        ret

set_var:                                ; rdi = symbol, rsi, rdx = value: in the frame at hand
        mov     rcx, [jx_frame]
        mov     rax, [rcx+FR.vars]
.look:
        test    rax, rax
        jz      .new
        cmp     [rax+VR.sym], rdi
        je      .put
        mov     rax, [rax+VR.next]
        jmp     .look
.new:
        push    rdi
        mov     edi, VR_size
        call    ar_alloc
        pop     rdi
        mov     [rax+VR.sym], rdi
        mov     rcx, [jx_frame]
        mov     rdi, [rcx+FR.vars]
        mov     [rax+VR.next], rdi
        mov     [rcx+FR.vars], rax
.put:
        mov     [rax+VR.val], rsi
        mov     [rax+VR.val+8], rdx
        ret

frame_new:                              ; rdi = what can be seen from it; it becomes the one at hand
        push    rdi
        mov     edi, FR_size
        call    ar_alloc
        pop     rdi
        mov     [rax+FR.up], rdi
        mov     [jx_frame], rax
        ret

assign:                                 ; rdi = target, rsi, rdx = value
        cmp     dword [rdi+ND.kind], N_NAME
        jne     .other
        mov     rdi, [rdi+ND.a]
        jmp     set_var
.other:
        cmp     dword [rdi+ND.kind], N_LIST
        je      .list
        SAVE    rdi, rsi, rdx           ; object.name
        mov     rdi, [rdi+ND.a]
        call    ev
        RESTORE rdi, rcx, r8
        mov     r9, rax
        shr     r9, 32
        cmp     eax, V_DICT
        jne     .no_space
        test    r9d, r9d
        jz      .no_space
        mov     rsi, [rdi+ND.b]
        mov     rax, [rdi+ND.c]
        mov     rdi, rdx
        mov     rdx, rax
        jmp     dict_set
.no_space:
        JDIE    "only a namespace has names that can be set"
.list:
        SAVE    rbx, r12, r13
        cmp     esi, V_LIST
        jne     .no_list
        mov     rbx, [rdi+ND.a]
        mov     r12, rdx
        mov     eax, [rbx+LS.n]
        cmp     eax, [r12+LS.n]
        jne     .no_list
        xor     r13d, r13d
.item:
        cmp     r13d, [rbx+LS.n]
        jae     .list_done
        mov     eax, r13d
        shl     rax, 4
        mov     rcx, [rbx+LS.at]
        mov     rdi, [rcx+rax]
        mov     rcx, [r12+LS.at]
        mov     rsi, [rcx+rax]
        mov     rdx, [rcx+rax+8]
        call    assign
        inc     r13d
        jmp     .item
.list_done:
        RESTORE rbx, r12, r13
        ret
.no_list:
        JDIE    "the values do not match the names they are given to"

ev_list:
        SAVE    rbx, r12, r13, r14
        mov     rbx, [rdi+ND.a]
        mov     r14d, [rdi+ND.b]
        call    list_new
        mov     r12, rdx
        xor     r13d, r13d
.next:
        cmp     r13d, [rbx+LS.n]
        jae     .done
        mov     eax, r13d
        shl     rax, 4
        add     rax, [rbx+LS.at]
        mov     rdi, [rax]
        call    ev
        mov     rsi, rax
        mov     rdi, r12
        call    list_add
        inc     r13d
        jmp     .next
.done:
        mov     rax, r14
        shl     rax, 32
        or      rax, V_LIST
        mov     rdx, r12
        RESTORE rbx, r12, r13, r14
        ret

ev_dict:
        SAVE    rbx, r12, r13
        mov     rbx, [rdi+ND.a]
        call    dict_new
        mov     r12, rdx
        xor     r13d, r13d
.next:
        cmp     r13d, [rbx+LS.n]
        jae     .done
        mov     eax, r13d
        shl     rax, 4
        add     rax, [rbx+LS.at]
        push    qword [rax+16]
        mov     rdi, [rax]
        call    ev
        pop     rdi
        SAVE    rax, rdx
        call    ev
        mov     rcx, rax
        mov     r8, rdx
        RESTORE rsi, rdx
        mov     rdi, r12
        call    dict_set
        add     r13d, 2
        jmp     .next
.done:
        mov     eax, V_DICT
        mov     rdx, r12
        RESTORE rbx, r12, r13
        ret

ev_attr:                                ; object.name
        push    rdi
        mov     rdi, [rdi+ND.a]
        call    ev
        pop     rcx
        mov     rdi, [rcx+ND.b]
        mov     r8, [rcx+ND.c]
        mov     rsi, rax
        ; a method, unless the object is a namespace
        cmp     eax, V_DICT
        jne     .methods
        shr     rax, 32
        jnz     .member
.methods:
        SAVE    rsi, rdx, rdi, r8
        call    method_find
        RESTORE rsi, rdx, rdi, r8
        test    eax, eax
        jz      .member
        mov     edx, eax
        mov     rax, FN_CODE << 32 | V_FN
        ret
.member:                                ; rsi, rdx = object, rdi, r8 = name
        cmp     esi, V_LOOP
        je      loop_attr
        cmp     esi, V_DICT
        jne     .none
        mov     rax, rdx
        mov     rsi, rdi
        mov     rdx, r8
        mov     rdi, rax
        jmp     dict_get
.none:
        xor     eax, eax
        xor     edx, edx
        ret

loop_attr:                              ; rdx = LP, rdi, r8 = name
        mov     r11, rdx
        mov     rsi, rdi
        mov     rdx, r8
        lea     rdi, [loop_names]
        push    r11
        call    fn_find
        pop     r11
        mov     rdx, [r11+LP.index]
        mov     r10, [r11+LP.n]
        cmp     eax, 1
        jb      .none
        je      .index
        cmp     eax, 3
        jb      .int                    ; index0
        je      .rev
        cmp     eax, 5
        jb      .rev0
        je      .first
        cmp     eax, 7
        jb      .last
        je      .length
        cmp     eax, 9
        jb      .before
        je      .after
        mov     edx, 1                  ; depth: nobody asks for more
        jmp     .int
.index:
        inc     rdx
.int:
        mov     eax, V_INT
        ret
.rev:
        sub     r10, rdx
        mov     rdx, r10
        jmp     .int
.rev0:
        sub     r10, rdx
        lea     rdx, [r10-1]
        jmp     .int
.first:
        test    rdx, rdx
        sete    dl
        jmp     .bool
.last:
        inc     rdx
        cmp     rdx, r10
        sete    dl
.bool:
        movzx   edx, dl
        mov     eax, V_BOOL
        ret
.length:
        mov     rdx, r10
        jmp     .int
.before:
        dec     rdx
        js      .none
        jmp     .item
.after:
        inc     rdx
        cmp     rdx, r10
        jae     .none
.item:
        shl     rdx, 4
        add     rdx, [r11+LP.items]
        mov     rax, [rdx]
        mov     rdx, [rdx+8]
        ret
.none:
        xor     eax, eax
        xor     edx, edx
        ret
section .rdata
loop_names:     FN "index", 1
                FN "index0", 2
                FN "revindex", 3
                FN "revindex0", 4
                FN "first", 5
                FN "last", 6
                FN "length", 7
                FN "previtem", 8
                FN "nextitem", 9
                FN "depth", 10
                db 0
section .text

ev_item:                                ; object[index]
        push    qword [rdi+ND.b]
        mov     rdi, [rdi+ND.a]
        call    ev
        pop     rdi
        SAVE    rax, rdx
        call    ev
        mov     rcx, rax
        mov     r8, rdx
        RESTORE rsi, rdx
item_of:                                ; rsi, rdx = object, rcx, r8 = index -> its value, V_UNDEF = none
        cmp     esi, V_DICT
        je      .dict
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_STR
        je      .text
        cmp     esi, V_LOOP
        jne     .none
        mov     rdi, rcx
        jmp     loop_attr
.dict:
        mov     rdi, rdx
        mov     rsi, rcx
        mov     rdx, r8
        jmp     dict_get
.list:
        call    .number
        jne     .none
        mov     ecx, [rdx+LS.n]
        test    r8, r8
        jns     .from_front
        add     r8, rcx
.from_front:
        cmp     r8, rcx
        jae     .none
        shl     r8, 4
        add     r8, [rdx+LS.at]
        mov     rax, [r8]
        mov     rdx, [r8+8]
        ret
.text:
        call    .number
        jne     .none
        push    r8
        call    utf8_count
        pop     r8
        test    r8, r8
        jns     .text_front
        add     r8, rax
.text_front:
        cmp     r8, rax
        jae     .none
        mov     edi, r8d
        call    utf8_at
        mov     r9, rax
        mov     edi, 1                  ; one character from there
        add     rdx, rax
        shr     rsi, 32
        sub     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        call    utf8_at
        shl     rax, 32
        or      rax, V_STR
        ret
.number:                                ; rcx, r8 = index -> ZF clear when it is no whole number
        cmp     ecx, V_INT
        je      .number_ret
        cmp     ecx, V_BOOL
.number_ret:
        ret
.none:
        xor     eax, eax
        xor     edx, edx
        ret

utf8_count:                             ; rsi, rdx = text value -> rax = characters; rsi, rdx kept
        mov     rcx, rsi
        shr     rcx, 32
        xor     eax, eax
.next:
        dec     rcx
        js      .ret
        mov     r8b, [rdx+rcx]
        and     r8b, 0xC0
        cmp     r8b, 0x80
        je      .next
        inc     rax
        jmp     .next
.ret:
        ret

utf8_at:                                ; rsi, rdx = text value, edi = character -> rax = its first byte
        mov     rcx, rsi
        shr     rcx, 32
        xor     eax, eax
.next:
        cmp     rax, rcx
        jae     .ret
        mov     r8b, [rdx+rax]
        and     r8b, 0xC0
        cmp     r8b, 0x80
        je      .inside
        dec     edi
        js      .ret
.inside:
        inc     rax
        jmp     .next
.ret:
        ret

ev_slice:                               ; object[start:stop:step]
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     rdi, [rbx+ND.a]
        call    ev
        mov     r12, rax
        mov     r13, rdx
        xor     ebp, ebp                ; length
        cmp     eax, V_LIST
        je      .list
        cmp     eax, V_STR
        jne     .empty
        mov     rsi, rax
        call    utf8_count
        mov     ebp, eax
        jmp     .parts
.empty:
        call    list_new
        jmp     .ret
.list:
        mov     ebp, [rdx+LS.n]
.parts:
        mov     rdi, [rbx+ND.d]
        mov     rdx, 1
        call    .part
        mov     r15, rdx                ; step
        test    r15, r15
        jz      .zero_step
        js      .backwards
        mov     rdi, [rbx+ND.b]
        xor     edx, edx
        call    .part
        xor     ecx, ecx
        mov     r8, rbp
        call    .limit
        push    rdx
        mov     rdi, [rbx+ND.c]
        mov     rdx, rbp
        call    .part
        xor     ecx, ecx
        mov     r8, rbp
        call    .limit
        jmp     .limits
.zero_step:
        JDIE    "the step of a slice cannot be 0"
.backwards:
        mov     rdi, [rbx+ND.b]
        lea     rdx, [rbp-1]
        call    .part
        mov     rcx, -1
        lea     r8, [rbp-1]
        call    .limit
        push    rdx
        mov     rdi, [rbx+ND.c]
        mov     rdx, -1
        sub     rdx, rbp                ; before the first one
        call    .part
        mov     rcx, -1
        lea     r8, [rbp-1]
        call    .limit
.limits:
        mov     rbx, rdx                ; stop
        pop     r14                     ; start
        cmp     r12d, V_STR
        je      .text
        call    list_new
        push    rdx
.item:
        call    .more
        jge     .items_done
        mov     rax, r14
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     rdi, [rsp]
        call    list_add
        add     r14, r15
        jmp     .item
.items_done:
        pop     rdx
        mov     rax, r12                ; a part of a tuple is a tuple
        jmp     .ret
.text:
        cmp     r15, 1
        jne     .characters
        cmp     rbx, r14
        jge     .part_of_text
        mov     rbx, r14
.part_of_text:
        mov     rsi, r12
        mov     rdx, r13
        mov     edi, r14d
        call    utf8_at
        mov     r14, rax
        mov     edi, ebx
        call    utf8_at
        lea     rdx, [r13+r14]
        sub     rax, r14
        shl     rax, 32
        or      rax, V_STR
        jmp     .ret
.characters:
        SB_BEGIN
.character:
        call    .more
        jge     .characters_done
        mov     rsi, r12
        mov     rdx, r13
        mov     ecx, V_INT
        mov     r8, r14
        call    item_of
        mov     rsi, rax
        call    put_val
        add     r14, r15
        jmp     .character
.characters_done:
        SB_END
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.more:                                  ; -> "greater or equal" when the end is reached
        test    r15, r15
        js      .more_back
        cmp     r14, rbx
        ret
.more_back:
        cmp     rbx, r14
        ret
.part:                                  ; rdi = node or 0, rdx = what counts without it -> rdx
        test    rdi, rdi
        jz      .part_ret
        push    rdx
        call    ev
        pop     rcx
        cmp     eax, V_INT
        je      .part_ret
        mov     rdx, rcx
        cmp     eax, V_BOOL
        jbe     .part_ret
        JDIE    "the parts of a slice must be whole numbers"
.part_ret:
        ret
.limit:                                 ; rdx = place, counted from the end if negative; to rcx .. r8
        test    rdx, rdx
        jns     .limit_ok
        add     rdx, rbp
.limit_ok:
        cmp     rdx, rcx
        cmovl   rdx, rcx
        cmp     rdx, r8
        cmovg   rdx, r8
        ret

; ---- calls -----------------------------------------------------------

; Evaluates arguments.  rdi = LS of nodes, rsi = LS of names and nodes (both may be 0),
; ecx = places to leave free in front -> rax = values, edx = how many (with the free
; places), r8 = LS of names and values or 0
arguments:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     rbp, rsi
        mov     r12d, ecx
        xor     r13d, r13d              ; plain ones
        test    rbx, rbx
        jz      .none
        mov     r13d, [rbx+LS.n]
.none:
        lea     edi, [r12+r13+1]
        shl     rdi, 4
        call    ar_alloc
        mov     r14, rax
        xor     r15d, r15d
.next:
        cmp     r15d, r13d
        jae     .named
        mov     eax, r15d
        shl     rax, 4
        add     rax, [rbx+LS.at]
        mov     rdi, [rax]
        call    ev
        lea     ecx, [r12+r15]
        shl     rcx, 4
        mov     [r14+rcx], rax
        mov     [r14+rcx+8], rdx
        inc     r15d
        jmp     .next
.named:
        xor     r8d, r8d
        test    rbp, rbp
        jz      .done
        cmp     dword [rbp+LS.n], 0
        je      .done
        call    dict_new
        mov     rbx, rdx
        xor     r15d, r15d
.name:
        cmp     r15d, [rbp+LS.n]
        jae     .names_done
        mov     eax, r15d
        shl     rax, 5
        add     rax, [rbp+LS.at]
        push    rax
        mov     rdi, [rax+16]
        call    ev
        pop     rcx
        mov     rsi, [rcx]
        cmp     esi, V_STR
        jne     .all                    ; ** object
        mov     r8, rdx
        mov     rdx, [rcx+8]
        mov     rcx, rax
        mov     rdi, rbx
        call    dict_set
        jmp     .name_next
.all:
        cmp     eax, V_DICT
        jne     .name_next
        mov     rdi, rbx
        mov     rsi, rdx
        call    dict_merge
.name_next:
        inc     r15d
        jmp     .name
.names_done:
        mov     r8, rbx
.done:
        mov     rax, r14
        lea     edx, [r12+r13]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

dict_merge:                             ; rdi = LS that gets the pairs of the LS rsi
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, [rsi+LS.n]
        mov     r13, [rsi+LS.at]
.next:
        dec     r12d
        js      .done
        mov     rdi, rbx
        mov     rsi, [r13]
        mov     rdx, [r13+8]
        mov     rcx, [r13+16]
        mov     r8, [r13+24]
        call    dict_set
        add     r13, 32
        jmp     .next
.done:
        RESTORE rbx, r12, r13
        ret

fn_run:                                 ; eax = function, rdi = arguments, esi = how many, r8 = named ones or 0
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     r14, r8
        lea     rcx, [image_base]
        add     rax, rcx
        mov     rsi, [r12]              ; functions get the first one in rsi and rdx, too
        mov     rdx, [r12+8]
        call    rax
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

ev_filter:
ev_test:
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     rdi, [rbx+ND.a]
        call    ev
        SAVE    rax, rdx
        mov     rdi, [rbx+ND.b]
        mov     rsi, [rbx+ND.c]
        mov     ecx, 1
        call    arguments
        pop     rcx
        mov     [rax+8], rcx
        pop     rcx
        mov     [rax], rcx
        mov     rdi, rax
        mov     esi, edx
        mov     eax, [rbx+ND.d]
        call    fn_run
        RESTORE rbx, r12
        ret

ev_call:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     rdi, [rbx+ND.a]
        cmp     dword [rdi+ND.kind], N_ATTR
        je      .method
.function:
        call    ev
        cmp     eax, V_FN
        jne     .no_function
        mov     r12, rax
        mov     r13, rdx
        mov     rdi, [rbx+ND.b]
        mov     rsi, [rbx+ND.c]
        xor     ecx, ecx
        call    arguments
        mov     rdi, rax
        mov     esi, edx
        shr     r12, 32
        cmp     r12d, FN_CODE
        je      .code
        mov     rdx, r13
        call    macro_call
        jmp     .ret
.code:
        mov     eax, r13d
        call    fn_run
        jmp     .ret
.no_function:
        mov     rdi, [rbx+ND.a]
        cmp     dword [rdi+ND.kind], N_NAME
        jne     .no_name
        SB_BEGIN
        PUT     "there is no function "
        mov     rdi, [rbx+ND.a]
        mov     rax, [rdi+ND.a]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        call    put_val
        SB_END
        jmp     unexpected.tell
.no_name:
        JDIE    "this cannot be called"
.method:                                ; object.name(...)
        mov     r12, rdi
        mov     rdi, [r12+ND.a]
        call    ev
        SAVE    rax, rdx
        mov     rsi, rax
        cmp     eax, V_DICT
        jne     .method_look
        shr     rax, 32
        jnz     .member                 ; a namespace has no methods
.method_look:
        mov     rdi, [r12+ND.b]
        mov     r8, [r12+ND.c]
        call    method_find
        test    eax, eax
        jz      .member
        mov     r13d, eax
        mov     rdi, [rbx+ND.b]
        mov     rsi, [rbx+ND.c]
        mov     ecx, 1
        call    arguments
        pop     rcx
        mov     [rax+8], rcx
        pop     rcx
        mov     [rax], rcx
        mov     rdi, rax
        mov     esi, edx
        mov     eax, r13d
        call    fn_run
        jmp     .ret
.member:                                ; a macro that is kept in an object
        add     rsp, 16
        mov     rdi, r12
        call    ev
        cmp     eax, V_FN
        je      .member_call
        SB_BEGIN
        PUT     "unknown method "
        mov     rsi, [r12+ND.b]
        mov     rdx, [r12+ND.c]
        call    put_val
        SB_END
        jmp     unexpected.tell
.member_call:
        mov     rdi, r12
        jmp     .function
.ret:
        RESTORE rbx, r12, r13
        ret

; rdx = MC, rdi = arguments, esi = how many, r8 = named ones or 0 -> the text it writes
macro_call:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdx
        mov     r12, rdi
        mov     r13d, esi
        mov     r14, r8
        inc     dword [jx_deep]
        cmp     dword [jx_deep], JINJA_DEEP
        jbe     .deep_ok
        JDIE    "too many macros call each other"
.deep_ok:
        push    qword [jx_frame]
        mov     rdi, [rbx+MC.frame]
        call    frame_new
        mov     rbp, [rbx+MC.params]
        xor     r15d, r15d
.param:
        test    rbp, rbp
        jz      .bound
        cmp     r15d, [rbp+LS.n]
        jae     .bound
        mov     eax, r15d
        shl     rax, 4
        add     rax, [rbp+LS.at]
        push    rax
        cmp     r15d, r13d
        jae     .not_plain
        mov     ecx, r15d
        shl     rcx, 4
        mov     rsi, [r12+rcx]
        mov     rdx, [r12+rcx+8]
        jmp     .bind
.not_plain:
        test    r14, r14
        jz      .default
        mov     rcx, [rax]              ; its symbol
        mov     rsi, [rcx]
        mov     rdx, [rcx+8]
        mov     rdi, r14
        call    dict_find
        test    rax, rax
        jz      .default
        mov     rsi, [rax+16]
        mov     rdx, [rax+24]
        jmp     .bind
.default:
        mov     rax, [rsp]
        mov     rdi, [rax+8]
        xor     esi, esi
        xor     edx, edx
        test    rdi, rdi
        jz      .bind
        call    ev
        mov     rsi, rax
.bind:
        pop     rax
        mov     rdi, [rax]
        call    set_var
        inc     r15d
        jmp     .param
.bound:
        test    r14, r14                ; "caller" may come from a call block
        jz      .run
        VTEXT   "caller"
        mov     rsi, rax
        mov     rdi, r14
        call    dict_get
        cmp     eax, V_FN
        jne     .run
        SAVE    rax, rdx
        VTEXT   "caller"
        mov     rsi, rax
        call    symbol_known
        RESTORE rsi, rdx
        test    rax, rax
        jz      .run
        mov     rdi, rax
        call    set_var
.run:
        SB_BEGIN
        mov     rdi, [rbx+MC.body]
        call    run
        SB_END
        pop     qword [jx_frame]
        dec     dword [jx_deep]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

symbol_known:                           ; rsi, rdx = name -> rax = its symbol, 0 = the template has none
        mov     rdi, [jl_symbols]
        call    dict_get
        mov     rax, rdx
        ret

; ---- operators -------------------------------------------------------

ev_not:
        mov     rdi, [rdi+ND.a]
        call    ev_true
        setz    dl
ret_bool:                               ; dl = 0 or 1
        movzx   edx, dl
        mov     eax, V_BOOL
        ret

ev_and:                                 ; the first value that is not true, or the last one
        push    rdi
        mov     rdi, [rdi+ND.a]
        call    ev
        SAVE    rax, rdx
        call    truth
        RESTORE rax, rdx
        pop     rdi
        jz      ev_either
        mov     rdi, [rdi+ND.b]
        jmp     ev
ev_or:
        push    rdi
        mov     rdi, [rdi+ND.a]
        call    ev
        SAVE    rax, rdx
        call    truth
        RESTORE rax, rdx
        pop     rdi
        jnz     ev_either
        mov     rdi, [rdi+ND.b]
        jmp     ev
ev_either:
        ret

ev_if:
        push    rdi
        mov     rdi, [rdi+ND.a]
        call    ev_true
        pop     rdi
        mov     rcx, [rdi+ND.b]
        jnz     .take
        mov     rcx, [rdi+ND.c]
        test    rcx, rcx
        jnz     .take
        xor     eax, eax
        xor     edx, edx
        ret
.take:
        mov     rdi, rcx
        jmp     ev

ev_both:                                ; rdi = node -> rsi, rdx = left, rcx, r8 = right value
        push    qword [rdi+ND.b]
        mov     rdi, [rdi+ND.a]
        call    ev
        pop     rdi
        SAVE    rax, rdx
        call    ev
        mov     rcx, rax
        mov     r8, rdx
        RESTORE rsi, rdx
        ret

ev_cmp:
        push    qword [rdi+ND.c]
        call    ev_both
        pop     rdi
        cmp     edi, JT_EQ
        je      .equal
        cmp     edi, JT_NE
        je      .not_equal
        push    rdi
        call    order
        pop     rdi
        jnz     .no_order
        cmp     edi, '<'
        je      .less
        cmp     edi, '>'
        je      .greater
        cmp     edi, JT_LE
        je      .less_equal
        test    eax, eax
        setns   dl
        jmp     ret_bool
.less:
        test    eax, eax
        sets    dl
        jmp     ret_bool
.greater:
        test    eax, eax
        setg    dl
        jmp     ret_bool
.less_equal:
        test    eax, eax
        setle   dl
        jmp     ret_bool
.equal:
        call    same_value
        sete    dl
        jmp     ret_bool
.not_equal:
        call    same_value
        setne   dl
        jmp     ret_bool
.no_order:
        JDIE    "these two values have no order"

is_number:                              ; esi = type -> ZF set for numbers and booleans
        cmp     esi, V_INT
        je      .ret
        cmp     esi, V_FLOAT
        je      .ret
        cmp     esi, V_BOOL
.ret:
        ret

to_double:                              ; rsi, rdx = a number -> xmm0
        cmp     esi, V_FLOAT
        je      .float
        cvtsi2sd xmm0, rdx
        ret
.float:
        movq    xmm0, rdx
        ret

; Both as doubles if one of them is.  rsi, rdx and rcx, r8 = numbers
; -> ZF set: whole numbers in rdx and r8; else xmm0 and xmm1
number_pair:
        cmp     esi, V_FLOAT
        je      .float
        cmp     ecx, V_FLOAT
        je      .float
        cmp     eax, eax
        ret
.float:
        call    to_double
        movaps  xmm2, xmm0
        xchg    rsi, rcx
        xchg    rdx, r8
        call    to_double
        xchg    rsi, rcx
        xchg    rdx, r8
        movaps  xmm1, xmm0
        movaps  xmm0, xmm2
        or      eax, 1
        ret

order:                                  ; rsi, rdx and rcx, r8 = values -> eax < 0, 0, > 0; ZF clear: no order
        cmp     esi, V_STR
        jne     .numbers
        cmp     ecx, V_STR
        jne     .no
        call    text_order
        jmp     .flags
.numbers:
        call    is_number
        jne     .no
        xchg    esi, ecx
        call    is_number
        xchg    esi, ecx
        jne     .no
        call    number_pair
        jne     .floats
        cmp     rdx, r8
        setg    al
        setl    cl
        jmp     .value
.floats:
        comisd  xmm0, xmm1
.flags:
        seta    al
        setb    cl
.value:
        movzx   eax, al
        movzx   ecx, cl
        sub     eax, ecx
        cmp     ecx, ecx
        ret
.no:
        or      ecx, 1
        ret

same_value:                             ; rsi, rdx and rcx, r8 = values -> ZF set when equal
        cmp     esi, ecx
        jne     .types
        cmp     esi, V_STR
        je      same_text
        cmp     esi, V_FLOAT
        je      .floats
        cmp     esi, V_NONE
        jbe     .yes
        cmp     esi, V_LIST
        je      .lists
        cmp     esi, V_DICT
        je      .dicts
        cmp     rdx, r8
        ret
.yes:
        cmp     eax, eax
        ret
.types:
        call    is_number
        jne     .ret
        xchg    esi, ecx
        call    is_number
        xchg    esi, ecx
        jne     .ret
        call    number_pair
        jne     .compare
        cmp     rdx, r8
        ret
.floats:
        call    number_pair
.compare:
        ucomisd xmm0, xmm1
.ret:
        ret
.lists:
        SAVE    rbx, r12, r13
        mov     r13d, [rdx+LS.n]
        cmp     r13d, [r8+LS.n]
        jne     .list_ret
        mov     rbx, [rdx+LS.at]
        mov     r12, [r8+LS.at]
.item:
        dec     r13d
        js      .same
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        mov     rcx, [r12]
        mov     r8, [r12+8]
        call    same_value
        jne     .list_ret
        add     rbx, 16
        add     r12, 16
        jmp     .item
.same:
        cmp     eax, eax
.list_ret:
        RESTORE rbx, r12, r13
        ret
.dicts:
        SAVE    rbx, r12, r13
        mov     r13d, [rdx+LS.n]
        cmp     r13d, [r8+LS.n]
        jne     .list_ret
        mov     rbx, [rdx+LS.at]
        mov     r12, r8
.pair:
        dec     r13d
        js      .same
        mov     rdi, r12
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    dict_find
        test    rax, rax
        jz      .differ
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        mov     rcx, [rax+16]
        mov     r8, [rax+24]
        call    same_value
        jne     .list_ret
        add     rbx, 32
        jmp     .pair
.differ:
        or      eax, 1
        jmp     .list_ret

ev_in:
        call    ev_both
        call    is_in
        setz    dl
        jmp     ret_bool
ev_notin:
        call    ev_both
        call    is_in
        setnz   dl
        jmp     ret_bool

is_in:                                  ; rsi, rdx in rcx, r8 -> ZF set when it is there
        cmp     ecx, V_STR
        je      .text
        cmp     ecx, V_LIST
        je      .list
        cmp     ecx, V_DICT
        jne     .no
        mov     rdi, r8
        call    dict_find
        test    rax, rax
        jz      .no
.yes:
        cmp     eax, eax
        ret
.no:
        or      eax, 1
        ret
.text:
        cmp     esi, V_STR
        jne     .no
        xchg    rsi, rcx
        xchg    rdx, r8
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .no
        jmp     .yes
.list:
        SAVE    rbx, r12, r13, r14
        mov     rbx, rsi
        mov     r12, rdx
        mov     r13, [r8+LS.at]
        mov     r14d, [r8+LS.n]
.item:
        dec     r14d
        js      .not_there
        mov     rsi, rbx
        mov     rdx, r12
        mov     rcx, [r13]
        mov     r8, [r13+8]
        call    same_value
        je      .list_ret
        add     r13, 16
        jmp     .item
.not_there:
        or      eax, 1
.list_ret:
        RESTORE rbx, r12, r13, r14
        ret

find_text:                              ; rsi, rdx = text, rcx, r8 = part of it, rdi = first byte to look at
        mov     r9, rsi                 ; -> rax = where, -1 = nowhere; the arguments are kept
        shr     r9, 32
        mov     r10, rcx
        shr     r10, 32
        mov     rax, rdi
.place:
        lea     r11, [rax+r10]
        cmp     r11, r9
        ja      .none
        push    rbx
        lea     rbx, [rdx+rax]
        xor     r11d, r11d
.byte:
        cmp     r11, r10
        jae     .found
        push    rcx
        mov     cl, [rbx+r11]
        cmp     cl, [r8+r11]
        pop     rcx
        jne     .next
        inc     r11
        jmp     .byte
.found:
        pop     rbx
        ret
.next:
        pop     rbx
        inc     rax
        jmp     .place
.none:
        mov     rax, -1
        ret

ev_neg:
        mov     rdi, [rdi+ND.a]
        call    ev
        cmp     eax, V_FLOAT
        je      .float
        neg     rdx
        cmp     eax, V_BOOL
        je      .int
        cmp     eax, V_INT
        jne     no_math
.int:
        mov     eax, V_INT
        ret
.float:
        btc     rdx, 63
        ret
ev_plus:
        mov     rdi, [rdi+ND.a]
        jmp     ev

no_math:
        JDIE    "these values cannot be calculated with"

ev_cat:                                 ; a ~ b: always a text
        call    ev_both
cat:
        SAVE    rcx, r8, rsi, rdx
        SB_BEGIN
        mov     rsi, [rsp+32]
        mov     rdx, [rsp+24]
        call    put_str
        mov     rsi, [rsp+48]
        mov     rdx, [rsp+40]
        call    put_str
        SB_END
        add     rsp, 32
        ret

ev_add:
        call    ev_both
        cmp     esi, V_STR
        je      .text
        cmp     ecx, V_STR
        je      .right_text
        cmp     esi, V_LIST
        je      .list
        call    both_numbers
        jne     .floats
        add     rdx, r8
        mov     eax, V_INT
        ret
.floats:
        addsd   xmm0, xmm1
        jmp     ret_float
.text:                                  ; what does not exist adds nothing
        cmp     ecx, V_STR
        je      cat
        cmp     ecx, V_NONE
        ja      .no_text
        mov     rax, rsi
        ret
.right_text:
        cmp     esi, V_NONE
        ja      .no_text
        mov     rax, rcx
        mov     rdx, r8
        ret
.no_text:
        JDIE    "only a text can be added to a text"
.list:
        cmp     ecx, V_LIST
        jne     no_math
        SAVE    rbx, r12
        mov     rbx, r8
        push    rdx
        call    list_new
        mov     r12, rdx
        pop     rsi
        mov     rdi, r12
        call    list_extend
        mov     rdi, r12
        mov     rsi, rbx
        call    list_extend
        mov     eax, V_LIST
        mov     rdx, r12
        RESTORE rbx, r12
        ret

list_extend:                            ; rdi = LS that gets the items of the LS rsi
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, [rsi+LS.at]
        mov     r13d, [rsi+LS.n]
.next:
        dec     r13d
        js      .done
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        mov     rdi, rbx
        call    list_add
        add     r12, 16
        jmp     .next
.done:
        RESTORE rbx, r12, r13
        ret

both_numbers:                           ; as number_pair, anything else is an error
        call    is_number
        jne     no_math
        xchg    esi, ecx
        call    is_number
        xchg    esi, ecx
        jne     no_math
        jmp     number_pair

ret_float:                              ; xmm0 -> a value
        movq    rdx, xmm0
        mov     eax, V_FLOAT
        ret

ev_sub:
        call    ev_both
        call    both_numbers
        jne     .floats
        sub     rdx, r8
        mov     eax, V_INT
        ret
.floats:
        subsd   xmm0, xmm1
        jmp     ret_float

ev_mul:
        call    ev_both
        cmp     esi, V_STR
        je      .text
        cmp     ecx, V_STR
        je      .turned
        call    both_numbers
        jne     .floats
        imul    rdx, r8
        mov     eax, V_INT
        ret
.floats:
        mulsd   xmm0, xmm1
        jmp     ret_float
.turned:
        xchg    rsi, rcx
        xchg    rdx, r8
.text:                                  ; 'ab' * 3
        cmp     ecx, V_INT
        jne     no_math
        SAVE    rbx, r12, r13
        mov     rbx, rsi
        mov     r12, rdx
        mov     r13, r8
        SB_BEGIN
.again:
        dec     r13
        js      .done
        mov     rsi, rbx
        mov     rdx, r12
        call    put_val
        jmp     .again
.done:
        SB_END
        RESTORE rbx, r12, r13
        ret

div_zero:
        JDIE    "a number is divided by 0"

ev_div:                                 ; always a float
        call    ev_both
        call    both_numbers
        jne     .floats
        cvtsi2sd xmm0, rdx
        cvtsi2sd xmm1, r8
.floats:
        xorps   xmm2, xmm2
        ucomisd xmm1, xmm2
        je      div_zero
        divsd   xmm0, xmm1
        jmp     ret_float

ev_fdiv:                                ; rounded down
        call    ev_both
        call    both_numbers
        jne     .floats
        call    floor_div
        mov     rdx, rax
        mov     eax, V_INT
        ret
.floats:
        xorps   xmm2, xmm2
        ucomisd xmm1, xmm2
        je      div_zero
        divsd   xmm0, xmm1
        call    floor_d
        jmp     ret_float

floor_div:                              ; rdx / r8 -> rax rounded down, rdx = what is left, with the sign of r8
        test    r8, r8
        jz      div_zero
        mov     rax, rdx
        cqo
        idiv    r8
        test    rdx, rdx
        jz      .ret
        mov     rcx, rdx
        xor     rcx, r8
        jns     .ret
        dec     rax
        add     rdx, r8
.ret:
        ret

ev_mod:
        call    ev_both
        cmp     esi, V_STR
        je      percent_format          ; '%d' % 5
        call    both_numbers
        jne     .floats
        call    floor_div
        mov     eax, V_INT
        ret
.floats:
        xorps   xmm2, xmm2
        ucomisd xmm1, xmm2
        je      div_zero
        SAVE    rbx, r12
        movq    rbx, xmm0
        movq    r12, xmm1
        divsd   xmm0, xmm1
        call    floor_d
        movq    xmm1, r12
        mulsd   xmm1, xmm0
        movq    xmm0, rbx
        subsd   xmm0, xmm1
        RESTORE rbx, r12
        jmp     ret_float

ev_pow:
        call    ev_both
        call    both_numbers
        jne     .floats
        test    r8, r8
        js      .negative
        mov     rax, 1
.next:
        dec     r8
        js      .int
        imul    rax, rdx
        jmp     .next
.int:
        mov     rdx, rax
        mov     eax, V_INT
        ret
.negative:
        cvtsi2sd xmm0, rdx
        cvtsi2sd xmm1, r8
.floats:
        call    pow_d
        jmp     ret_float

; ---- statements ------------------------------------------------------

st_text:
        mov     rsi, [rdi+ND.b]
        mov     rdi, [rdi+ND.a]
        call    put
        xor     eax, eax
        ret

st_out:
        mov     rdi, [rdi+ND.a]
        call    ev
        mov     rsi, rax
        call    put_str
        xor     eax, eax
        ret

st_do:
        mov     rdi, [rdi+ND.a]
        call    ev
        xor     eax, eax
        ret

st_if:
        push    rdi
        mov     rdi, [rdi+ND.a]
        call    ev_true
        pop     rdi
        mov     rcx, [rdi+ND.b]
        jnz     .take
        mov     rcx, [rdi+ND.c]
.take:
        mov     rdi, rcx
        jmp     run

st_set:
        push    rdi
        mov     rdi, [rdi+ND.b]
        call    ev
        pop     rdi
        mov     rdi, [rdi+ND.a]
        mov     rsi, rax
        call    assign
        xor     eax, eax
        ret

block_text:                             ; rdi = body, rsi = filters -> what comes out
        SAVE    rbx
        mov     rbx, rsi
        SB_BEGIN
        call    run
        SB_END
        push    qword [jx_hole]
        push    qword [jx_hole+8]
        mov     [jx_hole], rax
        mov     [jx_hole+8], rdx
        mov     rdi, rbx
        call    ev
        pop     qword [jx_hole+8]
        pop     qword [jx_hole]
        RESTORE rbx
        ret

st_setblock:
        push    rdi
        mov     rsi, [rdi+ND.c]
        mov     rdi, [rdi+ND.b]
        call    block_text
        pop     rdi
        mov     rdi, [rdi+ND.a]
        mov     rsi, rax
        call    assign
        xor     eax, eax
        ret

st_filter:
        mov     rsi, [rdi+ND.a]
        mov     rdi, [rdi+ND.b]
        call    block_text
        mov     rsi, rax
        call    put_str
        xor     eax, eax
        ret

macro_new:                              ; rdi = parameters, rsi = body -> a macro
        SAVE    rdi, rsi
        mov     edi, MC_size
        call    ar_alloc
        pop     rcx
        mov     [rax+MC.body], rcx
        pop     rcx
        mov     [rax+MC.params], rcx
        mov     rcx, [jx_frame]
        mov     [rax+MC.frame], rcx
        mov     rdx, rax
        mov     eax, V_FN               ; length FN_MACRO
        ret

st_macro:
        push    rdi
        mov     rsi, [rdi+ND.c]
        mov     rdi, [rdi+ND.b]
        call    macro_new
        pop     rdi
        mov     rdi, [rdi+ND.a]
        mov     rsi, rax
        call    set_var
        xor     eax, eax
        ret

st_callblock:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, [rbx+ND.a]         ; the call
        mov     rdi, [r12+ND.a]
        call    ev
        cmp     eax, V_FN
        jne     .no_macro
        shr     rax, 32
        jnz     .no_macro
        mov     r13, rdx
        mov     rdi, [r12+ND.b]
        mov     rsi, [r12+ND.c]
        xor     ecx, ecx
        call    arguments
        SAVE    rax, rdx
        test    r8, r8
        jnz     .named
        call    dict_new
        mov     r8, rdx
.named:
        push    r8
        mov     rdi, [rbx+ND.b]
        mov     rsi, [rbx+ND.c]
        call    macro_new
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET [rsp], "caller"
        pop     r8
        RESTORE rdi, rsi
        mov     rdx, r13
        call    macro_call
        mov     rsi, rax
        call    put_val
        xor     eax, eax
        RESTORE rbx, r12, r13
        ret
.no_macro:
        JDIE    "only macros can be used in a call block"

st_break:
        mov     eax, LOOP_BREAK
        ret
st_continue:
        mov     eax, LOOP_NEXT
        ret

items_of:                               ; rsi, rdx = value -> rax = its items, edx = how many
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_UNDEF
        je      .nothing
        cmp     esi, V_DICT
        je      .dict
        cmp     esi, V_STR
        je      .text
        JDIE    "this has no items to go through"
.nothing:
        xor     eax, eax
        ret
.list:                                  ; a copy, the list may grow in the loop
        SAVE    rbx
        mov     rbx, rdx
        mov     edi, [rbx+LS.n]
        shl     rdi, 4
        call    ar_alloc
        mov     rdi, rax
        mov     rsi, [rbx+LS.at]
        mov     ecx, [rbx+LS.n]
        mov     edx, ecx
        shl     rcx, 4
        rep     movsb
        RESTORE rbx
        ret
.dict:                                  ; its keys
        SAVE    rbx, r12
        mov     rbx, rdx
        mov     edi, [rbx+LS.n]
        shl     rdi, 4
        call    ar_alloc
        mov     rsi, [rbx+LS.at]
        xor     edx, edx
.key:
        cmp     edx, [rbx+LS.n]
        jae     .keys_done
        movups  xmm0, [rsi]
        mov     ecx, edx
        shl     rcx, 4
        movups  [rax+rcx], xmm0
        add     rsi, 32
        inc     edx
        jmp     .key
.keys_done:
        RESTORE rbx, r12
        ret
.text:                                  ; its characters
        SAVE    rbx, r12, r13, r14
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        call    utf8_count
        mov     edi, eax
        shl     rdi, 4
        call    ar_alloc
        mov     rbx, rax
        xor     r14d, r14d              ; characters
        xor     ecx, ecx                ; byte
.character:
        cmp     rcx, r13
        jae     .text_done
        mov     rdx, rcx
.more:
        inc     rcx
        cmp     rcx, r13
        jae     .character_end
        mov     al, [r12+rcx]
        and     al, 0xC0
        cmp     al, 0x80
        je      .more
.character_end:
        mov     rax, rcx
        sub     rax, rdx
        shl     rax, 32
        or      rax, V_STR
        add     rdx, r12
        mov     esi, r14d
        shl     rsi, 4
        mov     [rbx+rsi], rax
        mov     [rbx+rsi+8], rdx
        inc     r14d
        jmp     .character
.text_done:
        mov     rax, rbx
        mov     edx, r14d
        RESTORE rbx, r12, r13, r14
        ret

st_for:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     rdi, [rbx+ND.b]
        call    ev
        mov     rsi, rax
        call    items_of
        mov     r12, rax                ; items
        mov     r13d, edx               ; how many
        mov     r14, [jx_frame]
        cmp     qword [rbx+ND.e], 0
        je      .chosen
        xor     r15d, r15d              ; only those for which the condition is true
        xor     ebp, ebp
.choose:
        cmp     r15d, r13d
        jae     .chose
        mov     rdi, r14
        call    frame_new
        call    .bind
        mov     rdi, [rbx+ND.e]
        call    ev_true
        jz      .choose_next
        mov     eax, r15d
        shl     rax, 4
        movups  xmm0, [r12+rax]
        mov     eax, ebp
        shl     rax, 4
        movups  [r12+rax], xmm0
        inc     ebp
.choose_next:
        inc     r15d
        jmp     .choose
.chose:
        mov     r13d, ebp
        mov     [jx_frame], r14
.chosen:
        test    r13d, r13d
        jz      .empty
        mov     edi, LP_size
        call    ar_alloc
        mov     rbp, rax
        mov     [rbp+LP.n], r13
        mov     [rbp+LP.items], r12
        VTEXT   "loop"                  ; does the body know this name at all?
        mov     rsi, rax
        call    symbol_known
        push    rax
        xor     r15d, r15d
.next:
        mov     rdi, r14                ; variables live only until the next turn
        call    frame_new
        mov     [rbp+LP.index], r15
        mov     rdi, [rsp]
        test    rdi, rdi
        jz      .no_loop
        mov     esi, V_LOOP
        mov     rdx, rbp
        call    set_var
.no_loop:
        call    .bind
        mov     rdi, [rbx+ND.c]
        call    run
        cmp     eax, LOOP_BREAK
        je      .broken
        inc     r15d
        cmp     r15d, r13d
        jb      .next
.broken:
        pop     rax
        mov     [jx_frame], r14
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.empty:
        mov     rdi, [rbx+ND.d]
        call    run
        jmp     .ret
.bind:                                  ; item r15 to the names of the loop
        mov     eax, r15d
        shl     rax, 4
        mov     rsi, [r12+rax]
        mov     rdx, [r12+rax+8]
        mov     rdi, [rbx+ND.a]
        jmp     assign
