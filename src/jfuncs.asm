; ======================================================================
; jfuncs.asm - what chat templates can call: filters, tests, methods, functions
; ======================================================================
;
; A function finds its arguments in the array r12 (r13d = how many).  The first one is the
; value in front of the filter, the test or the point; it is in rsi and rdx, too.
; r14 = LS of the arguments that have a name, or 0.  The result goes into rax and rdx.
; It may change every register.

section .rdata
filters:        FN "abs", f_abs
                FN "attr", f_attr
                FN "capitalize", f_capitalize
                FN "count", f_length
                FN "d", f_default
                FN "default", f_default
                FN "dictsort", f_dictsort
                FN "e", f_escape
                FN "escape", f_escape
                FN "first", f_first
                FN "float", f_float
                FN "format", f_format
                FN "from_json", f_from_json
                FN "fromjson", f_from_json
                FN "indent", f_indent
                FN "int", f_int
                FN "items", f_items
                FN "join", f_join
                FN "last", f_last
                FN "length", f_length
                FN "list", f_list
                FN "lower", f_lower
                FN "map", f_map
                FN "max", f_max
                FN "min", f_min
                FN "reject", f_reject
                FN "rejectattr", f_rejectattr
                FN "replace", f_replace
                FN "reverse", f_reverse
                FN "round", f_round
                FN "safe", f_safe
                FN "select", f_select
                FN "selectattr", f_selectattr
                FN "sort", f_sort
                FN "string", f_string
                FN "sum", f_sum
                FN "title", f_title
                FN "tojson", f_tojson
                FN "trim", f_trim
                FN "unique", f_unique
                FN "upper", f_upper
                db 0

tests:          FN "boolean", t_boolean
                FN "callable", t_callable
                FN "defined", t_defined
                FN "divisibleby", t_divisibleby
                FN "eq", t_eq
                FN "equalto", t_eq
                FN "even", t_even
                FN "false", t_false
                FN "float", t_float
                FN "ge", t_ge
                FN "greaterthan", t_gt
                FN "gt", t_gt
                FN "in", t_in
                FN "integer", t_integer
                FN "iterable", t_iterable
                FN "le", t_le
                FN "lessthan", t_lt
                FN "lower", t_lower
                FN "lt", t_lt
                FN "mapping", t_mapping
                FN "ne", t_ne
                FN "none", t_none
                FN "number", t_number
                FN "odd", t_odd
                FN "sameas", t_sameas
                FN "sequence", t_iterable
                FN "string", t_string
                FN "true", t_true
                FN "undefined", t_undefined
                FN "upper", t_upper
                db 0

str_methods:    FN "capitalize", f_capitalize
                FN "count", m_count
                FN "endswith", m_endswith
                FN "find", m_find
                FN "format", m_format
                FN "index", m_index
                FN "isalnum", m_isalnum
                FN "isalpha", m_isalpha
                FN "isdecimal", m_isdigit
                FN "isdigit", m_isdigit
                FN "islower", t_lower
                FN "isnumeric", m_isdigit
                FN "isspace", m_isspace
                FN "isupper", t_upper
                FN "join", m_join
                FN "lower", f_lower
                FN "lstrip", m_lstrip
                FN "partition", m_partition
                FN "removeprefix", m_removeprefix
                FN "removesuffix", m_removesuffix
                FN "replace", f_replace
                FN "rfind", m_rfind
                FN "rpartition", m_rpartition
                FN "rsplit", m_rsplit
                FN "rstrip", m_rstrip
                FN "split", m_split
                FN "splitlines", m_splitlines
                FN "startswith", m_startswith
                FN "strip", f_trim
                FN "title", m_title
                FN "upper", f_upper
                db 0

list_methods:   FN "append", m_append
                FN "clear", m_clear
                FN "copy", m_copy
                FN "count", m_list_count
                FN "extend", m_extend
                FN "index", m_list_index
                FN "insert", m_insert
                FN "pop", m_list_pop
                FN "remove", m_remove
                FN "reverse", m_list_reverse
                db 0

dict_methods:   FN "clear", m_clear
                FN "copy", m_copy
                FN "get", m_get
                FN "items", f_items
                FN "keys", f_list
                FN "pop", m_pop
                FN "setdefault", m_setdefault
                FN "update", m_update
                FN "values", m_values
                db 0

loop_methods:   FN "changed", m_changed
                FN "cycle", m_cycle
                db 0

functions:      FN "dict", g_dict
                FN "namespace", g_namespace
                FN "raise_exception", g_raise
                FN "range", g_range
                FN "strftime_now", g_strftime_now
                db 0

section .bss
        alignb  8
key_path        resb VAL_size           ; what items are compared by; V_UNDEF: themselves
key_exact       resd 1                  ; 1 = capitals matter
fm_width        resd 1                  ; how a value is written: format_value
fm_digits       resd 1                  ; after the point, or characters of a text; -1 = all
fm_align        resd 1                  ; < > ^ or = (zeros between sign and number), 0 = as usual
fm_fill         resd 1
fm_sign         resd 1                  ; + or blank for positive numbers, 0 = nothing
fm_type         resd 1

section CODE

method_find:                            ; rsi, rdx = object, rdi, r8 = name -> eax = the function, 0 = there is none
        mov     eax, esi
        mov     rsi, rdi
        mov     rdx, r8
        lea     rdi, [str_methods]
        cmp     eax, V_STR
        je      fn_find
        lea     rdi, [list_methods]
        cmp     eax, V_LIST
        je      fn_find
        lea     rdi, [dict_methods]
        cmp     eax, V_DICT
        je      fn_find
        lea     rdi, [loop_methods]
        cmp     eax, V_LOOP
        je      fn_find
        xor     eax, eax
        ret

; ---- arguments -------------------------------------------------------

; ARG n, "name"        argument number n, or the one with this name -> rax, rdx; V_UNDEF = not given
%macro ARG 2
        LSTR    rdi, ecx, %2
        mov     esi, %1
        call    arg_get
%endmacro
; ARG_IS n, "name"     ... -> ZF clear when it is true
%macro ARG_IS 2
        ARG     %1, %2
        call    truth
%endmacro
; ARG_INT n, "name", d ... -> rdx = it, or d when it is no whole number
%macro ARG_INT 3
        ARG     %1, %2
        cmp     eax, V_INT
        je      %%given
        mov     rdx, %3
  %%given:
%endmacro
; ARG_TEXT n, "name"   ... -> rax, rdx; anything but a text is an error
%macro ARG_TEXT 2
        ARG     %1, %2
        cmp     eax, V_STR
        jne     no_text
%endmacro

arg_get:                                ; esi = number, rdi, ecx = name
        cmp     esi, r13d
        jae     .named
        shl     rsi, 4
        mov     rax, [r12+rsi]
        mov     rdx, [r12+rsi+8]
        ret
.named:
        test    r14, r14
        jz      .none
        mov     rdx, rdi
        mov     esi, ecx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, r14
        jmp     dict_get
.none:
        xor     eax, eax
        xor     edx, edx
        ret

no_text:
        JDIE    "a text is needed here"
no_list:
        JDIE    "a list is needed here"

path_get:                               ; rsi, rdx = value, rcx, r8 = a path like "function.name", or an index
        cmp     ecx, V_STR              ; -> what is there
        jne     item_of
        SAVE    rbx, r12
        mov     rbx, r8
        shr     rcx, 32
        lea     r12, [r8+rcx]
.part:
        mov     r8, rbx
.look:
        cmp     rbx, r12
        jae     .cut
        cmp     byte [rbx], '.'
        je      .cut
        inc     rbx
        jmp     .look
.cut:
        SAVE    rsi, rdx, r8
        mov     rdi, r8
        mov     rsi, rbx
        call    read_number             ; "0" stands for the first item
        mov     rcx, rax
        mov     r9, rdx
        RESTORE rsi, rdx, r8
        cmp     ecx, V_INT
        jne     .name
        mov     r8, r9
        jmp     .get
.name:
        mov     rcx, rbx
        sub     rcx, r8
        shl     rcx, 32
        or      rcx, V_STR
.get:
        call    item_of
        mov     rsi, rax
        cmp     rbx, r12
        jae     .ret
        inc     rbx
        jmp     .part
.ret:
        RESTORE rbx, r12
        ret

; ---- values as text --------------------------------------------------

to_text:                                ; rsi, rdx = value -> rax, rdx = it as a text
        mov     rax, rsi
        cmp     esi, V_STR
        je      .ret
        SB_BEGIN
        call    put_str
        SB_END
.ret:
        ret

put_str:                                ; rsi, rdx = value: a text as it is, others as Python shows them
        cmp     esi, V_STR
        je      put_val
        cmp     esi, V_UNDEF
        jne     put_repr
        ret
put_repr:                               ; texts get quotes
        cmp     esi, V_STR
        je      .text
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_DICT
        je      .dict
        cmp     esi, V_BOOL
        je      .bool
        cmp     esi, V_INT
        je      json_put
        cmp     esi, V_FLOAT
        je      json_put
        cmp     esi, V_NONE
        je      .none
        PUT     "Undefined"
        ret
.none:
        PUT     "None"
        ret
.bool:
        test    edx, edx
        jz      .false
        PUT     "True"
        ret
.false:
        PUT     "False"
        ret
.list:
        SAVE    rbx, r12, r13, r14
        mov     r14, rsi
        shr     r14, 32                 ; 1 = a tuple
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        mov     dil, '['
        test    r14d, r14d
        jz      .open
        mov     dil, '('
.open:
        call    put_char
        xor     r13d, r13d
.item:
        cmp     r13d, r12d
        jae     .items_done
        test    r13d, r13d
        jz      .first
        PUT     ", "
.first:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    put_repr
        add     rbx, 16
        inc     r13d
        jmp     .item
.items_done:
        mov     dil, ']'
        test    r14d, r14d
        jz      .close
        cmp     r12d, 1
        jne     .tuple
        mov     dil, ','
        call    put_char
.tuple:
        mov     dil, ')'
.close:
        call    put_char
        RESTORE rbx, r12, r13, r14
        ret
.dict:
        SAVE    rbx, r12, r13
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        mov     dil, '{'
        call    put_char
        xor     r13d, r13d
.pair:
        cmp     r13d, r12d
        jae     .pairs_done
        test    r13d, r13d
        jz      .first_pair
        PUT     ", "
.first_pair:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    put_repr
        PUT     ": "
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        call    put_repr
        add     rbx, 32
        inc     r13d
        jmp     .pair
.pairs_done:
        mov     dil, '}'
        call    put_char
        RESTORE rbx, r12, r13
        ret

.text:                                  ; 'text', or "text" when there are ' but no " in it
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
        xor     r13d, r13d
        mov     rcx, rbx
.quotes:
        cmp     rcx, r12
        jae     .choose
        mov     al, [rcx]
        inc     rcx
        cmp     al, '"'
        je      .double
        cmp     al, "'"
        jne     .quotes
        or      r13d, 1
        jmp     .quotes
.double:
        or      r13d, 2
        jmp     .quotes
.choose:
        cmp     r13d, 1
        mov     r13d, "'"
        jne     .quoted
        mov     r13d, '"'
.quoted:
        mov     dil, r13b
        call    put_char
.char:
        cmp     rbx, r12
        jae     .text_done
        mov     r14, rbx
        mov     rsi, rbx
        mov     rdx, r12
        call    utf8_next
        mov     rbx, rsi
        mov     cl, 'n'
        cmp     eax, 10
        je      .short
        mov     cl, 'r'
        cmp     eax, 13
        je      .short
        mov     cl, 't'
        cmp     eax, 9
        je      .short
        mov     cl, al
        cmp     eax, '\'
        je      .short
        cmp     eax, r13d
        je      .short
        cmp     eax, ' '
        jb      .hidden
        cmp     eax, 0x7F
        jb      .plain
        push    rax
        mov     edi, eax
        call    char_class
        shr     eax, 24
        mov     ecx, eax
        pop     rax
        test    ecx, UC_N | UC_L | UC_P | UC_M | UC_S
        jz      .hidden
.plain:
        mov     rdi, r14
        mov     rsi, rbx
        sub     rsi, r14
        call    put
        jmp     .char
.short:
        push    rcx
        mov     dil, '\'
        call    put_char
        pop     rdi
        call    put_char
        jmp     .char
.hidden:                                ; \x07, \u200b, \U000e0001
        mov     r14d, eax
        PUT     "\"
        mov     dil, 'x'
        mov     esi, 2
        cmp     r14d, 0x100
        jb      .hex
        mov     dil, 'u'
        mov     esi, 4
        cmp     r14d, 0x10000
        jb      .hex
        mov     dil, 'U'
        mov     esi, 8
.hex:
        push    rsi
        call    put_char
        pop     rsi
        mov     edi, r14d
        call    put_hex
        jmp     .char
.text_done:
        mov     dil, r13b
        call    put_char
        RESTORE rbx, r12, r13, r14
        ret

put_hex:                                ; edi = number, esi = digits
        SAVE    rbx, r12
        mov     ebx, edi
        mov     r12d, esi
.next:
        dec     r12d
        js      .done
        mov     eax, ebx
        lea     ecx, [r12*4]
        shr     eax, cl
        and     eax, 15
        lea     edi, [rax+'0']
        cmp     eax, 10
        jb      .digit
        lea     edi, [rax+'a'-10]
.digit:
        call    put_char
        jmp     .next
.done:
        RESTORE rbx, r12
        ret

; ---- texts -----------------------------------------------------------

f_string:
        jmp     to_text
f_safe:
        mov     rax, rsi
        ret

text_copy:                              ; rsi, rdx = value -> rax, rdx = a text that may be changed, ecx = its bytes
        call    to_text
        push    rax
        mov     rsi, rdx
        shr     rax, 32
        push    rax
        mov     rdi, rax
        call    ar_alloc
        mov     rdx, rax
        mov     rdi, rax
        pop     rcx
        push    rcx
        rep     movsb
        pop     rcx
        pop     rax
        ret

f_lower:
        call    text_copy
.next:
        dec     ecx
        js      .ret
        mov     r8b, [rdx+rcx]
        sub     r8b, 'A'
        cmp     r8b, 25
        ja      .next
        add     byte [rdx+rcx], 32
        jmp     .next
.ret:
        ret

f_upper:
        call    text_copy
.next:
        dec     ecx
        js      f_lower.ret
        lea     rdi, [rdx+rcx]
        call    big_letter
        jmp     .next

big_letter:                             ; rdi = address of a character
        mov     r8b, [rdi]
        sub     r8b, 'a'
        cmp     r8b, 25
        ja      .ret
        sub     byte [rdi], 32
.ret:
        ret

f_capitalize:
        call    f_lower
        mov     rcx, rax
        shr     rcx, 32
        jz      f_lower.ret
        mov     rdi, rdx
        jmp     big_letter

f_title:                                ; words begin after blanks, - ( { [ and <
        xor     ebx, ebx
        jmp     title
m_title:                                ; ... or after anything that is no letter
        mov     ebx, 1
title:
        call    f_lower
        mov     r9, rax
        shr     r9, 32
        xor     r10d, r10d
        mov     r11d, 1                 ; 1 = a word begins here
.next:
        cmp     r10, r9
        jae     .ret
        lea     rdi, [rdx+r10]
        test    r11d, r11d
        jz      .small
        call    big_letter
.small:
        mov     cl, [rdi]
        inc     r10
        xor     r11d, r11d
        cmp     cl, 0x80
        jae     .next
        test    ebx, ebx
        jz      .marks
        mov     ch, cl
        or      ch, 0x20
        sub     ch, 'a'
        cmp     ch, 25
        seta    r11b
        jmp     .next
.marks:
        cmp     cl, ' '
        je      .begins
        sub     cl, 9
        cmp     cl, 4
        jbe     .begins
        add     cl, 9
        cmp     cl, '-'
        je      .begins
        cmp     cl, '('
        je      .begins
        cmp     cl, '{'
        je      .begins
        cmp     cl, '['
        je      .begins
        cmp     cl, '<'
        jne     .next
.begins:
        inc     r11d
        jmp     .next
.ret:
        ret

is_space:                               ; eax = character -> ZF set for white space; changes ecx
        cmp     eax, ' '
        je      .ret
        cmp     eax, 0x3000
        ja      .ret
        je      .ret
        lea     ecx, [rax-9]
        cmp     ecx, 4
        jbe     .yes
        lea     ecx, [rax-28]
        cmp     ecx, 3
        jbe     .yes
        lea     ecx, [rax-0x2000]
        cmp     ecx, 10
        jbe     .yes
        cmp     eax, 0x85
        je      .ret
        cmp     eax, 0xA0
        je      .ret
        cmp     eax, 0x1680
        je      .ret
        cmp     eax, 0x2028
        je      .ret
        cmp     eax, 0x2029
        je      .ret
        cmp     eax, 0x202F
        je      .ret
        cmp     eax, 0x205F
.ret:
        ret
.yes:
        cmp     eax, eax
        ret

; Characters at the ends of a text.  rsi, rdx = text, edi = 1: at the beginning, 2: at the end,
; 3: both, rcx, r8 = which ones, white space when this is no text -> rax, rdx = what is left
strip:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
        mov     ebp, edi
        mov     r13, rcx
        mov     r14, r8
        test    ebp, 1
        jz      .end
.begin:
        cmp     rbx, r12
        jae     .done
        mov     r15, rbx
.begin_char:
        inc     r15
        cmp     r15, r12
        jae     .begin_known
        mov     al, [r15]
        and     al, 0xC0
        cmp     al, 0x80
        je      .begin_char
.begin_known:
        mov     rsi, rbx
        mov     rdx, r15
        call    .belongs
        jne     .end
        mov     rbx, r15
        jmp     .begin
.end:
        test    ebp, 2
        jz      .done
.end_next:
        cmp     r12, rbx
        jbe     .done
        mov     r15, r12
.end_char:
        dec     r15
        cmp     r15, rbx
        je      .end_known
        mov     al, [r15]
        and     al, 0xC0
        cmp     al, 0x80
        je      .end_char
.end_known:
        mov     rsi, r15
        mov     rdx, r12
        call    .belongs
        jne     .done
        mov     r12, r15
        jmp     .end_next
.done:
        mov     rdx, rbx
        mov     rax, r12
        sub     rax, rbx
        shl     rax, 32
        or      rax, V_STR
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.belongs:                               ; rsi .. rdx = a character -> ZF set when it is one of them
        cmp     r13d, V_STR
        je      .given
        call    utf8_next
        jmp     is_space
.given:
        mov     rcx, rdx
        sub     rcx, rsi
        shl     rcx, 32
        or      rcx, V_STR
        mov     r8, rsi
        mov     rsi, r13
        mov     rdx, r14
        xor     edi, edi
        call    find_text
        shr     rax, 63                 ; 1 = not found
        ret

f_trim:
        mov     ebx, 3
        jmp     trim
m_lstrip:
        mov     ebx, 1
        jmp     trim
m_rstrip:
        mov     ebx, 2
trim:
        ARG     1, "chars"
        mov     rbp, rax
        mov     r15, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    to_text
        mov     rsi, rax
        mov     edi, ebx
        mov     rcx, rbp
        mov     r8, r15
        jmp     strip

f_replace:                              ; old, new, how often
        call    to_text
        mov     rbx, rax
        mov     rbp, rdx
        ARG     1, "old"
        mov     rsi, rax
        call    to_text
        mov     r15, rdx
        push    rax                     ; [rsp+8+24] later: what goes
        ARG_INT 3, "count", -1
        push    rdx                     ; [rsp+24]: how often
        ARG     2, "new"
        mov     rsi, rax
        call    to_text
        mov     r12, rax
        mov     r13, rdx
        mov     rax, [rsp+8]
        shr     rax, 32
        jz      .nothing                ; "" is everywhere: leave the text as it is
        SB_BEGIN
        xor     r14d, r14d              ; bytes that are done
.next:
        cmp     qword [rsp+24], 0
        je      .rest
        dec     qword [rsp+24]
        mov     rsi, rbx
        mov     rdx, rbp
        mov     rcx, [rsp+32]
        mov     r8, r15
        mov     rdi, r14
        call    find_text
        test    rax, rax
        js      .rest
        push    rax
        lea     rdi, [rbp+r14]
        mov     rsi, rax
        sub     rsi, r14
        call    put
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        pop     r14
        mov     eax, [rsp+36]
        add     r14, rax
        jmp     .next
.rest:
        lea     rdi, [rbp+r14]
        mov     rsi, rbx
        shr     rsi, 32
        sub     rsi, r14
        call    put
        SB_END
        add     rsp, 16
        ret
.nothing:
        add     rsp, 16
        mov     rax, rbx
        mov     rdx, rbp
        ret

; ---- find, count, split ----------------------------------------------

chars_int:                              ; rdx = text, rax = bytes of it -> their number of characters as a value
        mov     rsi, rax
        shl     rsi, 32
        call    utf8_count
        mov     rdx, rax
        mov     eax, V_INT
        ret

find_part:                              ; argument 1 in the text, from argument 2 on -> rax = byte, -1 = not there
        ARG_INT 2, "start", 0
        xor     ebx, ebx
        test    rdx, rdx
        jz      .from
        mov     rdi, rdx
        jns     .front
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        push    rdi
        call    utf8_count
        pop     rdi
        add     rdi, rax
        jns     .front
        xor     edi, edi
.front:
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    utf8_at
        mov     rbx, rax
.from:
        ARG_TEXT 1, "sub"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        mov     rdi, rbx
        jmp     find_text

m_find:
        call    find_part
        test    rax, rax
        jns     chars_int
        mov     rdx, rax
        mov     eax, V_INT
        ret
m_index:
        call    find_part
        test    rax, rax
        jns     chars_int
        JDIE    "index: the text is not there"

m_rfind:
        call    find_last
        test    rax, rax
        jns     chars_int
        mov     rdx, rax
        mov     eax, V_INT
        ret
find_last:                              ; the last place of argument 1 -> rax = byte, -1 = none; rsi, rdx, rcx, r8 set
        ARG_TEXT 1, "sub"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        xor     edi, edi
        mov     rbx, -1
.next:
        call    find_text
        test    rax, rax
        js      .ret
        mov     rbx, rax
        lea     rdi, [rax+1]
        jmp     .next
.ret:
        mov     rax, rbx
        ret

m_count:
        ARG_TEXT 1, "sub"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        xor     edi, edi
        xor     ebx, ebx
        mov     rbp, rcx
        shr     rbp, 32
        jz      .ret
.next:
        call    find_text
        test    rax, rax
        js      .ret
        inc     ebx
        lea     rdi, [rax+rbp]
        jmp     .next
.ret:
        mov     edx, ebx
        mov     eax, V_INT
        ret

same_bytes:                             ; rsi, rdx = text, rdi = from there, r8 = other one, r10 = its bytes -> ZF set when the same
        mov     r9, rsi
        shr     r9, 32
        test    rdi, rdi
        js      .no
        lea     rax, [rdi+r10]
        cmp     rax, r9
        ja      .no
        add     rdi, rdx
        mov     r11, r10
.next:
        dec     r11
        js      .yes
        mov     al, [rdi+r11]
        cmp     al, [r8+r11]
        je      .next
        ret
.yes:
        cmp     eax, eax
        ret
.no:
        or      eax, 1
        ret

at_end:                                 ; ebx = 0: rsi, rdx begins with rcx, r8?  1: ends with it?  -> ZF
        mov     r10, rcx
        shr     r10, 32
        xor     edi, edi
        test    ebx, ebx
        jz      same_bytes
        mov     rdi, rsi
        shr     rdi, 32
        sub     rdi, r10
        jmp     same_bytes

m_startswith:
        xor     ebx, ebx
        jmp     with
m_endswith:
        mov     ebx, 1
with:                                   ; a text, or one of several
        ARG     1, "prefix"
        mov     r8, rdx
        mov     rcx, rax
        cmp     eax, V_STR
        je      .one
        cmp     eax, V_LIST
        jne     no_text
        mov     rbp, [rdx+LS.at]
        mov     r15d, [rdx+LS.n]
.next:
        dec     r15d
        js      .no
        mov     rcx, [rbp]
        mov     r8, [rbp+8]
        add     rbp, 16
        cmp     ecx, V_STR
        jne     no_text
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    at_end
        jne     .next
        jmp     .yes
.one:
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    at_end
        jne     .no
.yes:
        mov     dl, 1
        jmp     ret_bool
.no:
        xor     edx, edx
        jmp     ret_bool

m_removeprefix:
        xor     ebx, ebx
        jmp     remove_end
m_removesuffix:
        mov     ebx, 1
remove_end:
        ARG_TEXT 1, "prefix"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        push    rcx
        call    at_end
        pop     rcx
        mov     rax, [r12]
        mov     rdx, [r12+8]
        jne     .ret
        shr     rcx, 32
        test    ebx, ebx
        jnz     .shorter
        add     rdx, rcx
.shorter:
        shl     rcx, 32
        sub     rax, rcx
.ret:
        ret

m_split:
        xor     ebp, ebp
        jmp     split
m_rsplit:
        mov     ebp, 1
split:                                  ; separator (none: white space), how often; ebp = 1: counted from the end
        push    rbp
        ARG     1, "sep"
        mov     rbx, rax
        mov     r15, rdx
        ARG_INT 2, "maxsplit", -1
        push    rdx
        call    list_new
        mov     rbp, rdx                ; the parts
        mov     r13, [r12+8]            ; the text
        mov     r14d, [r12+4]           ; its bytes
        cmp     ebx, V_STR
        jne     .blanks
        mov     rcx, rbx
        shr     rcx, 32
        jz      .empty
        xor     edi, edi
.next:
        push    rdi
        mov     rsi, [r12]
        mov     rdx, r13
        mov     rcx, rbx
        mov     r8, r15
        call    find_text
        pop     rdi
        test    rax, rax
        js      .last
        push    rax
        lea     rdx, [r13+rdi]
        sub     rax, rdi
        call    .add
        pop     rdi
        mov     rcx, rbx
        shr     rcx, 32
        add     rdi, rcx
        jmp     .next
.last:
        lea     rdx, [r13+rdi]
        mov     rax, r14
        sub     rax, rdi
        call    .add
        jmp     .limit
.empty:
        JDIE    "split: the separator is empty"

.blanks:                                ; white space in any amount
        add     r14, r13                ; end of the text
        mov     r15, r13
.blank:
        cmp     r15, r14
        jae     .blanks_done
        mov     rsi, r15
        mov     rdx, r14
        call    utf8_next
        call    is_space
        jne     .word
        mov     r15, rsi
        jmp     .blank
.word:
        mov     rdi, r15                ; it begins here
.letter:
        mov     r15, rsi
        cmp     r15, r14
        jae     .word_end
        mov     rdx, r14
        push    rdi
        call    utf8_next
        pop     rdi
        call    is_space
        jne     .letter
.word_end:
        mov     rdx, rdi
        mov     rax, r15
        sub     rax, rdi
        call    .add
        jmp     .blank
.blanks_done:
        sub     r14, r13

.limit:                                 ; more parts than wanted are put together again
        mov     rbx, rbp
        pop     rcx                     ; how often
        pop     rbp
        test    rcx, rcx
        js      .ret
        inc     rcx                     ; parts
        mov     eax, [rbx+LS.n]
        sub     rax, rcx
        jle     .ret
        mov     [rbx+LS.n], ecx
        mov     rdx, [rbx+LS.at]
        test    ebp, ebp
        jnz     .from_end
        dec     rcx
        shl     rcx, 4
        add     rdx, rcx                ; the last part goes on to the end of the text
        mov     rax, r13
        add     rax, r14
        sub     rax, [rdx+8]
        mov     [rdx+4], eax
        jmp     .ret
.from_end:                              ; the first part begins at the beginning of the text
        shl     rax, 4
        add     rdx, rax
        mov     [rbx+LS.at], rdx
        mov     rax, [rdx+8]
        sub     rax, r13
        add     [rdx+4], eax
        mov     [rdx+8], r13
.ret:
        mov     rdx, rbx
        mov     eax, V_LIST
        ret
.add:                                   ; rdx = address, rax = bytes
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, rbp
        jmp     list_add

m_partition:
        ARG_TEXT 1, "sep"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        xor     edi, edi
        call    find_text
        xor     ebp, ebp
        jmp     partition
m_rpartition:
        call    find_last
        mov     ebp, 1
partition:                              ; rax = where argument 1 is
        mov     rbx, rax
        ARG     1, "sep"
        mov     r14, rax
        mov     r15, rdx
        call    list_new
        push    rdx
        mov     rcx, [r12+8]
        mov     r13d, [r12+4]
        test    rbx, rbx
        js      .not_there
        mov     rdx, rcx
        mov     rax, rbx
        call    .add
        mov     rsi, r14
        mov     rdx, r15
        mov     rdi, [rsp]
        call    list_add
        shr     r14, 32
        add     rbx, r14
        mov     rdx, [r12+8]
        add     rdx, rbx
        mov     rax, r13
        sub     rax, rbx
        call    .add
        jmp     .done
.not_there:                             ; (text, "", "") or ("", "", text)
        mov     r14d, 3
.part:
        dec     r14d
        js      .done
        xor     eax, eax
        mov     ecx, r14d
        test    ebp, ebp
        jnz     .from_end
        xor     ecx, 2
.from_end:
        mov     rdx, [r12+8]
        test    ecx, ecx
        jnz     .empty
        mov     rax, r13
.empty:
        call    .add
        jmp     .part
.done:
        pop     rdx
        mov     rax, 1 << 32 | V_LIST
        ret
.add:
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, [rsp+8]
        jmp     list_add

m_splitlines:
        ARG_IS  1, "keepends"
        setnz   bpl
        movzx   ebp, bpl
        call    list_new
        push    rdx
        mov     rbx, [r12+8]
        mov     r13d, [r12+4]
        add     r13, rbx
.line:
        cmp     rbx, r13
        jae     .done
        mov     rdx, rbx
.look:
        cmp     rbx, r13
        jae     .add
        mov     al, [rbx]
        cmp     al, 10
        je      .end
        cmp     al, 13
        je      .end
        inc     rbx
        jmp     .look
.end:
        lea     rcx, [rbx+1]
        cmp     al, 13
        jne     .end_known
        cmp     rcx, r13
        jae     .end_known
        cmp     byte [rcx], 10
        jne     .end_known
        inc     rcx
.end_known:
        test    ebp, ebp
        cmovnz  rbx, rcx
        push    rcx
        call    .put
        pop     rbx
        jmp     .line
.add:
        push    rbx
        call    .put
        pop     rbx
.done:
        pop     rdx
        mov     eax, V_LIST
        ret
.put:
        mov     rsi, rbx
        sub     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, [rsp+16]
        jmp     list_add

; Does a text consist of nothing else?  ebx = the classes of characters
m_isalnum:
        mov     ebx, UC_L | UC_N
        jmp     all_chars
m_isalpha:
        mov     ebx, UC_L
        jmp     all_chars
m_isdigit:
        mov     ebx, UC_N
        jmp     all_chars
m_isspace:
        xor     ebx, ebx
all_chars:
        mov     r13, rdx
        shr     rsi, 32
        jz      .no
        lea     r15, [rdx+rsi]
.next:
        cmp     r13, r15
        jae     .yes
        mov     rsi, r13
        mov     rdx, r15
        call    utf8_next
        mov     r13, rsi
        test    ebx, ebx
        jz      .space
        mov     edi, eax
        call    char_class
        shr     eax, 24
        test    eax, ebx
        jnz     .next
.no:
        xor     edx, edx
        jmp     ret_bool
.space:
        call    is_space
        je      .next
        jmp     .no
.yes:
        mov     dl, 1
        jmp     ret_bool

t_lower:                                ; at least one letter, and none of the other kind
        mov     bl, 'A'
        jmp     one_case
t_upper:
        mov     bl, 'a'
one_case:
        call    to_text
        shr     rax, 32
        xor     ecx, ecx                ; 1 = there is a letter
.next:
        dec     rax
        js      .done
        mov     r8b, [rdx+rax]
        mov     r9b, r8b
        sub     r8b, bl
        cmp     r8b, 25
        jbe     .no
        or      r9b, 0x20
        sub     r9b, 'a'
        cmp     r9b, 25
        ja      .next
        mov     ecx, 1
        jmp     .next
.no:
        xor     ecx, ecx
.done:
        mov     dl, cl
        jmp     ret_bool

f_indent:                               ; width or text, the first line too, empty lines too
        call    to_text
        mov     rbx, rdx
        shr     rax, 32
        lea     r15, [rdx+rax]
        ARG_IS  2, "first"
        setnz   bpl
        movzx   ebp, bpl
        ARG_IS  3, "blank"
        jz      .no_blank
        or      ebp, 2
.no_blank:
        ARG     1, "width"
        cmp     eax, V_STR
        je      .width_text
        cmp     eax, V_INT
        je      .blanks
        mov     edx, 4
.blanks:
        mov     r13, rdx
        SB_BEGIN
.blank:
        dec     r13
        js      .blank_done
        mov     dil, ' '
        call    put_char
        jmp     .blank
.blank_done:
        SB_END
.width_text:
        mov     r13, rax
        mov     r14, rdx
        SB_BEGIN
        test    ebp, 1
        jz      .line
        mov     rsi, r13
        mov     rdx, r14
        call    put_val
.line:
        cmp     rbx, r15
        jae     .done
        mov     dil, [rbx]
        inc     rbx
        push    rdi
        call    put_char
        pop     rdi
        cmp     dil, 10
        jne     .line
        test    ebp, 2
        jnz     .indent
        cmp     rbx, r15
        jae     .done
        cmp     byte [rbx], 10
        je      .line
.indent:
        mov     rsi, r13
        mov     rdx, r14
        call    put_val
        jmp     .line
.done:
        SB_END
        ret

f_escape:
        call    to_text
        mov     rbx, rdx
        shr     rax, 32
        lea     r15, [rdx+rax]
        SB_BEGIN
.next:
        cmp     rbx, r15
        jae     .done
        mov     dil, [rbx]
        inc     rbx
        cmp     dil, '&'
        je      .and
        cmp     dil, '<'
        je      .less
        cmp     dil, '>'
        je      .greater
        cmp     dil, '"'
        je      .double
        cmp     dil, "'"
        je      .single
        call    put_char
        jmp     .next
.and:
        PUT     "&amp;"
        jmp     .next
.less:
        PUT     "&lt;"
        jmp     .next
.greater:
        PUT     "&gt;"
        jmp     .next
.double:
        PUT     "&#34;"
        jmp     .next
.single:
        PUT     "&#39;"
        jmp     .next
.done:
        SB_END
        ret

; ---- numbers ---------------------------------------------------------

f_abs:
        cmp     esi, V_FLOAT
        je      .float
        call    is_number
        jne     no_math
        mov     rax, rdx
        neg     rax
        cmovns  rdx, rax
        mov     eax, V_INT
        ret
.float:
        btr     rdx, 63
        mov     eax, V_FLOAT
        ret

number_of:                              ; rsi, rdx = value -> eax, rdx = the number it is or that is written there, V_BAD = none
        mov     eax, V_INT
        cmp     esi, V_BOOL
        je      .ret
        mov     eax, esi
        call    is_number
        je      .ret
        cmp     esi, V_STR
        jne     .bad
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        shr     rax, 32
        mov     rdi, rdx
        lea     rsi, [rdx+rax]
        cmp     rdi, rsi
        jae     .bad
        cmp     byte [rdi], '+'
        jne     .read
        inc     rdi
.read:
        push    rsi
        call    read_number
        pop     rsi
        cmp     rdi, rsi                ; nothing may follow
        je      .ret
.bad:
        mov     eax, V_BAD
.ret:
        ret

f_int:                                  ; default, base
        ARG_INT 2, "base", 10
        cmp     dword [r12], V_STR
        jne     .plain
        cmp     rdx, 10
        jne     .digits
.plain:
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    number_of
        cmp     eax, V_INT
        je      .ret
        cmp     eax, V_FLOAT
        jne     .default
        movq    xmm0, rdx
        cvttsd2si rdx, xmm0
        mov     eax, V_INT
        jmp     .ret
.default:
        ARG     1, "default"
        cmp     eax, V_UNDEF
        jne     .ret
        mov     eax, V_INT
        xor     edx, edx
.ret:
        ret
.digits:                                ; in another base, perhaps with 0x in front
        mov     ebx, edx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        shr     rax, 32
        jz      .default
        lea     r15, [rdx+rax]
        xor     ebp, ebp
        cmp     byte [rdx], '-'
        jne     .unsigned
        inc     ebp
        inc     rdx
.unsigned:
        lea     rax, [rdx+2]
        cmp     rax, r15
        jae     .no_prefix
        cmp     byte [rdx], '0'
        jne     .no_prefix
        mov     cl, [rdx+1]
        or      cl, 0x20
        cmp     cl, 'x'
        je      .prefix
        cmp     cl, 'o'
        je      .prefix
        cmp     cl, 'b'
        jne     .no_prefix
        cmp     ebx, 2
        jne     .no_prefix
.prefix:
        mov     rdx, rax
.no_prefix:
        cmp     rdx, r15
        jae     .default
        xor     eax, eax
.digit:
        cmp     rdx, r15
        jae     .number
        movzx   ecx, byte [rdx]
        inc     rdx
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .value
        or      ecx, 0x20
        sub     ecx, 'a'-'0'-10
        cmp     ecx, 10
        jb      .default
.value:
        cmp     ecx, ebx
        jae     .default
        imul    rax, rbx
        add     rax, rcx
        jmp     .digit
.number:
        mov     rdx, rax
        test    ebp, ebp
        jz      .positive
        neg     rdx
.positive:
        mov     eax, V_INT
        ret

f_float:
        call    number_of
        cmp     eax, V_FLOAT
        je      .ret
        cmp     eax, V_INT
        jne     .default
        cvtsi2sd xmm0, rdx
        jmp     ret_float
.default:
        ARG     1, "default"
        cmp     eax, V_UNDEF
        jne     .ret
        mov     eax, V_FLOAT
        xor     edx, edx
.ret:
        ret

f_round:                                ; digits, "common", "ceil" or "floor"
        cmp     esi, V_FLOAT
        je      .float
        call    is_number
        jne     no_math
        mov     eax, V_INT
        ret
.float:
        ARG_INT 1, "precision", 0
        mov     rbx, rdx
        xor     ebp, ebp                ; to the nearest; 1 = down, -1 = up
        ARG     2, "method"
        cmp     eax, V_STR
        jne     .method_ok
        cmp     byte [rdx], 'f'
        jne     .no_floor
        inc     ebp
.no_floor:
        cmp     byte [rdx], 'c'
        jne     .method_ok
        cmp     byte [rdx+1], 'e'
        jne     .method_ok
        dec     ebp
.method_ok:
        mov     esi, ebx
        test    ebp, ebp
        jnz     .whole
        mov     rdi, [r12+8]
        call    to_decimal
        test    rax, rax
        js      .same                   ; it has no digits there
        mov     rdi, rax
        neg     ebx
        mov     esi, ebx
        mov     rdx, [r12+8]
        shr     rdx, 63
        call    from_decimal
        mov     rdx, rax
        jmp     .ret
.whole:                                 ; as in Python: multiplied with 64 bits, made a whole number, divided
        mov     edi, 1
        xor     edx, edx
        call    from_decimal
        movq    xmm1, rax
        cvtsi2sd xmm0, ebp              ; ceil is floor of the negative number
        mulsd   xmm0, [r12+8]
        mulsd   xmm0, xmm1
        cvttsd2si rax, xmm0
        neg     rax
        jo      .same                   ; so big that it is a whole number already
        call    floor_d
        cvttsd2si rdi, xmm0
        movsxd  rax, ebp
        imul    rdi, rax
        xor     edx, edx
        test    rdi, rdi
        jns     .divide
        neg     rdi
        inc     edx
.divide:
        neg     ebx
        mov     esi, ebx
        call    from_decimal
        mov     rdx, rax
        jmp     .ret
.same:
        mov     rdx, [r12+8]
.ret:
        mov     eax, V_FLOAT
        ret

; ---- lists -----------------------------------------------------------

list_of:                                ; rax = values, edx = how many -> a list of them
        SAVE    rax, rdx
        call    list_new
        RESTORE rdi, rcx
        mov     [rdx+LS.n], ecx
        mov     [rdx+LS.room], ecx
        mov     [rdx+LS.at], rdi
        ret

f_list:
        call    items_of
        jmp     list_of

f_length:
        cmp     esi, V_STR
        je      .text
        cmp     esi, V_LIST
        je      .list
        cmp     esi, V_DICT
        je      .list
        cmp     esi, V_UNDEF
        jne     .none
        xor     edx, edx
        jmp     .ret
.none:
        JDIE    "this has no length"
.text:
        call    utf8_count
        mov     rdx, rax
        jmp     .ret
.list:
        mov     edx, [rdx+LS.n]
.ret:
        mov     eax, V_INT
        ret

f_first:
        call    items_of
        test    edx, edx
        jz      nothing
        mov     rdx, [rax+8]
        mov     rax, [rax]
        ret
f_last:
        call    items_of
        test    edx, edx
        jz      nothing
        shl     rdx, 4
        add     rax, rdx
        mov     rdx, [rax-8]
        mov     rax, [rax-16]
        ret
nothing:
        xor     eax, eax
        xor     edx, edx
        ret

f_reverse:
        push    rsi
        call    items_of
        mov     rcx, rax                ; items_of gives a copy
        mov     r8d, edx
        shl     r8, 4
        lea     r8, [rax+r8-16]
.next:
        cmp     rcx, r8
        jae     .done
        movups  xmm0, [rcx]
        movups  xmm1, [r8]
        movups  [rcx], xmm1
        movups  [r8], xmm0
        add     rcx, 16
        sub     r8, 16
        jmp     .next
.done:
        pop     rsi
        call    list_of
        cmp     esi, V_STR
        jne     .ret
        mov     esi, V_LIST             ; a text stays a text
        xor     ecx, ecx
        xor     r8d, r8d
        jmp     join
.ret:
        ret

f_default:                              ; value, 1 = for everything that does not count as true
        cmp     esi, V_UNDEF
        je      .take
        ARG_IS  2, "boolean"
        jz      .keep
        mov     rax, [r12]
        mov     rdx, [r12+8]
        call    truth
        jz      .take
.keep:
        mov     rax, [r12]
        mov     rdx, [r12+8]
        ret
.take:
        ARG     1, "default_value"
        cmp     eax, V_UNDEF
        jne     .ret
        mov     eax, V_STR
.ret:
        ret

f_attr:
        ARG     1, "name"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        jmp     item_of

f_join:                                 ; separator, attribute
        ARG     2, "attribute"
        mov     [key_path], rax
        mov     [key_path+8], rdx
        ARG     1, "d"
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        jmp     join_by
m_join:
        mov     rcx, rsi
        mov     r8, rdx
        SAVE    rcx, r8
        ARG     1, "iterable"
        mov     rsi, rax
        RESTORE rcx, r8
join:                                   ; rsi, rdx = values, rcx, r8 = what stands between them -> a text
        mov     dword [key_path], V_UNDEF
join_by:
        SAVE    rbx, r12, r13, r14, r15
        mov     r13, rcx
        mov     r14, r8
        call    items_of
        mov     rbx, rax
        mov     r12d, edx
        xor     r15d, r15d
        SB_BEGIN
.next:
        cmp     r15d, r12d
        jae     .done
        test    r15d, r15d
        jz      .first
        mov     rsi, r13
        mov     rdx, r14
        call    put_str
.first:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        cmp     dword [key_path], V_UNDEF
        je      .value
        mov     rcx, [key_path]
        mov     r8, [key_path+8]
        call    path_get
        mov     rsi, rax
.value:
        call    put_str
        add     rbx, 16
        inc     r15d
        jmp     .next
.done:
        SB_END
        RESTORE rbx, r12, r13, r14, r15
        ret

f_items:                                ; pairs of key and value
        cmp     esi, V_UNDEF
        je      list_new
        cmp     esi, V_DICT
        jne     .no_dict
        mov     rbx, [rdx+LS.at]
        mov     r15d, [rdx+LS.n]
        call    list_new
        mov     r13, rdx
.next:
        dec     r15d
        js      .done
        mov     edi, LS_size            ; key and value lie there like the two items of a list
        call    ar_alloc
        mov     dword [rax+LS.n], 2
        mov     dword [rax+LS.room], 2
        mov     [rax+LS.at], rbx
        add     rbx, 32
        mov     rdx, rax
        mov     rsi, 1 << 32 | V_LIST
        mov     rdi, r13
        call    list_add
        jmp     .next
.done:
        mov     rdx, r13
        mov     eax, V_LIST
        ret
.no_dict:
        JDIE    "items: this is no object"

m_values:
        mov     rbx, [rdx+LS.at]
        mov     r15d, [rdx+LS.n]
        call    list_new
        mov     r13, rdx
.next:
        dec     r15d
        js      f_items.done
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        add     rbx, 32
        mov     rdi, r13
        call    list_add
        jmp     .next

items_or_none:                          ; rsi, rdx = value -> its items; none and the like have none
        mov     rax, rsi
        push    rdx
        call    truth
        pop     rdx
        jnz     items_of
        xor     edx, edx
        ret

; Every item through a filter: map("upper"), or one attribute of it: map(attribute="name")
f_map:
        call    items_or_none
        mov     rbx, rax
        mov     r15d, edx
        shl     r15, 4
        add     r15, rax                ; end of the items
        call    list_new
        push    rdx                     ; [rsp+16] = result
        cmp     r13d, 2
        jb      .attribute
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        cmp     esi, V_STR
        jne     no_text
        lea     rdi, [filters]
        call    fn_find
        test    eax, eax
        jz      .unknown
        push    rax                     ; [rsp+8] = filter
        mov     edi, r13d
        shl     rdi, 4
        call    ar_alloc
        push    rax                     ; [rsp] = its arguments
        lea     rsi, [r12+16]
        mov     rdi, rax
        lea     ecx, [r13-1]
        add     ecx, ecx
        rep     movsq
.next:
        cmp     rbx, r15
        jae     .done
        mov     rdi, [rsp]
        movups  xmm0, [rbx]
        movups  [rdi], xmm0
        add     rbx, 16
        lea     esi, [r13-1]
        mov     r8, r14
        mov     rax, [rsp+8]
        call    fn_run
        mov     rsi, rax
        mov     rdi, [rsp+16]
        call    list_add
        jmp     .next
.done:
        add     rsp, 16
.ret:
        pop     rdx
        mov     eax, V_LIST
        ret
.unknown:
        JDIE    "map: there is no filter with this name"
.attribute:
        ARG     100, "attribute"
        mov     rbp, rax
        mov     r13, rdx
.attr_next:
        cmp     rbx, r15
        jae     .ret
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        mov     rcx, rbp
        mov     r8, r13
        call    path_get
        cmp     eax, V_UNDEF
        jne     .attr_add
        push    r13
        xor     r13d, r13d
        ARG     100, "default"
        pop     r13
.attr_add:
        mov     rsi, rax
        mov     rdi, [rsp]
        call    list_add
        jmp     .attr_next

; Items for which a test is true, or not true
f_select:
        xor     ebx, ebx
        xor     ebp, ebp
        jmp     choose
f_reject:
        xor     ebx, ebx
        mov     ebp, 1
        jmp     choose
f_selectattr:
        mov     ebx, 1
        xor     ebp, ebp
        jmp     choose
f_rejectattr:
        mov     ebx, 1
        mov     ebp, 1
choose:                                 ; ebx = 1: argument 1 is the attribute that is tested, ebp = 1: not true
        sub     rsp, 32                 ; arguments of the test, end of the items, result
        xor     r15d, r15d              ; the test
        lea     esi, [rbx+1]
        cmp     esi, r13d
        jae     .no_test
        shl     rsi, 4
        mov     rdx, [r12+rsi+8]
        mov     rsi, [r12+rsi]
        lea     rdi, [tests]
        call    fn_find
        mov     r15d, eax
        test    eax, eax
        jz      .unknown
.no_test:
        dec     r13d
        sub     r13d, ebx               ; the value, and what follows the name of the test
        lea     edi, [r13+1]
        shl     rdi, 4
        call    ar_alloc
        mov     [rsp], rax
        mov     rdi, rax
        lea     esi, [rbx+1]
        shl     rsi, 4
        add     rsi, r12
        lea     ecx, [r13*2]
        rep     movsq
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    items_or_none
        mov     r14, rax
        shl     rdx, 4
        add     rdx, rax
        mov     [rsp+8], rdx
        call    list_new
        mov     [rsp+16], rdx
.next:
        cmp     r14, [rsp+8]
        jae     .done
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        test    ebx, ebx
        jz      .value
        mov     rcx, [r12+16]
        mov     r8, [r12+24]
        call    path_get
        mov     rsi, rax
.value:
        mov     rax, rsi
        test    r15d, r15d
        jz      .result
        mov     rdi, [rsp]
        mov     [rdi], rsi
        mov     [rdi+8], rdx
        mov     esi, r13d
        xor     r8d, r8d
        mov     eax, r15d
        call    fn_run
.result:
        call    truth
        setz    al
        movzx   eax, al
        cmp     eax, ebp
        jne     .skip
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        mov     rdi, [rsp+16]
        call    list_add
.skip:
        add     r14, 16
        jmp     .next
.done:
        mov     rdx, [rsp+16]
        mov     eax, V_LIST
        add     rsp, 32
        ret
.unknown:
        JDIE    "there is no test with this name"

; ---- order -----------------------------------------------------------

key_of:                                 ; rsi, rdx = item -> rax, rdx = what it is compared by
        mov     rax, rsi
        cmp     dword [key_path], V_UNDEF
        je      .value
        mov     rcx, [key_path]
        mov     r8, [key_path+8]
        call    path_get
.value:
        cmp     dword [key_exact], 0
        jne     .ret
        cmp     eax, V_STR
        jne     .ret
        mov     rsi, rax
        jmp     f_lower
.ret:
        ret

f_dictsort:                             ; capitals matter, "key" or "value", backwards
        call    f_items_kept
        mov     rbx, rdx                ; LS of the pairs
        ARG     2, "by"
        xor     ecx, ecx
        cmp     eax, V_STR
        jne     .by_key
        cmp     byte [rdx], 'v'
        sete    cl
.by_key:
        mov     dword [key_path], V_INT
        mov     [key_path+8], rcx
        ARG_IS  1, "case_sensitive"
        setnz   al
        movzx   eax, al
        mov     [key_exact], eax
        ARG_IS  3, "reverse"
        jmp     sort_flag
f_items_kept:                           ; f_items for one that needs its own arguments afterwards
        SAVE    r13, r15
        call    f_items
        RESTORE r13, r15
        ret

f_sort:                                 ; backwards, capitals matter, attribute
        call    f_list
        mov     rbx, rdx
        ARG     3, "attribute"
        mov     [key_path], rax
        mov     [key_path+8], rdx
        ARG_IS  2, "case_sensitive"
        setnz   al
        movzx   eax, al
        mov     [key_exact], eax
        ARG_IS  1, "reverse"
sort_flag:
        setnz   bpl
        movzx   ebp, bpl
        lea     ebp, [rbp*2-1]          ; -1 = small ones first, 1 = big ones first
; rbx = LS.  Puts its items into order; equal ones stay as they were
sort_list:
        mov     r12d, [rbx+LS.n]
        mov     edi, r12d
        shl     rdi, 4
        call    ar_alloc
        mov     r14, rax                ; the keys
        xor     r13d, r13d
.next:
        cmp     r13d, r12d
        jae     .done
        mov     r15d, r13d
        shl     r15, 4
        mov     rcx, [rbx+LS.at]
        mov     rsi, [rcx+r15]
        mov     rdx, [rcx+r15+8]
        SAVE    rsi, rdx
        call    key_of
        SAVE    rax, rdx                ; [rsp+8], [rsp] = key, [rsp+24], [rsp+16] = item
.up:
        test    r15, r15
        jz      .place
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        mov     rcx, [r14+r15-16]
        mov     r8, [r14+r15-8]
        call    order
        jnz     ev_cmp.no_order
        test    eax, eax
        jz      .place
        xor     eax, ebp                ; the same sign: it belongs before that one
        js      .place
        mov     rcx, [rbx+LS.at]
        movups  xmm0, [r14+r15-16]
        movups  xmm1, [rcx+r15-16]
        movups  [r14+r15], xmm0
        movups  [rcx+r15], xmm1
        sub     r15, 16
        jmp     .up
.place:
        pop     qword [r14+r15+8]
        pop     qword [r14+r15]
        mov     rcx, [rbx+LS.at]
        pop     qword [rcx+r15+8]
        pop     qword [rcx+r15]
        inc     r13d
        jmp     .next
.done:
        mov     rdx, rbx
        mov     eax, V_LIST
        ret

f_unique:                               ; capitals matter, attribute
        call    f_list
        mov     rbx, rdx
        ARG     2, "attribute"
        mov     [key_path], rax
        mov     [key_path+8], rdx
        ARG_IS  1, "case_sensitive"
        setnz   al
        movzx   eax, al
        mov     [key_exact], eax
        call    list_new
        mov     r12, rdx                ; keys
        call    list_new
        mov     r13, rdx                ; result
        xor     r15d, r15d
.next:
        cmp     r15d, [rbx+LS.n]
        jae     f_items.done
        mov     r14d, r15d
        shl     r14, 4
        add     r14, [rbx+LS.at]
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        call    key_of
        SAVE    rax, rdx
        mov     rsi, rax
        mov     ecx, V_LIST
        mov     r8, r12
        call    is_in
        RESTORE rsi, rdx
        jz      .known
        mov     rdi, r12
        call    list_add
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        mov     rdi, r13
        call    list_add
.known:
        inc     r15d
        jmp     .next

f_min:
        mov     ebp, -1
        jmp     best
f_max:
        mov     ebp, 1
best:                                   ; capitals matter, attribute; the item, not what it is compared by
        call    items_of
        mov     rbx, rax
        mov     r15d, edx
        ARG     2, "attribute"
        mov     [key_path], rax
        mov     [key_path+8], rdx
        ARG_IS  1, "case_sensitive"
        setnz   al
        movzx   eax, al
        mov     [key_exact], eax
        test    r15d, r15d
        jz      nothing
        mov     r12, rbx                ; the best so far
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    key_of
        mov     r13, rax                ; its key
        mov     r14, rdx
.next:
        dec     r15d
        jz      .done
        add     rbx, 16
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    key_of
        SAVE    rax, rdx
        mov     rsi, rax
        mov     rcx, r13
        mov     r8, r14
        call    order
        RESTORE rcx, rdx
        jnz     ev_cmp.no_order
        test    eax, eax
        jz      .next
        xor     eax, ebp
        js      .next
        mov     r12, rbx
        mov     r13, rcx
        mov     r14, rdx
        jmp     .next
.done:
        mov     rax, [r12]
        mov     rdx, [r12+8]
        ret

f_sum:                                  ; attribute, first number
        call    items_of
        mov     rbx, rax
        mov     r15d, edx
        ARG     1, "attribute"
        mov     [key_path], rax
        mov     [key_path+8], rdx
        mov     dword [key_exact], 1
        ARG     2, "start"
        cmp     eax, V_UNDEF
        jne     .start
        mov     eax, V_INT
.start:
        mov     r13, rax
        mov     r14, rdx
.next:
        dec     r15d
        js      .done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    key_of
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, r13
        mov     rdx, r14
        call    both_numbers
        jne     .floats
        add     rdx, r8
        mov     r13d, V_INT
        mov     r14, rdx
        jmp     .next
.floats:
        addsd   xmm0, xmm1
        mov     r13d, V_FLOAT
        movq    r14, xmm0
        jmp     .next
.done:
        mov     rax, r13
        mov     rdx, r14
        ret

; ---- methods of lists and objects ------------------------------------

none_value:
        mov     eax, V_NONE
        xor     edx, edx
        ret

m_append:
        cmp     r13d, 2
        jb      no_list
        mov     rdi, rdx
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        call    list_add
        jmp     none_value

m_extend:
        mov     rbx, rdx
        ARG     1, "iterable"
        mov     rsi, rax
        call    f_list
        mov     rdi, rbx
        mov     rsi, rdx
        call    list_extend
        jmp     none_value

m_clear:
        mov     dword [rdx+LS.n], 0
        jmp     none_value

m_copy:
        mov     rbx, rdx
        mov     r15, rsi
        call    list_new
        cmp     r15d, V_DICT
        je      .dict
        mov     r13, rdx
        mov     rdi, rdx
        mov     rsi, rbx
        call    list_extend
        jmp     .ret
.dict:
        mov     r13, rdx
        mov     rdi, rdx
        mov     rsi, rbx
        call    dict_merge
.ret:
        mov     rax, r15
        mov     rdx, r13
        ret

m_insert:                               ; place, value
        mov     rbx, rdx
        cmp     r13d, 3
        jb      no_list
        mov     rdi, rbx
        mov     ecx, 4
        call    ls_grow
        ARG_INT 1, "index", 0
        mov     ecx, [rbx+LS.n]
        dec     ecx                     ; items there were before
        test    rdx, rdx
        jns     .front
        add     rdx, rcx
        jns     .front
        xor     edx, edx
.front:
        cmp     rdx, rcx
        cmova   rdx, rcx
        mov     rdi, [rbx+LS.at]
        shl     rcx, 4
        shl     rdx, 4
.shift:
        cmp     rcx, rdx
        jbe     .place
        movups  xmm0, [rdi+rcx-16]
        movups  [rdi+rcx], xmm0
        sub     rcx, 16
        jmp     .shift
.place:
        movups  xmm0, [r12+32]
        movups  [rdi+rcx], xmm0
        jmp     none_value

take_item:                              ; rbx = LS, ecx = number of the item: takes it out -> rax, rdx
        mov     edi, [rbx+LS.n]
        dec     edi
        mov     [rbx+LS.n], edi
        sub     edi, ecx                ; items behind it
        shl     rcx, 4
        add     rcx, [rbx+LS.at]
        mov     rax, [rcx]
        mov     rdx, [rcx+8]
.shift:
        dec     edi
        js      .ret
        movups  xmm0, [rcx+16]
        movups  [rcx], xmm0
        add     rcx, 16
        jmp     .shift
.ret:
        ret

m_list_pop:
        mov     rbx, rdx
        ARG_INT 1, "index", -1
        mov     ecx, [rbx+LS.n]
        test    rdx, rdx
        jns     .front
        add     rdx, rcx
.front:
        cmp     rdx, rcx
        jae     .none
        mov     ecx, edx
        jmp     take_item
.none:
        JDIE    "pop: there is no such item"

place_of:                               ; rbx = LS, argument 1 -> ecx = its place, -1 = it is not there
        xor     r15d, r15d
.next:
        cmp     r15d, [rbx+LS.n]
        jae     .none
        mov     eax, r15d
        shl     rax, 4
        add     rax, [rbx+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     rcx, [r12+16]
        mov     r8, [r12+24]
        call    same_value
        je      .found
        inc     r15d
        jmp     .next
.none:
        mov     r15d, -1
.found:
        mov     ecx, r15d
        ret

m_list_index:
        mov     rbx, rdx
        call    place_of
        mov     edx, ecx
        mov     eax, V_INT
        test    ecx, ecx
        jns     m_remove.ret
        JDIE    "index: the value is not there"
m_remove:
        mov     rbx, rdx
        call    place_of
        test    ecx, ecx
        js      .none
        call    take_item
        jmp     none_value
.none:
        JDIE    "remove: the value is not there"
.ret:
        ret

m_list_count:
        mov     rbx, rdx
        xor     ebp, ebp
        xor     r15d, r15d
.next:
        cmp     r15d, [rbx+LS.n]
        jae     .done
        call    place_of.next
        test    ecx, ecx
        js      .done
        inc     ebp
        inc     r15d
        jmp     .next
.done:
        mov     edx, ebp
        mov     eax, V_INT
        ret

m_list_reverse:
        mov     rbx, rdx
        call    f_reverse
        mov     rax, [rdx+LS.at]
        mov     [rbx+LS.at], rax
        mov     eax, [rbx+LS.n]
        mov     [rbx+LS.room], eax
        jmp     none_value

m_get:                                  ; key, what comes instead
        mov     rdi, rdx
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        cmp     r13d, 2
        jb      no_text
        call    dict_find
        test    rax, rax
        jz      .other
        mov     rdx, [rax+24]
        mov     rax, [rax+16]
        ret
.other:
        ARG     2, "default"
        cmp     eax, V_UNDEF
        je      none_value
        ret

m_pop:
        mov     rbx, rdx
        mov     rdi, rdx
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        cmp     r13d, 2
        jb      no_text
        call    dict_find
        test    rax, rax
        jz      .other
        mov     rsi, [rax+16]
        mov     rdx, [rax+24]
        dec     dword [rbx+LS.n]
        mov     ecx, [rbx+LS.n]
        shl     rcx, 5
        add     rcx, [rbx+LS.at]        ; the last pair
.shift:
        cmp     rax, rcx
        jae     .done
        movups  xmm0, [rax+32]
        movups  xmm1, [rax+48]
        movups  [rax], xmm0
        movups  [rax+16], xmm1
        add     rax, 32
        jmp     .shift
.done:
        mov     rax, rsi
        ret
.other:
        cmp     r13d, 3
        jb      .none
        mov     rax, [r12+32]
        mov     rdx, [r12+40]
        ret
.none:
        JDIE    "pop: there is no such key"

m_setdefault:
        cmp     r13d, 2
        jb      no_text
        mov     rdi, rdx
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        call    dict_get
        cmp     eax, V_UNDEF
        jne     .ret
        ARG     2, "default"
        cmp     eax, V_UNDEF
        jne     .set
        mov     eax, V_NONE
.set:
        SAVE    rax, rdx
        mov     rcx, rax
        mov     r8, rdx
        mov     rdi, [r12+8]
        mov     rsi, [r12+16]
        mov     rdx, [r12+24]
        call    dict_set
        RESTORE rax, rdx
.ret:
        ret

m_update:
        mov     rbx, rdx
        add     r12, 16                 ; like dict(...), but into this one
        dec     r13d
        call    dict_fill
        jmp     none_value

m_changed:                              ; not the same values as in the turn before?
        mov     rbx, rdx
        lea     rax, [r12+16]
        lea     edx, [r13-1]
        call    list_of
        mov     rsi, rax
        mov     rcx, [rbx+LP.seen]
        mov     r8, [rbx+LP.seen+8]
        mov     [rbx+LP.seen], rax
        mov     [rbx+LP.seen+8], rdx
        call    same_value
        setne   dl
        jmp     ret_bool

m_cycle:
        mov     rax, [rdx+LP.index]
        lea     ecx, [r13-1]
        test    ecx, ecx
        jz      nothing
        xor     edx, edx
        div     rcx
        shl     rdx, 4
        mov     rax, [r12+rdx+16]
        mov     rdx, [r12+rdx+24]
        ret

; ---- functions -------------------------------------------------------

g_namespace:
        call    g_dict
        mov     rax, 1 << 32 | V_DICT
        ret

g_dict:
        call    dict_new
        mov     rbx, rdx
        call    dict_fill
        mov     rdx, rbx
        mov     eax, V_DICT
        ret

dict_fill:                              ; into the LS rbx: the object or the list of pairs in argument 0, then the named ones
        test    r13d, r13d
        jz      .named
        mov     rsi, [r12+8]
        cmp     dword [r12], V_DICT
        je      .dict
        cmp     dword [r12], V_LIST
        jne     .named
        mov     rbp, [rsi+LS.at]
        mov     r15d, [rsi+LS.n]
.pair:
        dec     r15d
        js      .named
        cmp     dword [rbp], V_LIST
        jne     no_list
        mov     rax, [rbp+8]
        add     rbp, 16
        cmp     dword [rax+LS.n], 2
        jne     no_list
        mov     rax, [rax+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     rcx, [rax+16]
        mov     r8, [rax+24]
        mov     rdi, rbx
        call    dict_set
        jmp     .pair
.dict:
        mov     rdi, rbx
        call    dict_merge
.named:
        test    r14, r14
        jz      .ret
        mov     rdi, rbx
        mov     rsi, r14
        jmp     dict_merge
.ret:
        ret

RANGE_MAX       equ 100000

g_range:                                ; end; or begin, end, step
        mov     ebx, r13d
.check:
        dec     ebx
        js      .numbers
        mov     eax, ebx
        shl     rax, 4
        cmp     dword [r12+rax], V_INT
        je      .check
        JDIE    "range needs whole numbers"
.numbers:
        xor     ebx, ebx                ; begin
        mov     rbp, [r12+8]            ; end
        mov     r15d, 1                 ; step
        cmp     r13d, 1
        jb      no_list
        je      .go
        mov     rbx, rbp
        mov     rbp, [r12+24]
        cmp     r13d, 2
        je      .go
        mov     r15, [r12+40]
        test    r15, r15
        jz      div_zero
.go:
        call    list_new
        mov     r13, rdx
.next:
        mov     rax, rbx
        sub     rax, rbp                ; negative = not there yet
        test    r15, r15
        jns     .up
        neg     rax
.up:
        test    rax, rax
        jns     f_items.done
        cmp     dword [r13+LS.n], RANGE_MAX
        jae     .long
        mov     esi, V_INT
        mov     rdx, rbx
        mov     rdi, r13
        call    list_add
        add     rbx, r15
        jmp     .next
.long:
        JDIE    "range: too many numbers"

g_raise:                                ; the template says itself what is wrong
        call    to_text
        SAVE    rax, rdx
        call    fail_begin
        RESTORE rsi, rdi
        shr     rsi, 32
        call    out_str
        jmp     fail_end

; ---- time ------------------------------------------------------------

section .rdata
month_names:    NAMES   "January", "February", "March", "April", "May", "June", "July", "August", \
                        "September", "October", "November", "December"
day_names:      NAMES   "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
section .bss
        alignb  4
local_time      resd 7                  ; year, month, day, hour, minute, second, day of the week (0 = Sunday)
section CODE

g_strftime_now:
        push    rsi
        push    rdx
        lea     rdi, [local_time]
        call    plat_local_time
        pop     rbx
        pop     rsi
        cmp     esi, V_STR
        jne     no_text
        shr     rsi, 32
        lea     r12, [rbx+rsi]
        SB_BEGIN
        call    time_text
        SB_END
        ret

time_text:                              ; rbx .. r12 = a format like "%d %b %Y"
        lea     r14, [local_time]
.next:
        cmp     rbx, r12
        jae     .ret
        mov     dil, [rbx]
        inc     rbx
        cmp     dil, '%'
        je      .code
.put:
        call    put_char
        jmp     .next
.ret:
        ret
.code:
        cmp     rbx, r12
        jae     .ret
        mov     r13d, 2                 ; digits
        mov     al, [rbx]
        inc     rbx
        cmp     al, '-'                 ; %-d: no zero in front
        je      .short
        cmp     al, '#'
        jne     .letter
.short:
        cmp     rbx, r12
        jae     .ret
        mov     r13d, 1
        mov     al, [rbx]
        inc     rbx
.letter:
        lea     rdx, [.numbers]         ; those that are just a number
.look:
        movzx   ecx, byte [rdx]
        test    ecx, ecx
        jz      .others
        add     rdx, 2
        cmp     al, cl
        jne     .look
        movzx   ecx, byte [rdx-1]
        mov     eax, [r14+rcx*4]
.number:                                ; eax = number, at least r13d digits
        mov     ecx, eax
        cmp     r13d, 3
        jb      .two
        cmp     ecx, 100
        jae     .two
        push    rcx
        mov     dil, '0'
        call    put_char
        pop     rcx
.two:
        cmp     r13d, 2
        jb      .digits
        cmp     ecx, 10
        jae     .digits
        push    rcx
        mov     dil, '0'
        call    put_char
        pop     rcx
.digits:
        mov     edi, ecx
        call    put_int
        jmp     .next
.others:
        lea     rdi, [month_names]
        mov     ecx, [r14+4]
        dec     ecx
        cmp     al, 'B'
        je      .name
        cmp     al, 'b'
        je      .name_short
        cmp     al, 'h'
        je      .name_short
        lea     rdi, [day_names]
        mov     ecx, [r14+24]
        cmp     al, 'A'
        je      .name
        cmp     al, 'a'
        je      .name_short
        cmp     al, 'y'
        je      .year
        cmp     al, 'I'
        je      .twelve
        cmp     al, 'p'
        je      .noon
        cmp     al, 'j'
        je      .day_of_year
        cmp     al, 'e'
        je      .day
        LSTR    rdx, ecx, "%Y-%m-%d"
        cmp     al, 'F'
        je      .again
        LSTR    rdx, ecx, "%m/%d/%y"
        cmp     al, 'D'
        je      .again
        cmp     al, 'x'
        je      .again
        LSTR    rdx, ecx, "%H:%M:%S"
        cmp     al, 'T'
        je      .again
        cmp     al, 'X'
        je      .again
        LSTR    rdx, ecx, "%H:%M"
        cmp     al, 'R'
        je      .again
        LSTR    rdx, ecx, "%a %b %e %H:%M:%S %Y"
        cmp     al, 'c'
        je      .again
        cmp     al, 'z'                 ; nobody has told it the time zone
        je      .next
        cmp     al, 'Z'
        je      .next
        mov     dil, al                 ; %% and what does not exist
        cmp     al, 'n'
        jne     .put
        mov     dil, 10
        jmp     .put
.again:                                 ; short for another format
        SAVE    rbx, r12
        mov     rbx, rdx
        lea     r12, [rdx+rcx]
        call    time_text
        RESTORE rbx, r12
        jmp     .next
.name_short:
        call    .nth
        mov     esi, 3
        call    put
        jmp     .next
.name:
        call    .nth
        call    put
        jmp     .next
.nth:                                   ; name number ecx of the table rdi -> rdi, esi
        movzx   esi, byte [rdi]
        inc     rdi
        dec     ecx
        js      .ret
        add     rdi, rsi
        jmp     .nth
.year:
        mov     eax, [r14]
        xor     edx, edx
        mov     ecx, 100
        div     ecx
        mov     eax, edx
        jmp     .number
.twelve:
        mov     eax, [r14+12]
        xor     edx, edx
        mov     ecx, 12
        div     ecx
        mov     eax, edx
        test    eax, eax
        jnz     .number
        mov     eax, 12
        jmp     .number
.noon:
        mov     dil, 'A'
        cmp     dword [r14+12], 12
        jb      .noon_put
        mov     dil, 'P'
.noon_put:
        call    put_char
        mov     dil, 'M'
        jmp     .put
.day:                                   ; a blank instead of the zero
        mov     eax, [r14+8]
        mov     r13d, 1
        cmp     eax, 10
        jae     .number
        push    rax
        mov     dil, ' '
        call    put_char
        pop     rax
        jmp     .number
.day_of_year:
        inc     r13d
        lea     rdx, [.days]
        mov     ecx, [r14+4]
        movzx   eax, word [rdx+rcx*2-2]
        add     eax, [r14+8]
        cmp     ecx, 3
        jb      .number
        mov     ecx, [r14]
        test    ecx, 3
        jnz     .number
        push    rax                     ; every fourth year, but not 1900 or 2100
        mov     eax, ecx
        xor     edx, edx
        mov     ecx, 100
        div     ecx
        mov     ecx, eax
        pop     rax
        test    edx, edx
        jnz     .leap
        test    ecx, 3
        jnz     .number
.leap:
        inc     eax
        jmp     .number
section .rdata
.numbers:       db "Y", 0, "m", 1, "d", 2, "H", 3, "M", 4, "S", 5, "w", 6, 0
        align   2, db 0
.days:          dw 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334
section CODE

; ---- JSON ------------------------------------------------------------

f_tojson:                               ; only ASCII, indentation, separators, keys in order
        call    json_plain
        ARG_IS  1, "ensure_ascii"
        setnz   al
        mov     [js_ascii], al
        ARG     2, "indent"
        cmp     eax, V_INT
        jne     .one_line
        mov     [js_indent], edx
        VTEXT   ","                     ; the new line replaces the blank
        mov     [js_comma], rax
        mov     [js_comma+8], rdx
.one_line:
        ARG     3, "separators"
        cmp     eax, V_LIST
        jne     .usual
        cmp     dword [rdx+LS.n], 2
        jne     .usual
        mov     rdx, [rdx+LS.at]
        movups  xmm0, [rdx]
        movups  xmm1, [rdx+16]
        movups  [js_comma], xmm0
        movups  [js_colon], xmm1
.usual:
        ARG_IS  4, "sort_keys"
        setnz   al
        mov     [js_sort], al
        SB_BEGIN
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        call    json_put
        SB_END
        ret

f_from_json:
        cmp     esi, V_STR
        jne     no_text
        mov     rdi, rdx
        shr     rsi, 32
        call    json_read
        cmp     eax, V_BAD
        je      .bad
        ret
.bad:
        JDIE    "from_json: this is no JSON"

; ---- "%d items" % n and "{} items".format(n) -------------------------

fm_clear:                               ; all settings as if nothing was said
        xor     eax, eax
        mov     [fm_width], eax
        mov     [fm_align], eax
        mov     [fm_sign], eax
        mov     [fm_type], eax
        mov     dword [fm_digits], -1
        mov     dword [fm_fill], ' '
        ret

fm_number:                              ; digits at rbx -> eax; rbx moves on
        xor     eax, eax
.next:
        cmp     rbx, r12
        jae     .ret
        movzx   ecx, byte [rbx]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .ret
        inc     rbx
        imul    eax, eax, 10
        add     eax, ecx
        and     eax, 0xFFFFF
        jmp     .next
.ret:
        ret

f_format:                               ; "..."|format(a, b)
        test    r14, r14
        jz      .list
        mov     ecx, V_DICT
        mov     r8, r14
        jmp     percent_format
.list:
        SAVE    rsi, rdx
        lea     rax, [r12+16]
        lea     edx, [r13-1]
        call    list_of
        mov     rcx, 1 << 32 | V_LIST
        mov     r8, rdx
        RESTORE rsi, rdx

percent_format:                         ; rsi, rdx = format, rcx, r8 = a value, a tuple of them, or an object -> the text
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
        mov     r13, rcx
        mov     r14, r8
        xor     r15d, r15d              ; values that are used
        SB_BEGIN
.next:
        cmp     rbx, r12
        jae     .done
        mov     dil, [rbx]
        inc     rbx
        cmp     dil, '%'
        je      .code
.put:
        call    put_char
        jmp     .next
.code:
        cmp     rbx, r12
        jae     .bad
        mov     dil, '%'
        cmp     [rbx], dil
        jne     .value
        inc     rbx
        jmp     .put
.value:
        call    fm_clear
        mov     ebp, -1                 ; no name
        cmp     byte [rbx], '('
        jne     .flag
        inc     rbx
        mov     rdx, rbx
.name:
        cmp     rbx, r12
        jae     .bad
        inc     rbx
        cmp     byte [rbx-1], ')'
        jne     .name
        cmp     r13d, V_DICT
        jne     .bad
        lea     rsi, [rbx-1]
        sub     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, r14
        call    dict_get
        SAVE    rax, rdx
        xor     ebp, ebp
.flag:
        cmp     rbx, r12
        jae     .bad
        mov     al, [rbx]
        inc     rbx
        cmp     al, '-'
        je      .left
        cmp     al, '0'
        je      .zeros
        cmp     al, '+'
        je      .sign
        cmp     al, ' '
        je      .sign
        cmp     al, '#'
        je      .flag
        dec     rbx
        call    fm_number
        mov     [fm_width], eax
        cmp     rbx, r12
        jae     .bad
        cmp     byte [rbx], '.'
        jne     .type
        inc     rbx
        call    fm_number
        mov     [fm_digits], eax
.type:
        cmp     rbx, r12
        jae     .bad
        movzx   eax, byte [rbx]
        inc     rbx
        mov     [fm_type], eax
        cmp     dword [fm_align], 0
        jne     .aligned
        mov     dword [fm_align], '>'
.aligned:
        test    ebp, ebp
        jz      .named
        mov     rsi, r13
        mov     rdx, r14
        mov     rax, 1 << 32 | V_LIST
        cmp     r13, rax
        jne     .single
        cmp     r15d, [r14+LS.n]
        jae     .bad
        mov     eax, r15d
        shl     rax, 4
        add     rax, [r14+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        jmp     .write
.single:
        test    r15d, r15d
        jnz     .bad
.write:
        inc     r15d
        call    format_value
        jmp     .next
.named:
        RESTORE rsi, rdx
        call    format_value
        jmp     .next
.left:
        mov     dword [fm_align], '<'
        jmp     .flag
.zeros:
        cmp     dword [fm_align], 0
        jne     .flag
        mov     dword [fm_align], '='
        mov     dword [fm_fill], '0'
        jmp     .flag
.sign:
        movzx   eax, al
        mov     [fm_sign], eax
        jmp     .flag
.done:
        SB_END
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad:
        JDIE    "the format does not fit its values"

m_format:                               ; "{} {0} {name} {:>5} {x.y!r}"
        mov     rbx, rdx
        shr     rsi, 32
        lea     rbp, [rdx+rsi]
        xor     r15d, r15d              ; values that are used
        SB_BEGIN
.next:
        cmp     rbx, rbp
        jae     .done
        mov     dil, [rbx]
        inc     rbx
        cmp     dil, '{'
        je      .open
        cmp     dil, '}'
        jne     .put
        cmp     rbx, rbp
        jae     percent_format.bad
        cmp     byte [rbx], '}'
        jne     percent_format.bad
        inc     rbx
.put:
        call    put_char
        jmp     .next
.open:
        cmp     rbx, rbp
        jae     percent_format.bad
        cmp     byte [rbx], '{'
        jne     .field
        inc     rbx
        jmp     .put
.field:
        call    fm_clear
        mov     r8, rbx                 ; its name
.name:
        cmp     rbx, rbp
        jae     percent_format.bad
        mov     al, [rbx]
        cmp     al, '}'
        je      .name_end
        cmp     al, ':'
        je      .name_end
        cmp     al, '!'
        je      .name_end
        cmp     al, '.'
        je      .name_end
        inc     rbx
        jmp     .name
.name_end:
        mov     rcx, rbx
        sub     rcx, r8
        jz      .counted
        SAVE    rcx, r8
        mov     rdi, r8
        mov     rsi, rbx
        call    read_number
        RESTORE rcx, r8
        cmp     eax, V_INT
        je      .position
        mov     esi, 1000               ; one of the arguments with names
        mov     rdi, r8
        call    arg_get
        jmp     .have
.counted:
        mov     edx, r15d
        inc     r15d
.position:
        inc     edx
        cmp     edx, r13d
        jae     percent_format.bad
        shl     rdx, 4
        mov     rax, [r12+rdx]
        mov     rdx, [r12+rdx+8]
.have:
        mov     rsi, rax
        cmp     byte [rbx], '.'         ; {x.y}
        jne     .converted
        inc     rbx
        mov     r8, rbx
.path:
        cmp     rbx, rbp
        jae     percent_format.bad
        mov     al, [rbx]
        cmp     al, '}'
        je      .path_end
        cmp     al, ':'
        je      .path_end
        cmp     al, '!'
        je      .path_end
        inc     rbx
        jmp     .path
.path_end:
        mov     rcx, rbx
        sub     rcx, r8
        shl     rcx, 32
        or      rcx, V_STR
        call    path_get
        mov     rsi, rax
.converted:
        SAVE    rsi, rdx
        cmp     byte [rbx], '!'
        jne     .spec
        movzx   eax, byte [rbx+1]
        add     rbx, 2
        cmp     al, 'r'
        jne     .spec
        RESTORE rsi, rdx
        SB_BEGIN
        call    put_repr
        SB_END
        SAVE    rax, rdx
.spec:
        cmp     byte [rbx], ':'
        jne     .close
        inc     rbx
        lea     rdx, [rbx+1]            ; a character to fill with stands in front of < > ^ =
        cmp     rdx, rbp
        jae     percent_format.bad
        mov     al, [rdx]
        call    .is_align
        jne     .no_fill
        movzx   ecx, byte [rbx]
        mov     [fm_fill], ecx
        movzx   eax, al
        mov     [fm_align], eax
        add     rbx, 2
        jmp     .spec_sign
.no_fill:
        mov     al, [rbx]
        call    .is_align
        jne     .spec_sign
        movzx   eax, al
        mov     [fm_align], eax
        inc     rbx
.spec_sign:
        movzx   eax, byte [rbx]
        cmp     al, '+'
        je      .has_sign
        cmp     al, ' '
        jne     .spec_zero
.has_sign:
        mov     [fm_sign], eax
        inc     rbx
.spec_zero:
        cmp     byte [rbx], '0'
        jne     .spec_width
        inc     rbx
        cmp     dword [fm_align], 0
        jne     .spec_width
        mov     dword [fm_align], '='
        mov     dword [fm_fill], '0'
.spec_width:
        xchg    r12, rbp                ; fm_number wants the end there
        call    fm_number
        mov     [fm_width], eax
        cmp     byte [rbx], '.'
        jne     .spec_type
        inc     rbx
        call    fm_number
        mov     [fm_digits], eax
.spec_type:
        xchg    r12, rbp
        movzx   eax, byte [rbx]
        cmp     al, '}'
        je      .close
        mov     [fm_type], eax
        inc     rbx
.close:
        cmp     rbx, rbp
        jae     percent_format.bad
        cmp     byte [rbx], '}'
        jne     percent_format.bad
        inc     rbx
        RESTORE rsi, rdx
        call    format_value
        jmp     .next
.done:
        SB_END
        ret
.is_align:                              ; al -> ZF
        cmp     al, '<'
        je      .align_ret
        cmp     al, '>'
        je      .align_ret
        cmp     al, '^'
        je      .align_ret
        cmp     al, '='
.align_ret:
        ret

format_value:                           ; rsi, rdx = value: into the text that is being written, as the fm_ settings say
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebx, [fm_type]
        xor     ebp, ebp                ; the sign
        test    ebx, ebx
        jnz     .typed
        mov     ebx, 's'
        cmp     esi, V_INT
        jne     .no_int
        mov     ebx, 'd'
.no_int:
        cmp     esi, V_FLOAT
        jne     .typed
        mov     ebx, 'f'
        cmp     dword [fm_digits], 0
        jge     .typed
        mov     ebx, 'g'
.typed:
        cmp     ebx, 's'
        je      .text
        cmp     ebx, 'r'
        je      .repr
        cmp     ebx, 'c'
        je      .character
        ; a number
        call    is_number
        jne     percent_format.bad
        cmp     dword [fm_align], 0
        jne     .aligned
        mov     dword [fm_align], '>'
.aligned:
        cmp     ebx, 'f'
        je      .float
        cmp     ebx, 'F'
        je      .float
        cmp     ebx, 'g'
        je      .float
        cmp     ebx, 'e'
        je      .float
        cmp     esi, V_FLOAT
        jne     .whole
        movq    xmm0, rdx
        cvttsd2si rdx, xmm0
.whole:
        test    rdx, rdx
        jns     .positive
        neg     rdx
        mov     ebp, '-'
.positive:
        mov     r12, rdx
        mov     ecx, 10
        cmp     ebx, 'd'
        je      .base
        cmp     ebx, 'i'
        je      .base
        cmp     ebx, 'u'
        je      .base
        mov     ecx, 16
        cmp     ebx, 'x'
        je      .base
        cmp     ebx, 'X'
        je      .base
        mov     ecx, 8
        cmp     ebx, 'o'
        je      .base
        mov     ecx, 2
        cmp     ebx, 'b'
        jne     percent_format.bad
.base:
        sub     rsp, 72
        lea     r13, [rsp+72]
        mov     rax, r12
.digit:
        xor     edx, edx
        div     rcx
        cmp     edx, 10
        jb      .digit_put
        add     edx, 'a'-'0'-10
        cmp     ebx, 'X'
        jne     .digit_put
        sub     edx, 32
.digit_put:
        add     edx, '0'
        dec     r13
        mov     [r13], dl
        test    rax, rax
        jnz     .digit
        SB_BEGIN
        mov     rdi, r13
        lea     rsi, [rsp+24+72]
        sub     rsi, r13
        call    put
        SB_END
        add     rsp, 72
        jmp     .pad
.float:
        call    to_double
        movq    rdx, xmm0
        btr     rdx, 63
        jnc     .float_plus
        mov     ebp, '-'
.float_plus:
        mov     rdi, rdx
        SB_BEGIN
        cmp     ebx, 'g'
        je      .shortest
        mov     esi, [fm_digits]
        test    esi, esi
        jns     .fixed
        mov     esi, 6
.fixed:
        call    put_fixed
        jmp     .float_done
.shortest:
        call    put_float
.float_done:
        SB_END
        jmp     .pad
.character:
        cmp     esi, V_INT
        jne     .text
        mov     eax, edx
        SB_BEGIN
        call    put_code
        SB_END
        jmp     .pad
.repr:
        SB_BEGIN
        call    put_repr
        SB_END
        jmp     .cut
.text:
        call    to_text
.cut:                                   ; a text: at most so many characters
        mov     edi, [fm_digits]
        test    edi, edi
        js      .pad
        mov     rsi, rax
        push    rdx
        call    utf8_at
        pop     rdx
        shl     rax, 32
        or      rax, V_STR
.pad:
        mov     r12, rax
        mov     r13, rdx
        test    ebp, ebp
        jnz     .signed
        cmp     ebx, 's'
        je      .signed
        mov     ebp, [fm_sign]
.signed:
        mov     rsi, rax
        call    utf8_count
        mov     r14d, [fm_width]
        sub     r14d, eax
        test    ebp, ebp
        jz      .counted
        dec     r14d
.counted:
        test    r14d, r14d
        jns     .room
        xor     r14d, r14d
.room:                                  ; r14d = how much is missing
        mov     eax, [fm_align]
        xor     edi, edi                ; so much of it in front
        cmp     eax, '>'
        cmove   edi, r14d
        cmp     eax, '^'
        jne     .front
        mov     edi, r14d
        shr     edi, 1
.front:
        sub     r14d, edi
        call    .fill
        test    ebp, ebp
        jz      .no_sign
        mov     edi, ebp
        call    put_char
.no_sign:
        cmp     dword [fm_align], '='
        jne     .body
        mov     edi, r14d
        xor     r14d, r14d
        call    .fill
.body:
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        mov     edi, r14d
        call    .fill
        RESTORE rbx, rbp, r12, r13, r14
        ret
.fill:                                  ; edi = how many
        push    rbx
        mov     ebx, edi
.fill_next:
        dec     ebx
        js      .fill_ret
        mov     edi, [fm_fill]
        call    put_char
        jmp     .fill_next
.fill_ret:
        pop     rbx
        ret

put_fixed:                              ; rdi = bits of a double, not negative, esi = digits after the point
        SAVE    rbx, r12, r13
        mov     ebx, esi
        cmp     ebx, 17
        jbe     .digits_ok
        mov     ebx, 17
.digits_ok:
        mov     esi, ebx
        mov     r12, rdi
        call    to_decimal
        test    rax, rax
        jns     .fits
        mov     rdi, r12
        RESTORE rbx, r12, r13           ; too big for it
        jmp     put_float
.fits:
        sub     rsp, 32
        lea     r12, [rsp+32]
        xor     r13d, r13d              ; digits so far
        mov     ecx, 10
.next:
        test    r13d, r13d
        jz      .digit
        cmp     r13d, ebx
        jne     .digit
        dec     r12
        mov     byte [r12], '.'
.digit:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     r12
        mov     [r12], dl
        inc     r13d
        test    rax, rax
        jnz     .next
        cmp     r13d, ebx               ; 0.05: zeros up to the one in front of the point
        jbe     .next
        mov     rdi, r12
        lea     rsi, [rsp+32]
        sub     rsi, r12
        call    put
        add     rsp, 32
        RESTORE rbx, r12, r13
        ret

; ---- tests -----------------------------------------------------------

t_defined:
        cmp     esi, V_UNDEF
        setne   dl
        jmp     ret_bool
t_undefined:
        cmp     esi, V_UNDEF
        jmp     ret_equal
t_none:
        cmp     esi, V_NONE
        jmp     ret_equal
t_string:
        cmp     esi, V_STR
        jmp     ret_equal
t_boolean:
        cmp     esi, V_BOOL
        jmp     ret_equal
t_integer:
        cmp     esi, V_INT
        jmp     ret_equal
t_float:
        cmp     esi, V_FLOAT
        jmp     ret_equal
t_callable:
        cmp     esi, V_FN
        jmp     ret_equal
t_number:
        call    is_number
ret_equal:                              ; ZF -> true or false
        sete    dl
        jmp     ret_bool
t_true:
        cmp     esi, V_BOOL
        jne     ret_equal
        cmp     edx, 1
        jmp     ret_equal
t_false:
        cmp     esi, V_BOOL
        jne     ret_equal
        test    edx, edx
        jmp     ret_equal
t_mapping:
        cmp     rsi, V_DICT             ; a namespace is none
        jmp     ret_equal
t_iterable:                             ; texts, lists, objects, and what is not defined
        cmp     esi, V_UNDEF
        je      ret_equal
        cmp     esi, V_STR
        je      ret_equal
        cmp     esi, V_LIST
        je      ret_equal
        cmp     rsi, V_DICT
        jmp     ret_equal

t_sameas:
        cmp     esi, [r12+16]
        jne     ret_equal
        cmp     rdx, [r12+24]
        jmp     ret_equal

%macro BOTH 0                           ; the value and argument 1
        cmp     r13d, 2
        jb      test_needs
        mov     rcx, [r12+16]
        mov     r8, [r12+24]
%endmacro
test_needs:
        JDIE    "this test needs another value"
t_eq:
        BOTH
        call    same_value
        jmp     ret_equal
t_ne:
        BOTH
        call    same_value
        setne   dl
        jmp     ret_bool
t_in:
        BOTH
        call    is_in
        jmp     ret_equal
t_lt:
        BOTH
        call    order
        jnz     ev_cmp.no_order
        jmp     ev_cmp.less
t_gt:
        BOTH
        call    order
        jnz     ev_cmp.no_order
        jmp     ev_cmp.greater
t_le:
        BOTH
        call    order
        jnz     ev_cmp.no_order
        jmp     ev_cmp.less_equal
t_ge:
        BOTH
        call    order
        jnz     ev_cmp.no_order
        test    eax, eax
        setns   dl
        jmp     ret_bool

t_odd:
        call    is_number
        jne     no_math
        and     edx, 1
        jmp     ret_bool
t_even:
        call    is_number
        jne     no_math
        test    dl, 1
        jmp     ret_equal
t_divisibleby:
        BOTH
        call    both_numbers
        jne     no_math
        call    floor_div
        test    rdx, rdx
        jmp     ret_equal
