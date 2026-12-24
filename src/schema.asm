; ======================================================================
; schema.asm - a JSON schema becomes a grammar
; ======================================================================
;
; The rules, their names and their order are those of llama.cpp, so that both programs let
; a model write the same JSON.  Only the pattern of a text is taken more seriously here: it
; says what the text is, and in JSON some characters are written in another way.

JK_ANY          equ 0                   ; kinds of schemas
JK_REF          equ 1                   ;   {"$ref": "#/..."}
JK_ONE_OF       equ 2                   ;   one of several schemas,
JK_TYPES        equ 3                   ;   or the same with one of several types
JK_ALL_OF       equ 4
JK_CONST        equ 5
JK_ENUM         equ 6
JK_NULL         equ 7
JK_BOOLEAN      equ 8
JK_NUMBER       equ 9
JK_INTEGER      equ 10
JK_STRING       equ 11
JK_ARRAY        equ 12
JK_TUPLE        equ 13
JK_OBJECT       equ 14

struc SV                                ; a schema that is being worked on
  .schema       resb VAL_size
  .name         resb VAL_size           ; what the names of its rules begin with, "" = it is the whole
  .rule         resb VAL_size           ; the name of its own rule
  .where        resb VAL_size           ; where it is, for messages
  .type         resb VAL_size           ; its type when the schema has a list of them
  .pay          resb VAL_size           ; what belongs to its kind
  .key          resb VAL_size           ;   and the name of that in the schema
endstruc

struc PM                                ; a member of an object that is written down as a rule
  .name         resb VAL_size
  .schema       resb VAL_size
  .where        resb VAL_size
  .need         resq 1                  ; 1 = it must be there
                resq 1
endstruc

struc PT                                ; a piece of a pattern
  .text         resb VAL_size
  .plain        resq 1                  ; 1 = it is text that goes between quotes, 0 = a piece of a rule
                resq 1
endstruc

SC_DEEP         equ 128                 ; schemas inside of schemas
SC_MIN          equ 1 << 63             ; no limit

section .bss
        alignb  8
sc_root         resb VAL_size           ; the whole schema: references point into it
sc_where        resb VAL_size           ; for the next schema_visit: where it is,
sc_type         resb VAL_size           ;   and its type if there are several
sc_rules        resq 1                  ; LS of name and text of every rule
sc_busy         resq 1                  ; LS of the references that are being followed
sc_refs         resb VAL_size           ; what the names of rules for references begin with
sc_from         resq 1                  ; the pattern: from here
sc_to           resq 1                  ;   to here
sc_ids          resq 1                  ; LS: what has got a rule of its own, and the name of that
sc_deep         resd 1
sc_round        resd 1                  ; brackets that are open
sc_other        resd 1                  ; 1 = the pattern is all right, but cannot be a grammar

section .rdata
; name, rule, and the other rules that it needs
%macro BASIC 2-*
        db      %%b - %%a
%%a:    db      %1
%%b:    db      %%d - %%c
%%c:    db      %2
%%d:
  %rotate 2
  %rep %0 - 2
    %strlen name_len %1
        db      name_len, %1
    %rotate 1
  %endrep
        db      0
%endmacro
basic_rules:
        BASIC   "boolean",       '("true" | "false")'
        BASIC   "decimal-part",  '[0-9]{1,16}'
        BASIC   "integral-part", '[0] | [1-9] [0-9]{0,15}'
        BASIC   "number",        '("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)?', "integral-part", "decimal-part"
        BASIC   "integer",       '("-"? integral-part)', "integral-part"
        BASIC   "value",         "object | array | string | number | boolean | null", "object", "array", "string", "number", "boolean", "null"
        BASIC   "object",        '"{" space ( string ":" space value ("," space string ":" space value)* )? space "}"', "string", "value"
        BASIC   "array",         '"[" space ( value ("," space value)* )? space "]"', "value"
        BASIC   "uuid",          '"\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\""'
        BASIC   "char",          '[^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})'
        BASIC   "string",        '"\"" char* "\""', "char"
        BASIC   "null",          '"null"'
        BASIC   "date",          '[0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [1-2] [0-9] | "3" [0-1] )'
        BASIC   "time",          '([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{3} )? ( "Z" | ( "+" | "-" ) ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] )'
        BASIC   "date-time",     'date "T" time', "date", "time"
        BASIC   "date-string",   '"\"" date "\""', "date"
        BASIC   "time-string",   '"\"" time "\""', "time"
        BASIC   "date-time-string", '"\"" date-time "\""', "date-time"
        db      0

section .text

; SC_GET "name"   a member of the schema rbx -> rax, rdx
%macro SC_GET 1+
        mov     rsi, [rbx+SV.schema]
        mov     rdx, [rbx+SV.schema+8]
        FIELD   %1
%endmacro
; SC_IS "text"    ZF set when SV.pay is this text
%macro SC_IS 1+
        mov     rsi, [rbx+SV.pay]
        mov     rdx, [rbx+SV.pay+8]
        VTEXT_IN rcx, r8, %1
        call    same_text
%endmacro
; SC_DIE "text"   the schema rbx is wrong
%macro SC_DIE 1+
        LSTR    rdi, esi, %1
        jmp     schema_fail
%endmacro

schema_fail:                            ; rdi, esi = what is wrong
        SAVE    rdi, rsi
        call    schema_blame
        RESTORE rdi, rsi
        call    out_str
        jmp     fail_end
schema_blame:
        call    fail_begin
        PRINT   "the JSON schema has an error at "
        mov     rdi, [rbx+SV.where+8]
        mov     rsi, [rbx+SV.where]
        shr     rsi, 32
        cmp     esi, 200
        jbe     .show
        mov     esi, 200                ; a schema that uses itself without an end
        call    out_str
        PRINT   " ..."
        jmp     .colon
.show:
        call    out_str
.colon:
        PRINT   ": "
        ret

; ---- names and rules -------------------------------------------------

rule_name_of:                           ; rsi, rdx = some text -> rax, rdx = a name for a rule made of it
        SAVE    r12, r13, r14
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        add     r13, rdx
        xor     r14d, r14d
        SB_BEGIN
.next:
        cmp     r12, r13
        jae     .end
        movzx   eax, byte [r12]
        inc     r12
        call    gp_is_word
        mov     edi, eax
        jc      .good
        test    r14d, r14d
        jnz     .next                   ; one - for all that stand together
        inc     r14d
        mov     edi, '-'
        call    put_char
        jmp     .next
.good:
        xor     r14d, r14d
        call    put_char
        jmp     .next
.end:
        SB_END
        RESTORE r12, r13, r14
        ret

; Another rule: rsi, rdx = name, rcx, r8 = its text -> rax, rdx = the name it gets: with a number
; behind it when there is another rule with this name
rule_add:
        SAVE    rbx, r12, r13, r14, r15
        mov     r14, rcx
        mov     r15, r8
        call    rule_name_of
        mov     r12, rax
        mov     r13, rdx
        mov     rsi, rax
        xor     ebx, ebx
.look:
        mov     rdi, [sc_rules]
        call    dict_find
        test    rax, rax
        jz      .new
        SAVE    rsi, rdx
        mov     rsi, [rax+16]
        mov     rdx, [rax+24]
        mov     rcx, r14
        mov     r8, r15
        call    same_text
        RESTORE rsi, rdx
        je      .there
        SB_BEGIN
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        mov     edi, ebx
        call    put_int
        SB_END
        inc     ebx
        mov     rsi, rax
        jmp     .look
.new:
        SAVE    rsi, rdx
        mov     rcx, r14
        mov     r8, r15
        call    dict_set
        RESTORE rsi, rdx
.there:
        mov     rax, rsi
        RESTORE rbx, r12, r13, r14, r15
        ret

basic_find:                             ; rsi, rdx = name -> rax = the length and the text of this rule, 0 = there is none
        lea     r10, [basic_rules]      ; rsi, rdx kept
.next:
        movzx   ecx, byte [r10]
        test    ecx, ecx
        jz      .none
        lea     r8, [r10+1]
        lea     r10, [r10+rcx+1]
        shl     rcx, 32
        call    same_text
        je      .found
        movzx   ecx, byte [r10]         ; its text,
        lea     r10, [r10+rcx+1]
.need:                                  ;   and what it needs
        movzx   ecx, byte [r10]
        lea     r10, [r10+rcx+1]
        test    ecx, ecx
        jnz     .need
        jmp     .next
.found:
        mov     rax, r10
        ret
.none:
        xor     eax, eax
        ret

; One of the basic rules, with all that it needs.  rsi, rdx = the name it is to have, rcx, r8 = its own
; -> rax, rdx = its name
basic:
        SAVE    rbx, r12, r13
        SAVE    rsi, rdx
        mov     rsi, rcx
        mov     rdx, r8
        call    basic_find
        mov     rbx, rax
        RESTORE rsi, rdx
        movzx   ecx, byte [rbx]
        lea     r8, [rbx+1]
        lea     rbx, [r8+rcx]
        shl     rcx, 32
        or      rcx, V_STR
        call    rule_add
        mov     r12, rax
        mov     r13, rdx
.need:
        movzx   eax, byte [rbx]
        test    eax, eax
        jz      .done
        lea     rdx, [rbx+1]
        lea     rbx, [rdx+rax]
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdi, [sc_rules]
        call    dict_find
        test    rax, rax
        jnz     .need
        mov     rcx, rsi
        mov     r8, rdx
        call    basic
        jmp     .need
.done:
        mov     rax, r12
        mov     rdx, r13
        RESTORE rbx, r12, r13
        ret
; BASIC_RULE "name"   -> rax, rdx = its name
%macro BASIC_RULE 1
        VTEXT_IN rsi, rdx, %1
        mov     rcx, rsi
        mov     r8, rdx
        call    basic
%endmacro

put_literal:                            ; rsi, rdx = text: as it is written in a rule, with quotes
        SAVE    r12, r13
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        add     r13, rdx
        mov     edi, '"'
        call    put_char
.next:
        cmp     r12, r13
        jae     .end
        movzx   edi, byte [r12]
        inc     r12
        cmp     edi, 10
        je      .line
        cmp     edi, 13
        je      .return
        cmp     edi, '"'
        je      .escape
        cmp     edi, '\'
        jne     .put
.escape:
        push    rdi
        mov     edi, '\'
        call    put_char
        pop     rdi
.put:
        call    put_char
        jmp     .next
.line:
        PUT     "\n"
        jmp     .next
.return:
        PUT     "\r"
        jmp     .next
.end:
        mov     edi, '"'
        call    put_char
        RESTORE r12, r13
        ret

put_const:                              ; rsi, rdx = a value: a rule that is its JSON
        SAVE    rsi, rdx
        call    json_compact
        RESTORE rsi, rdx
        SB_BEGIN
        call    json_put
        SB_END
        mov     rsi, rax
        jmp     put_literal

; An item several times: rsi, rdx = item, r12d = how often at least, r13d = at most (-1 = no limit)
put_times:
        cmp     r12d, r13d
        jbe     .order
        mov     r13d, r12d
.order:
        test    r13d, r13d
        jz      .ret
        call    put_val
        test    r12d, r12d
        jnz     .counted
        mov     edi, '?'
        cmp     r13d, 1
        je      put_char
        mov     edi, '*'
        cmp     r13d, -1
        je      put_char
.counted:
        cmp     r12d, 1
        jne     .numbers
        mov     edi, '+'
        cmp     r13d, -1
        je      put_char
.numbers:
        PUT     "{"
        mov     edi, r12d
        call    put_int
        PUT     ","
        cmp     r13d, -1
        je      .close
        mov     edi, r13d
        call    put_int
.close:
        PUT     "}"
.ret:
        ret

; The same with ',' between the items
put_list:                               ; rsi, rdx = item
        cmp     r12d, r13d
        jbe     .order
        mov     r13d, r12d
.order:
        test    r13d, r13d
        jz      .ret
        mov     eax, r12d
        inc     eax
        cmp     eax, 1
        jne     .several
        cmp     r13d, 1
        jne     .several
        call    put_val
        mov     edi, '?'
        jmp     put_char
.ret:
        ret
.several:
        SAVE    r12, r13, r14, r15
        mov     r14, rsi
        mov     r15, rdx
        test    r12d, r12d
        jnz     .item
        PUT     "("
        mov     rsi, r14
        mov     rdx, r15
.item:
        call    put_val
        PUT     " "
        SB_BEGIN
        PUT     '("," space '
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        PUT     ")"
        SB_END
        mov     rsi, rax
        mov     ecx, r12d               ; kept for the end
        push    rcx
        test    r12d, r12d
        jz      .least
        dec     r12d
.least:
        cmp     r13d, -1
        je      .most
        dec     r13d
.most:
        call    put_times
        pop     rcx
        test    ecx, ecx
        jnz     .done
        PUT     ")?"
.done:
        RESTORE r12, r13, r14, r15
        ret

; ---- whole numbers between two limits --------------------------------

%macro PUT_DIGIT 1
        mov     edi, %1
        call    put_char
%endmacro

put_span:                               ; edi, esi = two digits: [1-5], or [1]
        SAVE    r12, r13
        mov     r12d, edi
        mov     r13d, esi
        PUT_DIGIT '['
        PUT_DIGIT r12d
        cmp     r12d, r13d
        je      .end
        PUT_DIGIT '-'
        PUT_DIGIT r13d
.end:
        PUT_DIGIT ']'
        RESTORE r12, r13
        ret

put_digits:                             ; edi, esi = how many digits at least and at most
        SAVE    r12, r13
        mov     r12d, edi
        mov     r13d, esi
        cmp     r13d, r12d
        jge     .order
        mov     r13d, r12d
.order:
        PUT     "[0-9]"
        cmp     r12d, r13d
        jne     .numbers
        cmp     r12d, 1
        je      .ret
.numbers:
        PUT     "{"
        mov     edi, r12d
        call    put_int
        cmp     r12d, r13d
        je      .close
        PUT     ","
        mov     edi, r13d
        call    put_int
.close:
        PUT     "}"
.ret:
        RESTORE r12, r13
        ret

; All numbers of ecx digits from the one at rdi to the one at rsi
put_between:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, ecx
        xor     ebx, ebx                ; digits that are the same
.same:
        cmp     ebx, r14d
        jae     .alike
        mov     al, [r12+rbx]
        cmp     al, [r13+rbx]
        jne     .alike
        inc     ebx
        jmp     .same
.alike:
        test    ebx, ebx
        jz      .differ
        PUT_DIGIT '"'
        mov     rdi, r12
        mov     esi, ebx
        call    put
        PUT_DIGIT '"'
.differ:
        cmp     ebx, r14d
        jae     .ret
        test    ebx, ebx
        jz      .first
        PUT_DIGIT ' '
.first:
        mov     r15d, r14d
        sub     r15d, ebx
        dec     r15d                    ; digits after this one
        jnz     .more
        PUT_DIGIT '['
        movzx   edi, byte [r12+rbx]
        call    put_char
        PUT_DIGIT '-'
        movzx   edi, byte [r13+rbx]
        call    put_char
        PUT_DIGIT ']'
        jmp     .ret
.more:
        PUT_DIGIT '('
        xor     ebp, ebp                ; 1 = the last number is in already
        mov     al, '0'
        mov     rdi, r12
        call    .all
        jne     .from
        movzx   edi, byte [r12+rbx]     ; the first number ends in zeros
        movzx   esi, byte [r13+rbx]
        dec     esi
        call    put_span
        PUT_DIGIT ' '
        mov     edi, r15d
        mov     esi, r15d
        call    put_digits
        jmp     .last
.from:
        movzx   edi, byte [r12+rbx]
        mov     esi, edi
        call    put_span
        PUT     " ("
        lea     rdi, [r12+rbx+1]
        lea     rsi, [nines]
        mov     ecx, r15d
        call    put_between
        PUT     ")"
        movzx   edi, byte [r12+rbx]
        movzx   esi, byte [r13+rbx]
        inc     edi
        cmp     edi, esi
        jae     .last
        SAVE    rdi, rsi
        PUT     " | "
        mov     al, '9'
        mov     rdi, r13
        call    .all
        RESTORE rdi, rsi
        jne     .between
        mov     ebp, 1
        inc     esi
.between:
        dec     esi
        call    put_span
        PUT_DIGIT ' '
        mov     edi, r15d
        mov     esi, r15d
        call    put_digits
.last:
        test    ebp, ebp
        jnz     .close
        PUT     " | "
        movzx   edi, byte [r13+rbx]
        mov     esi, edi
        call    put_span
        PUT_DIGIT ' '
        lea     rdi, [zeros]
        lea     rsi, [r13+rbx+1]
        mov     ecx, r15d
        call    put_between
.close:
        PUT_DIGIT ')'
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.all:                                   ; are all digits of rdi behind number ebx al?  -> ZF
        lea     rdi, [rdi+rbx+1]
        mov     ecx, r15d
        repe    scasb
        ret

section .rdata
zeros:          times 24 db "0"
nines:          times 24 db "9"
section .text

digits_of:                              ; rax = number, 0 or more, rdi = room for 24 bytes -> rdi = its digits, ecx = how many
        add     rdi, 24
        mov     r8d, 10
        xor     ecx, ecx
.next:
        xor     edx, edx
        div     r8
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        inc     ecx
        test    rax, rax
        jnz     .next
        ret

; Whole numbers.  rdi, rsi = the smallest and the largest one, SC_MIN and -1 less than that = there is no limit
; edx = digits that they can have, ecx = 1: a zero in front is not possible
put_integers:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, edx
        mov     r15d, ecx
        sub     rsp, 64
        mov     rax, SC_MIN
        mov     rcx, rax
        dec     rcx
        cmp     r12, rax
        je      .no_least
        cmp     r13, rcx
        je      .least
        ; both limits
        test    r12, r12
        jns     .plus
        PUT     '"-" ('
        test    r13, r13
        jns     .both_signs
        mov     rdi, r13                ; both are below zero
        neg     rdi
        mov     rsi, r12
        neg     rsi
        mov     edx, r14d
        mov     ecx, 1
        call    put_integers
        PUT     ")"
        jmp     .ret
.both_signs:
        xor     edi, edi
        mov     rsi, r12
        neg     rsi
        mov     edx, r14d
        mov     ecx, 1
        call    put_integers
        PUT     ") | "
        xor     r12d, r12d
.plus:
        mov     rax, r12
        mov     rdi, rsp
        call    digits_of
        mov     r12, rdi                ; the first number that is left,
        mov     ebx, ecx                ;   and how many digits it has
        mov     rax, r13
        lea     rdi, [rsp+32]
        call    digits_of
        mov     r13, rdi
        mov     ebp, ecx
.length:
        cmp     ebx, ebp
        jae     .longest
        mov     rdi, r12
        lea     rsi, [nines]
        mov     ecx, ebx
        call    put_between
        PUT     " | "
        lea     r12, [powers]           ; 1 and zeros
        inc     ebx
        jmp     .length
.longest:
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, ebp
        call    put_between
        jmp     .ret

.least:                                 ; only the smallest one
        lea     ebp, [r14-1]            ; digits after the first one
        cmp     ebp, 1
        jge     .less
        mov     ebp, 1
.less:
        test    r12, r12
        js      .from_below
        jz      .from_zero
        cmp     r12, 9
        ja      .from_large
        lea     ebx, [r12+'0']
        mov     r12d, '0'               ; the first digit that can be
        add     r12d, r15d
        cmp     ebx, r12d
        jbe     .one_digit
        mov     edi, r12d
        lea     esi, [rbx-1]
        call    put_span
        PUT_DIGIT ' '
        mov     edi, 1
        mov     esi, ebp
        call    put_digits
        PUT     " | "
.one_digit:
        mov     edi, ebx
        mov     esi, '9'
        call    put_span
        PUT_DIGIT ' '
        xor     edi, edi
        mov     esi, ebp
        call    put_digits
        jmp     .ret
.from_below:
        PUT     '"-" ('
        mov     rdi, SC_MIN
        mov     rsi, r12
        neg     rsi
        mov     edx, r14d
        xor     ecx, ecx
        call    put_integers
        PUT     ") | [0] | [1-9] "
        xor     edi, edi
        lea     esi, [r14-1]
        call    put_digits
        jmp     .ret
.from_zero:
        test    r15d, r15d
        jz      .any_digits
        PUT     "[0] | [1-9] "
        xor     edi, edi
        mov     esi, ebp
        call    put_digits
        jmp     .ret
.any_digits:
        mov     edi, 1
        mov     esi, r14d
        call    put_digits
        jmp     .ret
.from_large:
        mov     rax, r12
        mov     rdi, rsp
        call    digits_of
        mov     r13, rdi
        mov     r14d, ecx               ; how many digits
        movzx   ebx, byte [r13]
        cmp     ebx, '1'
        jbe     .same_digit
        mov     edi, '0'
        add     edi, r15d
        lea     esi, [rbx-1]
        call    put_span
        PUT_DIGIT ' '
        mov     edi, r14d
        mov     esi, ebp
        call    put_digits
        PUT     " | "
.same_digit:
        mov     edi, ebx
        mov     esi, ebx
        call    put_span
        PUT     " ("
        xor     eax, eax                ; the number behind its first digit
        mov     ecx, 1
.digit:
        cmp     ecx, r14d
        jae     .number
        movzx   edx, byte [r13+rcx]
        sub     edx, '0'
        imul    rax, rax, 10
        add     rax, rdx
        inc     ecx
        jmp     .digit
.number:
        mov     rdi, rax
        mov     rsi, SC_MIN
        dec     rsi
        mov     edx, ebp
        xor     ecx, ecx
        call    put_integers
        PUT     ")"
        cmp     ebx, '9'
        jae     .ret
        PUT     " | "
        lea     edi, [rbx+1]
        mov     esi, '9'
        call    put_span
        PUT_DIGIT ' '
        lea     edi, [r14-1]
        mov     esi, ebp
        call    put_digits
        jmp     .ret

.no_least:                              ; only the largest one
        lea     ebp, [r14-1]
        cmp     ebp, 1
        jge     .less_too
        mov     ebp, 1
.less_too:
        test    r13, r13
        js      .up_to_below
        test    r15d, r15d
        jz      .up_to
        PUT     '"-" [1-9] '
        xor     edi, edi
        mov     esi, ebp
        call    put_digits
        PUT     " | "
.up_to:
        xor     edi, edi
        mov     rsi, r13
        mov     edx, r14d
        mov     ecx, 1
        call    put_integers
        jmp     .ret
.up_to_below:
        PUT     '"-" ('
        mov     rdi, r13
        neg     rdi
        mov     rsi, SC_MIN
        dec     rsi
        mov     edx, r14d
        xor     ecx, ecx
        call    put_integers
        PUT     ")"
.ret:
        add     rsp, 64
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

section .rdata
powers:         db "1"
                times 23 db "0"
section .text

; ---- what kind of schema is it? --------------------------------------

schema_new:                             ; rsi, rdx = schema -> rax = its SV; [sc_where] and [sc_type] belong to it
        SAVE    rsi, rdx
        mov     edi, SV_size
        call    ar_alloc
        RESTORE rsi, rdx
        mov     [rax+SV.schema], rsi
        mov     [rax+SV.schema+8], rdx
        mov     rcx, [sc_where]
        mov     rdx, [sc_where+8]
        mov     [rax+SV.where], rcx
        mov     [rax+SV.where+8], rdx
        mov     rcx, [sc_type]
        mov     rdx, [sc_type+8]
        mov     [rax+SV.type], rcx
        mov     [rax+SV.type+8], rdx
        mov     qword [sc_type], 0
        ret

; Where a part of the schema rbx is: rsi, rdx = the name of a member, rcx, r8 = a number or a text behind it, or V_UNDEF
where_part:
        SAVE    r12, r13, r14, r15
        mov     r12, rsi
        mov     r13, rdx
        mov     r14, rcx
        mov     r15, r8
        SB_BEGIN
        mov     rsi, [rbx+SV.where]
        mov     rdx, [rbx+SV.where+8]
        call    put_val
        PUT     "/"
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        cmp     r14d, V_UNDEF
        je      .end
        PUT     "/"
        cmp     r14d, V_INT
        je      .number
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        jmp     .end
.number:
        mov     rdi, r15
        call    put_int
.end:
        SB_END
        mov     [sc_where], rax
        mov     [sc_where+8], rdx
        RESTORE r12, r13, r14, r15
        ret

schema_kind:                            ; rbx = SV -> eax = JK_*, SV.pay and SV.key
        mov     rsi, [rbx+SV.schema]
        cmp     esi, V_BOOL
        je      .bool
        cmp     esi, V_DICT
        jne     .no_object
        SC_GET  "$ref"
        cmp     eax, V_UNDEF
        jne     .ref
        SC_GET  "properties"
        cmp     eax, V_UNDEF
        jne     .type
        SC_GET  "oneOf"
        VTEXT_IN rcx, r8, "oneOf"
        mov     edi, JK_ONE_OF
        cmp     eax, V_UNDEF
        jne     .several
        SC_GET  "anyOf"
        VTEXT_IN rcx, r8, "anyOf"
        mov     edi, JK_ONE_OF
        cmp     eax, V_UNDEF
        jne     .several
.type:
        mov     rax, [rbx+SV.type]
        mov     rdx, [rbx+SV.type+8]
        cmp     eax, V_UNDEF
        jne     .one_type
        SC_GET  "type"
        VTEXT_IN rcx, r8, "type"
        mov     edi, JK_TYPES
        cmp     eax, V_LIST
        je      .several
.one_type:
        mov     [rbx+SV.pay], rax
        mov     [rbx+SV.pay+8], rdx
        SC_GET  "const"
        mov     edi, JK_CONST
        cmp     eax, V_UNDEF
        jne     .set
        SC_GET  "enum"
        VTEXT_IN rcx, r8, "enum"
        mov     edi, JK_ENUM
        cmp     eax, V_UNDEF
        jne     .several
        mov     eax, [rbx+SV.pay]
        cmp     eax, V_NONE
        jbe     .no_type
        cmp     eax, V_STR
        jne     .bad_type
        cmp     dword [rbx+SV.pay+4], 0
        je      .no_type
        SC_IS   "object"
        je      .object
        SC_IS   "string"
        je      .string
        SC_IS   "array"
        je      .array
        SC_IS   "integer"
        mov     eax, JK_INTEGER
        je      .ret
        SC_IS   "number"
        mov     eax, JK_NUMBER
        je      .ret
        SC_IS   "boolean"
        mov     eax, JK_BOOLEAN
        je      .ret
        SC_IS   "null"
        mov     eax, JK_NULL
        je      .ret
        call    schema_blame
        PRINT   "there is no type "
        mov     rdi, [rbx+SV.pay+8]
        mov     esi, [rbx+SV.pay+4]
        call    out_str
        jmp     fail_end
.ret:
        ret
.set:
        mov     [rbx+SV.pay], rax
        mov     [rbx+SV.pay+8], rdx
        mov     eax, edi
        ret
.several:                               ; a list that must have something in it
        mov     [rbx+SV.key], rcx
        mov     [rbx+SV.key+8], r8
        cmp     eax, V_LIST
        jne     .no_list
        cmp     dword [rdx+LS.n], 0
        jne     .set
.no_list:
        call    schema_blame
        mov     rdi, [rbx+SV.key+8]
        mov     esi, [rbx+SV.key+4]
        call    out_str
        PRINT   " must be a list with at least one item"
        jmp     fail_end
.bool:
        cmp     qword [rbx+SV.schema+8], 0
        je      .false
.any:
        mov     eax, JK_ANY
        ret
.false:
        SC_DIE  "the schema 'false' allows nothing"
.no_object:
        SC_DIE  "a schema must be an object"
.bad_type:
        SC_DIE  "the type must be a text or a list of texts"
.ref:
        mov     edi, JK_REF
        cmp     eax, V_STR
        jne     .bad_ref
        mov     rcx, rax
        shr     rcx, 32
        cmp     ecx, 2
        jb      .bad_ref
        cmp     word [rdx], '#/'
        je      .set
.bad_ref:
        SC_DIE  "$ref must be a text like #/$defs/name: only parts of the same schema are possible"

.no_type:                               ; then its other members say what it is
        call    .has_members
        jnz     .is_object
        SC_GET  "allOf"
        VTEXT_IN rcx, r8, "allOf"
        mov     edi, JK_ALL_OF
        cmp     eax, V_UNDEF
        jne     .several
        SC_GET  "items"
        cmp     eax, V_UNDEF
        jne     .array
        SC_GET  "prefixItems"
        cmp     eax, V_UNDEF
        jne     .array
        SC_GET  "pattern"
        cmp     eax, V_UNDEF
        jne     .is_string
        SC_GET  "minLength"
        cmp     eax, V_UNDEF
        jne     .is_string
        SC_GET  "maxLength"
        cmp     eax, V_UNDEF
        jne     .is_string
        call    schema_format
        test    eax, eax
        jz      .any
.is_string:
        mov     eax, JK_STRING
        ret
.object:
        call    .has_members
        jnz     .is_object
.all_of:
        SC_GET  "allOf"
        VTEXT_IN rcx, r8, "allOf"
        mov     edi, JK_ALL_OF
        cmp     eax, V_UNDEF
        jne     .several
.is_object:
        mov     eax, JK_OBJECT
        ret
.string:
        SC_GET  "allOf"
        VTEXT_IN rcx, r8, "allOf"
        mov     edi, JK_ALL_OF
        cmp     eax, V_UNDEF
        jne     .several
        jmp     .is_string
.array:
        VTEXT_IN r9, r10, "items"
        mov     [rbx+SV.key], r9
        mov     [rbx+SV.key+8], r10
        SC_GET  "items"
        cmp     eax, V_UNDEF
        jne     .items
        VTEXT_IN r9, r10, "prefixItems"
        mov     [rbx+SV.key], r9
        mov     [rbx+SV.key+8], r10
        SC_GET  "prefixItems"
.items:
        mov     edi, JK_TUPLE
        cmp     eax, V_LIST
        je      .set
        mov     edi, JK_ARRAY
        cmp     eax, V_UNDEF
        jne     .set
        mov     eax, V_BOOL             ; anything can be in it
        mov     edx, 1
        jmp     .set
.has_members:                           ; -> ZF clear: it says which members there are
        SC_GET  "properties"
        cmp     eax, V_UNDEF
        jne     .hm_ret
        SC_GET  "additionalProperties"
        cmp     eax, V_UNDEF
        je      .hm_ret
        cmp     eax, V_BOOL
        jne     .hm_ret
        cmp     edx, 1
.hm_ret:
        ret

schema_format:                          ; -> eax = the format of a text: 0 none that is known, 1 uuid, 2 date, 3 time, 4 date-time
        SC_GET  "format"
        cmp     eax, V_UNDEF
        je      .none
        cmp     eax, V_STR
        jne     .bad
        mov     rsi, rax
        VTEXT_IN rcx, r8, "date"
        call    same_text
        mov     eax, 2
        je      .ret
        VTEXT_IN rcx, r8, "time"
        call    same_text
        mov     eax, 3
        je      .ret
        VTEXT_IN rcx, r8, "date-time"
        call    same_text
        mov     eax, 4
        je      .ret
        shr     rsi, 32
        cmp     esi, 4
        jb      .none
        cmp     dword [rdx], 'uuid'
        jne     .none
        mov     eax, 1
        cmp     esi, 4
        je      .ret
        cmp     esi, 5
        jne     .none
        movzx   ecx, byte [rdx+4]
        sub     ecx, '1'
        cmp     ecx, 4
        jbe     .ret
.none:
        xor     eax, eax
.ret:
        ret
.bad:
        SC_DIE  "format must be a text"

schema_count:                           ; rax, rdx = a member of the schema rbx, r8d = the number without it -> eax
        cmp     eax, V_UNDEF
        je      .none
        cmp     eax, V_INT
        jne     .bad
        test    rdx, rdx
        js      .bad
        mov     eax, 0x7FFFFFFE
        cmp     rdx, rax
        cmovb   eax, edx
        ret
.none:
        mov     eax, r8d
        ret
.bad:
        SC_DIE  "minItems, maxItems, minLength and maxLength must be whole numbers, 0 or more"

schema_limit:                           ; rax, rdx = a number of the schema rbx, r8d = 1: round it up -> rax
        cmp     eax, V_INT
        je      .int
        cmp     eax, V_FLOAT
        jne     .bad
        push    r8
        movq    xmm0, rdx
        test    r8d, r8d
        jz      .down
        xorpd   xmm1, xmm1
        subsd   xmm1, xmm0
        movapd  xmm0, xmm1
.down:
        call    floor_d
        pop     r8
        cvttsd2si rax, xmm0
        test    r8d, r8d
        jz      .ret
        neg     rax
.ret:
        ret
.int:
        mov     rax, rdx
        ret
.bad:
        SC_DIE  "minimum and maximum must be numbers"

schema_limits:                          ; the schema rbx is a whole number -> rdi, rsi = its limits
        SC_GET  "minimum"
        mov     r8d, 1
        cmp     eax, V_UNDEF
        jne     .least
        SC_GET  "exclusiveMinimum"
        xor     r8d, r8d
        cmp     eax, V_UNDEF
        jne     .above
        mov     rax, SC_MIN
        jmp     .least_set
.least:
        call    schema_limit
        jmp     .least_set
.above:
        call    schema_limit
        inc     rax
.least_set:
        push    rax
        SC_GET  "maximum"
        xor     r8d, r8d
        cmp     eax, V_UNDEF
        jne     .most
        SC_GET  "exclusiveMaximum"
        mov     r8d, 1
        cmp     eax, V_UNDEF
        jne     .below
        mov     rax, SC_MIN
        dec     rax
        jmp     .most_set
.most:
        call    schema_limit
        jmp     .most_set
.below:
        call    schema_limit
        dec     rax
.most_set:
        mov     rsi, rax
        pop     rdi
        ret

; ---- references ------------------------------------------------------

schema_target:                          ; rsi, rdx = "#/a/b", rbx = who asks -> rax, rdx = that part of the schema
        SAVE    r12, r13, r14, r15
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        add     r13, rdx                ; the end
        add     r12, 2
        mov     r14, [sc_root]
        mov     r15, [sc_root+8]
.next:
        mov     rdx, r12                ; one name
.name:
        cmp     r12, r13
        jae     .is_name
        cmp     byte [r12], '/'
        je      .is_name
        inc     r12
        jmp     .name
.is_name:
        mov     rsi, r12
        sub     rsi, rdx
        shl     rsi, 32
        or      rsi, V_STR
        cmp     r14d, V_LIST
        je      .list
        cmp     r14d, V_DICT
        jne     .none
        mov     rdi, r15
        call    dict_get
        cmp     eax, V_UNDEF
        je      .none
.found:
        mov     r14, rax
        mov     r15, rdx
        cmp     r12, r13
        jae     .done
        inc     r12
        jmp     .next
.done:
        mov     rax, r14
        mov     rdx, r15
        RESTORE r12, r13, r14, r15
        ret
.list:
        mov     rdi, rdx
        push    rsi
        push    rdx
        mov     rsi, r12
        call    read_number
        pop     r8
        pop     r9
        cmp     eax, V_INT
        jne     .none
        mov     ecx, [r15+LS.n]
        cmp     rdx, rcx
        jae     .none
        shl     rdx, 4
        add     rdx, [r15+LS.at]
        mov     rax, [rdx]
        mov     rdx, [rdx+8]
        jmp     .found
.none:
        call    schema_blame
        PRINT   "there is nothing at "
        mov     rdi, [rbx+SV.pay+8]
        mov     esi, [rbx+SV.pay+4]
        call    out_str
        jmp     fail_end

; ---- a schema and all that is in it ----------------------------------

name_empty:                             ; rbx = SV -> ZF set: it has no name, it is the whole
        cmp     dword [rbx+SV.name+4], 0
        ret

name_under:                             ; rsi, rdx = text or number -> rax, rdx = the name of the schema rbx, - and this
        SAVE    r12, r13
        mov     r12, rsi
        mov     r13, rdx
        SB_BEGIN
        call    name_empty
        je      .name
        mov     rsi, [rbx+SV.name]
        mov     rdx, [rbx+SV.name+8]
        call    put_val
        PUT     "-"
.name:
        cmp     r12d, V_INT
        je      .number
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        jmp     .end
.number:
        mov     rdi, r13
        call    put_int
.end:
        SB_END
        RESTORE r12, r13
        ret

own_rule:                               ; rax, rdx = text: this is the rule of the schema rbx -> rax, rdx = its name
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [rbx+SV.rule]
        mov     rdx, [rbx+SV.rule+8]
        jmp     rule_add

; OWN_BASIC "name"   the schema rbx is one of the basic rules
%macro OWN_BASIC 1
        VTEXT_IN rcx, r8, %1
        jmp     own_basic
%endmacro
own_basic:                              ; only the whole gets its own name for that
        mov     rsi, rcx
        mov     rdx, r8
        SAVE    rcx, r8
        VTEXT_IN rcx, r8, "root"
        mov     rsi, [rbx+SV.rule]
        mov     rdx, [rbx+SV.rule+8]
        call    same_text
        RESTORE rcx, r8
        je      basic
        mov     rsi, rcx
        mov     rdx, r8
        jmp     basic

; rsi, rdx = schema, rcx, r8 = the beginning of the names of its rules, "" = none
; -> rax, rdx = the name of the rule that stands for it
schema_visit:
        SAVE    rbx, rbp, r12, r13, r14, r15
        SAVE    rcx, r8
        call    schema_new
        mov     rbx, rax
        RESTORE rcx, r8
        mov     [rbx+SV.name], rcx
        mov     [rbx+SV.name+8], r8
        inc     dword [sc_deep]
        cmp     dword [sc_deep], SC_DEEP
        ja      .too_deep
        ; its own rule: names of the basic rules and root are taken
        VTEXT_IN rsi, rdx, "root"
        call    name_empty
        je      .rule_name
        call    same_text               ; rcx, r8 = the name
        je      .taken
        mov     rsi, rcx
        mov     rdx, r8
        call    basic_find
        test    rax, rax
        jz      .rule_name
.taken:
        SB_BEGIN
        mov     rsi, [rbx+SV.name]
        mov     rdx, [rbx+SV.name+8]
        call    put_val
        PUT     "-"
        SB_END
        mov     rsi, rax
.rule_name:
        mov     [rbx+SV.rule], rsi
        mov     [rbx+SV.rule+8], rdx
        call    schema_kind
        lea     rcx, [.kinds]
        mov     eax, [rcx+rax*4]
        lea     rcx, [image_base]
        add     rax, rcx
        mov     r12, [rbx+SV.pay]
        mov     r13, [rbx+SV.pay+8]
        call    rax
        dec     dword [sc_deep]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.too_deep:
        SC_DIE  "there are too many schemas inside of schemas"

section .rdata
        align   4, db 0
.kinds:         dd visit_any, visit_ref, visit_one_of, visit_one_of, visit_all_of, visit_const, visit_enum, visit_null
                dd visit_boolean, visit_number, visit_integer, visit_string, visit_array, visit_tuple, visit_object
section .text

; Each of these: rbx = SV, r12, r13 = SV.pay -> rax, rdx = the name of its rule.  They need not keep rbp and r12-r15

visit_any:
        BASIC_RULE "value"
        jmp     own_rule
visit_null:
        OWN_BASIC "null"
visit_boolean:
        OWN_BASIC "boolean"
visit_number:
        OWN_BASIC "number"

visit_const:
        SB_BEGIN
        mov     rsi, r12
        mov     rdx, r13
        call    put_const
        SB_END
        jmp     own_rule

visit_enum:
        SB_BEGIN
        PUT     "("
        mov     r14, [r13+LS.at]
        mov     r15d, [r13+LS.n]
.next:
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        call    put_const
        add     r14, 16
        dec     r15d
        jz      .end
        PUT     " | "
        jmp     .next
.end:
        PUT     ")"
        SB_END
        jmp     own_rule

visit_ref:
        SB_BEGIN
        mov     rsi, [sc_refs]
        mov     rdx, [sc_refs+8]
        call    put_val
        PUT     "ref"
        mov     rsi, r12
        mov     rdx, r13
        mov     rax, 1 << 32            ; without the #
        sub     rsi, rax
        inc     rdx
        call    rule_name_of
        mov     rsi, rax
        call    put_val
        SB_END
        mov     r14, rax
        mov     r15, rdx
        mov     rdi, [sc_rules]
        mov     rsi, r14
        mov     rdx, r15
        call    dict_find
        test    rax, rax
        jnz     .known
        mov     rdi, [sc_busy]          ; a schema that contains itself: its rule will be there
        mov     rsi, r12
        mov     rdx, r13
        call    dict_find
        test    rax, rax
        jnz     .known
        mov     rcx, r12
        mov     r8, r13
        call    dict_set
        mov     rsi, r12
        mov     rdx, r13
        call    schema_target
        mov     [sc_where], r12
        mov     [sc_where+8], r13
        mov     rsi, rax
        mov     rcx, r14
        mov     r8, r15
        call    schema_visit
        mov     r14, rax
        mov     r15, rdx
        mov     rdi, [sc_busy]
        mov     rsi, r12
        mov     rdx, r13
        call    dict_drop
.known:
        mov     rax, r14
        mov     rdx, r15
        jmp     own_rule

visit_one_of:                           ; one of several schemas, or the same schema with one of several types
        SB_BEGIN
        xor     r14d, r14d
.next:
        test    r14d, r14d
        jz      .first
        PUT     " | "
.first:
        mov     rsi, [rbx+SV.key]
        mov     rdx, [rbx+SV.key+8]
        mov     ecx, V_INT
        mov     r8d, r14d
        call    where_part
        SB_BEGIN
        call    name_empty
        je      .no_name
        mov     rsi, [rbx+SV.name]
        mov     rdx, [rbx+SV.name+8]
        call    put_val
        PUT     "-"
        jmp     .number
.no_name:
        PUT     "alternative-"
.number:
        mov     edi, r14d
        call    put_int
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        mov     eax, r14d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        push    rcx
        mov     r15, r8
        VTEXT_IN rcx, r8, "type"
        mov     rax, [rbx+SV.key]
        cmp     rax, rcx                ; oneOf and anyOf are longer
        pop     rcx
        mov     r8, r15
        jne     .schema
        mov     [sc_type], rsi
        mov     [sc_type+8], rdx
        mov     rsi, [rbx+SV.schema]
        mov     rdx, [rbx+SV.schema+8]
.schema:
        call    schema_visit
        mov     rsi, rax
        call    put_val
        inc     r14d
        cmp     r14d, [r13+LS.n]
        jb      .next
        SB_END
        jmp     own_rule

visit_tuple:
        SB_BEGIN
        PUT     '"[" space '
        xor     r14d, r14d
.next:
        cmp     r14d, [r13+LS.n]
        jae     .end
        test    r14d, r14d
        jz      .first
        PUT     ' "," space '
.first:
        mov     rsi, [rbx+SV.key]
        mov     rdx, [rbx+SV.key+8]
        mov     ecx, V_INT
        mov     r8d, r14d
        call    where_part
        SB_BEGIN
        VTEXT_IN rsi, rdx, "tuple-"
        call    name_under
        mov     rsi, rax
        call    put_val
        mov     edi, r14d
        call    put_int
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        mov     eax, r14d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        call    schema_visit
        mov     rsi, rax
        call    put_val
        inc     r14d
        jmp     .next
.end:
        PUT     ' space "]"'
        SB_END
        jmp     own_rule

visit_array:                            ; r12, r13 = the schema of its items
        mov     rsi, [rbx+SV.key]
        mov     rdx, [rbx+SV.key+8]
        xor     ecx, ecx
        call    where_part
        mov     rsi, r12
        mov     rdx, r13
        call    schema_new
        push    rbx
        mov     rbx, rax
        call    schema_kind
        pop     rbx
        mov     ebp, eax
        SC_GET  "minItems"
        xor     r8d, r8d
        call    schema_count
        mov     r14d, eax
        SC_GET  "maxItems"
        mov     r8d, -1
        call    schema_count
        mov     r15d, eax
        mov     eax, ebp                ; anything, and any number of them?
        or      eax, r14d
        jnz     .items
        cmp     r15d, -1
        jne     .items
        OWN_BASIC "array"
.items:
        mov     rsi, [rbx+SV.key]       ; the place has been used up
        mov     rdx, [rbx+SV.key+8]
        xor     ecx, ecx
        call    where_part
        VTEXT_IN rsi, rdx, "item"
        call    name_under
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, r12
        mov     rdx, r13
        call    schema_visit
        mov     r12d, r14d
        mov     r13d, r15d
        mov     r14, rax
        mov     r15, rdx
        SB_BEGIN
        PUT     '"[" space '
        mov     rsi, r14
        mov     rdx, r15
        call    put_list
        PUT     ' space "]"'
        SB_END
        jmp     own_rule

visit_integer:
        call    schema_limits
        mov     rax, SC_MIN
        mov     rcx, rax
        dec     rcx
        cmp     rdi, rax
        jne     .limits
        cmp     rsi, rcx
        jne     .limits
        OWN_BASIC "integer"
.limits:
        cmp     rdi, rsi
        jle     integers_rule
no_integers:
        SC_DIE  "no number is between these limits"
integers_rule:                          ; rdi, rsi = limits
        mov     r12, rdi
        mov     r13, rsi
        SB_BEGIN
        PUT     "("
        mov     rdi, r12
        mov     rsi, r13
        mov     edx, 16
        mov     ecx, 1
        call    put_integers
        PUT     ")"
        SB_END
        jmp     own_rule

visit_string:
        SC_GET  "pattern"
        cmp     eax, V_UNDEF
        je      .no_pattern
        cmp     eax, V_STR
        jne     .bad_pattern
        mov     rcx, rax
        shr     rcx, 32
        jnz     schema_pattern
.no_pattern:
        call    schema_format
        cmp     eax, 1
        jb      .length
        je      .uuid
        cmp     eax, 3
        jb      .date
        je      .time
        BASIC_RULE "date-time-string"
        jmp     own_rule
.date:
        BASIC_RULE "date-string"
        jmp     own_rule
.time:
        BASIC_RULE "time-string"
        jmp     own_rule
.uuid:
        OWN_BASIC "uuid"
.bad_pattern:
        SC_DIE  "pattern must be a text"
.length:
        SC_GET  "minLength"
        xor     r8d, r8d
        call    schema_count
        mov     r12d, eax
        SC_GET  "maxLength"
        mov     r8d, -1
        call    schema_count
        mov     r13d, eax
        test    r12d, r12d
        jnz     .counted
        cmp     r13d, -1
        jne     .counted
        OWN_BASIC "string"
.counted:
        BASIC_RULE "char"
        mov     r14, rax
        mov     r15, rdx
        SB_BEGIN
        PUT     '"\"" '
        mov     rsi, r14
        mov     rdx, r15
        call    put_times
        PUT     ' "\""'
        SB_END
        jmp     own_rule

; ---- objects ---------------------------------------------------------

member_add:                             ; rdi = LS, rsi, rdx = name, rcx, r8 = schema, r9d = 1: it must be there; [sc_where]
        SAVE    rcx, r8, r9
        mov     ecx, 6
        call    ls_grow
        RESTORE rcx, r8, r9
        mov     [rax+PM.name], rsi
        mov     [rax+PM.name+8], rdx
        mov     [rax+PM.schema], rcx
        mov     [rax+PM.schema+8], r8
        mov     [rax+PM.need], r9
        mov     rcx, [sc_where]
        mov     rdx, [sc_where+8]
        mov     [rax+PM.where], rcx
        mov     [rax+PM.where+8], rdx
        ret

; The members of the object rbx go into the list r14; ebp = 1: all of them must be there, 0: none, -1: those that it says
members_of:
        SAVE    r12, r13
        SC_GET  "properties"
        cmp     eax, V_UNDEF
        je      .ret
        cmp     eax, V_DICT
        jne     .bad
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
.next:
        dec     r13d
        js      .ret
        mov     rcx, [r12]
        mov     r8, [r12+8]
        VTEXT_IN rsi, rdx, "properties"
        call    where_part
        mov     r9d, ebp
        cmp     ebp, -1
        jne     .add
        ; is its name in the list "required"?
        SC_GET  "required"
        xor     r9d, r9d
        cmp     eax, V_LIST
        jne     .add
        mov     r10, [rdx+LS.at]
        mov     r11d, [rdx+LS.n]
.required:
        dec     r11d
        js      .add
        mov     rsi, [r10]
        mov     rdx, [r10+8]
        add     r10, 16
        cmp     esi, V_STR
        jne     .required
        mov     rcx, [r12]
        mov     r8, [r12+8]
        push    r9
        call    same_text
        pop     r9
        jne     .required
        inc     r9d
.add:
        mov     rdi, r14
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        mov     rcx, [r12+16]
        mov     r8, [r12+24]
        call    member_add
        add     r12, 32
        jmp     .next
.ret:
        RESTORE r12, r13
        ret
.bad:
        SC_DIE  "properties must be an object"

visit_object:
        ; what can be in it besides its members?
        VTEXT_IN rsi, rdx, "additionalProperties"
        xor     ecx, ecx
        call    where_part
        SC_GET  "additionalProperties"
        cmp     eax, V_UNDEF
        jne     .more
        SC_GET  "properties"
        cmp     eax, V_UNDEF
        jne     .no_more
.anything:
        mov     r12d, V_BOOL
        mov     r13d, 1
        jmp     .members
.no_more:
        xor     r12d, r12d
        jmp     .members
.more:
        cmp     eax, V_BOOL
        jne     .more_schema
        test    edx, edx
        jz      .no_more
        jmp     .anything
.more_schema:
        cmp     eax, V_DICT
        jne     .bad
        mov     r12, rax
        mov     r13, rdx
        mov     rsi, rax
        call    schema_new
        push    rbx
        mov     rbx, rax
        call    schema_kind
        pop     rbx
        cmp     eax, JK_ANY
        je      .anything
.members:
        call    list_new
        mov     r14, rdx
        mov     ebp, -1
        call    members_of
        cmp     dword [r14+LS.n], 0
        jne     .rule
        cmp     r12d, V_BOOL
        jne     .rule
        BASIC_RULE "object"             ; any object
        jmp     own_rule
.rule:
        call    object_rule
        jmp     own_rule
.bad:
        SC_DIE  "additionalProperties must be true, false or a schema"

; An object: r14 = LS of its members (PM), r12, r13 = the schema of all others, V_UNDEF = there are none
; -> rax, rdx = the text of its rule
object_rule:
        SAVE    rbp, r12, r13, r14, r15
        sub     rsp, 32                 ; three lists: pairs of names and rules of all members; those that must be there; the others
        mov     [rsp+24], r14
        call    dict_new
        mov     [rsp], rdx
        call    list_new
        mov     [rsp+8], rdx
        call    list_new
        mov     [rsp+16], rdx
        xor     r15d, r15d
.member:
        mov     r14, [rsp+24]
        cmp     r15d, [r14+LS.n]
        jae     .members_done
        mov     ebp, r15d
        shl     rbp, 6
        add     rbp, [r14+LS.at]        ; PM
        mov     rsi, [rbp+PM.name]
        mov     rdx, [rbp+PM.name+8]
        call    name_under
        push    rax
        push    rdx
        mov     rcx, [rbp+PM.where]
        mov     r8, [rbp+PM.where+8]
        mov     [sc_where], rcx
        mov     [sc_where+8], r8
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [rbp+PM.schema]
        mov     rdx, [rbp+PM.schema+8]
        call    schema_visit
        mov     r14, rax                ; the rule of its value
        mov     r8, rdx
        pop     rdx
        pop     rsi
        push    r8
        SB_BEGIN                        ; its name in front of it: another rule
        call    put_val
        PUT     "-kv"
        SB_END
        pop     r8
        push    rax
        push    rdx
        push    r8
        SB_BEGIN
        SB_BEGIN
        mov     rsi, [rbp+PM.name]
        mov     rdx, [rbp+PM.name+8]
        call    json_text
        SB_END
        mov     rsi, rax
        call    put_literal
        PUT     ' space ":" space '
        mov     rsi, r14
        mov     rdx, [rsp+24]           ; r8, under what SB_BEGIN keeps
        call    put_val
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        pop     rax
        pop     rdx
        pop     rsi
        call    rule_add
        mov     rcx, rax
        mov     r8, rdx
        mov     rdi, [rsp]
        mov     rsi, [rbp+PM.name]
        mov     rdx, [rbp+PM.name+8]
        call    dict_set
        mov     rdi, [rsp+8]
        cmp     qword [rbp+PM.need], 0
        jne     .list
        mov     rdi, [rsp+16]
.list:
        mov     rsi, [rbp+PM.name]
        mov     rdx, [rbp+PM.name+8]
        call    list_add
        inc     r15d
        jmp     .member
.members_done:
        cmp     r12d, V_UNDEF
        je      .lists
        ; all others: the rule of their values
        cmp     r12d, V_BOOL
        jne     .other_schema
        BASIC_RULE "value"
        jmp     .other_value
.other_schema:
        VTEXT_IN rsi, rdx, "additionalProperties"
        xor     ecx, ecx
        call    where_part
        VTEXT_IN rsi, rdx, "additional-value"
        call    name_under
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, r12
        mov     rdx, r13
        call    schema_visit
.other_value:
        mov     r12, rax
        mov     r13, rdx
        ;       and of their names: none of those above
        mov     r14, [rsp+24]
        cmp     dword [r14+LS.n], 0
        jne     .other_names
        BASIC_RULE "string"
        jmp     .other_name
.other_names:
        call    other_names
        mov     rcx, rax
        mov     r8, rdx
        SAVE    rcx, r8
        VTEXT_IN rsi, rdx, "additional-k"
        call    name_under
        mov     rsi, rax
        RESTORE rcx, r8
        call    rule_add
.other_name:
        mov     r14, rax
        mov     r15, rdx
        SB_BEGIN
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        PUT     ' ":" space '
        mov     rsi, r12
        mov     rdx, r13
        call    put_val
        SB_END
        mov     rcx, rax
        mov     r8, rdx
        SAVE    rcx, r8
        VTEXT_IN rsi, rdx, "additional-kv"
        call    name_under
        mov     rsi, rax
        RESTORE rcx, r8
        call    rule_add
        mov     rcx, rax
        mov     r8, rdx
        mov     rdi, [rsp]
        VTEXT_IN rsi, rdx, "*"
        call    dict_set
        mov     rdi, [rsp+16]
        VTEXT_IN rsi, rdx, "*"
        call    list_add
.lists:
        mov     rbp, [rsp]              ; the rules by name
        mov     r12, [rsp+8]
        mov     r13, [rsp+16]
        mov     eax, [r12+LS.n]
        or      eax, [r13+LS.n]
        jnz     .some
        VTEXT   '"{" space "}"'
        jmp     .ret
.some:
        SB_BEGIN
        PUT     '"{" space '
        xor     r14d, r14d
.need:
        cmp     r14d, [r12+LS.n]
        jae     .needed
        test    r14d, r14d
        jz      .need_first
        PUT     ' "," space '
.need_first:
        mov     rdi, r12
        call    .rule_of
        call    put_val
        inc     r14d
        jmp     .need
.needed:
        cmp     dword [r13+LS.n], 0
        je      .close
        PUT     " ("
        cmp     dword [r12+LS.n], 0
        je      .may_begin
        PUT     ' "," space ( '
.may_begin:
        xor     r14d, r14d
.may:
        test    r14d, r14d
        jz      .may_first
        PUT     " | "
.may_first:
        mov     edi, r14d
        xor     esi, esi
        call    object_rest
        mov     rsi, rax
        call    put_val
        inc     r14d
        cmp     r14d, [r13+LS.n]
        jb      .may
        cmp     dword [r12+LS.n], 0
        je      .may_end
        PUT     " )"
.may_end:
        PUT     " )?"
.close:
        PUT     ' space "}"'
        SB_END
.ret:
        add     rsp, 32
        RESTORE rbp, r12, r13, r14, r15
        ret
.rule_of:                               ; number r14d of the names rdi -> rsi, rdx = its rule
        mov     eax, r14d
        shl     rax, 4
        add     rax, [rdi+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     rdi, rbp
        call    dict_get
        mov     rsi, rax
        ret

; The members that need not be there, from number edi on, esi = 1: the first one can be missing, too.
; rbp = the rules by name, r13 = names -> rax, rdx = text
object_rest:
        SAVE    r12, r14, r15
        mov     r12d, esi
        mov     r14d, edi
        mov     rdi, r13
        call    object_rule.rule_of
        SAVE    rsi, rdx
        mov     r15d, r14d
        shl     r15, 4
        add     r15, [r13+LS.at]        ; its name
        SB_BEGIN
        test    r12d, r12d
        jnz     .may
        mov     rsi, [rsp+32]
        mov     rdx, [rsp+24]
        call    put_val
        call    .others
        jne     .rest
        PUT     " "
        call    .comma
        PUT     "*"
        jmp     .rest
.may:
        call    .comma
        mov     edi, '?'
        call    .others
        jne     .sign
        mov     edi, '*'
.sign:
        call    put_char
.rest:
        lea     eax, [r14+1]
        cmp     eax, [r13+LS.n]
        jae     .end
        PUT     " "
        lea     edi, [r14+1]
        mov     esi, 1
        call    object_rest
        mov     rcx, rax
        mov     r8, rdx
        SAVE    rcx, r8
        SB_BEGIN
        mov     rsi, [r15]
        mov     rdx, [r15+8]
        call    name_under
        mov     rsi, rax
        call    put_val
        PUT     "-rest"
        SB_END
        mov     rsi, rax
        RESTORE rcx, r8
        call    rule_add
        mov     rsi, rax
        call    put_val
.end:
        SB_END
        add     rsp, 16
        RESTORE r12, r14, r15
        ret
.others:                                ; ZF set: this one stands for all other names.  edi kept
        cmp     dword [r15+VAL.len], 1
        jne     .o_ret
        mov     rax, [r15+VAL.v]
        cmp     byte [rax], '*'
.o_ret:
        ret
.comma:
        PUT     '( "," space '
        mov     rsi, [rsp+40]
        mov     rdx, [rsp+32]
        call    put_val
        PUT     " )"
        ret

; The names of others: any text but the names in the list r14 (PM) -> rax, rdx = text of the rule
other_names:
        SAVE    rbx, rbp, r12, r13, r15
        BASIC_RULE "char"
        ; the names in order
        call    list_new
        mov     r15, rdx
        xor     r12d, r12d
.copy:
        mov     eax, r12d
        shl     rax, 6
        add     rax, [r14+LS.at]
        mov     rsi, [rax+PM.name]
        mov     rdx, [rax+PM.name+8]
        mov     rdi, r15
        call    list_add
        mov     r13, [r15+LS.at]
        mov     ecx, r12d
        shl     rcx, 4
.sink:
        test    ecx, ecx
        jz      .sunk
        lea     rdi, [r13+rcx]
        call    .below                  ; is it smaller than the one before it?
        jae     .sunk
        movups  xmm0, [rdi]
        movups  xmm1, [rdi-16]
        movups  [rdi], xmm1
        movups  [rdi-16], xmm0
        sub     ecx, 16
        jmp     .sink
.sunk:
        inc     r12d
        cmp     r12d, [r14+LS.n]
        jb      .copy
        SB_BEGIN
        PUT     '["] ( '
        xor     edi, edi
        mov     esi, [r15+LS.n]
        xor     edx, edx
        call    .level
        PUT     " )"
        mov     rax, [r15+LS.at]
        cmp     dword [rax+VAL.len], 0  ; "" is a name, too?
        je      .no_empty
        PUT     "?"
.no_empty:
        PUT     ' ["]'
        SB_END
        RESTORE rbx, rbp, r12, r13, r15
        ret

; What can come after edx bytes that the names edi ... esi - 1 have in common
.level:
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebx, edi
        mov     ebp, esi
        mov     r12d, edx
        cmp     edx, 1024
        ja      .too_long
        sub     rsp, 16
        call    list_new
        mov     [rsp], rdx              ; the characters that names go on with here
        mov     dword [rsp+8], 0        ; 1 = there are some
.name:
        cmp     ebx, ebp
        jae     .names_done
        call    .char_at                ; -> eax = bytes of its next character, r8 = where it is
        test    eax, eax
        jz      .name_next              ; it ends here
        mov     r13, r8
        mov     r14d, eax
        cmp     dword [rsp+8], 0
        je      .first
        PUT     " | "
.first:
        mov     dword [rsp+8], 1
        PUT     "["
        call    .put_sign
        PUT     "]"
        mov     rdi, [rsp]
        mov     rsi, r14
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    list_add
        ; all names that go on with the same one
        mov     esi, ebx
.same:
        inc     esi
        cmp     esi, ebp
        jae     .group
        push    rbx
        push    rsi
        mov     ebx, esi
        call    .char_at
        pop     rsi
        pop     rbx
        cmp     eax, r14d
        jne     .group
        mov     ecx, r14d
        push    rsi
        mov     rsi, r8
        mov     rdi, r13
        repe    cmpsb
        pop     rsi
        je      .same
.group:
        ; does any of them have more?
        mov     edi, ebx
        mov     ebx, esi                ; the next group
        lea     eax, [rsi-1]            ; the last one of a group is the longest or as long as the others
        push    rdi
        push    rsi
        push    rbx
        mov     ebx, eax
        lea     eax, [r12+r14]
        push    r12
        mov     r12d, eax
        call    .char_at
        pop     r12
        pop     rbx
        pop     rsi
        pop     rdi
        test    eax, eax
        jz      .leaf
        SAVE    rdi, rsi
        PUT     " ("
        RESTORE rdi, rsi
        lea     edx, [r12+r14]
        call    .level
        PUT     ")"
        jmp     .name
.leaf:
        PUT     " char+"
        jmp     .name
.name_next:
        inc     ebx
        jmp     .name
.names_done:
        cmp     dword [rsp+8], 0
        je      .level_done
        PUT     ' | [^"'
        mov     rbx, [rsp]
        xor     ebp, ebp
.reject:
        cmp     ebp, [rbx+LS.n]
        jae     .rejected
        mov     eax, ebp
        shl     rax, 4
        add     rax, [rbx+LS.at]
        mov     r14d, [rax+VAL.len]
        mov     r13, [rax+VAL.v]
        call    .put_sign
        inc     ebp
        jmp     .reject
.rejected:
        PUT     "] char*"
.level_done:
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13, r14
        ret
.too_long:
        DIE     "the JSON schema has a name that is too long"
.char_at:                               ; the character of the name ebx after r12d bytes -> r8 = address, eax = bytes, 0 = there is none
        mov     eax, ebx
        shl     rax, 4
        add     rax, [r15+LS.at]
        mov     ecx, [rax+VAL.len]
        mov     r8, [rax+VAL.v]
        xor     eax, eax
        sub     ecx, r12d
        jbe     .ca_ret
        mov     r9d, r12d
        add     r8, r9
        inc     eax
.ca_more:
        cmp     eax, ecx
        jae     .ca_ret
        mov     r9b, [r8+rax]
        and     r9b, 0xC0
        cmp     r9b, 0x80
        jne     .ca_ret
        inc     eax
        jmp     .ca_more
.ca_ret:
        ret
.put_sign:                              ; the character r13, r14d inside of [ ]
        movzx   edi, byte [r13]
        cmp     edi, '\'
        je      .ps_escape
        cmp     edi, ']'
        je      .ps_escape
        cmp     edi, '['
        je      .ps_escape
        cmp     edi, '-'
        je      .ps_escape
        cmp     edi, '^'
        jne     .ps_put
        PUT     "\x5E"
        ret
.ps_escape:
        mov     edi, '\'
        call    put_char
.ps_put:
        mov     rdi, r13
        mov     esi, r14d
        jmp     put
.below:                                 ; the text at rdi and the one before it -> CF set: it is smaller.  rcx, rdi kept
        SAVE    rcx, rdi
        mov     r8d, [rdi+VAL.len]
        mov     r9d, [rdi-16+VAL.len]
        mov     rsi, [rdi+VAL.v]
        mov     rdi, [rdi-16+VAL.v]
        mov     ecx, r8d
        cmp     ecx, r9d
        cmova   ecx, r9d
        test    ecx, ecx
        jz      .b_length
        repe    cmpsb
        jne     .b_ret
.b_length:
        cmp     r8d, r9d
.b_ret:
        RESTORE rcx, rdi
        ret

; ---- several schemas at once -----------------------------------------

struc ALO
  .members      resq 1                  ; LS of PM
  .values       resq 1                  ; LS: the rule of a value, and how many lists have it
  .leaves       resq 1                  ; LS of SV
  .deep         resq 1
endstruc

visit_all_of:                           ; r13 = LS of the schemas
        mov     edi, ALO_size
        call    ar_alloc
        mov     r12, rax
        call    list_new
        mov     [r12+ALO.members], rdx
        call    dict_new
        mov     [r12+ALO.values], rdx
        call    list_new
        mov     [r12+ALO.leaves], rdx
        xor     r15d, r15d
.next:
        cmp     r15d, [r13+LS.n]
        jae     .all
        mov     rsi, [rbx+SV.key]
        mov     rdx, [rbx+SV.key+8]
        mov     ecx, V_INT
        mov     r8d, r15d
        call    where_part
        mov     eax, r15d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        mov     edi, 1
        call    .component
        inc     r15d
        jmp     .next
.all:
        ; values that all of them have
        mov     r14, [r12+ALO.values]
        cmp     dword [r14+LS.n], 0
        je      .no_values
        mov     rdx, r14
        push    r12
        mov     r12d, [r14+LS.n]
        call    dict_sorted
        pop     r12
        mov     rbp, rax
        mov     r14d, [r14+LS.n]
        xor     r15d, r15d
        SB_BEGIN
        PUT     "("
.value:
        mov     eax, [r13+LS.n]
        cmp     [rbp+24], rax
        jne     .value_next
        test    r15d, r15d
        jz      .value_first
        PUT     " | "
.value_first:
        inc     r15d
        mov     rsi, [rbp]
        mov     rdx, [rbp+8]
        call    put_val
.value_next:
        add     rbp, 32
        dec     r14d
        jnz     .value
        PUT     ")"
        SB_END
        test    r15d, r15d
        jnz     own_rule
.no_values:
        mov     r14, [r12+ALO.members]
        cmp     dword [r14+LS.n], 0
        jne     .object
        mov     r15, [r12+ALO.leaves]
        mov     ecx, [r15+LS.n]
        test    ecx, ecx
        jz      .object
        ; all of them numbers: what fits the limits of all
        mov     rbp, [r15+LS.at]
        mov     r14d, ecx
        push    r12
        mov     r12, SC_MIN
        lea     r13, [r12-1]
        push    0                       ; 1 = whole numbers
.number:
        mov     rax, [rbp]              ; its kind
        cmp     eax, JK_NUMBER
        je      .number_next
        cmp     eax, JK_INTEGER
        jne     .no_numbers
        mov     qword [rsp], 1
        push    rbx
        mov     rbx, [rbp+8]
        call    schema_limits
        pop     rbx
        cmp     rdi, r12
        cmovg   r12, rdi
        cmp     rsi, r13
        cmovl   r13, rsi
.number_next:
        add     rbp, 16
        dec     r14d
        jnz     .number
        pop     rax
        pop     rcx
        test    eax, eax
        jz      .leaf
        cmp     r12, r13
        jg      no_integers
        mov     rdi, r12
        mov     rsi, r13
        mov     rax, SC_MIN
        mov     rcx, rax
        dec     rcx
        cmp     rdi, rax
        jne     integers_rule
        cmp     rsi, rcx
        jne     integers_rule
        OWN_BASIC "integer"
.no_numbers:
        pop     rax
        pop     r12
        jmp     .leaf
.object:
        mov     r14, [r12+ALO.members]
        call    members_once
        xor     r12d, r12d
        call    object_rule
        jmp     own_rule
.leaf:                                  ; as if only the one that says most was there
        mov     rdi, [r15+LS.at]
        mov     ecx, [r15+LS.n]
        mov     r9d, -1
.leaf_next:
        mov     r8, [rdi+8]
        mov     r8, [r8+SV.schema+8]
        mov     r8d, [r8+LS.n]
        cmp     r8d, r9d
        jle     .leaf_less
        mov     r9d, r8d
        mov     rax, [rdi+8]
.leaf_less:
        add     rdi, 16
        dec     ecx
        jnz     .leaf_next
        mov     rcx, [rax+SV.where]
        mov     rdx, [rax+SV.where+8]
        mov     [sc_where], rcx
        mov     [sc_where+8], rdx
        mov     rcx, [rax+SV.type]
        mov     rdx, [rax+SV.type+8]
        mov     [sc_type], rcx
        mov     [sc_type+8], rdx
        mov     rsi, [rax+SV.schema]
        mov     rdx, [rax+SV.schema+8]
        mov     rcx, [rbx+SV.name]
        mov     r8, [rbx+SV.name+8]
        jmp     schema_visit

; rsi, rdx = a schema, edi = 1: all of it counts, 0: it is only one of several
.component:
        SAVE    rbx, rbp, r13, r14, r15
        mov     ebp, edi
        call    schema_new
        mov     rbx, rax
        inc     qword [r12+ALO.deep]
        cmp     qword [r12+ALO.deep], SC_DEEP
        ja      .deep
        call    schema_kind
        mov     r13, [rbx+SV.pay+8]
        cmp     eax, JK_REF
        je      .c_ref
        cmp     eax, JK_OBJECT
        je      .c_object
        cmp     eax, JK_ENUM
        je      .c_enum
        cmp     eax, JK_ANY
        je      .c_done
        test    ebp, ebp
        jz      .c_done
        cmp     qword [r12+ALO.deep], 1
        jne     .c_leaf
        cmp     eax, JK_ONE_OF
        je      .c_several
        cmp     eax, JK_TYPES
        je      .c_types
.c_leaf:
        mov     esi, eax
        mov     rdi, [r12+ALO.leaves]
        mov     rdx, rbx
        call    list_add
.c_done:
        dec     qword [r12+ALO.deep]
        RESTORE rbx, rbp, r13, r14, r15
        ret
.deep:
        SC_DIE  "there are too many schemas inside of schemas"
.c_ref:
        mov     rsi, [rbx+SV.pay]
        mov     rdx, r13
        call    schema_target
        mov     rsi, rax
        mov     edi, ebp
        call    .component
        jmp     .c_done
.c_object:
        mov     r14, [r12+ALO.members]
        call    members_of
        jmp     .c_done
.c_enum:
        xor     r14d, r14d
.c_value:
        cmp     r14d, [r13+LS.n]
        jae     .c_done
        SB_BEGIN
        mov     eax, r14d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        call    put_const
        SB_END
        mov     rsi, rax
        push    rdx
        mov     rdi, [r12+ALO.values]
        call    dict_get
        mov     r8d, 1
        cmp     eax, V_INT
        jne     .c_first
        lea     r8, [rdx+1]
.c_first:
        pop     rdx
        mov     ecx, V_INT
        mov     rdi, [r12+ALO.values]
        call    dict_set
        inc     r14d
        jmp     .c_value
.c_several:                             ; one of these: nothing of it has to be there
        xor     r14d, r14d
.c_one:
        cmp     r14d, [r13+LS.n]
        jae     .c_done
        mov     rsi, [rbx+SV.key]
        mov     rdx, [rbx+SV.key+8]
        mov     ecx, V_INT
        mov     r8d, r14d
        call    where_part
        mov     eax, r14d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        xor     edi, edi
        call    .component
        inc     r14d
        jmp     .c_one
.c_types:
        xor     r14d, r14d
.c_type:
        cmp     r14d, [r13+LS.n]
        jae     .c_done
        mov     eax, r14d
        shl     rax, 4
        add     rax, [r13+LS.at]
        mov     rcx, [rax]
        mov     rdx, [rax+8]
        mov     [sc_type], rcx
        mov     [sc_type+8], rdx
        mov     rsi, [rbx+SV.schema]
        mov     rdx, [rbx+SV.schema+8]
        xor     edi, edi
        call    .component
        inc     r14d
        jmp     .c_type

members_once:                           ; r14 = LS of PM: one with the name of another goes; if one of them must be there, both must
        SAVE    rbx, r12, r13
        xor     ebx, ebx
.next:
        cmp     ebx, [r14+LS.n]
        jae     .done
        mov     r12d, ebx
        shl     r12, 6
        add     r12, [r14+LS.at]
        inc     ebx
        mov     r13d, ebx
.other:
        cmp     r13d, [r14+LS.n]
        jae     .next
        mov     r10d, r13d
        shl     r10, 6
        add     r10, [r14+LS.at]
        inc     r13d
        mov     rsi, [r12+PM.name]
        mov     rdx, [r12+PM.name+8]
        mov     rcx, [r10+PM.name]
        mov     r8, [r10+PM.name+8]
        call    same_text
        jne     .other
        mov     rax, [r10+PM.need]
        or      [r12+PM.need], rax
        dec     r13d
        mov     ecx, [r14+LS.n]         ; the others move up
        dec     ecx
        mov     [r14+LS.n], ecx
        sub     ecx, r13d
        shl     rcx, 6
        mov     rdi, r10
        lea     rsi, [r10+PM_size]
        rep     movsb
        jmp     .other
.done:
        RESTORE rbx, r12, r13
        ret

; ---- the pattern of a text -------------------------------------------
;
; A regular expression becomes a rule.  What a grammar cannot say (looking ahead, for example) makes
; the pattern as a whole useless: then any text is allowed, as in llama.cpp.
;
; The pattern is about the text, but the rule is about how it is written in JSON: there a quotation
; mark, a backslash and a new line are two characters.

; PUT_KEEP "text"   the same as PUT, rsi and rdx stay
%macro PUT_KEEP 1+
        SAVE    rsi, rdx
        PUT     %1
        RESTORE rsi, rdx
%endmacro

; PT_DIE "text"     the pattern is wrong;  PT_NO: it is all right, but no grammar can say it
%macro PT_DIE 1+
        LSTR    rdi, esi, %1
        jmp     fail_pattern
%endmacro
fail_pattern:
        SAVE    rdi, rsi
        call    fail_begin
        PRINT   "the pattern of a text is wrong: "
        RESTORE rdi, rsi
        call    out_str
        jmp     fail_end
pattern_no:
        mov     dword [sc_other], 1
        call    fail_begin
        jmp     fail_end

schema_pattern:                         ; rax, rdx = the pattern of the text rbx
        mov     rsi, rax
        mov     rcx, [sc_rules]
        mov     ecx, [rcx+LS.n]
        push    rcx
        mov     dword [sc_other], 0
        push    qword [sb_ptr]
        push    qword [sb_n]
        push    qword [sb_room]
        mov     rdi, rbx
        lea     rax, [pattern_rule]
        call    try
        pop     qword [sb_room]
        pop     qword [sb_n]
        pop     qword [sb_ptr]
        pop     r8
        test    ecx, ecx
        jnz     .ret
        cmp     dword [sc_other], 0
        je      fail_end                ; the message is there
        mov     rcx, [sc_rules]         ; its rules are not needed
        mov     [rcx+LS.n], r8d
        BASIC_RULE "string"
        jmp     own_rule
.ret:
        ret

pattern_rule:                           ; rdi = SV, rsi, rdx = pattern -> rax, rdx = the name of its rule
        mov     rbx, rdi
        shr     rsi, 32
        cmp     esi, 2
        jb      pattern_no
        cmp     byte [rdx], '^'
        jne     pattern_no
        cmp     byte [rdx+rsi-1], '$'
        jne     pattern_no
        lea     rax, [rdx+rsi-1]
        mov     [sc_to], rax
        inc     rdx
        mov     [sc_from], rdx
        call    dict_new
        mov     [sc_ids], rdx
        mov     dword [sc_round], 0
        SB_BEGIN
        PUT     '"\"" ('
        call    pattern_part
        mov     rsi, rax
        call    put_val
        PUT     ') "\""'
        SB_END
        cmp     dword [sc_round], 0
        jne     .open
        jmp     own_rule
.open:
        PT_DIE  "a bracket ) is missing"

; Everything up to the end or to the bracket ) that belongs to it -> rax, rdx = a piece of a rule
; r12 = the place in the pattern, r13 = its end, r14 = LS of the pieces (PT)
pattern_part:
        SAVE    rbp, r12, r13, r14, r15
        call    list_new
        mov     r14, rdx
        mov     r13, [sc_to]
.next:
        mov     r12, [sc_from]
        cmp     r12, r13
        jae     .end
        movzx   eax, byte [r12]
        cmp     al, '.'
        je      .dot
        cmp     al, '('
        je      .group
        cmp     al, ')'
        je      .group_end
        cmp     al, '['
        je      .class
        cmp     al, '|'
        je      .or
        cmp     al, '*'
        je      .sign
        cmp     al, '+'
        je      .sign
        cmp     al, '?'
        je      .sign
        cmp     al, '{'
        je      .times
        cmp     al, '^'
        je      pattern_no
        cmp     al, '$'
        je      pattern_no
        cmp     al, ']'
        je      pattern_no
        cmp     al, '}'
        je      pattern_no
        cmp     al, '\'
        jne     .text
        ; \d \w \s and the like are classes
        lea     rax, [r12+1]
        cmp     rax, r13
        jae     .no_escape
        mov     al, [rax]
        or      al, 0x20
        cmp     al, 'd'
        je      .class
        cmp     al, 'w'
        je      .class
        cmp     al, 's'
        je      .class
        cmp     al, 'b'
        je      pattern_no
        cmp     al, 'p'
        je      pattern_no
        cmp     al, 'k'
        je      pattern_no
        mov     al, [r12+1]
        cmp     al, '1'
        jb      .text
        cmp     al, '9'
        jbe     pattern_no              ; the text of a group once more
.text:
        call    pattern_text
        mov     r9d, 1
        jmp     .add
.dot:
        inc     r12
        mov     [sc_from], r12
        VTEXT_IN rsi, rdx, "dot"
        VTEXT_IN rcx, r8, '[^"\\\x7F\x00-\x1F] | [\\] (["\\bft] | "u" [0-9a-fA-F]{4})'
        call    rule_add
        xor     r9d, r9d
        jmp     .add
.class:
        call    pattern_class
        xor     r9d, r9d
        jmp     .add
.or:
        inc     qword [sc_from]
        VTEXT   "|"
        xor     r9d, r9d
.add:                                   ; rax, rdx = text, r9d = PT.plain
        mov     rsi, rax
        mov     rdi, r14
        mov     ecx, 5
        call    ls_grow
        mov     [rax+PT.text], rsi
        mov     [rax+PT.text+8], rdx
        mov     [rax+PT.plain], r9
        jmp     .next
.no_escape:
        PT_DIE  "there is nothing after its last backslash"

.group:
        inc     r12
        cmp     r12, r13
        jae     .group_in
        cmp     byte [r12], '?'
        jne     .group_in
        lea     rax, [r12+1]
        cmp     rax, r13
        jae     pattern_no
        cmp     byte [rax], ':'         ; the others look ahead, or have a name
        jne     pattern_no
        add     r12, 2
.group_in:
        mov     [sc_from], r12
        inc     dword [sc_round]
        cmp     dword [sc_round], SC_DEEP
        ja      pattern_no
        SB_BEGIN
        PUT     "("
        call    pattern_part
        mov     rsi, rax
        call    put_val
        PUT     ")"
        SB_END
        xor     r9d, r9d
        jmp     .add
.group_end:
        cmp     dword [sc_round], 0
        je      .no_group
        dec     dword [sc_round]
        inc     qword [sc_from]
.end:                                   ; all pieces, texts that stand together as one
        SB_BEGIN
        xor     r15d, r15d
        xor     ebp, ebp                ; 1 = a text is open
.piece:
        cmp     r15d, [r14+LS.n]
        jae     .pieces
        mov     r12d, r15d
        shl     r12, 5
        add     r12, [r14+LS.at]
        cmp     qword [r12+PT.plain], 0
        je      .rule
        test    ebp, ebp
        jnz     .piece_put
        call    .space
        mov     edi, '"'
        call    put_char
        mov     ebp, 1
        jmp     .piece_put
.rule:
        call    .close
        call    .space
.piece_put:
        mov     rsi, [r12+PT.text]
        mov     rdx, [r12+PT.text+8]
        call    put_val
        inc     r15d
        jmp     .piece
.pieces:
        call    .close
        SB_END
        RESTORE rbp, r12, r13, r14, r15
        ret
.no_group:
        PT_DIE  "there is a bracket ) too many"
.close:
        test    ebp, ebp
        jz      .close_ret
        xor     ebp, ebp
        mov     edi, '"'
        jmp     put_char
.space:
        test    r15d, r15d
        jz      .close_ret
        mov     edi, ' '
        jmp     put_char
.close_ret:
        ret

.last:                                  ; -> r15 = the piece that is repeated
        mov     r15d, [r14+LS.n]
        test    r15d, r15d
        jz      .nothing
        dec     r15d
        shl     r15, 5
        add     r15, [r14+LS.at]
        ret
.nothing:
        PT_DIE  "there is nothing to repeat"
.put_last:                              ; that piece as a part of a rule
        cmp     qword [r15+PT.plain], 0
        je      .put_text
        mov     edi, '"'
        call    put_char
        call    .put_text
        mov     edi, '"'
        jmp     put_char
.put_text:
        mov     rsi, [r15+PT.text]
        mov     rdx, [r15+PT.text+8]
        jmp     put_val

.sign:                                  ; * + ?
        movzx   ebp, al
        inc     qword [sc_from]
        call    .last
        SB_BEGIN
        call    .put_last
        mov     edi, ebp
        call    put_char
        SB_END
.repeated:
        mov     [r15+PT.text], rax
        mov     [r15+PT.text+8], rdx
        mov     qword [r15+PT.plain], 0
        mov     r12, [sc_from]          ; *? and the like: the same texts, only in another order
        cmp     r12, r13
        jae     .next
        cmp     byte [r12], '?'
        jne     .next
        inc     qword [sc_from]
        jmp     .next

.times:                                 ; {2} {2,} {2,5} {,5}
        inc     r12
        xor     ecx, ecx
        xor     edx, edx                ; digits
        call    .number
        push    rcx                     ; at least
        cmp     r12, r13
        jae     pattern_no
        mov     eax, ecx
        cmp     byte [r12], '}'
        jne     .times_two
        test    edx, edx
        jz      pattern_no
        jmp     .times_end
.times_two:
        cmp     byte [r12], ','
        jne     pattern_no
        inc     r12
        call    .number
        cmp     r12, r13
        jae     pattern_no
        cmp     byte [r12], '}'
        jne     pattern_no
        mov     eax, ecx
        test    edx, edx
        jnz     .times_end
        mov     eax, -1
.times_end:
        inc     r12
        mov     [sc_from], r12
        mov     ebp, eax                ; at most
        call    .last
        cmp     qword [r15+PT.plain], 0
        jne     .times_put
        ; a piece of a rule becomes a rule; the same piece the same rule
        mov     rdi, [sc_ids]
        mov     rsi, [r15+PT.text]
        mov     rdx, [r15+PT.text+8]
        call    dict_find
        test    rax, rax
        jnz     .times_known
        SB_BEGIN
        mov     rsi, [rbx+SV.rule]
        mov     rdx, [rbx+SV.rule+8]
        call    put_val
        PUT     "-"
        mov     rax, [sc_ids]
        mov     edi, [rax+LS.n]
        inc     edi
        call    put_int
        SB_END
        mov     rsi, rax
        mov     rcx, [r15+PT.text]
        mov     r8, [r15+PT.text+8]
        call    rule_add
        mov     rcx, rax
        mov     r8, rdx
        mov     rdi, [sc_ids]
        mov     rsi, [r15+PT.text]
        mov     rdx, [r15+PT.text+8]
        call    dict_set
        mov     rdi, [sc_ids]
        mov     rsi, [r15+PT.text]
        mov     rdx, [r15+PT.text+8]
        call    dict_find
.times_known:
        mov     rcx, [rax+16]
        mov     rdx, [rax+24]
        mov     [r15+PT.text], rcx
        mov     [r15+PT.text+8], rdx
.times_put:
        pop     rcx
        SAVE    r12, r13
        mov     r12d, ecx
        mov     r13d, ebp
        SB_BEGIN
        SB_BEGIN
        call    .put_last
        SB_END
        mov     rsi, rax
        call    put_times
        SB_END
        RESTORE r12, r13
        jmp     .repeated
.number:                                ; -> ecx = number, edx = how many digits; r12 moves on
        xor     ecx, ecx
        xor     edx, edx
.digit:
        cmp     r12, r13
        jae     .number_ret
        movzx   eax, byte [r12]
        sub     eax, '0'
        cmp     eax, 9
        ja      .number_ret
        cmp     ecx, 1000000
        ja      pattern_no
        imul    ecx, ecx, 10
        add     ecx, eax
        inc     edx
        inc     r12
        jmp     .digit
.number_ret:
        ret

; One character of the pattern at r12, r13 = the end -> eax = character; r12 moves on.  Changes rcx, rdx, rsi, r8-r11
pattern_char:
        mov     rsi, r12
        mov     rdx, r13
        call    utf8_next
        mov     r12, rsi
        cmp     eax, '\'
        je      .escape
        ret
.escape:
        cmp     r12, r13
        jae     .end
        movzx   eax, byte [r12]
        inc     r12
        mov     ecx, 2
        cmp     al, 'x'
        je      .hex
        mov     ecx, 4
        cmp     al, 'u'
        je      .hex
        cmp     al, 'n'
        je      .line
        cmp     al, 't'
        je      .tab
        cmp     al, 'r'
        je      .return
        cmp     al, 'f'
        je      .page
        cmp     al, 'v'
        je      .down
        cmp     al, '0'
        je      .zero
        cmp     al, '9'
        ja      .no_digit
        cmp     al, '1'
        jae     pattern_no
.no_digit:
        mov     ecx, eax                ; a letter that has some other meaning
        or      ecx, 0x20
        sub     ecx, 'a'
        cmp     ecx, 26
        jb      pattern_no
        cmp     al, 0x80
        jae     pattern_no
        ret
.end:
        PT_DIE  "there is nothing after its last backslash"
.line:
        mov     eax, 10
        ret
.tab:
        mov     eax, 9
        ret
.return:
        mov     eax, 13
        ret
.page:
        mov     eax, 12
        ret
.down:
        mov     eax, 11
        ret
.zero:
        xor     eax, eax
        ret
.hex:
        xor     eax, eax
.hex_digit:
        cmp     r12, r13
        jae     pattern_no
        movzx   edx, byte [r12]
        sub     edx, '0'
        cmp     edx, 9
        jbe     .hex_add
        or      edx, 0x20
        sub     edx, 'a' - '0'
        cmp     edx, 5
        ja      pattern_no
        add     edx, 10
.hex_add:
        shl     eax, 4
        or      eax, edx
        inc     r12
        dec     ecx
        jnz     .hex_digit
        ret

; Characters that stand for themselves, from r12 on.  Before * + ? { the last one is on its own
; -> rax, rdx = how they are written between the quotes of a rule
pattern_text:
        SAVE    rbx
        xor     ebx, ebx                ; how many there are
        SB_BEGIN
.next:
        cmp     r12, r13
        jae     .end
        movzx   eax, byte [r12]
        call    .is_sign
        je      .end
        cmp     al, '\'
        jne     .char
        lea     rcx, [r12+1]            ; a class like \d
        cmp     rcx, r13
        jae     .char
        mov     al, [rcx]
        cmp     al, '1'
        jb      .letter
        cmp     al, '9'
        jbe     .end
.letter:
        or      al, 0x20
        cmp     al, 'd'
        je      .end
        cmp     al, 'w'
        je      .end
        cmp     al, 's'
        je      .end
        cmp     al, 'b'
        je      .end
        cmp     al, 'p'
        je      .end
        cmp     al, 'k'
        je      .end
.char:
        push    r12
        call    pattern_char
        pop     rcx
        cmp     r12, r13                ; is it repeated?
        jae     .take
        mov     dl, [r12]
        cmp     dl, '*'
        je      .repeated
        cmp     dl, '+'
        je      .repeated
        cmp     dl, '?'
        je      .repeated
        cmp     dl, '{'
        jne     .take
.repeated:
        test    ebx, ebx
        jz      .only
        mov     r12, rcx                ; it is the next piece
        jmp     .end
.only:
        call    .put
        jmp     .end
.take:
        call    .put
        inc     ebx
        jmp     .next
.end:
        SB_END
        mov     [sc_from], r12
        RESTORE rbx
        ret
.is_sign:                               ; al = a character with a meaning? -> ZF set
        cmp     al, '|'
        je      .is_ret
        cmp     al, '.'
        je      .is_ret
        cmp     al, '('
        je      .is_ret
        cmp     al, ')'
        je      .is_ret
        cmp     al, '['
        je      .is_ret
        cmp     al, ']'
        je      .is_ret
        cmp     al, '{'
        je      .is_ret
        cmp     al, '}'
        je      .is_ret
        cmp     al, '*'
        je      .is_ret
        cmp     al, '+'
        je      .is_ret
        cmp     al, '?'
        je      .is_ret
        cmp     al, '^'
        je      .is_ret
        cmp     al, '$'
.is_ret:
        ret
.put:                                   ; eax = character: as JSON writes it, and that as a rule writes it
        cmp     eax, '"'
        je      .quote
        cmp     eax, '\'
        je      .backslash
        cmp     eax, 0x20
        jb      .control
        sub     rsp, 16
        mov     rdi, rsp
        call    utf8_put
        mov     rsi, rdi
        mov     rdi, rsp
        sub     rsi, rdi
        call    put
        add     rsp, 16
        ret
.quote:
        PUT     '\\\"'
        ret
.backslash:
        PUT     '\\\\'
        ret
.control:
        lea     rcx, [json_controls]
.control_next:
        mov     edx, [rcx]
        test    edx, edx
        jz      pattern_no              ; it has no short form
        add     rcx, 4
        cmp     dl, al
        jne     .control_next
        mov     ebx, edx
        PUT     '\\'
        movzx   edi, bh
        mov     ebx, 1
        jmp     put_char

section .rdata
        align   4, db 0
json_controls:  db 8, "b", 0, 0
                db 9, "t", 0, 0
                db 10, "n", 0, 0
                db 12, "f", 0, 0
                db 13, "r", 0, 0
                dd 0
section .text

; [a-z], [^,] or \d -> rax, rdx = a piece of a rule
pattern_class:
        SAVE    rbx, rbp, r14, r15
        mov     r14, r12                ; where it begins
        ; its characters: pairs of the first and the last one
        push    qword [gr_ranges+LS.at]
        push    qword [gr_ranges+LS.n]
        xor     eax, eax
        mov     [gr_ranges+LS.at], rax
        mov     [gr_ranges+LS.n], rax
        xor     ebx, ebx                ; 1 = all but these
        xor     ebp, ebp                ; 1 = it can be written as it is
        cmp     byte [r12], '\'
        jne     .bracket
        call    .short                  ; ZF set: it was one like \d
        jmp     .read
.bracket:
        inc     r12
        mov     ebp, 1
        cmp     r12, r13
        jae     .open
        cmp     byte [r12], '^'
        jne     .next
        inc     ebx
        inc     r12
        xor     ebp, ebp
.next:
        cmp     r12, r13
        jae     .open
        cmp     byte [r12], ']'
        je      .close
        call    .short
        je      .not_as_it_is
        cmp     byte [r12], '\'
        jne     .plain
        mov     al, [r12+1]             ; these mean the same in a rule: \\ \] \- \t \r \n
        cmp     al, ']'
        je      .plain
        cmp     al, '-'
        je      .plain
        cmp     al, '['
        je      .plain
        xor     ebp, ebp
.plain:
        call    pattern_char
        mov     esi, eax
        mov     edx, eax
        lea     rcx, [r12+1]
        cmp     rcx, r13
        jae     .one
        cmp     byte [r12], '-'
        jne     .one
        cmp     byte [r12+1], ']'
        je      .one
        push    r12
        push    rsi
        inc     r12
        call    .short_look
        je      .no_span                ; [a-\d]
        call    pattern_char
        mov     edx, eax
        pop     rsi
        pop     rcx
        jmp     .one
.no_span:
        pop     rsi
        pop     r12
        mov     edx, esi
.one:
        call    gp_range
        jmp     .next
.not_as_it_is:
        xor     ebp, ebp
        jmp     .next
.open:
        PT_DIE  "a bracket ] is missing"
.close:
        inc     r12
.read:
        mov     [sc_from], r12
        xor     edi, edi
        mov     esi, ebx
        call    gp_order                ; -> edx = the first one, r8d = how many
        mov     r15, [gr_ranges+LS.at]
        lea     r15, [r15+rdx*8]
        mov     ebx, r8d
        test    ebx, ebx
        jz      pattern_no              ; no character at all
        ; characters that JSON writes in another way?
        xor     ecx, ecx
.special:
        cmp     ecx, ebx
        jae     .special_none
        mov     eax, [r15+rcx*8]
        mov     edx, [r15+rcx*8+4]
        inc     ecx
        cmp     eax, 0x20
        jb      .rewrite
        cmp     eax, '"'
        ja      .above_quote
        cmp     edx, '"'
        jae     .rewrite
.above_quote:
        cmp     eax, '\'
        ja      .special
        cmp     edx, '\'
        jb      .special
.rewrite:
        xor     ebp, ebp
.special_none:
        SB_BEGIN
        test    ebp, ebp
        jz      .write
        mov     rdi, r14                ; as it is
        mov     rsi, [sc_from]
        sub     rsi, rdi
        call    put
        jmp     .written
.write:
        call    .write_class
.written:
        SB_END
        pop     qword [gr_ranges+LS.n]
        pop     qword [gr_ranges+LS.at]
        RESTORE rbx, rbp, r14, r15
        ret

.short_look:                            ; is there one like \d at r12? -> ZF set, al = its letter
        cmp     byte [r12], '\'
        jne     .sl_ret
        lea     rax, [r12+1]
        cmp     rax, r13
        jae     .sl_no
        mov     al, [r12+1]
        cmp     al, 'd'
        je      .sl_ret
        cmp     al, 'w'
        je      .sl_ret
        cmp     al, 's'
        je      .sl_ret
        cmp     al, 'D'
        je      .sl_ret
        cmp     al, 'W'
        je      .sl_ret
        cmp     al, 'S'
        je      .sl_ret
.sl_no:
        or      al, 1                   ; clears ZF
.sl_ret:
        ret
.short:                                 ; the same, and its characters go on the list
        call    .short_look
        jne     .sl_ret
        add     r12, 2
        lea     r8, [short_classes]
.short_find:
        movzx   ecx, byte [r8]          ; letter, how many pairs, pairs
        movzx   r9d, byte [r8+1]
        add     r8, 4
        cmp     cl, al
        je      .short_pairs
        lea     r8, [r8+r9*8]
        jmp     .short_find
.short_pairs:
        dec     r9d
        js      .short_done
        mov     esi, [r8]
        mov     edx, [r8+4]
        add     r8, 8
        call    gp_range
        jmp     .short_pairs
.short_done:
        cmp     eax, eax
        ret

; ([a-z] | "\\n"): the characters of the ranges r15, ebx of them
.write_class:
        SB_BEGIN                        ; those that are written as they are
        xor     ecx, ecx
.range:
        cmp     ecx, ebx
        jae     .ranges_done
        push    rcx
        mov     esi, [r15+rcx*8]
        mov     edx, [r15+rcx*8+4]
        cmp     esi, 0x20
        jae     .from_there
        mov     esi, 0x20
.from_there:
        mov     ecx, '"'
        call    .without
        mov     ecx, '\'
        call    .without
        call    .put_range
        pop     rcx
        inc     ecx
        jmp     .range
.ranges_done:
        SB_END
        mov     rsi, rax
        PUT_KEEP "("
        xor     ebp, ebp                ; 1 = there is something before it
        mov     rax, rsi
        shr     rax, 32
        jz      .no_plain
        inc     ebp
        PUT_KEEP "["
        call    put_val
        PUT     "]"
.no_plain:
        mov     esi, '"'
        call    .has
        jnc     .no_quote
        call    .or
        PUT     '"\\\""'
.no_quote:
        mov     esi, '\'
        call    .has
        jnc     .no_backslash
        call    .or
        PUT     '"\\\\"'
.no_backslash:
        lea     r14, [json_controls]
.control:
        movzx   esi, byte [r14]
        test    esi, esi
        jz      .controls_done
        call    .has
        jnc     .no_control
        call    .or
        PUT     '"\\'
        movzx   edi, byte [r14+1]
        call    put_char
        PUT     '"'
.no_control:
        add     r14, 4
        jmp     .control
.controls_done:
        PUT     ")"
        ret
.or:
        test    ebp, ebp
        jz      .or_first
        PUT     " | "
.or_first:
        inc     ebp
        ret
.has:                                   ; esi = character -> CF set: it is one of them
        xor     ecx, ecx
.has_next:
        cmp     ecx, ebx
        jae     .has_no
        cmp     esi, [r15+rcx*8]
        jb      .has_no
        cmp     [r15+rcx*8+4], esi
        jae     .has_yes
        inc     ecx
        jmp     .has_next
.has_yes:
        stc
        ret
.has_no:
        clc
        ret
.without:                               ; esi, edx = first and last: what lies below ecx is written, the rest stays
        cmp     esi, ecx
        ja      .w_ret
        cmp     edx, ecx
        jb      .w_ret
        SAVE    rcx, rdx
        lea     edx, [rcx-1]
        call    .put_range
        RESTORE rcx, rdx
        lea     esi, [rcx+1]
.w_ret:
        ret
.put_range:                             ; esi, edx = first and last, nothing when there are none.  esi, edx kept
        cmp     esi, edx
        ja      .w_ret
        SAVE    rsi, rdx
        mov     edi, esi
        call    .put_char
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        cmp     esi, edx
        je      .pr_done
        PUT     "-"
        mov     rdi, [rsp]
        call    .put_char
.pr_done:
        RESTORE rsi, rdx
        ret
.put_char:                              ; edi = character: letters and digits as they are, the others as numbers
        mov     al, dil
        cmp     edi, 0x80
        jae     .pc_number
        cmp     al, '-'
        je      .pc_number
        call    gp_is_word
        jc      put_char
.pc_number:
        push    rdi
        mov     ecx, 2
        cmp     edi, 0x100
        jb      .pc_byte
        mov     ecx, 4
        cmp     edi, 0x10000
        jb      .pc_word
        mov     ecx, 8
        push    rcx
        PUT     "\U"
        jmp     .pc_digits
.pc_word:
        push    rcx
        PUT     "\u"
        jmp     .pc_digits
.pc_byte:
        push    rcx
        PUT     "\x"
.pc_digits:
        pop     rcx
.pc_digit:
        dec     ecx
        js      .pc_end
        push    rcx
        mov     edi, [rsp+8]
        shl     ecx, 2
        shr     edi, cl
        and     edi, 15
        lea     rax, [hex_big]
        movzx   edi, byte [rax+rdi]
        call    put_char
        pop     rcx
        jmp     .pc_digit
.pc_end:
        pop     rdi
        ret

section .rdata
hex_big:        db "0123456789ABCDEF"
short_classes:
        db      "d", 1, 0, 0
        dd      '0', '9'
        db      "w", 4, 0, 0
        dd      '0', '9', 'A', 'Z', '_', '_', 'a', 'z'
        db      "s", 2, 0, 0
        dd      9, 13, ' ', ' '
        db      "D", 2, 0, 0
        dd      1, '0' - 1, '9' + 1, 0x10FFFF
        db      "W", 5, 0, 0
        dd      1, '0' - 1, '9' + 1, 'A' - 1, 'Z' + 1, '_' - 1, '`', '`', 'z' + 1, 0x10FFFF
        db      "S", 3, 0, 0
        dd      1, 8, 14, 31, '!', 0x10FFFF
section .text

; ---- the whole ---------------------------------------------------------

rules_begin:                            ; no rules yet, only the one for white space
        call    dict_new
        mov     [sc_rules], rdx
        call    dict_new
        mov     [sc_busy], rdx
        mov     dword [sc_deep], 0
        mov     qword [sc_type], 0
        mov     qword [sc_refs], V_STR
        call    json_compact
        VTEXT_IN rcx, r8, '| " " | "\n"{1,2} [ \t]{0,20}'
        DICT_SET [sc_rules], "space"
        ret

schema_rules:                           ; rsi, rdx = a schema, rcx, r8 = name for its rules -> rax, rdx = the name of its rule
        mov     [sc_root], rsi
        mov     [sc_root+8], rdx
        mov     r9, 1 << 32 | V_STR
        mov     [sc_where], r9
        LSTR    r9, r10d, "#"
        mov     [sc_where+8], r9
        jmp     schema_visit

rules_text:                             ; -> rax, rdx = all rules as the text of a grammar, in the order of their names
        SAVE    rbx, r12
        mov     rdx, [sc_rules]
        mov     r12d, [rdx+LS.n]
        call    dict_sorted
        mov     rbx, rax
        SB_BEGIN
.next:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    put_val
        PUT     " ::= "
        mov     rsi, [rbx+16]
        mov     rdx, [rbx+24]
        call    put_val
        PUT     10
        add     rbx, 32
        dec     r12d
        jnz     .next
        SB_END
        RESTORE rbx, r12
        ret

schema_grammar:                         ; rsi, rdx = a schema -> rax, rdx = the text of its grammar
        SAVE    rsi, rdx
        call    rules_begin
        RESTORE rsi, rdx
        mov     ecx, V_STR              ; the whole: no name
        xor     r8d, r8d
        call    schema_rules
        jmp     rules_text
