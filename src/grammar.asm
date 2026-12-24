; ======================================================================
; grammar.asm - replies in a given form
; ======================================================================
;
; A grammar says which texts are allowed, in the notation GBNF of llama.cpp:
;       root ::= "yes" | "no" | [0-9]{1,3} ("." [0-9]+)?
; It is turned into rules with alternatives, each of them a row of elements (GE).  While a
; reply is written, the places where it can be in the grammar are nodes (GN): an element, how
; often it has been there, and the node where things go on when its alternative is over.
; Equal nodes are the same node, and equal sets of them the same state (GST).  What a byte
; makes of a state is worked out once and kept in a table, so that a token costs a few looks
; into such tables, however large the grammar is.
;
; When the token that has been chosen does not fit, all those that do are found with a tree of
; the whole vocabulary (TR): what cannot begin like this is left out with everything behind it.
; Then the choice is made once more among them, as llama.cpp does it.

GE_END          equ 0                   ; elements: the end of an alternative,
GE_CHARS        equ 1                   ;   a character out of some ranges,
GE_RULE         equ 2                   ;   a rule,
GE_TIMES        equ 3                   ;   a rule several times,
GE_TOKEN        equ 4                   ;   a certain token,
GE_UNTIL        equ 5                   ;   any text up to a mark, and the mark: ~"</think>" (only here, not in llama.cpp)

struc GE
  .kind         resd 1
  .a            resd 1                  ; the rule; or the first of its ranges; or the first character of the mark
  .n            resd 1                  ; how many ranges or characters; or how often at least
  .m            resd 1                  ; how often at most, -1 = no limit; tokens: 1 = all but these
endstruc

struc GN                                ; a place in the grammar
  .at           resd 1                  ; the element that comes next
  .n            resd 1                  ; how often it has been there; characters of the mark that are there
  .up           resd 1                  ; where it goes on after this alternative, 0 = the text is complete
  .same         resd 1                  ; the next one in the same slot of the hash table
endstruc

struc GST                                ; a state
  .first        resd 1                  ; its places in gs_list, in order
  .n            resd 1
  .part         resd 1                  ; a character that is not complete yet: its bits; above bit 24 how many
                                        ;   bytes are missing, above bit 28 how many it has.  0 = there is none
  .can          resd 1                  ; GC_*
  .same         resd 1
  .hash         resd 1
                resd 2
endstruc
GC_END          equ 1                   ; the text can end here,
GC_CHARS        equ 2                   ;   go on with a character,
GC_TOKEN        equ 4                   ;   go on with a token that the grammar names

struc TR                                ; the tree of the vocabulary: a byte of some tokens
  .token        resd 1                  ; a token that ends here, -1 = none
  .over         resd 1                  ; the number of the first byte that is no part of what begins like this
  .deep         resw 1                  ; bytes before it
  .byte         resb 1
                resb 1
endstruc

GN_MAX          equ 1 << 18
GN_SLOTS        equ 1 << 18
GS_MAX          equ 1 << 14
GS_SLOTS        equ 1 << 14
GS_LIST         equ 1 << 20
GO_MAX          equ 1 << 16             ; more places in one state are too many
GR_NAMES        equ 4096                ; slots for the names of rules
GR_DEEP         equ 256                 ; brackets inside of brackets
GR_TIMES        equ 1000000             ; the largest number in {1,5}
TR_DEEP         equ 2048                ; longest token, in bytes

GR_OFF          equ 0
GR_ON           equ 1
GR_WAIT         equ 2                   ; it begins with a tool call, if there is one

section .bss
        alignb  8
gr_arena        resb AR_size
gr_lists:                               ; the grammar.  All of these are LS
gr_elems        resb LS_size            ; GE
gr_alts         resb LS_size            ; dwords: the first element of an alternative
gr_rules        resb LS_size            ; two dwords: the first alternative of a rule and how many it has, 0 = the rule is missing
gr_ranges       resb LS_size            ; two dwords: the first and the last character (or token)
gr_marks        resb LS_size            ; two dwords: a character of a mark; how much of the mark is there when the next one is wrong
gr_names        resb LS_size            ; 32 bytes: the name of a rule, a text value, and the next one in the same slot
gr_named        resb LS_size            ; two dwords: tokens that the grammar names; they do not count as text
gp_pile         resb LS_size            ; GE: alternatives that are being read
gp_alt_pile     resb LS_size
gr_lists_end:
gr_slots        resd GR_NAMES
gp_text         resq 1
gp_deep         resd 1
gr_state        resd 1                  ; where the reply is
gr_on           resd 1                  ; GR_*
gr_ready        resd 1                  ; 1 = there is a grammar for the next reply
gr_lazy         resd 1                  ; 1 = it is only for tool calls
gr_masked       resd 1                  ; 1 = sample takes only tokens that fit
gr_full         resd 1                  ; 1 = no room was left for places or states
gr_broken       resd 1                  ; 1 = even one single state has no room: this grammar is too complicated
gn_n            resd 1
gs_n            resd 1
gs_list_n       resd 1
gr_stamp        resd 1
go_n            resd 1
gr_know         resd 1                  ; the token that has been looked at last, and the state after it
gr_know_state   resd 1
gr_part         resd 1
        alignb  8
gn_at           resq 1                  ; the places
gn_slots        resq 1
gn_mark         resq 1                  ; a stamp for each of them: it is in the set already
gw_list         resq 1                  ; places that have to be looked at
go_list         resq 1                  ; places of the state that is being made
gs_at           resq 1                  ; the states
gs_step         resq 1                  ; 256 dwords for each: the state after a byte, 0 = none, -1 = not known yet
gs_slots        resq 1
gs_list         resq 1
gr_piece        resb TR_DEEP
gr_path         resd TR_DEEP + 2
section .mbss
        alignb  8
tr_at           resq 1                  ; TR: all bytes of all tokens, what begins alike stands together
tr_same         resq 1                  ; for every token: another one with the same text, -1 = none
gr_fit          resq 1                  ; a byte for every token: 1 = it fits
tr_good         resq 1                  ; a byte for every token: 1 = it is made of characters, the last one may go on in the next token
tr_good_after   resq 1                  ; ... when the token before it has ended with this part of a character:
tr_good_part    resd 1
tr_n            resd 1

section .text

; GROW ls, log2 of the bytes per item -> rax = a new item.  Changes rcx, rdi too
%macro GROW 2
        lea     rdi, [%1]
        mov     ecx, %2
        call    ls_grow
%endmacro

; GP_DIE "text"   an error in the grammar
%macro GP_DIE 1+
        LSTR    rdi, esi, %1
        jmp     gp_fail
%endmacro

gp_fail:                                ; rdi, esi = what is wrong at r12
        SAVE    rdi, rsi
        call    fail_begin
        PRINT   "the grammar has an error in line "
        mov     rcx, [gp_text]
        mov     edi, 1
.line:
        cmp     rcx, r12
        jae     .number
        cmp     byte [rcx], 10
        jne     .same
        inc     edi
.same:
        inc     rcx
        jmp     .line
.number:
        call    out_dec
        PRINT   ": "
        RESTORE rdi, rsi
        call    out_str
        cmp     byte [r12], 0
        je      .end
        PRINT   " at: "
        xor     esi, esi
.rest:
        cmp     esi, 40
        jae     .show
        cmp     byte [r12+rsi], ' '
        jb      .show
        inc     esi
        jmp     .rest
.show:
        mov     rdi, r12
        call    out_str
.end:
        jmp     fail_end

; ---- reading the notation --------------------------------------------
; r12 = the text from here on, there is a zero byte at its end; ebp = 1: inside of brackets

gp_space:                               ; edi = 1: new lines are only space, too
        mov     al, [r12]
        cmp     al, ' '
        je      .over
        cmp     al, 9
        je      .over
        cmp     al, '#'
        je      .note
        test    edi, edi
        jz      .ret
        cmp     al, 10
        je      .over
        cmp     al, 13
        jne     .ret
.over:
        inc     r12
        jmp     gp_space
.note:
        inc     r12
        mov     al, [r12]
        test    al, al
        jz      .ret
        cmp     al, 10
        je      gp_space
        cmp     al, 13
        jne     .note
        jmp     gp_space
.ret:
        ret

gp_is_word:                             ; al = character -> CF set: it can stand in a name
        mov     cl, al
        sub     cl, '0'
        cmp     cl, 10
        jb      .ret
        cmp     al, '-'
        je      .yes
        mov     cl, al
        or      cl, 0x20
        sub     cl, 'a'
        cmp     cl, 26
.ret:
        ret
.yes:
        stc
        ret

gp_name:                                ; -> rsi, rdx = the name here
        mov     rdx, r12
.next:
        mov     al, [r12]
        call    gp_is_word
        jnc     .end
        inc     r12
        jmp     .next
.end:
        mov     rsi, r12
        sub     rsi, rdx
        jz      .none
        shl     rsi, 32
        or      rsi, V_STR
        ret
.none:
        GP_DIE  "a name is missing"

gp_rule_new:                            ; -> eax = a new rule without a name; r8-r11 kept
        SAVE    rsi, rdx
        GROW    gr_names, 5
        GROW    gr_rules, 3
        xor     ecx, ecx
        mov     [rax], rcx
        mov     eax, [gr_rules+LS.n]
        dec     eax
        RESTORE rsi, rdx
        ret

gp_rule_id:                             ; rsi, rdx = name -> eax = its rule
        SAVE    rbx, r13, r14, r15
        mov     r13, rsi
        mov     r14, rdx
        mov     rdi, rdx
        shr     rsi, 32
        call    hash_str
        and     eax, GR_NAMES - 1
        lea     rbx, [gr_slots]
        lea     rbx, [rbx+rax*4]
        mov     r15d, [rbx]
.next:
        test    r15d, r15d
        jz      .new
        lea     r10d, [r15-1]
        shl     r10, 5
        add     r10, [gr_names+LS.at]
        mov     rsi, r13
        mov     rdx, r14
        mov     rcx, [r10]
        mov     r8, [r10+8]
        call    same_text
        je      .found
        mov     r15d, [r10+16]
        jmp     .next
.new:
        call    gp_rule_new
        mov     ecx, eax
        shl     rcx, 5
        add     rcx, [gr_names+LS.at]
        mov     [rcx], r13
        mov     [rcx+8], r14
        mov     edx, [rbx]
        mov     [rcx+16], edx
        lea     r15d, [rax+1]
        mov     [rbx], r15d
.found:
        lea     eax, [r15-1]
        RESTORE rbx, r13, r14, r15
        ret

gp_number:                              ; -> eax = the number here
        movzx   ecx, byte [r12]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .none
        xor     eax, eax
.next:
        imul    rax, rax, 10
        add     rax, rcx
        cmp     rax, 0x7FFFFFFF
        ja      .large
        inc     r12
        movzx   ecx, byte [r12]
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .next
        ret
.none:
        GP_DIE  "a number is missing"
.large:
        GP_DIE  "this number is too large"

gp_char:                                ; -> eax = the character here, of a text or between [ and ]
        movzx   eax, byte [r12]
        test    eax, eax
        jz      .end
        cmp     al, '\'
        je      .escape
        push    rsi
        push    rdx
        mov     rsi, r12
        lea     rdx, [r12+4]            ; behind the text there are zeros
        call    utf8_next
        mov     r12, rsi
        pop     rdx
        pop     rsi
        ret
.end:
        GP_DIE  "the text ends too early"
.escape:
        movzx   ecx, byte [r12+1]
        mov     r8d, 2
        cmp     cl, 'x'
        je      .hex
        mov     r8d, 4
        cmp     cl, 'u'
        je      .hex
        mov     r8d, 8
        cmp     cl, 'U'
        je      .hex
        mov     eax, 9
        cmp     cl, 't'
        je      .done
        mov     eax, 13
        cmp     cl, 'r'
        je      .done
        mov     eax, 10
        cmp     cl, 'n'
        je      .done
        mov     eax, ecx
        cmp     cl, '\'
        je      .done
        cmp     cl, '"'
        je      .done
        cmp     cl, '['
        je      .done
        cmp     cl, ']'
        je      .done
        cmp     cl, '-'
        je      .done
        GP_DIE  "this character does not go with a backslash"
.done:
        add     r12, 2
        ret
.hex:
        add     r12, 2
        xor     eax, eax
.digit:
        movzx   ecx, byte [r12]
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .add
        or      ecx, 0x20
        sub     ecx, 'a' - '0'
        cmp     ecx, 5
        ja      .no_hex
        add     ecx, 10
.add:
        shl     eax, 4
        or      eax, ecx
        inc     r12
        dec     r8d
        jnz     .digit
        ret
.no_hex:
        GP_DIE  "a digit 0-9 or a-f is missing"

gp_range:                               ; esi, edx = first and last character: another range
        GROW    gr_ranges, 3
        mov     [rax], esi
        mov     [rax+4], edx
        ret

gp_push:                                ; esi = kind, edx = a, r8d = n, r9d = m: an element goes on the pile
        GROW    gp_pile, 4
        mov     [rax+GE.kind], esi
        mov     [rax+GE.a], edx
        mov     [rax+GE.n], r8d
        mov     [rax+GE.m], r9d
        ret

; The ranges from number edi on are put in order, and joined where they touch; esi = 1: all characters
; but these are meant.  -> edx = number of the first one, r8d = how many
gp_order:
        SAVE    rbx, rbp, r12, r13
        mov     ebp, esi
        mov     r12d, edi
        mov     r13d, [gr_ranges+LS.n]
        mov     rbx, [gr_ranges+LS.at]
        lea     ecx, [r12+1]
.next:
        cmp     ecx, r13d
        jae     .sorted
        mov     rax, [rbx+rcx*8]
        mov     edx, ecx
.sink:
        mov     r8, [rbx+rdx*8-8]
        cmp     r8d, eax
        jbe     .sunk
        mov     [rbx+rdx*8], r8
        dec     edx
        cmp     edx, r12d
        ja      .sink
.sunk:
        mov     [rbx+rdx*8], rax
        inc     ecx
        jmp     .next
.sorted:
        mov     ecx, r12d               ; read here,
        mov     edx, r12d               ;   written there
.join:
        cmp     ecx, r13d
        jae     .joined
        mov     eax, [rbx+rcx*8]
        mov     r8d, [rbx+rcx*8+4]
        inc     ecx
        cmp     eax, r8d
        ja      .join                   ; [z-a]: nothing
        cmp     edx, r12d
        je      .separate
        mov     r9d, [rbx+rdx*8-4]
        inc     r9                      ; 64 bits: no overflow
        cmp     r9, rax
        jb      .separate
        cmp     [rbx+rdx*8-4], r8d
        jae     .join
        mov     [rbx+rdx*8-4], r8d
        jmp     .join
.separate:
        mov     [rbx+rdx*8], eax
        mov     [rbx+rdx*8+4], r8d
        inc     edx
        jmp     .join
.joined:
        mov     [gr_ranges+LS.n], edx
        test    ebp, ebp
        jz      .ret
        ; what lies between them.  New ranges, the old ones stay unused
        mov     r13d, edx
        mov     ebx, r12d
        mov     r12d, edx
        mov     ebp, 1
.gap:
        cmp     ebx, r13d
        jae     .last
        mov     rax, [gr_ranges+LS.at]
        mov     esi, ebp
        mov     edx, [rax+rbx*8]
        mov     ebp, [rax+rbx*8+4]
        inc     rbp
        inc     ebx
        cmp     esi, edx
        jae     .gap_none
        dec     edx
        call    gp_range
.gap_none:
        cmp     rbp, 0x10FFFF
        jbe     .gap
        jmp     .all
.last:
        mov     esi, ebp
        mov     edx, 0x10FFFF
        call    gp_range
.all:
        mov     edx, [gr_ranges+LS.n]
.ret:
        mov     r8d, edx
        sub     r8d, r12d
        mov     edx, r12d
        RESTORE rbx, rbp, r12, r13
        ret

; The elements on the pile from number edi on leave it and become an alternative -> eax = its first element
gp_finish:
        SAVE    rbx, r13
        mov     ebx, edi
        mov     r8d, edi
        mov     r13d, [gr_elems+LS.n]
.next:
        cmp     ebx, [gp_pile+LS.n]
        jae     .end
        mov     eax, ebx
        shl     rax, 4
        add     rax, [gp_pile+LS.at]
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        GROW    gr_elems, 4
        mov     [rax], rsi
        mov     [rax+8], rdx
        inc     ebx
        jmp     .next
.end:
        GROW    gr_elems, 4
        xor     ecx, ecx
        mov     [rax], rcx
        mov     [rax+8], rcx
        mov     [gp_pile+LS.n], r8d
        mov     eax, r13d
        RESTORE rbx, r13
        ret

; One alternative: its elements go on the pile
gp_sequence:
        SAVE    r13, r14, r15
        mov     r14d, [gp_pile+LS.n]    ; the last item begins there
.next:
        mov     al, [r12]
        cmp     al, '"'
        je      .text
        cmp     al, '['
        je      .class
        cmp     al, '('
        je      .group
        cmp     al, '.'
        je      .any
        cmp     al, '<'
        je      .token
        cmp     al, '!'
        je      .token
        cmp     al, '~'
        je      .until
        cmp     al, '*'
        je      .star
        cmp     al, '+'
        je      .plus
        cmp     al, '?'
        je      .maybe
        cmp     al, '{'
        je      .times
        call    gp_is_word
        jnc     .ret
        ; a rule
        call    gp_name
        call    gp_rule_id
        mov     r14d, [gp_pile+LS.n]
.rule:
        mov     esi, GE_RULE
        mov     edx, eax
        xor     r8d, r8d
        xor     r9d, r9d
        call    gp_push
.space:
        mov     edi, ebp
        call    gp_space
        jmp     .next
.ret:
        RESTORE r13, r14, r15
        ret

.text:                                  ; "abc"
        inc     r12
        mov     r14d, [gp_pile+LS.n]
.text_char:
        cmp     byte [r12], '"'
        je      .text_end
        call    gp_char
        mov     esi, eax
        mov     edx, eax
        call    gp_range
        mov     esi, GE_CHARS
        mov     edx, [gr_ranges+LS.n]
        dec     edx
        mov     r8d, 1
        xor     r9d, r9d
        call    gp_push
        jmp     .text_char
.text_end:
        inc     r12
        jmp     .space

.any:
        inc     r12
        mov     r14d, [gp_pile+LS.n]
        mov     esi, 1
        mov     edx, 0x10FFFF
        call    gp_range
        mov     edx, [gr_ranges+LS.n]
        dec     edx
        mov     r8d, 1
        jmp     .chars

.class:                                 ; [a-z_] or [^"]
        inc     r12
        mov     r14d, [gp_pile+LS.n]
        mov     r13d, [gr_ranges+LS.n]
        xor     r15d, r15d
        cmp     byte [r12], '^'
        jne     .class_next
        inc     r15d
        inc     r12
.class_next:
        cmp     byte [r12], ']'
        je      .class_end
        call    gp_char
        mov     esi, eax
        mov     edx, eax
        cmp     byte [r12], '-'
        jne     .class_one
        cmp     byte [r12+1], ']'
        je      .class_one
        inc     r12
        push    rsi
        call    gp_char
        pop     rsi
        mov     edx, eax
.class_one:
        call    gp_range
        jmp     .class_next
.class_end:
        inc     r12
        cmp     [gr_ranges+LS.n], r13d
        je      .space                  ; [] is nothing at all, as in llama.cpp
        mov     edi, r13d
        mov     esi, r15d
        call    gp_order
.chars:
        mov     esi, GE_CHARS
        xor     r9d, r9d
        call    gp_push
        jmp     .space

.group:                                 ; ( ... )
        inc     dword [gp_deep]
        cmp     dword [gp_deep], GR_DEEP
        ja      .too_deep
        inc     r12
        mov     edi, 1
        call    gp_space
        call    gp_rule_new
        SAVE    rbx, rbp
        mov     ebx, eax
        mov     ebp, 1
        call    gp_alternates
        mov     eax, ebx
        RESTORE rbx, rbp
        cmp     byte [r12], ')'
        jne     .no_bracket
        inc     r12
        dec     dword [gp_deep]
        mov     r14d, [gp_pile+LS.n]
        jmp     .rule
.too_deep:
        GP_DIE  "too many brackets inside of brackets"
.no_bracket:
        GP_DIE  "a bracket ) is missing"

.star:
        xor     r13d, r13d
        jmp     .no_limit
.plus:
        mov     r13d, 1
.no_limit:
        mov     r15d, -1
        jmp     .sign
.maybe:
        xor     r13d, r13d
        mov     r15d, 1
.sign:
        inc     r12
.repeat:                                ; r13d = how often at least, r15d = at most
        cmp     r14d, [gp_pile+LS.n]
        jae     .nothing
        ; what is repeated must be a rule
        mov     eax, r14d
        shl     rax, 4
        add     rax, [gp_pile+LS.at]
        cmp     dword [rax+GE.kind], GE_RULE
        jne     .new_rule
        mov     edx, [rax+GE.a]
        lea     eax, [r14+1]
        cmp     eax, [gp_pile+LS.n]
        mov     eax, edx
        jne     .new_rule
        mov     [gp_pile+LS.n], r14d
        jmp     .repeated
.new_rule:
        mov     edi, r14d
        call    gp_finish
        mov     esi, eax
        GROW    gr_alts, 2
        mov     [rax], esi
        call    gp_rule_new
        mov     rcx, [gr_rules+LS.at]
        mov     edx, [gr_alts+LS.n]
        dec     edx
        mov     [rcx+rax*8], edx
        mov     dword [rcx+rax*8+4], 1
.repeated:
        mov     esi, GE_TIMES
        mov     edx, eax
        mov     r8d, r13d
        mov     r9d, r15d
        call    gp_push
        jmp     .space
.nothing:
        GP_DIE  "there is nothing to repeat"
.times:                                 ; {2} {2,} {2,5}
        inc     r12
        mov     edi, ebp
        call    gp_space
        call    gp_number
        mov     r13d, eax
        mov     r15d, eax
        mov     edi, ebp
        call    gp_space
        cmp     byte [r12], '}'
        je      .times_end
        cmp     byte [r12], ','
        jne     .times_bad
        inc     r12
        mov     edi, ebp
        call    gp_space
        mov     r15d, -1
        cmp     byte [r12], '}'
        je      .times_end
        call    gp_number
        mov     r15d, eax
        mov     edi, ebp
        call    gp_space
        cmp     byte [r12], '}'
        jne     .times_bad
        cmp     r15d, r13d
        jb      .times_wrong
.times_end:
        cmp     r13d, GR_TIMES
        ja      .times_many
        cmp     r15d, GR_TIMES
        jbe     .sign
        mov     r15d, -1
        jmp     .sign
.times_bad:
        GP_DIE  "a bracket } is missing"
.times_wrong:
        GP_DIE  "the second number is smaller than the first one"
.times_many:
        GP_DIE  "this is repeated too often"

.token:                                 ; <think> or <[12]> or <[1,5-7]>, with ! before it: any other one
        mov     r14d, [gp_pile+LS.n]
        mov     r13d, [gr_ranges+LS.n]
        xor     r15d, r15d
        cmp     byte [r12], '!'
        jne     .token_begins
        inc     r15d
        inc     r12
        cmp     byte [r12], '<'
        jne     .no_token
.token_begins:
        cmp     byte [r12+1], '['
        je      .numbers
        mov     rdi, r12
        xor     esi, esi
.token_end:
        inc     esi
        cmp     byte [r12+rsi], 0
        je      .no_token
        cmp     byte [r12+rsi], '>'
        jne     .token_end
        inc     esi
        push    rsi
        call    vocab_find
        pop     rsi
        test    eax, eax
        js      .not_known
        add     r12, rsi
        mov     esi, eax
        mov     edx, eax
        call    gp_range
        jmp     .token_done
.numbers:
        add     r12, 2
.numbers_next:
        call    gp_number
        mov     esi, eax
        mov     edx, eax
        cmp     byte [r12], '-'
        jne     .numbers_one
        inc     r12
        push    rsi
        call    gp_number
        pop     rsi
        mov     edx, eax
        cmp     edx, esi
        jb      .times_wrong
.numbers_one:
        cmp     edx, [hp_vocab]
        jae     .not_known
        call    gp_range
        cmp     byte [r12], ','
        jne     .numbers_end
        inc     r12
        jmp     .numbers_next
.numbers_end:
        cmp     word [r12], ']>'
        jne     .no_token
        add     r12, 2
.token_done:
        mov     edi, r13d
        xor     esi, esi
        call    gp_order
        mov     esi, GE_TOKEN
        mov     r9d, r15d
        call    gp_push
        jmp     .space
.no_token:
        GP_DIE  "a token looks like <name> or <[number]>"
.not_known:
        GP_DIE  "the model does not have this token"

.until:                                 ; ~"text"
        cmp     byte [r12+1], '"'
        jne     .no_mark
        add     r12, 2
        mov     r14d, [gp_pile+LS.n]
        mov     r13d, [gr_marks+LS.n]
.until_char:
        cmp     byte [r12], '"'
        je      .until_end
        call    gp_char
        mov     esi, eax
        ; how much of the mark is there when it goes on with something else: the longest beginning
        ; of the mark that the characters so far end with
        GROW    gr_marks, 3
        mov     [rax], esi
        mov     dword [rax+4], 0
        jmp     .until_char
.until_end:
        inc     r12
        mov     r15d, [gr_marks+LS.n]
        sub     r15d, r13d
        jz      .no_mark
        mov     r8, [gr_marks+LS.at]
        lea     r8, [r8+r13*8]
        mov     ecx, 1                  ; character that gets its number
        xor     edx, edx                ; the number of the one before
.back_next:
        cmp     ecx, r15d
        jae     .back_done
        mov     eax, [r8+rcx*8]
.back:
        cmp     eax, [r8+rdx*8]
        je      .back_same
        test    edx, edx
        jz      .back_set
        mov     edx, [r8+rdx*8-4]
        jmp     .back
.back_same:
        inc     edx
.back_set:
        mov     [r8+rcx*8+4], edx
        inc     ecx
        jmp     .back_next
.back_done:
        mov     esi, GE_UNTIL
        mov     edx, r13d
        mov     r8d, r15d
        xor     r9d, r9d
        call    gp_push
        jmp     .space
.no_mark:
        GP_DIE  "after ~ the text is missing where this ends"

; All alternatives of the rule ebx
gp_alternates:
        SAVE    r13, r14, r15
        mov     r13d, [gp_alt_pile+LS.n]
.next:
        mov     r15d, [gp_pile+LS.n]
        call    gp_sequence
        mov     edi, r15d
        call    gp_finish
        mov     esi, eax
        GROW    gp_alt_pile, 2
        mov     [rax], esi
        cmp     byte [r12], '|'
        jne     .end
        inc     r12
        mov     edi, 1
        call    gp_space
        jmp     .next
.end:
        mov     r14d, [gr_alts+LS.n]
        mov     r15d, r13d
.copy:
        cmp     r15d, [gp_alt_pile+LS.n]
        jae     .copied
        mov     rax, [gp_alt_pile+LS.at]
        mov     esi, [rax+r15*4]
        GROW    gr_alts, 2
        mov     [rax], esi
        inc     r15d
        jmp     .copy
.copied:
        mov     rax, [gr_rules+LS.at]
        mov     [rax+rbx*8], r14d
        sub     r15d, r13d
        mov     [rax+rbx*8+4], r15d
        mov     [gp_alt_pile+LS.n], r13d
        RESTORE r13, r14, r15
        ret

; The next reply has to follow this grammar.  rsi, rdx = its text; an error in it is an error of the request
grammar_use:
        push    rbx
        mov     dword [gr_ready], 0
        mov     rbx, [ar_now]
        SAVE    rsi, rdx
        lea     rdi, [gr_arena]
        call    use_arena
        RESTORE rsi, rdx
        lea     rax, [grammar_read]
        call    try
        mov     [ar_now], rbx
        pop     rbx
        test    ecx, ecx
        jz      fail_end                ; the message is there
        call    grammar_begin
        cmp     dword [gr_broken], 0
        jne     .broken
        mov     dword [gr_ready], 1
        ret
.broken:
        DIE     "the grammar is too complicated"

grammar_read:                           ; rsi, rdx = text
        SAVE    rbx, rbp, r12, r13
        mov     r13, rsi
        shr     r13, 32
        mov     r12, rdx
        lea     rdi, [gr_lists]
        mov     ecx, gr_lists_end - gr_lists
        xor     eax, eax
        rep     stosb
        lea     rdi, [gr_slots]
        mov     ecx, GR_NAMES
        rep     stosd
        mov     [gp_deep], eax
        lea     rdi, [r13+16]           ; with zeros behind it
        call    ar_alloc
        mov     rdi, rax
        mov     rsi, r12
        mov     rcx, r13
        mov     r12, rax
        mov     [gp_text], rax
        rep     movsb
        mov     edi, 1
        call    gp_space
.rule:
        cmp     byte [r12], 0
        je      .all
        call    gp_name
        call    gp_rule_id
        mov     ebx, eax
        xor     edi, edi
        call    gp_space
        cmp     word [r12], '::'
        jne     .no_sign
        cmp     byte [r12+2], '='
        jne     .no_sign
        add     r12, 3
        mov     edi, 1
        call    gp_space
        xor     ebp, ebp
        call    gp_alternates
        mov     al, [r12]
        test    al, al
        jz      .all
        cmp     al, 10
        je      .line
        cmp     al, 13
        jne     .no_line
.line:
        mov     edi, 1
        call    gp_space
        jmp     .rule
.no_sign:
        GP_DIE  "::= is missing after the name of the rule"
.no_line:
        GP_DIE  "this belongs to no rule"
.all:
        mov     rsi, [gr_start]
        mov     rdx, [gr_start+8]
        cmp     esi, V_STR
        je      .start
        VTEXT_IN rsi, rdx, "root"
.start:
        call    gp_rule_id
        mov     rcx, [gr_rules+LS.at]
        cmp     dword [rcx+rax*8+4], 0
        je      .no_root
        mov     ebx, eax
        call    grammar_check
        ; the tokens that it names
        xor     r12d, r12d
.element:
        cmp     r12d, [gr_elems+LS.n]
        jae     .named
        mov     r13d, r12d
        shl     r13, 4
        add     r13, [gr_elems+LS.at]
        inc     r12d
        cmp     dword [r13+GE.kind], GE_TOKEN
        jne     .element
        xor     ebp, ebp
.token:
        cmp     ebp, [r13+GE.n]
        jae     .element
        mov     eax, [r13+GE.a]
        add     eax, ebp
        mov     rcx, [gr_ranges+LS.at]
        mov     rsi, [rcx+rax*8]
        GROW    gr_named, 3
        mov     [rax], rsi
        inc     ebp
        jmp     .token
.named:
        mov     [gr_root], ebx
        call    pools_make
        call    tree_make
        RESTORE rbx, rbp, r12, r13
        ret
.no_root:
        DIE     "the grammar has no rule with the name root"

section .bss
        alignb  8
gr_start        resb VAL_size           ; the rule that the reply begins with, V_UNDEF = root
gr_root         resd 1                  ;   and its number
section .text

; ---- is the grammar all right? ---------------------------------------

rule_print:                             ; eax = rule: its name; one without a name belongs to the one before it
.look:
        mov     ecx, eax
        shl     rcx, 5
        add     rcx, [gr_names+LS.at]
        mov     rsi, [rcx]
        shr     rsi, 32
        jnz     .show
        test    eax, eax
        jz      .show
        dec     eax
        jmp     .look
.show:
        mov     rdi, [rcx+8]
        jmp     out_str

; Every rule that is used must be there, and none may begin with itself.  What is repeated and can
; be nothing at all counts as "not at all": otherwise it could be repeated without an end
grammar_check:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     ebx, ebx
.element:
        cmp     ebx, [gr_elems+LS.n]
        jae     .complete
        mov     eax, ebx
        shl     rax, 4
        add     rax, [gr_elems+LS.at]
        inc     ebx
        mov     ecx, [rax+GE.kind]
        cmp     ecx, GE_RULE
        je      .uses
        cmp     ecx, GE_TIMES
        jne     .element
.uses:
        mov     eax, [rax+GE.a]
        mov     rcx, [gr_rules+LS.at]
        cmp     dword [rcx+rax*8+4], 0
        jne     .element
        push    rax
        call    fail_begin
        PRINT   "the grammar uses a rule that is not there: "
        pop     rax
        call    rule_print
        jmp     fail_end
.complete:
        ; which rules can be nothing at all?
        mov     edi, [gr_rules+LS.n]
        shl     rdi, 1
        call    ar_alloc
        mov     r12, rax                ; a byte for every rule: 1 = it can
        mov     r13d, [gr_rules+LS.n]
        lea     r13, [rax+r13]          ; and one for the search below
.again:
        xor     ebp, ebp                ; 1 = something new
        xor     ebx, ebx
.rule:
        cmp     ebx, [gr_rules+LS.n]
        jae     .round
        cmp     byte [r12+rbx], 0
        jne     .rule_next
        mov     rax, [gr_rules+LS.at]
        mov     r14d, [rax+rbx*8]
        mov     r15d, [rax+rbx*8+4]
.alternative:
        test    r15d, r15d
        jz      .rule_next
        dec     r15d
        mov     rax, [gr_alts+LS.at]
        mov     eax, [rax+r14*4]
        inc     r14d
.part:
        call    .can_be_nothing
        jc      .is_end
        jnz     .alternative
        inc     eax
        jmp     .part
.is_end:
        mov     byte [r12+rbx], 1
        mov     ebp, 1
.rule_next:
        inc     ebx
        jmp     .rule
.round:
        test    ebp, ebp
        jnz     .again
        ; repetitions of them
        xor     ebx, ebx
.times:
        cmp     ebx, [gr_elems+LS.n]
        jae     .times_done
        mov     eax, ebx
        shl     rax, 4
        add     rax, [gr_elems+LS.at]
        inc     ebx
        cmp     dword [rax+GE.kind], GE_TIMES
        jne     .times
        mov     ecx, [rax+GE.a]
        cmp     byte [r12+rcx], 0
        je      .times
        mov     dword [rax+GE.n], 0
        cmp     dword [rax+GE.m], 2000
        jbe     .times
        mov     dword [rax+GE.m], -1
        jmp     .times
.times_done:
        ; does a rule begin with itself?  A pile of: rule, number of the alternative, element or -1
        mov     edi, [gr_rules+LS.n]
        lea     rdi, [rdi+rdi*2]
        shl     rdi, 2
        call    ar_alloc
        mov     r14, rax
        xor     ebx, ebx
.search:
        cmp     ebx, [gr_rules+LS.n]
        jae     .good
        mov     eax, ebx
        inc     ebx
        cmp     byte [r13+rax], 0
        jne     .search
        mov     r15, r14
        call    .enter
.top:
        cmp     r15, r14
        jbe     .search
        mov     eax, [r15-4]
        cmp     eax, -1
        jne     .at_element
        mov     ecx, [r15-12]
        mov     rdx, [gr_rules+LS.at]
        mov     esi, [r15-8]
        cmp     esi, [rdx+rcx*8+4]
        jae     .leave
        inc     dword [r15-8]
        add     esi, [rdx+rcx*8]
        mov     rax, [gr_alts+LS.at]
        mov     eax, [rax+rsi*4]
        mov     [r15-4], eax
        jmp     .top
.leave:
        mov     byte [r13+rcx], 2       ; this one is all right
        sub     r15, 12
        jmp     .top
.at_element:
        mov     edx, eax
        shl     rdx, 4
        add     rdx, [gr_elems+LS.at]
        call    .can_be_nothing         ; eax kept
        mov     ecx, -1
        jc      .go_on                  ; the end of the alternative
        lea     r8d, [rax+1]
        cmovz   ecx, r8d                ; what follows can be the beginning, too
.go_on:
        mov     [r15-4], ecx
        mov     ecx, [rdx+GE.kind]
        cmp     ecx, GE_RULE
        je      .begins
        cmp     ecx, GE_TIMES
        jne     .top
.begins:
        mov     eax, [rdx+GE.a]
        cmp     byte [r13+rax], 1
        je      .itself
        ja      .top
        call    .enter
        jmp     .top
.enter:                                 ; eax = rule
        mov     byte [r13+rax], 1       ; it is on the pile
        mov     [r15], eax
        mov     dword [r15+4], 0
        mov     dword [r15+8], -1
        add     r15, 12
        ret
.itself:
        push    rax
        call    fail_begin
        PRINT   "the grammar has a rule that begins with itself, which is not possible: "
        pop     rax
        call    rule_print
        jmp     fail_end
.good:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.can_be_nothing:                        ; eax = element -> CF: it is the end; ZF: it can be nothing.  eax, rdx kept
        mov     ecx, eax
        shl     rcx, 4
        add     rcx, [gr_elems+LS.at]
        mov     r8d, [rcx+GE.kind]
        test    r8d, r8d
        jz      .cn_end
        cmp     r8d, GE_RULE
        je      .cn_rule
        cmp     r8d, GE_TIMES
        jne     .cn_no
        cmp     dword [rcx+GE.n], 0
        je      .cn_yes
.cn_rule:
        mov     ecx, [rcx+GE.a]
        cmp     byte [r12+rcx], 1
        clc
        ret
.cn_no:
        or      r8d, 1                  ; clears ZF and CF
        ret
.cn_yes:
        cmp     eax, eax
        ret
.cn_end:
        stc
        ret

; ---- places and states -----------------------------------------------

pools_make:                             ; memory for them, once
        cmp     qword [gn_at], 0
        jne     .ret
        mov     edi, GN_MAX * (GN_size + 4 * 3) + GN_SLOTS * 4 + GS_MAX * (GST_size + 1024) + GS_SLOTS * 4 + GS_LIST * 4
        call    plat_alloc
        mov     [gn_at], rax
        add     rax, GN_MAX * GN_size
        mov     [gn_slots], rax
        add     rax, GN_SLOTS * 4
        mov     [gn_mark], rax
        add     rax, GN_MAX * 4
        mov     [gw_list], rax
        add     rax, GN_MAX * 4
        mov     [go_list], rax
        add     rax, GN_MAX * 4
        mov     [gs_at], rax
        add     rax, GS_MAX * GST_size
        mov     [gs_step], rax
        add     rax, GS_MAX * 1024
        mov     [gs_slots], rax
        add     rax, GS_SLOTS * 4
        mov     [gs_list], rax
.ret:
        ret

states_forget:
        mov     rdi, [gs_slots]
        mov     ecx, GS_SLOTS
        xor     eax, eax
        rep     stosd
        mov     dword [gs_n], 1         ; 0 = nothing fits any more
        mov     dword [gs_list_n], 0
        ret
places_forget:
        mov     rdi, [gn_slots]
        mov     ecx, GN_SLOTS
        xor     eax, eax
        rep     stosd
        mov     dword [gn_n], 1         ; 0 = the text is complete
        ret

reply_grammar:                          ; a new reply begins
        mov     dword [gr_on], GR_OFF
        cmp     dword [gr_ready], 0
        je      grammar_begin.ret
        mov     dword [gr_on], GR_ON
        cmp     dword [gr_lazy], 0
        je      grammar_begin
        mov     dword [gr_on], GR_WAIT
grammar_begin:                          ; the first state
        mov     dword [gr_know], -1
        mov     dword [gr_broken], 0
        mov     dword [gr_full], 0
        SAVE    rbx, r12
        call    states_forget
        call    places_forget
        call    set_begin
        mov     eax, [gr_root]
        mov     rcx, [gr_rules+LS.at]
        mov     ebx, [rcx+rax*8]
        mov     r12d, [rcx+rax*8+4]
.alternative:
        mov     rax, [gr_alts+LS.at]
        mov     esi, [rax+rbx*4]
        xor     edx, edx
        xor     ecx, ecx
        call    place
        call    set_add
        inc     ebx
        dec     r12d
        jnz     .alternative
        xor     edi, edi
        call    state_of
        mov     [gr_state], eax
        mov     ecx, [gr_full]
        or      [gr_broken], ecx
        RESTORE rbx, r12
.ret:
        ret

; A place: esi = element, edx = how often it has been there, ecx = the place after its alternative
; -> eax; -1 = there is no room, or ecx was -1.  Changes only rax and r8-r11
place:
        cmp     ecx, -1
        je      .none
        mov     eax, esi
        shl     rax, 4
        add     rax, [gr_elems+LS.at]
        cmp     dword [rax+GE.kind], GE_END
        je      .over
        call    place_slot
        mov     r10, [gn_at]
        mov     eax, [r9]
.next:
        test    eax, eax
        jz      .new
        mov     r8d, eax
        shl     r8, 4
        add     r8, r10
        cmp     [r8+GN.at], esi
        jne     .other
        cmp     [r8+GN.n], edx
        jne     .other
        cmp     [r8+GN.up], ecx
        je      .ret
.other:
        mov     eax, [r8+GN.same]
        jmp     .next
.new:
        mov     eax, [gn_n]
        cmp     eax, GN_MAX
        jae     .full
        inc     dword [gn_n]
        mov     r8d, eax
        shl     r8, 4
        add     r8, r10
        mov     [r8+GN.at], esi
        mov     [r8+GN.n], edx
        mov     [r8+GN.up], ecx
        mov     r11d, [r9]
        mov     [r8+GN.same], r11d
        mov     [r9], eax
.ret:
        ret
.over:                                  ; nothing comes after it in its alternative
        mov     eax, ecx
        ret
.full:
        mov     dword [gr_full], 1
.none:
        mov     eax, -1
        ret

place_slot:                             ; esi, edx, ecx = place -> r9 = its slot; changes r8, r10
        imul    r8d, esi, 0x9E3779B1
        imul    r9d, edx, 0x85EBCA77
        add     r8d, r9d
        imul    r9d, ecx, 0xC2B2AE3D
        add     r8d, r9d
        mov     r9d, r8d
        shr     r9d, 15
        xor     r8d, r9d
        and     r8d, GN_SLOTS - 1
        mov     r9, [gn_slots]
        lea     r9, [r9+r8*4]
        ret

set_begin:                              ; no places yet
        inc     dword [gr_stamp]
        mov     dword [go_n], 0
        ret

; The place eax goes into the set, or all those that it leads to without a single character
set_add:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, [gw_list]
        xor     ebx, ebx                ; places in there
        mov     r13, [gn_mark]
        call    .mark
.next:
        test    ebx, ebx
        jz      .done
        dec     ebx
        mov     eax, [r12+rbx*4]
        test    eax, eax
        jz      .keep
        mov     r14d, eax
        shl     r14, 4
        add     r14, [gn_at]            ; GN
        mov     r15d, [r14+GN.at]
        shl     r15, 4
        add     r15, [gr_elems+LS.at]   ; GE
        mov     ecx, [r15+GE.kind]
        cmp     ecx, GE_RULE
        je      .rule
        cmp     ecx, GE_TIMES
        je      .times
.keep:                                  ; here it waits for a character or a token
        mov     ecx, [go_n]
        cmp     ecx, GO_MAX
        jae     .many
        mov     rdx, [go_list]
        mov     [rdx+rcx*4], eax
        inc     dword [go_n]
        jmp     .next
.many:
        mov     dword [gr_broken], 1
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.rule:
        call    .after
.into:                                  ; eax = where it goes on after the rule of r15
        mov     ebp, eax
        mov     eax, [r15+GE.a]
        mov     rcx, [gr_rules+LS.at]
        mov     r14d, [rcx+rax*8]
        mov     r15d, [rcx+rax*8+4]
.alternative:
        test    r15d, r15d
        jz      .next
        dec     r15d
        lea     eax, [r14+r15]
        mov     rcx, [gr_alts+LS.at]
        mov     esi, [rcx+rax*4]
        xor     edx, edx
        mov     ecx, ebp
        call    place
        call    .mark
        jmp     .alternative
.times:
        mov     edx, [r14+GN.n]
        cmp     edx, [r15+GE.n]
        jb      .once_more
        call    .after                  ; it was there often enough
        call    .mark
        mov     edx, [r14+GN.n]
.once_more:
        mov     ecx, [r15+GE.m]
        cmp     ecx, -1
        je      .endless
        cmp     edx, ecx
        jae     .next
        inc     edx
        cmp     edx, ecx
        jb      .count
        call    .after                  ; for the last time
        jmp     .into
.endless:                               ; there is no need to count any further than to the least
        inc     edx
        cmp     edx, [r15+GE.n]
        cmova   edx, [r15+GE.n]
.count:
        mov     esi, [r14+GN.at]
        mov     ecx, [r14+GN.up]
        call    place
        jmp     .into
.after:                                 ; -> eax = the place after the element of r14
        mov     esi, [r14+GN.at]
        inc     esi
        xor     edx, edx
        mov     ecx, [r14+GN.up]
        jmp     place
.mark:                                  ; eax = place: it has to be looked at, unless it was there already
        cmp     eax, -1
        je      .marked
        mov     ecx, [gr_stamp]
        cmp     [r13+rax*4], ecx
        je      .marked
        mov     [r13+rax*4], ecx
        mov     [r12+rbx*4], eax
        inc     ebx
.marked:
        ret

; The state with the places of the set.  edi = the character that is not complete (GST.part)
; -> eax, 0 = there are no places, -1 = there is no room
state_of:
        SAVE    rbx, rbp, r12, r13
        xor     eax, eax
        mov     ebx, [go_n]
        test    ebx, ebx
        jz      .ret
        mov     ebp, edi
        mov     r12, [go_list]
        lea     r9, [sort_steps]        ; in order, first with large steps
.sort_step:
        mov     r10d, [r9]
        add     r9, 4
        mov     ecx, r10d
.sort:
        cmp     ecx, ebx
        jae     .sorted
        mov     eax, [r12+rcx*4]
        mov     edx, ecx
.sink:
        mov     r11d, edx
        sub     r11d, r10d
        mov     r8d, [r12+r11*4]
        cmp     r8d, eax
        jbe     .sunk
        mov     [r12+rdx*4], r8d
        mov     edx, r11d
        cmp     edx, r10d
        jae     .sink
.sunk:
        mov     [r12+rdx*4], eax
        inc     ecx
        jmp     .sort
.sorted:
        cmp     r10d, 1
        jne     .sort_step
        mov     eax, ebp
        xor     ecx, ecx
.hash:
        xor     eax, [r12+rcx*4]
        imul    eax, eax, 0x9E3779B1
        mov     edx, eax
        shr     edx, 15
        xor     eax, edx
        inc     ecx
        cmp     ecx, ebx
        jb      .hash
        mov     r13d, eax
        and     eax, GS_SLOTS - 1
        mov     r8, [gs_slots]
        lea     r8, [r8+rax*4]
        mov     eax, [r8]
.look:
        test    eax, eax
        jz      .new
        mov     r9d, eax
        shl     r9, 5
        add     r9, [gs_at]
        cmp     [r9+GST.hash], r13d
        jne     .other
        cmp     [r9+GST.n], ebx
        jne     .other
        cmp     [r9+GST.part], ebp
        jne     .other
        mov     edi, [r9+GST.first]
        shl     rdi, 2
        add     rdi, [gs_list]
        mov     rsi, r12
        mov     ecx, ebx
        repe    cmpsd
        je      .ret
.other:
        mov     eax, [r9+GST.same]
        jmp     .look
.new:
        mov     eax, [gs_n]
        cmp     eax, GS_MAX
        jae     .full
        mov     ecx, [gs_list_n]
        lea     edx, [rcx+rbx]
        cmp     edx, GS_LIST
        ja      .full
        mov     [gs_list_n], edx
        inc     dword [gs_n]
        mov     r9d, eax
        shl     r9, 5
        add     r9, [gs_at]
        mov     [r9+GST.first], ecx
        mov     [r9+GST.n], ebx
        mov     [r9+GST.part], ebp
        mov     [r9+GST.hash], r13d
        mov     edx, [r8]
        mov     [r9+GST.same], edx
        mov     [r8], eax
        mov     edi, ecx
        shl     rdi, 2
        add     rdi, [gs_list]
        xor     ecx, ecx
        xor     r8d, r8d                ; what it can do
.place:
        mov     edx, [r12+rcx*4]
        mov     [rdi+rcx*4], edx
        mov     esi, GC_END
        test    edx, edx
        jz      .can
        call    element_of
        mov     esi, GC_TOKEN
        cmp     dword [rdx+GE.kind], GE_TOKEN
        je      .can
        mov     esi, GC_CHARS
.can:
        or      r8d, esi
        inc     ecx
        cmp     ecx, ebx
        jb      .place
        mov     [r9+GST.can], r8d
        mov     edi, eax                ; what bytes make of it is not known yet
        shl     rdi, 10
        add     rdi, [gs_step]
        push    rax
        mov     ecx, 128
        mov     rax, -1
        rep     stosq
        pop     rax
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.full:
        mov     dword [gr_full], 1
        mov     eax, -1
        jmp     .ret

section .rdata
        align   4, db 0
sort_steps:     dd 8929, 3905, 1750, 701, 301, 132, 57, 23, 10, 4, 1
section .text

element_of:                             ; edx = place -> rdx = its GE
        shl     rdx, 4
        add     rdx, [gn_at]
        mov     edx, [rdx+GN.at]
        shl     rdx, 4
        add     rdx, [gr_elems+LS.at]
        ret

; Is a character, or one of several, among the ranges?  rdx = GE, r8d = the first one, r9d = the last one
; -> CF set: yes.  Changes rax, rcx
in_ranges:
        mov     ecx, [rdx+GE.n]
        mov     eax, [rdx+GE.a]
        shl     rax, 3
        add     rax, [gr_ranges+LS.at]
.next:
        dec     ecx
        js      .no
        cmp     r9d, [rax]
        jb      .no                     ; they are in order
        cmp     [rax+4], r8d
        jae     .yes
        add     rax, 8
        jmp     .next
.no:
        clc
        ret
.yes:
        stc
        ret

; A character goes on, or a new one begins.  edx = the part of it that is there (GST.part), esi = byte
; -> edx = the part with this byte, 0 = the character is complete; r8d, r9d = the first and the last character that
; it can become; CF set: that is no character.  Changes rax, rcx, rsi
part_step:
        test    edx, edx
        jnz     .goes_on
        mov     r8d, esi
        mov     r9d, esi
        test    esi, esi
        jz      .wrong
        cmp     esi, 0x80
        jae     .begins
        clc
        ret
.begins:
        cmp     esi, 0xC2
        jb      .wrong
        cmp     esi, 0xF5
        jae     .wrong
        and     r8d, 0x1F
        mov     edx, 2                  ; bytes that it has
        cmp     esi, 0xE0
        jb      .missing
        and     r8d, 0x0F
        inc     edx
        cmp     esi, 0xF0
        jb      .missing
        and     r8d, 0x07
        inc     edx
.missing:
        lea     ecx, [rdx-1]
        jmp     .part
.goes_on:
        mov     eax, esi
        and     eax, 0xC0
        cmp     eax, 0x80
        jne     .wrong
        mov     r8d, edx
        and     r8d, 0xFFFFFF
        shl     r8d, 6
        and     esi, 0x3F
        or      r8d, esi
        mov     ecx, edx
        shr     ecx, 24
        and     ecx, 15
        shr     edx, 28
        dec     ecx
        jz      .complete
.part:                                  ; r8d = bits, ecx = missing bytes, edx = how many it has
        mov     esi, edx
        shl     esi, 4
        or      esi, ecx
        shl     esi, 24
        or      esi, r8d
        lea     ecx, [rcx+rcx*2]
        shl     ecx, 1                  ; bits that are missing
        shl     r8d, cl
        mov     r9d, 1
        shl     r9d, cl
        dec     r9d
        or      r9d, r8d
        mov     eax, 0x80
        cmp     edx, 3
        jb      .least
        mov     eax, 0x800
        je      .least
        mov     eax, 0x10000
.least:
        mov     edx, esi
        cmp     r8d, eax
        cmovb   r8d, eax
        mov     eax, 0x10FFFF
        cmp     r9d, eax
        cmova   r9d, eax
        mov     eax, 0xD7FF             ; D800-DFFF are no characters
        cmp     r9d, 0xDFFF
        cmove   r9d, eax
        mov     eax, r8d
        and     eax, -0x800
        cmp     eax, 0xD800
        je      .wrong
        cmp     r9d, r8d                ; CF set when there is none
        ret
.complete:
        mov     r9d, r8d
        xor     edx, edx                ; clears CF
        ret
.wrong:
        stc
        ret

; A whole text: rsi = text, ecx = bytes, edx = part -> edx = the part after it; CF set: these are no characters
part_text:
        SAVE    rbx, r12
        mov     rbx, rsi
        mov     r12d, ecx
.next:
        dec     r12d
        js      .end
        movzx   esi, byte [rbx]
        inc     rbx
        call    part_step
        jnc     .next
        RESTORE rbx, r12
        ret
.end:
        RESTORE rbx, r12
        clc
        ret

; edi = state, esi = byte -> eax = the state after it, 0 = it does not fit, -1 = there is no room
state_step:
        mov     eax, edi
        shl     rax, 10
        add     rax, [gs_step]
        lea     r8, [rax+rsi*4]
        mov     eax, [r8]
        cmp     eax, -1
        je      .work
        ret
.work:
        SAVE    rbx, rbp, r12, r13, r14, r15
        push    r8
        mov     ebx, edi
        shl     rbx, 5
        add     rbx, [gs_at]
        cmp     dword [gr_broken], 0
        jne     .nothing
        mov     edx, [rbx+GST.part]
        call    part_step
        jc      .nothing
        mov     ebp, edx
        test    edx, edx
        jz      .char
        ; still not complete: which places could take one of the characters that it can become?
        call    set_begin
        mov     r12d, [rbx+GST.first]
        shl     r12, 2
        add     r12, [gs_list]
        mov     r13d, [rbx+GST.n]
.part_place:
        mov     edx, [r12]
        test    edx, edx
        jz      .part_next
        call    element_of
        cmp     dword [rdx+GE.kind], GE_UNTIL
        je      .part_keep
        cmp     dword [rdx+GE.kind], GE_CHARS
        jne     .part_next
        call    in_ranges
        jnc     .part_next
.part_keep:
        mov     eax, [r12]
        mov     ecx, [go_n]
        mov     rdx, [go_list]
        mov     [rdx+rcx*4], eax
        inc     dword [go_n]
.part_next:
        add     r12, 4
        dec     r13d
        jnz     .part_place
        mov     edi, ebp
        jmp     .state
.char:                                  ; r8d = character
        mov     ebp, r8d
        call    set_begin
        mov     r12d, [rbx+GST.first]
        shl     r12, 2
        add     r12, [gs_list]
        mov     r13d, [rbx+GST.n]
.place:
        mov     edx, [r12]
        add     r12, 4
        test    edx, edx
        jz      .place_next
        mov     r14d, edx
        shl     r14, 4
        add     r14, [gn_at]
        call    element_of
        mov     ecx, [rdx+GE.kind]
        cmp     ecx, GE_UNTIL
        je      .until
        cmp     ecx, GE_CHARS
        jne     .place_next
        mov     r8d, ebp
        mov     r9d, ebp
        call    in_ranges
        jnc     .place_next
.after:
        mov     esi, [r14+GN.at]
        inc     esi
        xor     edx, edx
.go:
        mov     ecx, [r14+GN.up]
        call    place
        call    set_add
.place_next:
        dec     r13d
        jnz     .place
        xor     edi, edi
        cmp     dword [gr_broken], 0
        jne     .nothing
.state:
        call    state_of
        cmp     dword [gr_full], 0
        jne     .no_room
.known:
        pop     r8
        mov     [r8], eax
        jmp     .ret
.nothing:
        xor     eax, eax
        jmp     .known
.no_room:
        pop     r8
        mov     eax, -1
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.until:                                 ; a character of the mark, or it begins again
        mov     r9d, [rdx+GE.a]
        shl     r9, 3
        add     r9, [gr_marks+LS.at]
        mov     ecx, [r14+GN.n]
.until_look:
        cmp     [r9+rcx*8], ebp
        je      .until_fits
        test    ecx, ecx
        jz      .until_go
        mov     ecx, [r9+rcx*8-4]
        jmp     .until_look
.until_fits:
        inc     ecx
        cmp     ecx, [rdx+GE.n]
        jae     .after                  ; that was all of it
.until_go:
        mov     edx, ecx
        mov     esi, [r14+GN.at]
        jmp     .go

; When there is no more room: all states and places are forgotten but some.
; rdi = numbers of states, esi = how many: they get other numbers.  -> eax = 0: that did not help
states_keep:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     dword [gr_full], 0
        ; their places, and all that these lead to later
        inc     dword [gr_stamp]
        mov     r10d, [gr_stamp]
        mov     r11, [gn_mark]
        mov     r14, [gw_list]
        xor     r15d, r15d              ; there: part, number of places, places ... of every state
        xor     ebx, ebx
.state:
        mov     edx, [r12+rbx*4]
        shl     rdx, 5
        add     rdx, [gs_at]
        mov     ecx, [rdx+GST.n]
        lea     eax, [r15+rcx+2]
        cmp     eax, GN_MAX
        ja      .fail
        mov     eax, [rdx+GST.part]
        mov     [r14+r15*4], eax
        mov     [r14+r15*4+4], ecx
        add     r15d, 2
        mov     r8d, [rdx+GST.first]
        shl     r8, 2
        add     r8, [gs_list]
.place:
        mov     eax, [r8]
        add     r8, 4
        mov     [r14+r15*4], eax
        inc     r15d
.up:
        test    eax, eax
        jz      .up_done
        cmp     [r11+rax*4], r10d
        je      .up_done
        mov     [r11+rax*4], r10d
        shl     rax, 4
        add     rax, [gn_at]
        mov     eax, [rax+GN.up]
        jmp     .up
.up_done:
        dec     ecx
        jnz     .place
        inc     ebx
        cmp     ebx, r13d
        jb      .state
        ; new numbers for the places.  Where it goes on afterwards always has a smaller number than the place itself
        push    r12
        push    r13
        mov     r12d, [gn_n]
        mov     r13d, 1                 ; the next new number
        mov     ebx, 1
        push    r12
        call    places_forget
        pop     r12
        mov     rbp, [go_list]
        mov     dword [rbp], 0
.number:
        cmp     ebx, r12d
        jae     .numbered
        cmp     [r11+rbx*4], r10d
        jne     .number_next
        mov     r8d, ebx
        shl     r8, 4
        add     r8, [gn_at]
        mov     esi, [r8+GN.at]
        mov     edx, [r8+GN.n]
        mov     ecx, [r8+GN.up]
        mov     ecx, [rbp+rcx*4]
        mov     [rbp+rbx*4], r13d
        mov     r8d, r13d
        shl     r8, 4
        add     r8, [gn_at]
        mov     [r8+GN.at], esi
        mov     [r8+GN.n], edx
        mov     [r8+GN.up], ecx
        push    r8
        call    place_slot
        pop     r8
        mov     eax, [r9]
        mov     [r8+GN.same], eax
        mov     [r9], r13d
        inc     r13d
.number_next:
        inc     ebx
        jmp     .number
.numbered:
        mov     [gn_n], r13d
        pop     r13
        pop     r12
        ; the places of the states
        xor     ebx, ebx
.list:
        cmp     ebx, r15d
        jae     .lists
        mov     ecx, [r14+rbx*4+4]
        add     ebx, 2
.list_place:
        mov     eax, [r14+rbx*4]
        mov     eax, [rbp+rax*4]
        mov     [r14+rbx*4], eax
        inc     ebx
        dec     ecx
        jnz     .list_place
        jmp     .list
.lists:
        call    states_forget
        xor     ebx, ebx
.again:
        mov     edi, [r14]
        mov     ecx, [r14+4]
        mov     [go_n], ecx
        add     r14, 8
        mov     rsi, r14
        push    rdi
        mov     rdi, [go_list]
        rep     movsd
        pop     rdi
        mov     r14, rsi
        call    state_of
        mov     [r12+rbx*4], eax
        inc     ebx
        cmp     ebx, r13d
        jb      .again
        mov     dword [gr_know], -1
        mov     eax, 1
        jmp     .ret
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- tokens ------------------------------------------------------------

token_shown:                            ; edi = token -> rax, edx = the text it adds, 0 bytes = none
        mov     rcx, [vt_type]
        xor     edx, edx
        cmp     edi, [vt_n]
        jae     .ret
        cmp     dword [rcx+rdi*4], 5    ; TT_UNUSED
        je      .ret
        lea     rax, [gr_piece]
        call    piece_text
        xchg    rax, rdx
        shr     rdx, 32
        cmp     edx, TR_DEEP - 48
        jbe     .ret
        xor     edx, edx
.ret:
        ret

token_named:                            ; edi = token -> CF set: the grammar names it, then its text does not count
        mov     ecx, [gr_named+LS.n]
        mov     rax, [gr_named+LS.at]
.next:
        dec     ecx
        js      .no
        cmp     edi, [rax+rcx*8]
        jb      .next
        cmp     [rax+rcx*8+4], edi
        jb      .next
        stc
        ret
.no:
        clc
        ret

token_matches:                          ; edi = token, rdx = GE of the kind GE_TOKEN -> CF set: it is the one
        mov     r8d, edi
        mov     r9d, edi
        call    in_ranges
        jc      .in
        cmp     dword [rdx+GE.m], 1     ; all but these
        cmc
        ret
.in:
        cmp     dword [rdx+GE.m], 1
        ret

; edi = token -> eax = the state after it, 0 = it does not fit
token_step:
        cmp     edi, [gr_know]
        jne     .work
        mov     eax, [gr_know_state]
        ret
.work:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     ebx, edi
        xor     r15d, r15d              ; 1 = room has been made already
.again:
        mov     r13d, [gr_state]
        shl     r13, 5
        add     r13, [gs_at]
        mov     edi, ebx
        call    is_eog
        jne     .text
        mov     eax, [gr_state]         ; nothing comes after it
        test    dword [r13+GST.can], GC_END
        jnz     .known
        xor     eax, eax
        jmp     .known
.text:
        mov     edi, ebx
        call    token_shown
        mov     r12, rax
        mov     r14d, edx
        xor     eax, eax
        test    r14d, r14d
        jz      .known
        cmp     byte [r12], 0
        je      .known
        mov     rsi, r12
        mov     ecx, r14d
        mov     edx, [r13+GST.part]
        call    part_text
        mov     eax, 0
        jc      .known
        mov     [gr_part], edx          ; the character that is not complete after it
        ; as text
        xor     ebp, ebp                ; the state after it
        test    dword [r13+GST.can], GC_CHARS
        jz      .token
        mov     edi, ebx
        call    token_named
        jc      .token
        mov     ebp, [gr_state]
.byte:
        movzx   esi, byte [r12]
        inc     r12
        mov     edi, ebp
        call    state_step
        mov     ebp, eax
        cmp     eax, -1
        je      .full
        test    eax, eax
        jz      .token
        dec     r14d
        jnz     .byte
.token:                                 ; and as this very token
        mov     eax, ebp
        test    dword [r13+GST.can], GC_TOKEN
        jz      .known
        call    set_begin
        mov     r12d, [r13+GST.first]
        shl     r12, 2
        add     r12, [gs_list]
        mov     r14d, [r13+GST.n]
.place:
        mov     edx, [r12]
        test    edx, edx
        jz      .place_next
        call    element_of
        cmp     dword [rdx+GE.kind], GE_TOKEN
        jne     .place_next
        mov     edi, ebx
        call    token_matches
        jnc     .place_next
        mov     eax, [r12]
        shl     rax, 4
        add     rax, [gn_at]
        mov     esi, [rax+GN.at]
        inc     esi
        xor     edx, edx
        mov     ecx, [rax+GN.up]
        call    place
        call    set_add
.place_next:
        add     r12, 4
        dec     r14d
        jnz     .place
        cmp     dword [go_n], 0
        mov     eax, ebp
        je      .known
        test    ebp, ebp
        jz      .both
        ; the places of both ways
        shl     rbp, 5
        add     rbp, [gs_at]
        mov     r12d, [rbp+GST.first]
        shl     r12, 2
        add     r12, [gs_list]
        mov     r14d, [rbp+GST.n]
.text_place:
        mov     eax, [r12]
        add     r12, 4
        call    set_add                 ; it is a place that waits: nothing else comes with it
        dec     r14d
        jnz     .text_place
.both:
        mov     edi, [gr_part]
        call    state_of
        cmp     dword [gr_full], 0
        jne     .full
.known:
        mov     [gr_know], ebx
        mov     [gr_know_state], eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.too_much:                              ; not even one token has room: it does not fit
        mov     dword [gr_broken], 1
        jmp     .ret
.full:
        xor     eax, eax
        test    r15d, r15d
        jnz     .too_much
        inc     r15d
        lea     rdi, [gr_state]
        mov     esi, 1
        call    states_keep
        test    eax, eax
        jnz     .again
        jmp     .ret

; edi = token: it has been written.  One that does not fit ends the grammar
grammar_accept:
        cmp     dword [gr_on], GR_ON
        jne     .ret
        call    token_step
        test    eax, eax
        jz      .off
        mov     [gr_state], eax
        mov     dword [gr_know], -1
.ret:
        ret
.off:
        mov     dword [gr_on], GR_OFF
        ret

; A whole text: rdi, esi -> eax = 2: it is complete, 1: it can go on, 0: it does not fit
grammar_fits:
        SAVE    rdi, rsi
        call    grammar_begin
        RESTORE rdi, rsi
        call    grammar_text
        test    eax, eax
        jnz     grammar_done
        ret
grammar_done:                           ; what is there now -> eax = 2: it is complete, 1: it can go on
        mov     ecx, [gr_state]
        shl     rcx, 5
        add     rcx, [gs_at]
        mov     eax, 1
        test    dword [rcx+GST.can], GC_END
        jz      .ret
        inc     eax
.ret:
        ret

; The bytes of a text one after the other: rdi = text, esi = bytes -> eax = 0: it does not fit
grammar_text:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        mov     ebx, 2
.next:
        test    r13d, r13d
        jz      .good
        mov     edi, [gr_state]
        movzx   esi, byte [r12]
        call    state_step
        cmp     eax, -1
        je      .full
        test    eax, eax
        jz      .ret
        mov     [gr_state], eax
        mov     ebx, 2
        inc     r12
        dec     r13d
        jmp     .next
.full:
        xor     eax, eax
        dec     ebx
        jz      .ret
        lea     rdi, [gr_state]
        mov     esi, 1
        call    states_keep
        jmp     .next
.good:
        mov     dword [gr_know], -1
        mov     eax, 1
.ret:
        RESTORE rbx, r12, r13
        ret

; ---- the tree of the vocabulary ----------------------------------------

struc TB                                ; a byte while the tree is built
  .key          resd 1                  ; the one before it << 8 | byte
  .token        resd 1
  .child        resd 1
  .next         resd 1                  ; another one with the same byte before it
endstruc

tree_make:                              ; for the model that is open, once
        cmp     qword [tr_at], 0
        jne     .ret
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     ebx, [hp_vocab]
        lea     rdi, [rbx+64]
        call    mem_alloc
        mov     [gr_fit], rax
        lea     rdi, [rbx+64]
        call    mem_alloc
        mov     [tr_good], rax
        lea     rdi, [rbx+64]
        call    mem_alloc
        mov     [tr_good_after], rax
        mov     rdi, [tr_good]
        xor     edx, edx
        call    tokens_good.fill
        lea     rdi, [rbx*4+64]
        call    mem_alloc
        mov     [tr_same], rax
        mov     rdi, rax
        mov     ecx, ebx
        mov     eax, -1
        rep     stosd
        ; at most so many bytes
        mov     rcx, [vt_len]
        mov     edx, [vt_n]
        xor     ebp, ebp
        xor     eax, eax
.sum:
        cmp     eax, edx
        jae     .summed
        mov     r8d, [rcx+rax*4]
        cmp     r8d, TR_DEEP
        ja      .sum_next
        add     ebp, r8d
.sum_next:
        inc     eax
        jmp     .sum
.summed:
        mov     eax, 1 << 24            ; more do not fit into TB.key
        cmp     ebp, eax
        cmova   ebp, eax
        lea     rdi, [rbp+2]
        shl     rdi, 4
        call    plat_alloc
        mov     r12, rax                ; TB, number 0 = the beginning of all tokens
        mov     dword [r12+TB.token], -1
        bsr     ecx, ebp
        add     ecx, 2
        mov     eax, 1
        shl     eax, cl
        dec     eax
        push    rax                     ; [rsp] = mask of the hash table
        lea     rdi, [rax*4+4]
        call    plat_alloc
        mov     r13, rax                ; dwords: number of a TB
        mov     r14d, 1                 ; how many TB there are
        xor     ebx, ebx
.token:
        cmp     ebx, [vt_n]
        jae     .tokens
        cmp     ebx, [hp_vocab]
        jae     .tokens
        mov     edi, ebx
        call    is_eog
        je      .token_next
        mov     edi, ebx
        call    token_shown
        test    edx, edx
        jz      .token_next
        mov     rsi, rax
        lea     rdi, [rax+rdx]
        xor     r15d, r15d              ; the byte before
.byte:
        movzx   ecx, byte [rsi]
        inc     rsi
        test    ecx, ecx
        jz      .token_next             ; such a token never fits
        mov     eax, r15d
        shl     eax, 8
        or      eax, ecx
        mov     r8d, eax                ; key
        imul    eax, eax, 0x9E3779B1
        mov     edx, eax
        shr     edx, 13
        xor     eax, edx
.probe:
        and     eax, [rsp]
        mov     ecx, [r13+rax*4]
        test    ecx, ecx
        jz      .new
        mov     edx, ecx
        shl     rdx, 4
        cmp     [r12+rdx+TB.key], r8d
        je      .there
        inc     eax
        jmp     .probe
.new:
        mov     ecx, r14d
        cmp     ecx, 1 << 24
        jae     .token_next
        inc     r14d
        mov     [r13+rax*4], ecx
        mov     edx, ecx
        shl     rdx, 4
        add     rdx, r12
        mov     [rdx+TB.key], r8d
        mov     dword [rdx+TB.token], -1
        mov     eax, r15d
        shl     rax, 4
        mov     r9d, [r12+rax+TB.child]
        mov     [rdx+TB.next], r9d
        mov     [r12+rax+TB.child], ecx
.there:
        mov     r15d, ecx
        cmp     rsi, rdi
        jb      .byte
        mov     eax, r15d
        shl     rax, 4
        add     rax, r12
        mov     ecx, [rax+TB.token]
        mov     [rax+TB.token], ebx
        mov     rdx, [tr_same]
        mov     [rdx+rbx*4], ecx
.token_next:
        inc     ebx
        jmp     .token
.tokens:
        mov     rdi, r13
        call    plat_free
        ; now in the order in which they are walked through
        mov     edi, r14d
        imul    rdi, rdi, TR_size
        call    mem_alloc
        mov     [tr_at], rax
        mov     r13, rax
        xor     ebx, ebx                ; written so far
        xor     ebp, ebp                ; bytes before
        lea     r15, [gr_path]          ; for each of these: its number here
        mov     eax, [r12+TB.child]
.walk:
        test    eax, eax
        jz      .back
        mov     r8d, eax
        shl     r8, 4
        add     r8, r12
        mov     ecx, ebx
        imul    rcx, rcx, TR_size
        add     rcx, r13
        mov     edx, [r8+TB.token]
        mov     [rcx+TR.token], edx
        mov     [rcx+TR.deep], bp
        mov     dl, [r8+TB.key]
        mov     [rcx+TR.byte], dl
        mov     [rcx+TR.over], eax      ; for the way back: which TB it is
        mov     [r15+rbp*4], ebx
        inc     ebx
        inc     ebp
        mov     eax, [r8+TB.child]
        jmp     .walk
.back:
        test    ebp, ebp
        jz      .walked
        dec     ebp
        mov     ecx, [r15+rbp*4]
        imul    rcx, rcx, TR_size
        add     rcx, r13
        mov     eax, [rcx+TR.over]
        mov     [rcx+TR.over], ebx
        shl     rax, 4
        mov     eax, [r12+rax+TB.next]
        jmp     .walk
.walked:
        mov     [tr_n], ebx
        mov     rdi, r12
        call    plat_free
        pop     rax
        RESTORE rbx, rbp, r12, r13, r14, r15
.ret:
        ret

; Which tokens go on well after the part of a character edx (GST.part)?  -> rax = a byte for each of them
tokens_good:
        mov     rax, [tr_good]
        test    edx, edx
        jz      .ret
        mov     rax, [tr_good_after]
        cmp     edx, [tr_good_part]
        je      .ret
        mov     [tr_good_part], edx
        mov     rdi, rax
.fill:                                  ; rdi = these bytes
        SAVE    rbx, r12, r13, rdi
        mov     r12, rdi
        mov     r13d, edx
        xor     ebx, ebx
.token:
        cmp     ebx, [hp_vocab]
        jae     .done
        mov     byte [r12+rbx], 0
        mov     edi, ebx
        call    is_eog
        je      .next
        mov     edi, ebx
        call    token_shown
        test    edx, edx
        jz      .next
        mov     rsi, rax
        mov     ecx, edx
        mov     edx, r13d
        call    part_text
        setnc   [r12+rbx]
.next:
        inc     ebx
        jmp     .token
.done:
        RESTORE rbx, r12, r13, rax
.ret:
        ret

; gr_fit gets a 1 for every token that fits now -> eax = how many
grammar_mark:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [gr_fit]
        mov     rdi, r15
        mov     ecx, [hp_vocab]
        xor     eax, eax
        rep     stosb
        mov     eax, [gr_state]
        mov     [gr_path], eax
        call    .now
        test    dword [r13+GST.can], GC_CHARS
        jz      .named
        ; as text
        mov     rbx, [tr_at]
        mov     r12d, [tr_n]
        imul    r12, r12, TR_size
        add     r12, rbx                ; the end
        xor     ebp, ebp                ; where room has been made last
        lea     r14, [gr_path]          ; the states after every byte
        mov     r8, [gs_step]
        mov     r9, [tr_same]
.next:
        cmp     rbx, r12
        jae     .walked
        movzx   ecx, word [rbx+TR.deep]
        movzx   edx, byte [rbx+TR.byte]
        mov     eax, [r14+rcx*4]
        shl     rax, 10
        add     rax, r8
        mov     eax, [rax+rdx*4]
        test    eax, eax
        jz      .over
        js      .work
.known:
        mov     [r14+rcx*4+4], eax
        mov     eax, [rbx+TR.token]
        add     rbx, TR_size
        test    eax, eax
        js      .next
.same:
        mov     byte [r15+rax], 1
        mov     eax, [r9+rax*4]
        test    eax, eax
        jns     .same
        jmp     .next
.over:
        mov     ebx, [rbx+TR.over]
        imul    rbx, rbx, TR_size
        add     rbx, [tr_at]
        jmp     .next
.work:
        mov     edi, [r14+rcx*4]
        mov     esi, edx
        push    rcx
        call    state_step
        pop     rcx
        mov     r8, [gs_step]
        mov     r9, [tr_same]
        cmp     eax, -1
        jne     .worked
        xor     eax, eax
        cmp     rbp, rbx
        jne     .make_room
        mov     dword [gr_broken], 1    ; there is not even room for this one
        jmp     .walked
.make_room:
        mov     rbp, rbx
        mov     rdi, r14
        lea     esi, [rcx+1]
        call    states_keep
        mov     r8, [gs_step]
        mov     r9, [tr_same]
        test    eax, eax
        jz      .over
        mov     eax, [r14]
        mov     [gr_state], eax
        jmp     .next
.worked:
        test    eax, eax
        jz      .over
        jmp     .known
.walked:
        ; tokens that the grammar names do not count as text
        xor     ebx, ebx
.not_text:
        cmp     ebx, [gr_named+LS.n]
        jae     .named
        mov     rax, [gr_named+LS.at]
        mov     ecx, [rax+rbx*8]
        mov     edx, [rax+rbx*8+4]
        inc     ebx
.not_this:
        cmp     ecx, [hp_vocab]
        jae     .not_text
        mov     byte [r15+rcx], 0
        inc     ecx
        cmp     ecx, edx
        jbe     .not_this
        jmp     .not_text
.named:
        call    .now
        test    dword [r13+GST.can], GC_TOKEN
        jz      .end
        mov     r12d, [r13+GST.first]
        shl     r12, 2
        add     r12, [gs_list]
        mov     r14d, [r13+GST.n]
.place:
        mov     edx, [r12]
        test    edx, edx
        jz      .place_next
        call    element_of
        cmp     dword [rdx+GE.kind], GE_TOKEN
        jne     .place_next
        mov     rbp, rdx
        mov     edx, [r13+GST.part]
        call    tokens_good
        mov     rbx, rax
        mov     r8d, [rbp+GE.a]
        shl     r8, 3
        add     r8, [gr_ranges+LS.at]
        mov     r9d, [rbp+GE.n]
        xor     r10d, r10d
.range:                                 ; these tokens, or those between them
        dec     r9d
        js      .ranges_done
        mov     ecx, [r8]
        mov     edx, [r8+4]
        add     r8, 8
        cmp     dword [rbp+GE.m], 1
        jne     .range_take
        lea     eax, [rdx+1]
        lea     edx, [rcx-1]
        mov     ecx, r10d
        mov     r10d, eax
.range_take:
        call    .take
        jmp     .range
.ranges_done:
        cmp     dword [rbp+GE.m], 1
        jne     .place_next
        mov     ecx, r10d
        mov     edx, [hp_vocab]
        dec     edx
        call    .take
.place_next:
        add     r12, 4
        dec     r14d
        jnz     .place
.end:
        test    dword [r13+GST.can], GC_END
        jz      .count
        mov     ecx, [eog_count]
        lea     rdx, [eog_ids]
.eog:
        dec     ecx
        js      .count
        mov     eax, [rdx+rcx*4]
        cmp     eax, [hp_vocab]
        jae     .eog
        mov     byte [r15+rax], 1
        jmp     .eog
.count:
        xor     eax, eax
        xor     ecx, ecx
        mov     edx, [hp_vocab]
.count_next:
        movzx   r8d, byte [r15+rcx]
        add     eax, r8d
        inc     ecx
        cmp     ecx, edx
        jb      .count_next
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.take:                                  ; tokens ecx to edx
        cmp     ecx, edx
        jg      .taken
        mov     al, [rbx+rcx]
        or      [r15+rcx], al
        inc     ecx
        jmp     .take
.taken:
        ret
.now:                                   ; r13 = the state of the reply
        mov     r13d, [gr_state]
        shl     r13, 5
        add     r13, [gs_at]
        ret

; -> eax = the next token: what sample says, if it fits; -1 = there is no token that fits
next_token:
        cmp     dword [gr_on], GR_ON
        jne     sample
        call    sample
        push    rax
        mov     edi, eax
        call    token_step
        pop     rcx
        test    eax, eax
        mov     eax, ecx
        jnz     .ret
        call    grammar_mark
        test    eax, eax
        jz      .nothing
        mov     dword [gr_masked], 1
        call    sample
        mov     dword [gr_masked], 0
.ret:
        ret
.nothing:
        dec     eax
        ret

; ---- tests -------------------------------------------------------------

section .bss
        alignb  8
opt_grammars    resq 1
gt_arena        resb AR_size
section .text

; --grammar-test FILE: a list of jobs.  {"schema": ...} gives {"grammar": text}.  {"grammar": text, "tokens": [...]} gives which
; tokens fit, at the beginning and after every one of these: {"fits": [[how many, hash of them], ...]}.
; {"grammar": text, "texts": [...]} gives a number for every text: 2 = it is complete, 1 = it can go on, 0 = it does not fit
grammars_file:
        lea     rdi, [talk_arena]
        call    use_arena
        mov     rdi, [opt_grammars]
        call    plat_map_file
        test    rax, rax
        jz      .no_file
        mov     rdi, rax
        mov     rsi, rdx
        call    json_read
        cmp     eax, V_LIST
        jne     .no_file
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
        PRINT   "["
.job:
        dec     r12d
        js      .done
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    .one
        test    r12d, r12d
        jz      .job
        PRINT   ",", 10
        jmp     .job
.done:
        PRINT   "]", 10
        xor     edi, edi
        jmp     plat_exit
.no_file:
        DIE     "--grammar-test needs a JSON file with a list"

.one:                                   ; rdx = a job
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, rdx
        lea     rdi, [gt_arena]
        call    use_arena
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "schema"
        cmp     eax, V_UNDEF
        je      .grammar
        mov     rsi, rax
        lea     rax, [schema_grammar]
        call    try
        test    ecx, ecx
        jz      .error
        mov     r13, rax
        mov     r14, rdx
        SB_BEGIN
        PUT     '{"grammar":'
        mov     rsi, r13
        mov     rdx, r14
        call    json_text
        jmp     .end
.error:
        SB_BEGIN
        PUT     '{"error":'
        lea     rdx, [err_text]
        mov     esi, [err_len]
        shl     rsi, 32
        or      rsi, V_STR
        call    json_text
.end:
        PUT     "}"
        SB_END
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    out_str
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.grammar:
        call    plat_time_us
        mov     rbx, rax
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "grammar"
        mov     rsi, rax
        lea     rax, [grammar_use]
        call    try
        test    ecx, ecx
        jz      .error
        call    reply_grammar
        call    plat_time_us
        sub     rax, rbx
        mov     rbp, rax
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "texts"
        cmp     eax, V_LIST
        je      .texts
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "tokens"
        xor     r14d, r14d
        cmp     eax, V_LIST
        jne     .no_tokens
        mov     r13, [rdx+LS.at]
        mov     r14d, [rdx+LS.n]
.no_tokens:
        SB_BEGIN
        PUT     '{"read":'
        mov     rdi, rbp
        call    put_int
        PUT     ',"fits":['
        xor     ebp, ebp                ; microseconds
.token:
        call    plat_time_us
        mov     rbx, rax
        call    grammar_mark
        push    rax
        call    plat_time_us
        sub     rax, rbx
        add     rbp, rax
        PUT     "["
        pop     rdi
        call    put_int
        PUT     ',"'
        call    .hash
        push    rax
        shr     rax, 32
        mov     edi, eax
        mov     esi, 8
        call    put_hex
        pop     rdi
        mov     edi, edi
        mov     esi, 8
        call    put_hex
        PUT     '"]'
        test    r14d, r14d
        jz      .tokens_end
        mov     edi, [r13+8]
        add     r13, 16
        dec     r14d
        call    grammar_accept
        cmp     dword [gr_on], GR_ON
        jne     .tokens_end             ; it did not fit
        PUT     ","
        jmp     .token
.tokens_end:
        PUT     '],"left":'
        mov     edi, r14d
        call    put_int
        PUT     ',"time":'
        mov     rdi, rbp
        call    put_int
        PUT     ',"states":'
        mov     edi, [gs_n]
        call    put_int
        PUT     ',"places":'
        mov     edi, [gn_n]
        call    put_int
        jmp     .end
.texts:
        mov     r13, [rdx+LS.at]
        mov     r14d, [rdx+LS.n]
        SB_BEGIN
        PUT     '{"texts":['
.text:
        dec     r14d
        js      .texts_end
        mov     rdi, [r13+8]
        mov     esi, [r13+4]
        add     r13, 16
        call    grammar_fits
        mov     edi, eax
        call    put_int
        test    r14d, r14d
        jz      .text
        PUT     ","
        jmp     .text
.texts_end:
        PUT     "]"
        jmp     .end
.hash:                                  ; -> rax = FNV-1a of the numbers of all tokens that fit
        mov     rax, 0xCBF29CE484222325
        mov     r8, 0x100000001B3
        mov     rcx, [gr_fit]
        xor     edx, edx
.hash_next:
        cmp     byte [rcx+rdx], 0
        je      .hash_over
        xor     rax, rdx
        imul    rax, r8
.hash_over:
        inc     edx
        cmp     edx, [hp_vocab]
        jb      .hash_next
        ret
