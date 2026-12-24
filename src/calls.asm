; ======================================================================
; calls.asm - tools: how a model writes that it wants to call one, learned
;             from its chat template, and the calls found in its replies
; ======================================================================
;
; Every family has its own way:
;     <tool_call> {"name": "f", "arguments": {"a": 1}} </tool_call>
;     <tool_call> <function=f> <parameter=a> 1 </parameter> </function> </tool_call>
;     [TOOL_CALLS]f[ARGS]{"a": 1}
;     <|tool_call_start|>[f(a=1)]<|tool_call_end|>
; None of them is written down here.  The template of the model gets a message with two
; calls whose names and values are words that stand nowhere else; what it writes between
; these words are the marks of the family.  Models are not that exact: white space
; between marks does not count, a mark that is missing is no error, and arguments may
; look like JSON or like Python.

FK_NONE         equ 0                   ; the kinds:
FK_JSON         equ 1                   ;   objects, {"name": "f", "arguments": {}} or {"f": {}}
FK_NAME         equ 2                   ;   the name, then the arguments in one piece: {"a": 1} or {a:1} or (a=1)
FK_TAGS         equ 3                   ;   the name, then every argument between marks
FK_HEAD         equ 4                   ;   the name is in the header of a part: to=functions.f<|message|>{"a": 1}

; in a literal these stand for a word that is different each time (no text has such bytes)
H_ID            equ 0xF8                ; the id of the call
H_NAME          equ 0xF9                ; the name of the tool
H_KEY           equ 0xFA                ; the name of the argument, once more

FM_STARTS       equ 4

section .bss
        alignb  8
fm_begin:
fm_lead         resb VAL_size           ; all that stands before the first name (FK_JSON: before the first object)
fm_call         resb VAL_size           ; the part of it that stands before every name,
fm_last         resb VAL_size           ;   and the last mark of that
fm_name_end     resb VAL_size           ; between a name and the arguments
fm_key          resb VAL_size           ; before the name of an argument
fm_key_text     resb VAL_size           ; between that and a value which is a text,
fm_key_raw      resb VAL_size           ;   and which is something else
fm_val_end      resb VAL_size           ; after a value
fm_rest         resb VAL_size           ; everything else, between calls and after them
fm_starts       resb VAL_size * FM_STARTS ; marks that tell: now come calls
fm_starts_n     resd 1
fm_kind         resd 1                  ; FK_*
fm_loose        resd 1                  ; 1 = a name needs no mark before it: [f(a=1), g(b=2)]
fm_by_id        resd 1                  ; 1 = the id has the name in it: functions.f:0
fm_bare         resd 1                  ; 1 = no marks at all, the reply begins with the call
        alignb  8
fm_end:

call_tools      resq 1                  ; LS of the tools of a request, 0 = nobody asks for calls
ct_calls        resd 1                  ; the template of the model writes calls: bit 0 one, bit 1 several in a reply
        alignb  8
cl_name         resb VAL_size           ; the call that has been read: texts
cl_args         resb VAL_size           ;   as JSON
cl_id           resb VAL_size           ;   V_UNDEF = the model gave none
cl_key          resb VAL_size
cl_schema       resb VAL_size           ; what the arguments of this tool can be
cl_begin        resq 1
cl_stack        resq 1
cl_atom         resb VAL_size           ; the mark that was found
cl_final        resd 1                  ; 1 = nothing follows the text, 2 = and it was cut off
cl_cut          resd 1                  ; 1 = the last value has no end

section CODE

; ---- marks ---------------------------------------------------------------

; The next mark of a literal; it ends before white space, < and [
; rsi = where to look, rdx = end of the literal -> rsi = the mark, ecx = its bytes, ZF set: there is none
atom_next:
        xor     ecx, ecx
.white:
        cmp     rsi, rdx
        jae     .none
        cmp     byte [rsi], ' '
        ja      .char
        inc     rsi
        jmp     .white
.char:
        inc     ecx
        lea     rax, [rsi+rcx]
        cmp     rax, rdx
        jae     .done
        cmp     byte [rax], ' '
        ja      .no_white
        cmp     ecx, 3                  ; a blank after the character FF5C, in marks such as <|DSML| calls>
        jb      .done
        cmp     word [rax-3], 0xBDEF
        jne     .done
        cmp     byte [rax-1], 0x9C
        jne     .done
        jmp     .char
.no_white:
        cmp     byte [rax], '<'
        je      .done
        cmp     byte [rax], ']'         ; ]<]minimax[>[ begins here
        jne     .bracket
        lea     r10, [rax+2]
        cmp     r10, rdx
        jae     .char
        cmp     word [rax+1], '<]'
        je      .done
.bracket:
        cmp     byte [rax], '['
        jne     .char
        cmp     byte [rax-1], '>'       ; functools[ is one mark, ><[ and ][ are not
        je      .done
        cmp     byte [rax-1], ']'
        jne     .char
.done:
        test    ecx, ecx
        ret
.none:
        cmp     eax, eax
        ret

white:                                  ; r12 goes over white space -> al = the character there, 0 = the end (r13)
        cmp     r12, r13                ; all other registers are kept
        jae     .end
        mov     al, [r12]
        cmp     al, ' '
        ja      .ret
        inc     r12
        jmp     white
.end:
        xor     eax, eax
.ret:
        ret

name_char:                              ; al = character -> ZF set: it can belong to a name; changes only ecx
        cmp     al, '_'
        je      .ret
        cmp     al, '-'
        je      .ret
        cmp     al, '.'
        je      .ret
        cmp     al, '/'
        je      .ret
        cmp     al, 0x80
        jae     .yes
        movzx   ecx, al
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .yes
        movzx   ecx, al
        or      ecx, 0x20
        sub     ecx, 'a'
        cmp     ecx, 25
        jbe     .yes
        or      ecx, -1
.ret:
        ret
.yes:
        cmp     eax, eax
        ret

; Does the text at r12 begin with this mark?  rsi = the mark, ecx = its bytes
; -> eax = 1: yes, r12 is behind it now; 0: no; 2: the text ends before that is clear
atom_here:
        lea     r9, [rsi+rcx]
        mov     r8, r12
.next:
        cmp     rsi, r9
        jae     .yes
        movzx   eax, byte [rsi]
        cmp     al, H_ID
        jb      .char
        cmp     al, H_KEY
        jbe     .hole
.char:
        cmp     r8, r13
        jae     .ended
        lea     ecx, [rax-'0']
        cmp     ecx, 9
        jbe     .number
        cmp     al, [r8]
        jne     .no
        inc     rsi
        inc     r8
        jmp     .next
.number:                                ; index="1" stands for index="2" too
        mov     r10, r8
.digit:
        cmp     r8, r13
        jae     .ended
        movzx   ecx, byte [r8]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .digits
        inc     r8
        jmp     .digit
.digits:
        cmp     r8, r10
        je      .no
.mark_digit:
        inc     rsi
        cmp     rsi, r9
        jae     .yes
        movzx   ecx, byte [rsi]
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .mark_digit
        jmp     .next
.hole:
        inc     rsi
        cmp     al, H_KEY
        je      .key
        mov     r10, r8
.word:
        cmp     r8, r13
        jae     .ended
        mov     al, [r8]
        inc     r8
        cmp     al, ':'
        je      .word
        call    name_char
        je      .word
        dec     r8
        cmp     r8, r10
        je      .no
        cmp     byte [rsi-1], H_ID
        jne     .next
        mov     [cl_id+VAL.v], r10
        mov     rax, r8
        sub     rax, r10
        mov     [cl_id+VAL.len], eax
        mov     dword [cl_id], V_STR
        jmp     .next
.key:
        mov     r10, [cl_key+VAL.v]
        mov     r11d, [cl_key+VAL.len]
.key_char:
        test    r11d, r11d
        jz      .next
        cmp     r8, r13
        jae     .ended
        mov     al, [r10]
        cmp     al, [r8]
        jne     .no
        inc     r10
        inc     r8
        dec     r11d
        jmp     .key_char
.yes:
        mov     r12, r8
        mov     eax, 1
        ret
.no:
        xor     eax, eax
        ret
.ended:
        mov     eax, 2
        ret

; ... with all marks of the literal rdi (a VAL) one after the other?  -> as above, but r12 stays unless it is so
seq_here:
        SAVE    rbx, rbp, r14
        mov     rbx, [rdi+VAL.v]
        mov     ebp, [rdi+VAL.len]
        add     rbp, rbx
        mov     r14, r12
.next:
        mov     rsi, rbx
        mov     rdx, rbp
        call    atom_next
        jz      .all
        lea     rbx, [rsi+rcx]
        call    white
        call    atom_here
        cmp     eax, 1
        je      .next
        mov     r12, r14
        jmp     .ret
.all:
        mov     eax, 1
.ret:
        RESTORE rbx, rbp, r14
        ret

; ... with one of the marks of the literal rdi?  -> as above, [cl_atom] = the mark, the longest one that fits
set_here:
        SAVE    rbx, rbp, r14, r15
        SAVE    r12
        mov     rbx, [rdi+VAL.v]
        mov     ebp, [rdi+VAL.len]
        add     rbp, rbx
        xor     r14d, r14d              ; 2: the text ends too early for one of them
        xor     r15d, r15d              ; where the text goes on after the longest one
.next:
        mov     rsi, rbx
        mov     rdx, rbp
        call    atom_next
        jz      .all
        lea     rbx, [rsi+rcx]
        SAVE    rsi, rcx
        mov     r12, [rsp+16]
        call    atom_here
        RESTORE rsi, rcx
        cmp     eax, 1
        je      .fits
        or      r14d, eax
        jmp     .next
.fits:
        cmp     r12, r15
        jbe     .next
        mov     r15, r12
        mov     [cl_atom+VAL.v], rsi
        mov     [cl_atom+VAL.len], ecx
        jmp     .next
.all:
        RESTORE r12
        test    r14d, r14d              ; a longer one is still possible
        jz      .known
        cmp     dword [cl_final], 0
        je      .ended
.known:
        test    r15, r15
        jz      .ended
        mov     r12, r15
        mov     eax, 1
        jmp     .ret
.ended:
        mov     eax, r14d
.ret:
        RESTORE rbx, rbp, r14, r15
        ret

; Both for a text that may go on: when that has to be known first, the caller of calls_next waits.  -> ZF set: yes
seq_ask:
        call    seq_here
        jmp     set_ask.look
set_ask:
        call    set_here
.look:
        cmp     eax, 2
        je      .ended
        cmp     eax, 1
        ret
.ended:
        cmp     dword [cl_final], 0
        je      text_ends
        cmp     eax, 1
        ret

seq_loose:                              ; rdi = VAL of a literal: r12 goes over those marks of it that are there
        SAVE    rbx, rbp
        mov     rbx, [rdi+VAL.v]
        mov     ebp, [rdi+VAL.len]
        add     rbp, rbx
.next:
        mov     rsi, rbx
        mov     rdx, rbp
        call    atom_next
        jz      .ret
        lea     rbx, [rsi+rcx]
        call    white
        call    atom_here
        cmp     eax, 2
        jne     .next
        cmp     dword [cl_final], 0
        je      text_ends
        jmp     .next
.ret:
        RESTORE rbx, rbp
        ret

text_ends:                              ; more of the text is needed: calls_next returns
        mov     rsp, [cl_stack]
        xor     eax, eax
        jmp     calls_next.ret

; ---- values that look like JSON, like Python, or like neither ------------

; r12 = first character of a value, in brackets, quotes or not -> r12 = behind it
value_end:
        xor     edx, edx                ; brackets that are open
        mov     dword [cl_cut], 0
.next:
        cmp     r12, r13
        jae     .ended
        mov     al, [r12]
        cmp     al, '"'
        je      .quoted
        cmp     al, "'"
        je      .quoted
        cmp     al, '{'
        je      .open
        cmp     al, '['
        je      .open
        cmp     al, '('
        je      .open
        cmp     al, '}'
        je      .close
        cmp     al, ']'
        je      .close
        cmp     al, ')'
        je      .close
        cmp     al, '<'
        je      .mark
        test    edx, edx
        jnz     .step
        cmp     al, ','                 ; a number or a word ends here
        je      .ret
        cmp     al, ' '
        jbe     .ret
.step:
        inc     r12
        jmp     .next
.open:
        inc     edx
        inc     r12
        jmp     .next
.close:
        test    edx, edx
        jz      .ret
        inc     r12
        dec     edx
        jnz     .next
.ret:
        ret
.quoted:
        mov     cl, al
.in_quotes:
        inc     r12
        cmp     r12, r13
        jae     .ended
        mov     al, [r12]
        cmp     al, cl
        je      .quote_end
        cmp     al, '\'
        jne     .in_quotes
        inc     r12
        jmp     .in_quotes
.quote_end:
        inc     r12
        test    edx, edx
        jnz     .next
        ret
.mark:                                  ; <|"|> is a quote too
        call    gemma_quote
        jne     .step
        add     r12, 5
.in_marks:
        cmp     r12, r13
        jae     .ended
        call    gemma_quote
        je      .mark_end
        inc     r12
        jmp     .in_marks
.mark_end:
        add     r12, 5
        test    edx, edx
        jnz     .next
        ret
.ended:
        cmp     dword [cl_final], 0
        je      text_ends
        mov     r12, r13
        mov     dword [cl_cut], 1
        ret

gemma_quote:                            ; ZF set: <|"|> is at r12; changes only rax
        lea     rax, [r12+5]
        cmp     rax, r13
        ja      .no
        cmp     dword [r12], '<|"|'
        jne     .ret
        cmp     byte [r12+4], '>'
.ret:
        ret
.no:
        or      eax, 1
        ret

; A text in quotes of any kind at r12 -> rax, rdx = it, r12 = behind it; V_UNDEF: there is none
loose_text:
        call    white
        cmp     al, '"'
        je      .quoted
        cmp     al, "'"
        je      .quoted
        call    gemma_quote
        je      .gemma
        xor     eax, eax
        ret
.gemma:
        add     r12, 5
        mov     rdx, r12
.gemma_next:
        cmp     r12, r13
        jae     .gemma_all
        call    gemma_quote
        je      .gemma_end
        inc     r12
        jmp     .gemma_next
.gemma_end:
        mov     rax, r12
        add     r12, 5
        jmp     .gemma_text
.gemma_all:
        mov     rax, r12
.gemma_text:
        sub     rax, rdx
        shl     rax, 32
        or      rax, V_STR
        ret
.quoted:
        SAVE    rbx, rbp, r14
        mov     bl, al
        inc     r12
        mov     r14, r12
.find_end:
        cmp     r12, r13
        jae     .copy
        mov     al, [r12]
        cmp     al, bl
        je      .copy
        inc     r12
        cmp     al, '\'
        jne     .find_end
        inc     r12
        jmp     .find_end
.copy:
        cmp     r12, r13
        cmova   r12, r13
        mov     rdi, r12
        sub     rdi, r14
        call    ar_alloc
        mov     rbp, r12                ; end of what is copied
        mov     r12, r14
        mov     r14, rax
        push    rax
.char:
        cmp     r12, rbp
        jae     .copied
        mov     al, [r12]
        inc     r12
        cmp     al, '\'
        je      .special
.put:
        mov     [r14], al
        inc     r14
        jmp     .char
.special:
        cmp     r12, rbp
        jae     .put
        mov     cl, [r12]
        inc     r12
        mov     al, 10
        cmp     cl, 'n'
        je      .put
        mov     al, 9
        cmp     cl, 't'
        je      .put
        mov     al, 13
        cmp     cl, 'r'
        je      .put
        mov     al, 8
        cmp     cl, 'b'
        je      .put
        mov     al, 12
        cmp     cl, 'f'
        je      .put
        cmp     cl, 10                  ; a line that goes on
        je      .char
        cmp     cl, 'u'
        je      .unicode
        mov     al, cl
        cmp     cl, '\'
        je      .put
        cmp     cl, '"'
        je      .put
        cmp     cl, "'"
        je      .put
        cmp     cl, '/'
        je      .put
        mov     byte [r14], '\'         ; Python leaves the others as they are
        inc     r14
        jmp     .put
.unicode:
        call    .hex4
        js      .no_unicode
        mov     edi, eax
        and     eax, 0xFC00
        cmp     eax, 0xD800
        jne     .write
        lea     rax, [r12+6]            ; the second half of a character
        cmp     rax, rbp
        ja      .write
        cmp     word [r12], '\u'
        jne     .write
        push    rdi
        add     r12, 2
        call    .hex4
        pop     rdi
        js      .no_unicode
        and     eax, 0x3FF
        and     edi, 0x3FF
        shl     edi, 10
        lea     edi, [rdi+rax+0x10000]
.write:
        mov     eax, edi
        mov     rdi, r14
        call    utf8_put
        mov     r14, rdi
        jmp     .char
.no_unicode:
        mov     byte [r14], '\'
        inc     r14
        mov     al, 'u'
        jmp     .put
.hex4:                                  ; four digits at r12 -> eax, SF set: these are none, r12 stays
        lea     rax, [r12+4]
        cmp     rax, rbp
        ja      .hex_no
        xor     eax, eax
        xor     edx, edx
.hex_digit:
        movzx   ecx, byte [r12+rdx]
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .hex_ok
        or      ecx, 0x20
        sub     ecx, 'a'-'0'
        cmp     ecx, 5
        ja      .hex_no
        add     ecx, 10
.hex_ok:
        shl     eax, 4
        or      eax, ecx
        inc     edx
        cmp     edx, 4
        jb      .hex_digit
        add     r12, 4
        test    eax, eax
        ret
.hex_no:
        or      eax, -1
        ret
.copied:
        pop     rdx
        mov     rax, r14
        sub     rax, rdx
        shl     rax, 32
        or      rax, V_STR
        mov     r12, rbp
        cmp     r12, r13
        jae     .quoted_ret
        inc     r12                     ; over the quote
.quoted_ret:
        RESTORE rbx, rbp, r14
        ret

; The value at r12 as JSON into the text that is being written; r12 = behind it
loose_value:
        call    white
        cmp     r12, r13
        jae     .null
        cmp     al, '{'
        je      .dict
        cmp     al, '['
        je      .list
        cmp     al, '('
        je      .list
        call    loose_text
        test    eax, eax
        jz      .word
        mov     rsi, rax
        jmp     json_text
.null:
        PUT     "null"
        ret
.dict:
        inc     r12
        jmp     loose_pairs
.list:
        inc     r12
        SAVE    rbx
        xor     ebx, ebx
        mov     dil, '['
        call    put_char
.item:
        call    white
        cmp     r12, r13
        jae     .list_end
        cmp     al, ','
        je      .over
        cmp     al, ']'
        je      .closed
        cmp     al, ')'
        je      .closed
        cmp     al, '}'
        je      .closed
        test    ebx, ebx
        jz      .first
        mov     dil, ','
        call    put_char
.first:
        inc     ebx
        call    loose_value
        jmp     .item
.over:
        inc     r12
        jmp     .item
.closed:
        inc     r12
.list_end:
        mov     dil, ']'
        call    put_char
        RESTORE rbx
        ret
.word:                                  ; until the next , or bracket
        SAVE    r14
        mov     r14, r12
.word_next:
        cmp     r12, r13
        jae     .word_end
        mov     al, [r12]
        cmp     al, ','
        je      .word_end
        cmp     al, ']'
        je      .word_end
        cmp     al, '}'
        je      .word_end
        cmp     al, ')'
        je      .word_end
        inc     r12
        jmp     .word_next
.word_end:
        mov     rdx, r14
        mov     rsi, r12
        sub     rsi, r14
        shl     rsi, 32
        or      rsi, V_STR
        RESTORE r14
        mov     edi, TY_ALL
        jmp     put_typed

; Pairs behind an opening bracket, a: 1, "b": 2 or a=1, b=2, as a JSON object
loose_pairs:
        SAVE    rbx, r14
        xor     ebx, ebx
        mov     dil, '{'
        call    put_char
.next:
        call    white
        cmp     r12, r13
        jae     .end
        cmp     al, ','
        je      .over
        cmp     al, '}'
        je      .closed
        cmp     al, ')'
        je      .closed
        cmp     al, ']'
        je      .closed
        test    ebx, ebx
        jz      .first
        mov     dil, ','
        call    put_char
.first:
        inc     ebx
        call    loose_text
        test    eax, eax
        jnz     .key
        mov     r14, r12
.key_char:
        cmp     r12, r13
        jae     .key_end
        mov     al, [r12]
        cmp     al, ':'
        je      .key_end
        cmp     al, '='
        je      .key_end
        cmp     al, ','
        je      .key_end
        cmp     al, '}'
        je      .key_end
        cmp     al, ')'
        je      .key_end
        inc     r12
        jmp     .key_char
.key_end:
        mov     rdx, r14
        mov     rsi, r12
        sub     rsi, r14
        shl     rsi, 32
        or      rsi, V_STR
        mov     edi, 2
        xor     ecx, ecx
        call    strip
.key:
        mov     rsi, rax
        call    json_text
        mov     dil, ':'
        call    put_char
        call    white
        cmp     al, ':'
        je      .colon
        cmp     al, '='
        jne     .no_value
.colon:
        inc     r12
        call    loose_value
        jmp     .next
.no_value:
        PUT     "null"
        jmp     .next
.over:
        inc     r12
        jmp     .next
.closed:
        inc     r12
.end:
        mov     dil, '}'
        call    put_char
        RESTORE rbx, r14
        ret

; ---- what a value can be ---------------------------------------------------

TY_STR          equ 1
TY_NUM          equ 2
TY_BOOL         equ 4
TY_NULL         equ 8
TY_OBJ          equ 16
TY_LIST         equ 32
TY_ALL          equ 63

section .rdata
type_names:     NAMES   "string", "number", "integer", "boolean", "null", "object", "array", \
                        "str", "float", "int", "bool", "dict", "list"
type_bits:      db      TY_STR, TY_NUM, TY_NUM, TY_BOOL, TY_NULL, TY_OBJ, TY_LIST, \
                        TY_STR, TY_NUM, TY_NUM, TY_BOOL, TY_OBJ, TY_LIST, TY_ALL
section CODE

type_bit:                               ; rsi, rdx = value -> eax = its bit
        mov     ecx, esi
        mov     eax, TY_STR
        cmp     ecx, V_STR
        je      .ret
        mov     eax, TY_NUM
        cmp     ecx, V_INT
        je      .ret
        cmp     ecx, V_FLOAT
        je      .ret
        mov     eax, TY_BOOL
        cmp     ecx, V_BOOL
        je      .ret
        mov     eax, TY_OBJ
        cmp     ecx, V_DICT
        je      .ret
        mov     eax, TY_LIST
        cmp     ecx, V_LIST
        je      .ret
        mov     eax, TY_NULL
.ret:
        ret

type_named:                             ; rsi, rdx = value, a name such as "integer" -> eax = bits
        SAVE    rbx, r12, r13, r14
        mov     r12, rsi
        mov     r13, rdx
        lea     r14, [type_names]
        lea     rbx, [type_bits]
.next:
        call    next_mark
        jz      .bits
        mov     rsi, r12
        mov     rdx, r13
        cmp     esi, V_STR
        jne     .other
        call    same_text
        je      .bits
.other:
        inc     rbx
        jmp     .next
.bits:
        movzx   eax, byte [rbx]
        RESTORE rbx, r12, r13, r14
        ret

; rsi, rdx = a JSON schema, edi = how deep we are -> eax = what a value of it can be (TY_*)
schema_types:
        cmp     esi, V_DICT
        jne     .all
        cmp     edi, 8
        ja      .all
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, rdx
        mov     r14d, edi
        xor     ebp, ebp
        mov     esi, V_DICT
        FIELD   "type"
        mov     rsi, rax
        cmp     eax, V_STR
        jne     .no_name
        call    type_named
        jmp     .ret
.no_name:
        lea     rcx, [type_named]
        cmp     eax, V_LIST
        je      .list
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "enum"
        lea     rcx, [type_bit]
        cmp     eax, V_LIST
        je      .list
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "const"
        mov     rsi, rax
        test    eax, eax
        jz      .any_of
        call    type_bit
        jmp     .ret
.any_of:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "anyOf"
        lea     rcx, [.deeper]
        cmp     eax, V_LIST
        je      .list
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "oneOf"
        lea     rcx, [.deeper]
        cmp     eax, V_LIST
        je      .list
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "allOf"
        lea     rcx, [.deeper]
        cmp     eax, V_LIST
        je      .list
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "$ref"
        cmp     eax, V_STR
        jne     .by_parts
        call    schema_ref
        mov     rsi, rax
        lea     edi, [r14+1]
        call    schema_types
        jmp     .ret
.by_parts:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "properties"
        mov     ecx, TY_OBJ
        cmp     eax, V_DICT
        mov     eax, ecx
        je      .ret
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "items"
        cmp     eax, V_DICT
        mov     eax, TY_LIST
        je      .ret
        mov     eax, TY_ALL
        jmp     .ret
.list:                                  ; one of several: rcx = what tells the bits of each
        mov     rbx, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        mov     r12, rcx
.item:
        dec     r13d
        js      .list_done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    r12
        or      ebp, eax
        jmp     .item
.list_done:
        mov     eax, ebp
        test    eax, eax
        jnz     .ret
        mov     eax, TY_ALL
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.deeper:
        lea     edi, [r14+1]
        jmp     schema_types
.all:
        mov     eax, TY_ALL
        ret

schema_ref:                             ; rax, rdx = "#/$defs/place" -> rax, rdx = the schema there, or V_UNDEF
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdx
        shr     rax, 32
        lea     rbp, [rdx+rax]
        mov     r12, [cl_schema]
        mov     r13, [cl_schema+8]
.next:
        cmp     rbx, rbp
        jae     .done
        mov     al, [rbx]
        cmp     al, '#'
        je      .over
        cmp     al, '/'
        je      .over
        mov     rdi, rbx
.part:
        inc     rbx
        cmp     rbx, rbp
        jae     .look
        cmp     byte [rbx], '/'
        jne     .part
.look:
        mov     rcx, rbx
        sub     rcx, rdi
        mov     rsi, r12
        mov     rdx, r13
        call    member
        mov     r12, rax
        mov     r13, rdx
        jmp     .next
.over:
        inc     rbx
        jmp     .next
.done:
        mov     rax, r12
        mov     rdx, r13
        RESTORE rbx, rbp, r12, r13
        ret

; A value that was written without quotes, as JSON: rsi, rdx = the text, edi = what it can be
put_typed:
        cmp     edi, TY_STR
        je      json_text
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     ebx, edi
        mov     r12, rsi
        mov     r13, rdx
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        mov     r14, rax
        mov     r15, rdx
        mov     rdi, rdx
        mov     rsi, rax
        shr     rsi, 32
        LSTR    rdx, ecx, "True"        ; words of Python
        call    .word
        je      .true
        LSTR    rdx, ecx, "False"
        call    .word
        je      .false
        LSTR    rdx, ecx, "None"
        call    .word
        je      .none
        call    json_read
        cmp     eax, V_BAD
        je      .no_json
        mov     rbp, rax
        mov     r8, rdx
        mov     esi, eax
        call    type_bit
        test    eax, ebx
        jnz     .good
        test    ebx, TY_STR
        jnz     .text
.good:
        cmp     ebp, V_INT
        je      .number
        cmp     ebp, V_FLOAT
        je      .number
.raw:
        mov     rsi, r14
        mov     rdx, r15
        call    put_val
        jmp     .ret
.number:                                ; 007 and 1. are numbers, but no JSON
        mov     rcx, r14
        shr     rcx, 32
        mov     al, [r15+rcx-1]
        sub     al, '0'
        cmp     al, 9
        ja      .again
        cmp     byte [r15], '-'
        jne     .zero
        inc     r15
        dec     rcx
.zero:
        cmp     byte [r15], '0'
        jne     .number_raw
        cmp     rcx, 1
        je      .number_raw
        mov     al, [r15+1]
        sub     al, '0'
        cmp     al, 9
        jbe     .again
.number_raw:
        mov     rcx, r14                ; back over the sign
        shr     rcx, 32
        mov     rdi, r13
        mov     rsi, r12
        mov     rdx, r13
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        mov     rsi, rax
        call    put_val
        jmp     .ret
.again:
        mov     rsi, rbp
        mov     rdx, r8
        call    json_put
        jmp     .ret
.true:
        test    ebx, TY_BOOL
        jz      .text
        PUT     "true"
        jmp     .ret
.false:
        test    ebx, TY_BOOL
        jz      .text
        PUT     "false"
        jmp     .ret
.none:
        test    ebx, TY_NULL
        jnz     .null
        test    ebx, TY_STR
        jnz     .text
.null:
        PUT     "null"
        jmp     .ret
.no_json:
        mov     rcx, r14
        shr     rcx, 32
        jz      .text
        test    ebx, TY_OBJ | TY_LIST
        jz      .text
        mov     al, [r15]
        cmp     al, '{'
        je      .loose
        cmp     al, '['
        jne     .text
.loose:                                 ; {'a': True}
        SAVE    r12, r13
        mov     r12, r15
        lea     r13, [r15+rcx]
        call    loose_value
        RESTORE r12, r13
        jmp     .ret
.text:
        mov     rsi, r12
        mov     rdx, r13
        call    json_text
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.word:                                  ; rdi, rsi = rdx, ecx ?  -> ZF; rdi and rsi kept
        SAVE    rdi, rsi
        call    str_eq
        RESTORE rdi, rsi
        ret

; ---- the tools of the request ----------------------------------------------

tool_part:                              ; rsi, rdx = a tool -> rsi, rdx = the object with its name
        SAVE    rsi, rdx
        FIELD   "function"
        cmp     eax, V_DICT
        je      .inner
        RESTORE rsi, rdx
        ret
.inner:
        add     rsp, 16
        mov     rsi, rax
        ret

; [cl_schema] = what the arguments of the tool cl_name can be -> ZF set: there is no such tool
tool_find:
        SAVE    rbx, r12, r13, r14
        mov     dword [cl_schema], V_UNDEF
        mov     rbx, [call_tools]
        test    rbx, rbx
        jz      .ret
        mov     r12d, [rbx+LS.n]
        mov     rbx, [rbx+LS.at]
.next:
        dec     r12d
        js      .none
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    tool_part
        mov     r13, rsi
        mov     r14, rdx
        FIELD   "name"
        cmp     eax, V_STR
        jne     .next
        mov     rsi, rax
        mov     rcx, [cl_name]
        mov     r8, [cl_name+8]
        call    same_text
        jne     .next
        mov     rsi, r13
        mov     rdx, r14
        FIELD   "parameters"
        test    eax, eax
        jnz     .schema
        mov     rsi, r13
        mov     rdx, r14
        FIELD   "input_schema"
.schema:
        mov     [cl_schema], rax
        mov     [cl_schema+8], rdx
        or      eax, 1
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13, r14
        ret

; ---- a call ----------------------------------------------------------------

; The name of a tool at r12 -> [cl_name], ZF set: there is none
name_here:
        SAVE    rbx, rbp, r14, r15
        call    white
        cmp     r12, r13
        jb      .some
        cmp     dword [cl_final], 0
        je      text_ends
        jmp     .none
.some:
        xor     r15d, r15d
        cmp     al, '"'
        jne     .names
        inc     r12
        inc     r15d
.names:
        cmp     dword [fm_by_id], 0
        jne     .by_id
        xor     ebp, ebp                ; bytes of the longest name that fits
        mov     rbx, [call_tools]
        test    rbx, rbx
        jz      .other
        mov     r14d, [rbx+LS.n]
        mov     rbx, [rbx+LS.at]
.tool:
        dec     r14d
        js      .tools_done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    tool_part
        FIELD   "name"
        cmp     eax, V_STR
        jne     .tool
        shr     rax, 32
        jz      .tool
        mov     r8, rax
        mov     r9, r13
        sub     r9, r12
        xor     ecx, ecx
.char:
        cmp     rcx, r8
        jae     .fits
        cmp     rcx, r9
        jae     .ended
        mov     al, [rdx+rcx]
        cmp     al, [r12+rcx]
        jne     .tool
        inc     rcx
        jmp     .char
.fits:
        cmp     r8, r9
        jae     .ended
        mov     al, [r12+r8]
        call    name_char
        je      .tool                   ; a longer name
.better:
        cmp     r8d, ebp
        cmova   ebp, r8d
        jmp     .tool
.ended:
        cmp     dword [cl_final], 0
        je      text_ends
        cmp     r8, r9
        je      .better
        jmp     .tool
.tools_done:
        test    ebp, ebp
        jnz     .found
.other:                                 ; none that we know: as many characters as can belong to a name
        mov     r8, r12
.run:
        cmp     r8, r13
        jae     .run_ended
        mov     al, [r8]
        call    name_char
        jne     .run_done
        inc     r8
        jmp     .run
.run_ended:
        cmp     dword [cl_final], 0
        je      text_ends
.run_done:
        mov     rbp, r8
        sub     rbp, r12
        jz      .none
        mov     rax, r12
        call    .plain_name
        jmp     .behind
.found:
        mov     [cl_name+VAL.v], r12
        mov     [cl_name+VAL.len], ebp
.behind:
        mov     dword [cl_name], V_STR
        add     r12, rbp
        test    r15d, r15d
        jz      .good
        cmp     r12, r13
        jae     .good
        cmp     byte [r12], '"'
        jne     .good
        inc     r12
.good:
        call    tool_find
        or      eax, 1
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r14, r15
        ret
.by_id:                                 ; functions.f:0
        mov     r8, r12
.id:
        cmp     r8, r13
        jae     .id_ended
        mov     al, [r8]
        inc     r8
        cmp     al, ':'
        je      .id
        call    name_char
        je      .id
        dec     r8
        jmp     .id_done
.id_ended:
        cmp     dword [cl_final], 0
        je      text_ends
.id_done:
        mov     rbp, r8
        sub     rbp, r12
        jz      .none
        mov     [cl_id+VAL.v], r12
        mov     [cl_id+VAL.len], ebp
        mov     dword [cl_id], V_STR
        mov     rax, r12
        call    .plain_name
        jmp     .behind
.plain_name:                            ; rax, ebp = functions.f:0 -> [cl_name] = f
        mov     ecx, ebp
        cmp     ecx, 11
        jb      .prefix_done
        mov     rdx, 'function'
        cmp     [rax], rdx
        jne     .prefix_done
        cmp     word [rax+8], 's.'
        jne     .prefix_done
        add     rax, 10
        sub     ecx, 10
.prefix_done:
        mov     r9d, ecx
.suffix:
        test    r9d, r9d
        jz      .name_set
        dec     r9d
        movzx   edx, byte [rax+r9]
        cmp     dl, ':'
        je      .suffix_cut
        sub     edx, '0'
        cmp     edx, 9
        jbe     .suffix
        jmp     .name_set
.suffix_cut:
        test    r9d, r9d
        cmovnz  ecx, r9d
.name_set:
        mov     [cl_name+VAL.v], rax
        mov     [cl_name+VAL.len], ecx
        ret

; The arguments in one piece at r12, {"a": 1} or {a:1} or (a=1) -> [cl_args]
args_here:
        SAVE    rbx, r14
        mov     r14, r12
        call    value_end
        mov     rsi, r12
        sub     rsi, r14
        mov     rbx, rsi
        shl     rbx, 32
        or      rbx, V_STR
        cmp     byte [r14], '{'
        jne     .loose
        mov     rdi, r14
        call    json_read
        cmp     eax, V_DICT
        je      .as_it_is
.loose:
        cmp     dword [cl_cut], 0       ; the reply was cut off in the middle: everybody shall see that
        je      .repair
        cmp     dword [cl_final], 2
        je      .as_it_is
.repair:
        SAVE    r12, r13
        mov     r13, r12
        lea     r12, [r14+1]
        SB_BEGIN
        call    loose_pairs
        SB_END
        RESTORE r12, r13
        jmp     .set
.as_it_is:
        mov     rax, rbx
        mov     rdx, r14
.set:
        mov     [cl_args], rax
        mov     [cl_args+8], rdx
        RESTORE rbx, r14
        ret

section .rdata
name_keys:      NAMES   "name", "tool_name", "function", "tool", "function_name", "recipient_name"
args_keys:      NAMES   "arguments", "parameters", "args", "input", "tool_input"
id_keys:        NAMES   "id", "tool_call_id", "call_id", "tool_use_id"
section CODE

; An object at r12 as a call: {"name": "f", "arguments": {"a": 1}}, {"f": {"a": 1}}, also {"function": {"name": ...
; -> [cl_name], [cl_args], [cl_id], r12 = behind it, ZF set: it is none, r12 stays
object_here:
        SAVE    rbx, rbp, r14, r15
        mov     r14, r12
        call    value_end
        mov     r15, r12                ; its end
        SAVE    r13, qword [cl_final]
        cmp     dword [cl_final], 0
        jne     .complete
        mov     dword [cl_final], 1     ; as far as this object goes, it is all there
.complete:
        mov     r13, r15
        lea     r12, [r14+1]
        mov     dword [cl_name], V_UNDEF
        mov     dword [cl_args], V_UNDEF
        xor     ebp, ebp                ; members
        xor     ebx, ebx                ; the value of the last one
.member:
        call    white
        cmp     r12, r13
        jae     .members_done
        cmp     al, ','
        je      .over
        cmp     al, '}'
        je      .members_done
        call    loose_text
        test    eax, eax
        jz      .members_done           ; keys are texts
        mov     [cl_key], rax
        mov     [cl_key+8], rdx
        call    white
        cmp     al, ':'
        jne     .members_done
        inc     r12
        call    white
        inc     ebp
        mov     rbx, r12
        lea     rdi, [name_keys]
        call    .is_one
        je      .name
        lea     rdi, [args_keys]
        call    .is_one
        je      .args
        lea     rdi, [id_keys]
        call    .is_one
        je      .id
.skip:
        mov     r12, rbx
        call    value_end
        jmp     .member
.over:
        inc     r12
        jmp     .member
.name:
        cmp     byte [r12], '{'         ; "function": {"name": ..., "arguments": ...}
        je      .inside
        call    loose_text
        test    eax, eax
        jz      .skip
        mov     [cl_name], rax
        mov     [cl_name+8], rdx
        jmp     .member
.inside:
        inc     r12
        jmp     .member
.id:
        call    loose_text
        test    eax, eax
        jz      .skip
        mov     [cl_id], rax
        mov     [cl_id+8], rdx
        jmp     .member
.args:
        cmp     byte [r12], '{'
        je      .args_object
        call    loose_text              ; the JSON as a text
        test    eax, eax
        jz      .skip
        mov     [cl_args], rax
        mov     [cl_args+8], rdx
        jmp     .member
.args_object:
        call    args_here
        jmp     .member

.members_done:
        RESTORE r13, qword [cl_final]
        cmp     dword [cl_name], V_STR
        je      .good
        cmp     ebp, 1                  ; {"f": {"a": 1}}
        jne     .none
        cmp     byte [rbx], '{'
        jne     .none
        mov     rax, [cl_key]
        mov     rdx, [cl_key+8]
        mov     [cl_name], rax
        mov     [cl_name+8], rdx
        mov     r12, rbx
        push    r13
        mov     r13, r15
        call    args_here
        pop     r13
.good:
        cmp     dword [cl_args], V_STR
        je      .have_args
        VTEXT   "{}"
        mov     [cl_args], rax
        mov     [cl_args+8], rdx
.have_args:
        mov     r12, r15
        call    tool_find
        or      eax, 1
        jmp     .ret
.none:
        mov     r12, r14
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r14, r15
        ret
.is_one:                                ; is cl_key one of the names rdi?  -> ZF
        SAVE    r14
        mov     r14, rdi
.key_next:
        call    next_mark
        jz      .key_none
        mov     rsi, [cl_key]
        mov     rdx, [cl_key+8]
        call    same_text
        jne     .key_next
        jmp     .key_ret
.key_none:
        or      eax, 1
.key_ret:
        RESTORE r14
        ret

; Arguments between marks from r12 on, as members of an object: rsi, rdx = the schema of that object
; edi = 1: as items of a list.  Writes them, and moves r12 behind them
tags_here:
        SAVE    rbx, rbp, r14, r15
        SAVE    rsi, rdx                ; [rsp+8], [rsp]
        mov     r15d, edi
        xor     ebp, ebp
        mov     dil, '{'
        test    r15d, r15d
        jz      .open
        mov     dil, '['
.open:
        call    put_char
.next:
        mov     r14, r12
        lea     rdi, [fm_key]
        call    seq_ask
        jne     .done
        cmp     r12, r13
        jae     .some
        cmp     byte [r12], '/'         ; </invoke> is not the name of an argument
        jne     .some
        mov     r12, r14
        jmp     .done
.some:
        ; the name goes as far as the first mark after it
        mov     rsi, [fm_key_text+VAL.v]
        mov     edx, [fm_key_text+VAL.len]
        add     rdx, rsi
        call    atom_next
        mov     r14, r12
.key_end:
        cmp     r12, r13
        jae     .key_ended
        mov     al, [rsi]
        cmp     al, [r12]
        jne     .key_step
        SAVE    rsi, rcx, r12
        call    atom_here
        RESTORE rsi, rcx, r12
        cmp     eax, 1
        je      .key
        cmp     eax, 2
        jne     .key_step
        cmp     dword [cl_final], 0
        je      text_ends
.key_step:
        inc     r12
        jmp     .key_end
.key_ended:
        cmp     dword [cl_final], 0
        je      text_ends
        jmp     .done
.key:
        mov     rdx, r14
        mov     rsi, r12
        sub     rsi, r14
        shl     rsi, 32
        or      rsi, V_STR
        mov     edi, 3
        xor     ecx, ecx
        call    strip
        mov     [cl_key], rax
        mov     [cl_key+8], rdx

        ; the marks between name and value can say what the value is
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        test    r15d, r15d
        jnz     .item_schema
        FIELD   "properties"
        mov     rsi, rax
        mov     rdi, [cl_key+8]
        mov     ecx, [cl_key+4]
        call    member
        jmp     .schema
.item_schema:
        FIELD   "items"
.schema:
        mov     rbx, rdx                ; r14, rbx = the schema of the value
        mov     r14, rax
        mov     rsi, rax
        xor     edi, edi
        call    schema_types
        push    rax
        mov     rsi, [fm_key_text]
        mov     rdx, [fm_key_text+8]
        mov     rcx, [fm_key_raw]
        mov     r8, [fm_key_raw+8]
        call    same_text
        pushf
        lea     rdi, [fm_key_text]
        call    seq_ask
        jne     .other_kind
        popf
        je      .value
        mov     dword [rsp], TY_STR
        jmp     .value
.other_kind:
        lea     rdi, [fm_key_raw]
        call    seq_ask
        je      .raw_kind
        ; type="boolean": over it, up to the last mark
        mov     rsi, [fm_key_text]
        mov     rdx, [fm_key_text+8]
        call    last_atom
        mov     [cl_atom], rax
        mov     [cl_atom+8], rdx
.kind_word:
        cmp     r12, r13
        jae     .kind_ended
        lea     rdi, [cl_atom]
        SAVE    r12
        call    seq_ask
        RESTORE rcx
        je      .raw_kind
        lea     r12, [rcx+1]
        jmp     .kind_word
.kind_ended:
        cmp     dword [cl_final], 0
        je      text_ends
.raw_kind:
        popf
        mov     dword [rsp], TY_ALL & ~TY_STR
.value:
        ; <parameter=a>\n: this line end does not belong to the value
        mov     rcx, [fm_key_text+8]
        mov     eax, [fm_key_text+4]
        cmp     byte [rcx+rax-1], 10
        jne     .find_end
        cmp     r12, r13
        jae     .line_ended
        cmp     byte [r12], 13
        jne     .line_end
        inc     r12
        cmp     r12, r13
        jae     .line_ended
.line_end:
        cmp     byte [r12], 10
        jne     .find_end
        inc     r12
        jmp     .find_end
.line_ended:
        cmp     dword [cl_final], 0
        je      text_ends
.find_end:
        call    value_find              ; -> rax, rdx = the value
        mov     r8, rax
        mov     r9, rdx
        test    ebp, ebp
        jz      .first
        SAVE    r8, r9
        mov     dil, ','
        call    put_char
        RESTORE r8, r9
.first:
        inc     ebp
        test    r15d, r15d
        jnz     .no_key
        SAVE    r8, r9
        mov     rsi, [cl_key]
        mov     rdx, [cl_key+8]
        call    json_text
        mov     dil, ':'
        call    put_char
        RESTORE r8, r9
.no_key:
        pop     rdi                     ; what it can be
        test    edi, TY_STR
        jnz     .plain
        test    edi, TY_OBJ | TY_LIST
        jz      .plain
        ; perhaps with marks inside
        SAVE    r8, r9, r12, r13, rdi, qword [cl_final]
        mov     dword [cl_final], 1
        mov     r12, r9
        mov     r13, r8
        shr     r13, 32
        add     r13, r9
        lea     rdi, [fm_key]
        SAVE    r12
        call    seq_ask
        RESTORE r12
        jne     .no_marks
        mov     rsi, r14
        mov     rdx, rbx
        mov     edi, [rsp+8]            ; what it can be
        test    edi, TY_OBJ
        setz    dil
        movzx   edi, dil
        call    tags_here
        RESTORE r8, r9, r12, r13, rdi, qword [cl_final]
        jmp     .next
.no_marks:
        RESTORE r8, r9, r12, r13, rdi, qword [cl_final]
.plain:
        mov     rsi, r8
        mov     rdx, r9
        cmp     dword [cl_cut], 0
        jne     .cut
        call    put_typed
        jmp     .next
.cut:                                   ; its end is missing: so it stays, the closing brackets too
        cmp     dword [cl_final], 2
        jne     .cut_repair
        call    json_text
        dec     qword [sb_n]            ; (without the quote at its end)
        add     rsp, 16
        jmp     .ret
.cut_repair:
        call    put_typed
.done:
        mov     dil, '}'
        test    r15d, r15d
        jz      .close
        mov     dil, ']'
.close:
        call    put_char
        add     rsp, 16
.ret:
        RESTORE rbx, rbp, r14, r15
        ret

last_atom:                              ; rsi, rdx = literal -> rax, rdx = its last mark
        SAVE    rbx
        shr     rsi, 32
        lea     r8, [rdx+rsi]
        mov     rbx, rdx
        xor     r9d, r9d
        mov     rsi, rdx
.next:
        mov     rdx, r8
        call    atom_next
        jz      .done
        mov     rbx, rsi
        mov     r9d, ecx
        add     rsi, rcx
        jmp     .next
.done:
        mov     rdx, rbx
        mov     rax, r9
        shl     rax, 32
        or      rax, V_STR
        RESTORE rbx
        ret

; A value from r12 up to the mark after it -> rax, rdx = the text, r12 = behind the mark, [cl_cut] = 1: there was none
value_find:
        SAVE    rbx, rbp, r14, r15
        mov     dword [cl_cut], 0
        mov     rbx, r12
        mov     r14, r12
        xor     r15d, r15d              ; 1 = <![CDATA[ ... ]]>
        LSTR    rdi, ecx, "<![CDATA["
        mov     rax, r13
        sub     rax, r12
        cmp     rax, rcx
        jb      .maybe_cdata
        mov     rsi, r12
        push    rcx
        repe    cmpsb
        pop     rcx
        jne     .find
        inc     r15d
        add     rbx, rcx
        mov     r14, rbx
.cdata:                                 ; its end is the only thing that counts
        lea     rax, [r14+3]
        cmp     rax, r13
        ja      .ended
        cmp     word [r14], ']]'
        jne     .cdata_next
        cmp     byte [r14+2], '>'
        je      .cdata_end
.cdata_next:
        inc     r14
        jmp     .cdata
.cdata_end:
        mov     rbp, r14
        lea     r12, [r14+3]
        lea     rdi, [fm_val_end]
        call    seq_ask
        jmp     .text
.maybe_cdata:                           ; the text is too short to tell
        test    rax, rax
        jz      .find
        mov     rsi, r12
        mov     ecx, eax
        repe    cmpsb
        jne     .find
        cmp     dword [cl_final], 0
        je      text_ends
.find:
        mov     rsi, [fm_val_end+VAL.v]
        mov     edx, [fm_val_end+VAL.len]
        add     rdx, rsi
        call    atom_next
        jz      .ended                  ; there is no such mark
        mov     al, [rsi]
.scan:
        cmp     r14, r13
        jae     .ended
        cmp     al, [r14]
        je      .look
        inc     r14
        jmp     .scan
.look:
        mov     rbp, r14                ; perhaps here
        mov     r12, r14
        lea     rdi, [fm_val_end]
        call    seq_ask
        jne     .not_here
        mov     r14, r12
        ; what follows must be the next argument or the end of the call: a text can have this mark in it
        call    white
        cmp     r12, r13
        jae     .end_of_text
        lea     rdi, [fm_key]
        call    seq_ask
        je      .here
        lea     rdi, [fm_rest]
        call    set_ask
        je      .here
.not_here:
        lea     r14, [rbp+1]
        jmp     .find
.end_of_text:
        cmp     dword [cl_final], 0
        je      text_ends
.here:
        mov     r12, r14
.text:
        ; \n</parameter>: nor does this line end
        mov     rax, rbp
        sub     rax, rbx
        jbe     .none
        test    r15d, r15d
        jnz     .whole
        mov     rcx, [fm_val_end+VAL.v]
        cmp     byte [rcx], 10
        jne     .whole
        cmp     byte [rbx+rax-1], 10
        jne     .whole
        dec     rax
        jz      .whole
        cmp     byte [rbx+rax-1], 13
        jne     .whole
        dec     rax
.whole:
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, rbx
.ret:
        RESTORE rbx, rbp, r14, r15
        ret
.none:
        xor     eax, eax
        jmp     .whole
.ended:
        cmp     dword [cl_final], 0
        je      text_ends
        mov     dword [cl_cut], 1
        mov     rbp, r13
        mov     r12, r13
        jmp     .text

; The next call in a text that begins with the marks of calls.
; rdi = text, rsi = bytes, edx = 0: it may go on, 1: it is complete, 2: it was cut off
; -> eax = 1: here is one, in cl_name, cl_args, cl_id, and rdx = bytes that are done with
;          0: more of the text is needed
;          2: no call follows; rdx = bytes that belonged to the calls
;          3: a call was cut off before anything could be known of it
calls_next:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [cl_stack], rsp
        mov     [cl_final], edx
        mov     [cl_begin], rdi
        mov     r12, rdi
        lea     r13, [rdi+rsi]
        mov     dword [cl_id], V_UNDEF
        mov     dword [cl_cut], 0
.again:
        call    white
        cmp     r12, r13
        jae     .end
        mov     r14, r12
        cmp     dword [fm_call+VAL.len], 0
        je      .marks
        lea     rdi, [fm_call]
        call    seq_ask
        je      .named
.marks:
        lea     rdi, [fm_lead]
        call    set_ask
        je      .mark
        lea     rdi, [fm_rest]
        call    set_ask
        je      .mark
        mov     al, [r12]
        cmp     al, '{'
        je      .object
        cmp     al, ','
        je      .over
        cmp     al, ';'
        je      .over
        cmp     al, '['
        je      .over
        cmp     al, ']'
        je      .over
        cmp     dword [fm_loose], 0
        je      .none
        ; f(a=1)
        mov     r8, r12
.word:
        cmp     r8, r13
        jae     .word_ended
        mov     al, [r8]
        call    name_char
        jne     .word_done
        inc     r8
        jmp     .word
.word_ended:
        cmp     dword [cl_final], 0
        je      text_ends
        jmp     .none
.word_done:
        cmp     r8, r12
        je      .none
        cmp     al, '('
        jne     .none
        jmp     .named
.over:
        inc     r12
        jmp     .again
.mark:                                  ; a name comes after the last mark before names
        cmp     dword [fm_call+VAL.len], 0
        je      .again
        mov     ecx, [cl_atom+VAL.len]
        cmp     ecx, [fm_last+VAL.len]
        jne     .again
        mov     rsi, [cl_atom+VAL.v]
        mov     rdi, [fm_last+VAL.v]
        repe    cmpsb
        jne     .again
.named:
        call    white
        cmp     al, '{'                 ; an object where others have the name
        je      .object
        cmp     al, '['
        je      .again
        call    name_here
        jz      .none
        call    id_here
        lea     rdi, [fm_name_end]
        call    seq_loose
        call    white
        cmp     r12, r13
        jb      .args
        cmp     dword [cl_final], 0
        je      text_ends
.args:
        cmp     al, '{'
        je      .piece
        cmp     al, '('
        je      .piece
        cmp     dword [fm_kind], FK_TAGS
        je      .tags
        VTEXT   "{}"
        jmp     .args_set
.piece:
        call    args_here
        jmp     .good
.tags:
        SB_BEGIN
        mov     rsi, [cl_schema]
        mov     rdx, [cl_schema+8]
        xor     edi, edi
        call    tags_here
        SB_END
.args_set:
        mov     [cl_args], rax
        mov     [cl_args+8], rdx
.good:
        mov     eax, 1
        jmp     .done
.object:
        call    object_here
        jnz     .good
.none:
        mov     r12, r14
        mov     eax, 2
        cmp     eax, [cl_final]
        jne     .done
        mov     rdi, [cl_begin]         ; if there could be more, would that be waited for?
        mov     rsi, r13
        sub     rsi, rdi
        xor     edx, edx
        call    calls_next
        mov     dword [cl_final], 2
        cmp     eax, 1
        mov     eax, 2
        adc     eax, 0
        jmp     .done
.end:
        mov     eax, [cl_final]
        test    eax, eax
        jz      text_ends
        cmp     eax, 2                  ; cut off after the first marks of a call
        mov     eax, 2
        jne     .done
        inc     eax
.done:
        mov     rdx, r12
        sub     rdx, [cl_begin]
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

id_here:                                ; r12 = behind a name: with functions.f:0 it is also the id of the call
        cmp     r12, r13
        jae     .ret
        cmp     byte [r12], ':'
        jne     .ret
        cmp     dword [cl_id], V_UNDEF
        jne     .ret
        mov     rdx, [cl_name+VAL.v]
        sub     rdx, 10
        cmp     rdx, [cl_begin]
        jb      .ret
        mov     rax, 'function'
        cmp     [rdx], rax
        jne     .ret
        cmp     word [rdx+8], 's.'
        jne     .ret
        mov     r8, r12
.digit:
        inc     r8
        cmp     r8, r13
        jae     .ended
        movzx   eax, byte [r8]
        sub     eax, '0'
        cmp     eax, 9
        jbe     .digit
.set:
        mov     [cl_id+VAL.v], rdx
        sub     r8, rdx
        mov     [cl_id+VAL.len], r8d
        mov     dword [cl_id], V_STR
.ret:
        ret
.ended:
        cmp     dword [cl_final], 0
        jne     .set
        jmp     text_ends

; The arguments of a call whose name is known, everything as in calls_next
args_next:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [cl_stack], rsp
        mov     [cl_final], edx
        mov     [cl_begin], rdi
        mov     r12, rdi
        lea     r13, [rdi+rsi]
        mov     dword [cl_id], V_UNDEF
        call    white
        cmp     r12, r13
        jb      .some
        cmp     dword [cl_final], 0
        je      text_ends
.none:
        VTEXT   "{}"
        mov     [cl_args], rax
        mov     [cl_args+8], rdx
        jmp     calls_next.good
.some:
        cmp     al, '{'
        jne     .none
        call    args_here
        jmp     calls_next.good

; ---- how the model writes calls ----------------------------------------------

; The words that stand nowhere else
%define ZQ_CALL1 '{"id":"call00001","type":"function","function":{"name":"zq_first","arguments":', \
                 '{"zq_ka":"zq_va","zq_kb":"zq_vb","zq_kd":7341}}}'
%define ZQ_CALL2 ',{"id":"call00002","type":"function","function":{"name":"zq_second","arguments":{"zq_kc":"zq_vc"}}}'
%define ZQ_TOOLS '"tools":[{"type":"function","function":{"name":"zq_first","description":"d","parameters":{"type":"object",', \
                 '"properties":{"zq_ka":{"type":"string"},"zq_kb":{"type":"string"},"zq_kd":{"type":"integer"}}}}},', \
                 '{"type":"function","function":{"name":"zq_second","description":"d","parameters":{"type":"object",', \
                 '"properties":{"zq_kc":{"type":"string"}}}}}]'

ZQ_ONE          equ 1                   ; variants: only one call,
ZQ_THINK        equ 2                   ;   with empty thoughts,
ZQ_AFTER        equ 4                   ;   the conversation goes on,
ZQ_NULL         equ 8                   ;   and no content instead of an empty one

section .bss
lr_begin        resd 1                  ; places in the text of the template: where the reply begins,
lr_name         resd 1                  ;   the first name and its end,
lr_name_end     resd 1
lr_args         resd 1                  ;   the arguments and their end,
lr_args_end     resd 1
lr_second       resd 1                  ;   the same of the second call, -1 = there is none
lr_tail         resd 1
lr_key          resd 1
lr_plain        resb VAL_size           ; the text with a usual answer
lr_text         resb VAL_size
section CODE

; rdi, ecx = part of the text rbx, esi = from here, edx = to here -> eax = its last place there, SF set: nowhere
last_of:
        mov     r8d, ecx
        mov     r9d, edx
        sub     r9d, ecx
.place:
        cmp     r9d, esi
        jl      .none
        movsxd  rax, r9d
        add     rax, rbx
        xor     ecx, ecx
.char:
        cmp     ecx, r8d
        jae     .found
        mov     dl, [rax+rcx]
        cmp     dl, [rdi+rcx]
        jne     .next
        inc     ecx
        jmp     .char
.next:
        dec     r9d
        jmp     .place
.found:
        mov     eax, r9d
        test    eax, eax
        ret
.none:
        or      eax, -1
        ret

; LAST "word", from, to   -> eax and the flags as above
%macro LAST 3
        mov     esi, %2
        mov     edx, %3
        LSTR    rdi, ecx, %1
        call    last_of
%endmacro

lr_slice:                               ; esi, edx = from, to in the text rbx -> rax, rdx = that part
        sub     edx, esi
        jg      .some
        xor     edx, edx
.some:
        mov     eax, edx
        shl     rax, 32
        or      rax, V_STR
        movsxd  rdx, esi
        add     rdx, rbx
        ret

; A literal for later: rax, rdx = text -> rax, rdx = a copy that lives as long as the template,
; with a byte H_* for every word that is different each time
lit_keep:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdx
        mov     rbp, rax
        shr     rbp, 32
        add     rbp, rdx
        push    qword [ar_now]
        lea     rcx, [tpl_arena]
        mov     [ar_now], rcx
        mov     rdi, rax
        shr     rdi, 32
        inc     rdi
        call    ar_alloc
        pop     qword [ar_now]
        mov     r12, rax
        mov     r13, rax
.next:
        cmp     rbx, rbp
        jae     .done
        lea     r9, [lit_words]
.word:
        movzx   ecx, byte [r9]
        test    ecx, ecx
        jz      .char
        lea     rax, [rbx+rcx]
        cmp     rax, rbp
        ja      .word_next
        lea     rdi, [r9+1]
        mov     rsi, rbx
        mov     edx, ecx
        repe    cmpsb
        mov     ecx, edx
        jne     .word_next
        mov     al, [r9+rcx+1]
        mov     [r13], al
        inc     r13
        add     rbx, rcx
        jmp     .next
.word_next:
        lea     r9, [r9+rcx+2]
        jmp     .word
.char:
        mov     al, [rbx]
        mov     [r13], al
        inc     rbx
        inc     r13
        jmp     .next
.done:
        mov     rdx, r12
        mov     rax, r13
        sub     rax, r12
        shl     rax, 32
        or      rax, V_STR
        RESTORE rbx, rbp, r12, r13
        ret

section .rdata
lit_words:      db 9, "call00001", H_ID, 9, "call00002", H_ID, 8, "zq_first", H_NAME, 9, "zq_second", H_NAME
                db 5, "zq_ka", H_KEY, 5, "zq_kb", H_KEY, 5, "zq_kc", H_KEY, 5, "zq_kd", H_KEY, 0
section CODE

; KEEP variable, from, to     keeps this part of the text as a literal
%macro KEEP 3
        mov     esi, %2
        mov     edx, %3
        call    lr_slice
        call    lit_keep
        mov     [%1], rax
        mov     [%1+8], rdx
%endmacro

same_tail:                              ; rsi, rdx and rcx, r8 = texts -> eax = bytes that are the same at their ends
        shr     rsi, 32
        shr     rcx, 32
        xor     eax, eax
.next:
        dec     rsi
        js      .ret
        dec     rcx
        js      .ret
        mov     r9b, [rdx+rsi]
        cmp     r9b, [r8+rcx]
        jne     .ret
        inc     eax
        jmp     .next
.ret:
        ret

; rsi, rdx = literal, edi = bytes at its end -> eax = where the first whole mark in these bytes begins
whole_marks:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdx
        shr     rsi, 32
        lea     rbp, [rdx+rsi]
        mov     r12, rbp
        sub     r12, rdi
        xor     r13d, r13d
        mov     rsi, rbx
.next:
        mov     rdx, rbp
        call    atom_next
        jz      .none
        cmp     rsi, r12
        jb      .skip
        lea     rax, [rsi+2]
        cmp     rax, rbp
        jae     .is_closing
        mov     rax, rsi
        cmp     word [rsi+1], '<]'
        je      .found
.is_closing:
        mov     al, [rsi]               ; > and "] belong to what stands before them, if they are alone
        cmp     al, '>'
        je      .closing
        cmp     al, '"'
        je      .closing
        cmp     al, ']'
        je      .closing
        cmp     al, ')'
        je      .closing
        cmp     al, "'"
        je      .closing
        mov     rax, rsi
        jmp     .found
.closing:
        test    r13, r13
        cmovz   r13, rsi
.skip:
        add     rsi, rcx
        jmp     .next
.none:
        mov     rax, r13
        test    rax, rax
        jnz     .found
        mov     rax, rbp
.found:
        sub     rax, rbx
        RESTORE rbx, rbp, r12, r13
        ret

; Writes a conversation with calls (edx = ZQ_*), ecx = 1: with an answer instead -> rax, rdx = it, V_BAD: that does not work
zq_render:
        SAVE    rbx, r12
        mov     ebx, edx
        mov     r12d, ecx
        SB_BEGIN
        PUT     '{"messages":[{"role":"user","content":"@u@"},{"role":"assistant","content":"'
        test    r12d, r12d
        jz      .no_answer
        PUT     '@c@'
.no_answer:
        PUT     '"'
        test    ebx, ZQ_THINK
        jz      .no_thoughts
        PUT     ',"reasoning_content":""'
.no_thoughts:
        test    r12d, r12d
        jnz     .calls_done
        PUT     ',"tool_calls":[', ZQ_CALL1
        test    ebx, ZQ_ONE
        jnz     .one
        PUT     ZQ_CALL2
.one:
        PUT     ']'
.calls_done:
        PUT     '}'
        test    ebx, ZQ_AFTER
        jz      .no_after
        test    r12d, r12d
        jnz     .user
        PUT     ',{"role":"tool","tool_call_id":"call00001","name":"zq_first","content":"ok"}'
        test    ebx, ZQ_ONE
        jnz     .no_after
        PUT     ',{"role":"tool","tool_call_id":"call00002","name":"zq_second","content":"ok"}'
        jmp     .no_after
.user:
        PUT     ',{"role":"user","content":"@v@"}'
.no_after:
        PUT     '],', ZQ_TOOLS, ',"add_generation_prompt":false}'
        SB_END
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    json_read
        mov     rdi, rdx
        call    prompt_text
        RESTORE rbx, r12
        ret

; Finds out how the template of the model writes calls, see the beginning of this file
calls_learn:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     eax, eax
        lea     rdi, [fm_begin]
        mov     ecx, (fm_end - fm_begin) / 8
        rep     stosq
        mov     dword [ct_objects], 1
        mov     dword [ct_calls], 3
        call    shape_clear
        mov     rax, [ct_text]
        mov     rdx, [ct_text+8]
        HAS_TEXT "<|channel|>"
        test    ecx, ecx
        jz      .no_heads
        HAS_TEXT "<|message|>"
        test    ecx, ecx
        jz      .no_heads
        mov     dword [fm_kind], FK_HEAD
        mov     dword [fs_args], FA_HEAD
        lea     rdi, [run_arena]
        call    use_arena
        call    heads_learn
        jmp     .ret
.no_heads:
        lea     rdi, [run_arena]
        call    use_arena
        xor     ebp, ebp                ; variant after variant
.variant:
        lea     rcx, [zq_order]
        movzx   edx, byte [rcx+rbp]
        xor     ecx, ecx
        test    edx, ZQ_NULL
        setnz   cl
        mov     [ct_null], ecx
        xor     ecx, ecx
        call    zq_render
        cmp     eax, V_STR
        jne     .variant_next
        mov     [lr_text], rax
        mov     [lr_text+8], rdx
        mov     rbx, rdx
        shr     rax, 32
        mov     r12d, eax
        LAST    "@u@", 0, r12d
        js      .variant_next
        lea     r13d, [rax+3]
        LAST    "zq_va", r13d, r12d
        js      .variant_next
        mov     r14d, eax               ; (the name can stand behind the value once more)
        LAST    "zq_ka", r13d, r14d
        js      .variant_next
        mov     r14d, eax
        cmp     r14d, r13d
        je      .variant_next
        cmp     byte [rbx+r14-1], "'"   ; {'a': 1}: it does not expect an object here
        jne     .good
        cmp     dword [ct_objects], 0
        je      .variant_next
        mov     dword [ct_objects], 0
        jmp     .variant
.variant_next:
        inc     ebp
        cmp     ebp, zq_order_end - zq_order
        jb      .variant
        mov     dword [ct_objects], 1
        mov     dword [ct_calls], 0     ; it knows no calls
        mov     dword [ct_null], 0
        call    calls_guess
        jmp     .ret

.good:
        lea     rcx, [zq_order]
        test    byte [rcx+rbp], ZQ_ONE
        jz      .several
        mov     dword [ct_calls], 1     ; only one in each reply
.several:
        mov     [lr_key], r14d
        ; where does the reply begin?  There where a usual answer looks different
        lea     rcx, [zq_order]
        movzx   edx, byte [rcx+rbp]
        mov     ecx, 1
        call    zq_render
        mov     dword [lr_plain], V_UNDEF
        cmp     eax, V_STR
        jne     .begin_known
        mov     [lr_plain], rax
        mov     [lr_plain+8], rdx
        shr     rax, 32
        cmp     eax, r12d
        cmova   eax, r12d
        xor     ecx, ecx
.same:
        cmp     ecx, eax
        jae     .same_end
        mov     sil, [rdx+rcx]
        cmp     sil, [rbx+rcx]
        jne     .same_end
        inc     ecx
        jmp     .same
.same_end:
        cmp     ecx, r13d
        jbe     .begin_known
        mov     r13d, ecx
        mov     eax, [lr_plain+4]       ; and of the usual answer only that part is of interest
        sub     eax, ecx
        mov     [lr_plain+4], eax
        add     [lr_plain+8], rcx
.word_begin:                            ; not in the middle of a mark
        mov     al, [rbx+r13]
        cmp     al, '<'
        je      .begin_known
        cmp     al, '['
        je      .begin_known
        cmp     al, '{'
        je      .begin_known
        cmp     al, ' '
        jbe     .begin_known
        cmp     byte [rbx+r13-1], ' '
        jbe     .begin_known
        dec     r13d
        jmp     .word_begin
.begin_known:
        call    marks_over              ; the marks of thoughts are no marks of calls
        mov     [lr_begin], r13d

        ; What is the first argument like?
        mov     r14d, [lr_key]
        mov     al, [rbx+r14-1]
        mov     cl, [rbx+r14+5]
        cmp     cl, '='
        je      .python
        cmp     al, '{'
        je      .bare
        cmp     al, '"'
        jne     .tags
        lea     eax, [r14+5]
        cmp     byte [rbx+rax], '\'     ; an object as a text in an object: {\"a\": 1}
        jne     .not_escaped
        inc     eax
.not_escaped:
        cmp     byte [rbx+rax], '"'
        jne     .tags
.colon:
        inc     eax
        cmp     eax, r12d
        jae     .tags
        cmp     byte [rbx+rax], ' '
        jbe     .colon
        cmp     byte [rbx+rax], ':'
        jne     .tags
        LAST    "{", 0, r14d
        jmp     .object

.python:                                ; f(a=1)
        LAST    "(", 0, r14d
        mov     [lr_args], eax
        mov     dword [fm_loose], 1
        jmp     .one_piece
.bare:                                  ; f{a:1}
        lea     eax, [r14-1]
        mov     [lr_args], eax
        jmp     .one_piece

        ; An object.  Does it stand in another one?
.object:
        mov     [lr_args], eax
        xor     r15d, r15d
.outward:
        mov     r14d, eax
        mov     esi, eax
        call    before
        cmp     al, '"'                 ; the object as a text
        jne     .not_text
        call    before
.not_text:
        cmp     al, ':'
        jne     .outside
        inc     r15d
        xor     ecx, ecx                ; brackets that are closed again before it
.open:
        dec     esi
        cmp     esi, [lr_begin]
        jl      .none
        mov     al, [rbx+rsi]
        cmp     al, '}'
        je      .shut
        cmp     al, ']'
        je      .shut
        cmp     al, '['
        je      .opened
        cmp     al, '{'
        jne     .open
.opened:
        dec     ecx
        jns     .open
        mov     eax, esi
        jmp     .outward
.shut:
        inc     ecx
        jmp     .open
.outside:
        test    r15d, r15d
        jz      .one_piece

        ; {"name": ..., "arguments": ...}: only what stands around these objects is of interest
        mov     dword [fm_kind], FK_JSON
        lea     r13d, [rsi+1]           ; end of the text before it, without white space
        mov     eax, r14d
        call    whole_end
        mov     r15d, eax
        mov     esi, r13d
        call    after_objects
        jmp     .starts

        ; the name, then the arguments in one piece
.one_piece:
        mov     dword [fm_kind], FK_NAME
        mov     eax, [lr_args]
        call    whole_end
        mov     [lr_args_end], eax
        LAST    "zq_first", [lr_begin], [lr_args]
        js      .only_id
        mov     [lr_name], eax
        add     eax, 8
        jmp     .name_known
.only_id:
        LAST    "call00001", [lr_begin], [lr_args]
        js      .none
        mov     [lr_name], eax
        add     eax, 9
        mov     dword [fm_by_id], 1
.name_known:
        mov     [lr_name_end], eax
        KEEP    fm_name_end, [lr_name_end], [lr_args]
        call    second_call             ; -> lr_second, and lr_tail = what follows the arguments of it
        call    name_marks
        jmp     .starts

        ; every argument between marks of its own
.tags:
        mov     dword [fm_kind], FK_TAGS
        LAST    "zq_first", [lr_begin], [lr_key]
        js      .none
        mov     [lr_name], eax
        add     eax, 8
        mov     [lr_name_end], eax
        LAST    "zq_va", [lr_key], r12d
        js      .none
        mov     r13d, eax               ; first value
        mov     ecx, [lr_key]
        add     ecx, 5
        KEEP    fm_key_text, ecx, r13d
        LAST    "zq_vb", r13d, r12d
        js      .none
        mov     r14d, eax
        LAST    "zq_kb", r13d, r14d
        js      .none
        mov     r14d, eax               ; second name
        ; what stands before both names is the mark before names
        mov     esi, [lr_name_end]
        mov     edx, [lr_key]
        call    lr_slice
        SAVE    rax, rdx
        lea     esi, [r13+5]
        mov     edx, r14d
        call    lr_slice
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        call    same_tail
        mov     edi, eax
        RESTORE rsi, rdx
        call    whole_marks
        add     eax, [lr_name_end]
        mov     r15d, eax
        mov     [lr_key_mark], eax
        KEEP    fm_name_end, [lr_name_end], r15d
        KEEP    fm_key, r15d, [lr_key]
        sub     r15d, [lr_key]          ; - bytes of that mark
        add     r15d, r14d
        lea     ecx, [r13+5]
        KEEP    fm_val_end, ecx, r15d
        LAST    "7341", r14d, r12d
        js      .none
        mov     r13d, eax
        LAST    "zq_kd", r14d, r13d
        js      .none
        lea     ecx, [rax+5]
        KEEP    fm_key_raw, ecx, r13d
        lea     r14d, [r13+4]           ; end of the last value
        mov     [lr_args_end], r14d
        call    second_tags
        call    name_marks
        jmp     .starts

.none:                                  ; no idea
        xor     eax, eax
        lea     rdi, [fm_begin]
        mov     ecx, (fm_end - fm_begin) / 8
        rep     stosq
        jmp     .ret

.starts:
        call    find_starts
        call    shape_learn
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

section .rdata
zq_order:       db 0, ZQ_THINK, ZQ_ONE, ZQ_ONE | ZQ_THINK, ZQ_AFTER, ZQ_AFTER | ZQ_THINK, \
                   ZQ_AFTER | ZQ_ONE, ZQ_AFTER | ZQ_ONE | ZQ_THINK, ZQ_NULL, ZQ_NULL | ZQ_ONE, ZQ_NULL | ZQ_AFTER
zq_order_end:
section CODE

before:                                 ; esi = place in the text rbx -> esi = the one before it that is no white space, al = it
        dec     esi
        js      .none
        mov     al, [rbx+rsi]
        cmp     al, ' '
        jbe     before
        ret
.none:
        xor     eax, eax
        ret

whole_end:                              ; eax = where a value begins in the text rbx, of r12d bytes -> eax = its end
        SAVE    r12, r13
        lea     r13, [rbx+r12]
        mov     eax, eax
        lea     r12, [rbx+rax]
        mov     dword [cl_final], 1
        call    value_end
        mov     rax, r12
        sub     rax, rbx
        RESTORE r12, r13
        ret

marks_over:                             ; r13d = place in the text rbx: over white space and marks of thoughts and answers
        SAVE    r14, r15
.again:
        cmp     r13d, r12d
        jae     .ret
        cmp     byte [rbx+r13], ' '
        ja      .marks
        inc     r13d
        jmp     .again
.marks:
        lea     r14, [think_table]
        call    .look
        je      .again
        lea     r14, [skip_marks]
        call    .look
        je      .again
        cmp     dword [ct_part], V_STR
        jne     .ret
        mov     eax, [ct_part+4]
        lea     edx, [r13+rax]
        cmp     edx, r12d
        ja      .ret
        mov     ecx, eax
        mov     rdi, [ct_part+8]
        lea     rsi, [rbx+r13]
        repe    cmpsb
        jne     .ret
        mov     r13d, edx
        jmp     .again
.ret:
        RESTORE r14, r15
        ret
.look:                                  ; one of the names r14 here? -> ZF set: yes, and r13d is behind it
        call    next_mark
        jz      .no
        mov     rax, rcx
        shr     rax, 32
        mov     r15d, eax
        lea     edx, [r13+rax]
        cmp     edx, r12d
        ja      .look
        mov     ecx, eax
        mov     rdi, r8
        lea     rsi, [rbx+r13]
        repe    cmpsb
        jne     .look
        add     r13d, r15d
        cmp     eax, eax
        ret
.no:
        or      eax, 1
        ret

; Second call with its arguments in one piece -> [lr_second] = its name or -1, [lr_tail] = the end of the last call
second_call:
        mov     dword [lr_second], -1
        mov     eax, [lr_args_end]
        mov     [lr_tail], eax
        cmp     dword [fm_by_id], 0
        jne     .id
        LAST    "zq_second", [lr_args_end], r12d
        jmp     .found
.id:
        LAST    "call00002", [lr_args_end], r12d
.found:
        js      .ret
        push    rax
        LAST    "zq_kc", eax, r12d
        pop     rcx
        js      .ret
        mov     [lr_second], ecx
        ; its arguments begin with the bracket before this name
.bracket:
        dec     eax
        mov     dl, [rbx+rax]
        cmp     dl, '{'
        je      .end
        cmp     dl, '('
        je      .end
        cmp     eax, ecx
        ja      .bracket
.end:
        call    whole_end
        mov     [lr_tail], eax
.ret:
        ret

; ... and with every argument between marks
second_tags:
        mov     dword [lr_second], -1
        mov     eax, [lr_args_end]
        mov     [lr_tail], eax
        LAST    "zq_second", [lr_args_end], r12d
        js      .ret
        push    rax
        LAST    "zq_vc", eax, r12d
        pop     rcx
        js      .ret
        mov     [lr_second], ecx
        add     eax, 5
        mov     [lr_tail], eax
.ret:
        ret

; What stands before every name, and what between and after calls: fm_lead, fm_call, fm_last, fm_rest
name_marks:
        SAVE    r13, r14
        mov     r14d, [lr_name]         ; [f(a=1)]: the bracket does not belong to the marks
        cmp     dword [fm_loose], 0
        je      .lead
        mov     esi, r14d
        call    before
        cmp     al, '['
        cmove   r14d, esi
.lead:
        KEEP    fm_lead, [lr_begin], r14d
        mov     r13d, [lr_begin]        ; with one call only we cannot know better
        cmp     dword [lr_second], 0
        jl      .call
        mov     esi, [lr_begin]
        mov     edx, r14d
        call    lr_slice
        SAVE    rax, rdx
        mov     esi, [lr_args_end]
        mov     edx, [lr_second]
        call    lr_slice
        mov     rcx, rax
        mov     r8, rdx
        mov     rsi, [rsp+8]
        mov     rdx, [rsp]
        call    same_tail
        mov     edi, eax
        RESTORE rsi, rdx
        call    whole_marks
        add     r13d, eax
.call:
        cmp     dword [fm_loose], 0
        jne     .rest
        KEEP    fm_call, r13d, r14d
        mov     rsi, rax
        call    last_atom
        mov     [fm_last], rax
        mov     [fm_last+8], rdx
.rest:
        mov     eax, [lr_args_end]
        mov     edx, [lr_second]
        test    edx, edx
        jns     .two
        mov     edx, eax
.two:
        call    keep_rest
        RESTORE r13, r14
        ret

; fm_rest = the text from eax to edx, and from [lr_tail] to the end
keep_rest:
        SAVE    r13, r14
        mov     r13d, eax
        mov     r14d, edx
        SB_BEGIN
        mov     esi, r13d
        mov     edx, r14d
        call    lr_slice
        mov     rsi, rax
        call    put_val
        mov     dil, ' '
        call    put_char
        mov     esi, [lr_tail]
        mov     edx, r12d
        call    lr_slice
        mov     rsi, rax
        call    put_val
        SB_END
        call    lit_keep
        mov     [fm_rest], rax
        mov     [fm_rest+8], rdx
        RESTORE r13, r14
        ret

; Objects: esi = end of the text before the first one, r15d = its end
after_objects:
        SAVE    r13, r14
        mov     r14d, esi
        test    r14d, r14d              ; <tool_calls>[{: the bracket is no mark, in functools[{ it is
        jz      .lead
        cmp     byte [rbx+r14-1], '['
        jne     .lead
        cmp     r14d, 2
        jb      .lead
        mov     al, [rbx+r14-2]
        cmp     al, ' '
        jbe     .bracket
        cmp     al, '>'
        je      .bracket
        cmp     al, ']'
        jne     .lead
.bracket:
        dec     r14d
.lead:
        KEEP    fm_lead, [lr_begin], r14d
        mov     [lr_args_end], r15d
        mov     [lr_tail], r15d
        mov     r13d, r15d
        LAST    "zq_kc", r15d, r12d
        js      .rest
        ; the second one begins with the first { after the first one
.open:
        cmp     byte [rbx+r13], '{'
        je      .second
        inc     r13d
        cmp     r13d, r12d
        jb      .open
        mov     r13d, r15d
        jmp     .rest
.second:
        mov     eax, r13d
        call    whole_end
        mov     [lr_tail], eax
.rest:
        mov     eax, r15d
        mov     edx, r13d
        call    keep_rest
        RESTORE r13, r14
        ret

; [fm_starts]: marks of fm_lead that a usual answer does not have
find_starts:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, [fm_lead+VAL.v]
        mov     ebp, [fm_lead+VAL.len]
        add     rbp, rbx
        xor     r12d, r12d              ; the word before
        xor     r13d, r13d
.next:
        mov     rsi, rbx
        mov     rdx, rbp
        call    atom_next
        jz      .done
        lea     rbx, [rsi+rcx]
        xor     edx, edx                ; has it a character that words do not have?
        xor     r8d, r8d
.char:
        mov     al, [rsi+r8]
        cmp     al, H_ID
        jb      .no_hole
        cmp     al, H_KEY
        jbe     .hole
.no_hole:
        cmp     al, '<'
        je      .special
        cmp     al, '['
        je      .special
        cmp     al, '|'
        je      .special
        cmp     al, '>'
        jne     .char_next
.special:
        inc     edx
.char_next:
        inc     r8d
        cmp     r8d, ecx
        jb      .char
        test    edx, edx
        jnz     .mark
        test    r12, r12                ; only a word: perhaps it belongs to the next mark
        cmovz   r12, rsi
        jmp     .next
.hole:
        xor     r12d, r12d
        jmp     .next
.mark:
        test    r12, r12                ; "function call<|role_sep|>" is one mark
        jz      .alone
        add     ecx, esi
        sub     ecx, r12d
        mov     rsi, r12
.alone:
        xor     r12d, r12d
        cmp     ecx, 3                  ; too short to tell anything
        jb      .next
        shl     rcx, 32
        or      rcx, V_STR
        mov     r14, rcx
        mov     r8, rsi
        mov     r13, rsi
        mov     rsi, [lr_plain]
        mov     rdx, [lr_plain+8]
        cmp     esi, V_STR
        jne     .new
        xor     edi, edi
        call    find_text
        test    rax, rax
        jns     .next                   ; a usual answer has it too
.new:
        mov     ecx, [fm_starts_n]
        cmp     ecx, FM_STARTS
        jae     .done
        inc     dword [fm_starts_n]
        shl     ecx, 4
        lea     rax, [fm_starts]
        mov     [rax+rcx], r14
        mov     [rax+rcx+8], r13
        jmp     .next
.done:
        cmp     dword [fm_starts_n], 0
        jne     .ret
        mov     dword [fm_bare], 1
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

; ---- the message that was found -------------------------------------------

; The members of the message that the reply has become, for an answer in JSON: "role" ... without the brackets
put_message:
        SAVE    rbx, r12, r13
        PUT     '"role":"assistant","content":'
        lea     rdx, [rp_answer]
        call    put_grown
        cmp     qword [rp_thoughts], 0
        je      .calls
        PUT     ',"reasoning_content":'
        lea     rdx, [rp_thoughts]
        call    put_grown
.calls:
        cmp     dword [rp_call_n], 0
        je      .ret
        PUT     ',"tool_calls":['
        xor     ebx, ebx
.next:
        test    ebx, ebx
        jz      .first
        PUT     ','
.first:
        PUT     '{"type":"function",'
        mov     edi, ebx
        call    put_call
        PUT     '}'
        inc     ebx
        cmp     ebx, [rp_call_n]
        jb      .next
        PUT     ']'
.ret:
        RESTORE rbx, r12, r13
        ret

put_call:                               ; edi = number of a call: "function":{"name": ..., "arguments": ...},"id": ...
        SAVE    rbx
        mov     ebx, edi
        imul    ebx, 3 * VAL_size
        mov     rax, [rp_calls]
        add     rbx, [rax+LS.at]
        PUT     '"function":{"name":'
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        call    put_text
        PUT     ',"arguments":'
        mov     rsi, [rbx+VAL_size]
        mov     rdx, [rbx+VAL_size+8]
        call    put_text
        PUT     '},"id":'
        mov     rsi, [rbx+VAL_size*2]
        mov     rdx, [rbx+VAL_size*2+8]
        call    put_text
        RESTORE rbx
        ret

put_grown:                              ; rdx = a text that grows, as JSON
        call    text_value
        mov     rsi, rax
        jmp     put_text

; ---- for tests/replies.py ---------------------------------------------------

; --replies FILE: a JSON list of {"template": file, "cases": [{"messages", "tools", "reply", "pieces", "cut"}]}.  For
; every case: the prompt, and the messages that such a reply becomes, once when all of it comes at once ("reply") and
; once when it comes in the pieces; a list in place of a piece is a control token.  A case can also have a form like a
; request, such as "response_format".  Then "fits" says whether the reply follows it: 2 = yes, 1 = its beginning, 0 = no.
; "must": the reply has to call a tool, "only": one of these, "one_call": and not more than one.  "late" says the same of a grammar
; that begins with the first call, for "reply" and for the pieces: -1 = it has not begun
section .bss
        alignb  8
opt_replies     resq 1
seen_arena      resb AR_size
seen_reply      resb AR_size
seen_texts      resq 3
seen_lens       resd 4
section CODE

replies_file:
        lea     rdi, [talk_arena]
        call    use_arena
        mov     rdi, [opt_replies]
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
        lea     rax, [seen_lens]        ; a vocabulary with three tokens, the third is what a piece says
        mov     [vt_len], rax
        mov     dword [rax], 3
        mov     dword [rax+4], 4
        lea     rax, [seen_texts]
        mov     [vt_ptr], rax
        LSTR    rcx, edx, "<s>"
        mov     [rax], rcx
        LSTR    rcx, edx, "</s>"
        mov     [rax+8], rcx
        mov     dword [vt_n], 3
        mov     dword [tok_bos], 0
        mov     dword [tok_eos], 1
        lea     rax, [.nothing]
        mov     [piece_tell], rax
        lea     rax, [seen_reply]
        mov     [rp_arena], rax
        mov     dword [rp_budget], -1
        PRINT   "["
.job:
        dec     r12d
        js      .done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        SAVE    rbx, r12
        call    .template
        RESTORE rbx, r12
        test    r12d, r12d
        jz      .job
        PRINT   ",", 10
        jmp     .job
.done:
        PRINT   "]", 10
        xor     edi, edi
        jmp     plat_exit
.no_file:
        DIE     "--replies needs a JSON file with a list"
.nothing:
        ret

.template:                              ; rsi, rdx = a job
        mov     r12, rdx
        FIELD   "template"
        mov     rsi, rax
        lea     rax, [talk_arena]
        mov     [ar_now], rax
        call    text_copy               ; with a 0 at its end
        mov     rdi, rdx
        call    plat_map_file
        test    rax, rax
        jz      .no_file
        mov     rdi, rax
        mov     rsi, rdx
        SAVE    rdi, rsi
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "ends"                  ; the texts of tokens that end a reply
        cmp     eax, V_LIST
        jne     .no_ends
        mov     [test_ends], rdx
.no_ends:
        RESTORE rdi, rsi
        call    template_use
        mov     ebx, ecx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "cases"
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        PRINT   "["
.case:
        lea     rdi, [seen_arena]
        call    use_arena
        SB_BEGIN
        PUT     "{"
        test    ebx, ebx
        jnz     .use
        call    .put_error
        jmp     .case_end
.use:
        mov     r14, [r12+8]
        mov     rsi, [r12]
        mov     rdx, r14
        FIELD   "tools"
        xor     ecx, ecx
        cmp     eax, V_LIST
        jne     .tools
        cmp     dword [rdx+LS.n], 0
        cmovne  rcx, rdx
.tools:
        mov     [call_tools], rcx
        SB_END                          ; (other texts are made in between)
        call    dict_new
        mov     r15, rdx
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "messages"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r15, "messages"
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "tools"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r15, "tools"
        mov     ecx, V_BOOL
        mov     r8d, 1
        DICT_SET r15, "add_generation_prompt"
        mov     rdi, r15
        call    think_setting
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "continue"
        mov     [go_want], edx          ; 1 = the last message goes on
        mov     rdi, r15
        call    prompt_text
        mov     [seen_prompt], rax
        mov     [seen_prompt+8], rdx
        cmp     eax, V_BAD
        jne     .prompt
        SB_BEGIN
        PUT     "{"
        call    .put_error
        jmp     .case_end
.prompt:
        mov     rdi, r14
        mov     rsi, r15
        lea     rax, [.form]
        call    try
        test    ecx, ecx
        jnz     .formed
        mov     eax, [err_len]          ; -2 and less: an error
        neg     eax
        dec     eax
.formed:
        mov     [seen_fits], eax
        lea     rax, [seen_arena]
        mov     [ar_now], rax
        SB_BEGIN
        cmp     dword [seen_fits], -1
        jge     .no_error
        PUT     ',"form_error":'
        lea     rdx, [err_text]
        mov     esi, [err_len]
        shl     rsi, 32
        or      rsi, V_STR
        call    json_text
.no_error:
        cmp     dword [seen_fits], 2
        je      .fits_well
        cmp     dword [seen_fits], -1
        je      .no_fits
        PUT     ',"grammar":'
        mov     rdi, [gp_text]
        call    str_len
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rdi
        call    json_text
.fits_well:
        PUT     ',"fits":'
        mov     edi, [seen_fits]
        call    put_int
.no_fits:
        SB_END
        mov     [seen_form], rax
        mov     [seen_form+8], rdx
        xor     ebp, ebp                ; all at once
        call    .reply
        mov     ebp, 1                  ; in pieces
        call    .reply
        cmp     dword [gr_ready], 0
        je      .no_late
        cmp     dword [gr_lazy], 0
        je      .no_late
        SB_BEGIN
        PUT     ',"late":['
        movsxd  rdi, dword [seen_late]
        call    put_int
        PUT     ','
        movsxd  rdi, dword [seen_late+4]
        call    put_int
        PUT     ']'
        cmp     dword [seen_late], 0
        je      .late_text
        cmp     dword [seen_late+4], 0
        jne     .late_end
.late_text:
        PUT     ',"grammar":'
        mov     rdi, [gp_text]
        call    str_len
        mov     rsi, rax
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rdi
        call    json_text
.late_end:
        SB_END
        mov     [seen_form], rax
        mov     [seen_form+8], rdx
.no_late:
        SB_BEGIN
        PUT     '{"prompt":'
        mov     rsi, [seen_prompt]
        mov     rdx, [seen_prompt+8]
        call    json_text
        PUT     ',"message":{'
        mov     rsi, [seen_message]
        mov     rdx, [seen_message+8]
        call    put_val
        PUT     '},"pieces":{'
        mov     rsi, [seen_message+VAL_size]
        mov     rdx, [seen_message+VAL_size+8]
        call    put_val
        PUT     '}'
        mov     rsi, [seen_form]
        mov     rdx, [seen_form+8]
        call    put_val
        PUT     ',"format":{'
        call    put_format
        PUT     '}'
.case_end:
        PUT     "}"
        SB_END
        mov     rdi, rdx
        shr     rax, 32
        mov     rsi, rax
        call    out_str
        add     r12, 16
        dec     r13d
        jz      .template_end
        PRINT   ",", 10
        jmp     .case
.template_end:
        PRINT   "]"
        ret
.form:                                  ; rdi = LS of the case, rsi = LS of the variables -> eax
        SAVE    r12, r13
        mov     r12, rdi
        mov     r13, rsi
        call    form_fields
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "must"
        mov     [rq_must], edx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "one_call"
        mov     [rq_one_call], edx
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "only"
        mov     [rq_names], rdx
        mov     rdi, r13
        mov     rsi, [seen_prompt]
        mov     rdx, [seen_prompt+8]
        call    chat_form
        or      eax, -1
        cmp     dword [gr_ready], 0
        je      .form_ret
        cmp     dword [gr_lazy], 0
        jne     .form_ret
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "reply"
        call    .fits
        cmp     eax, 2
        je      .form_ret
        push    rax
        mov     esi, V_DICT             ; the same with the marks at its end
        mov     rdx, r12
        FIELD   "whole"
        call    .fits
        pop     rcx
        cmp     eax, ecx
        cmovl   eax, ecx
.form_ret:
        RESTORE r12, r13
        ret
.fits:
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        jmp     grammar_fits
.put_error:
        PUT     '"error":'
        lea     rdx, [err_text]
        mov     esi, [err_len]
        shl     rsi, 32
        or      rsi, V_STR
        jmp     json_text

.reply:                                 ; ebp = 0: the text in "reply", 1: "pieces" -> [seen_message], number ebp
        lea     rdi, [seen_reply]
        call    use_arena
        call    reply_keeps
        mov     rax, [seen_prompt]
        mov     rdx, [seen_prompt+8]
        call    reply_begin
        call    reply_grammar
        mov     esi, V_DICT
        mov     rdx, r14
        test    ebp, ebp
        jnz     .pieces
        FIELD   "reply"
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        call    reply_feed
        jmp     .fed
.pieces:
        FIELD   "pieces"
        cmp     eax, V_LIST
        jne     .fed
        SAVE    rbx, r12
        mov     rbx, [rdx+LS.at]
        mov     r12d, [rdx+LS.n]
.piece:
        dec     r12d
        js      .pieces_end
        mov     rax, [rbx]
        mov     rdi, [rbx+8]
        add     rbx, 16
        cmp     eax, V_STR
        je      .feed
        mov     rdx, [rdi+LS.at]        ; a control token
        mov     rax, [rdx]
        mov     rdx, [rdx+8]
        shr     rax, 32
        mov     [seen_lens+8], eax
        mov     [seen_texts+16], rdx
        mov     edi, 2
        call    mark_of
        mov     rdi, rax
        mov     eax, edx
        shl     rax, 32
        test    edx, edx
        jz      .piece
.feed:
        shr     rax, 32
        mov     esi, eax
        cmp     dword [gr_on], GR_ON
        jne     .feed_reader
        SAVE    rdi, rsi
        call    grammar_text
        RESTORE rdi, rsi
        test    eax, eax
        jnz     .feed_reader
        mov     dword [gr_on], GR_OFF
.feed_reader:
        call    reply_feed
        jmp     .piece
.pieces_end:
        RESTORE rbx, r12
.fed:
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "cut"
        mov     edi, 1
        cmp     eax, V_BOOL
        jne     .end
        add     edi, edx
.end:
        call    reply_end
        or      eax, -1
        cmp     dword [gr_on], GR_WAIT
        je      .late
        xor     eax, eax
        cmp     dword [gr_on], GR_ON
        jne     .late
        call    grammar_done
.late:
        lea     rcx, [seen_late]
        mov     [rcx+rbp*4], eax
        lea     rax, [seen_arena]
        mov     [ar_now], rax
        SB_BEGIN
        call    put_message
        SB_END
        mov     ecx, ebp
        shl     ecx, 4
        lea     r8, [seen_message]
        mov     [r8+rcx], rax
        mov     [r8+rcx+8], rdx
        ret

section .bss
        alignb  8
seen_prompt     resb VAL_size
seen_message    resb VAL_size * 2
seen_form       resb VAL_size
seen_fits       resd 1
seen_late       resd 2
section .rdata
format_names:   NAMES   "lead", "call", "last", "name_end", "key", "key_text", "key_raw", "val_end", "rest", \
                        "start", "start_2", "start_3", "start_4"
shape_names:    NAMES   "first", "late", "next", "end", "open", "text", "raw", "quote", "sep", "close"
section CODE

put_format:                             ; what calls_learn has found, as JSON without the brackets
        SAVE    rbx, r12, r13, r14
        PUT     '"kind":'
        mov     edi, [fm_kind]
        call    put_int
        PUT     ',"loose":'
        mov     edi, [fm_loose]
        call    put_int
        PUT     ',"by_id":'
        mov     edi, [fm_by_id]
        call    put_int
        PUT     ',"bare":'
        mov     edi, [fm_bare]
        call    put_int
        PUT     ',"objects":'
        mov     edi, [ct_objects]
        call    put_int
        PUT     ',"answer":['
        lea     rbx, [an_begin]
        mov     r12d, AN_TEXTS
.answer:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, VAL_size
        call    json_text
        dec     r12d
        jz      .answer_end
        PUT     ","
        jmp     .answer
.answer_end:
        PUT     "]"
        lea     rbx, [fm_begin]
        lea     r14, [format_names]
        call    .next
        PUT     ',"shape":{"args":'
        mov     edi, [fs_args]
        call    put_int
        lea     rbx, [fs_vars]
        lea     r14, [shape_names]
        call    .next
        PUT     "}"
        RESTORE rbx, r12, r13, r14
        ret
.next:
        call    next_mark
        jz      .ret
        cmp     dword [rbx], V_STR
        jne     .step
        cmp     dword [rbx+4], 0
        je      .step
        SAVE    rcx, r8
        PUT     ','
        RESTORE rsi, rdx
        call    json_text
        PUT     ':"'
        mov     r12, [rbx+8]
        mov     r13d, [rbx+4]
        add     r13, r12
.char:
        mov     al, [r12]
        inc     r12
        cmp     al, H_ID
        je      .id
        cmp     al, H_NAME
        je      .name
        cmp     al, H_KEY
        je      .key
        cmp     al, '"'
        je      .quote
        cmp     al, '\'
        je      .quote
        cmp     al, 10
        je      .line
        mov     dil, al
        call    put_char
        jmp     .char_next
.id:
        PUT     '{ID}'
        jmp     .char_next
.name:
        PUT     '{NAME}'
        jmp     .char_next
.key:
        PUT     '{KEY}'
        jmp     .char_next
.line:
        PUT     '\n'
        jmp     .char_next
.quote:
        push    rax
        PUT     '\'
        pop     rdi
        call    put_char
.char_next:
        cmp     r12, r13
        jb      .char
        PUT     '"'
.step:
        add     rbx, VAL_size
        jmp     .next
.ret:
        ret
