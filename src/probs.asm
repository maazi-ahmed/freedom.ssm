; ======================================================================
; probs.asm - how likely the tokens of a reply were, and which others
;             could have stood there
; ======================================================================
;
; When a request wants "logprobs" (or "n_probs"), every token of the reply is kept with its logarithm of the
; probability, and with the most likely ones at its place: as the model gives them, before any sampling.  With
; "post_sampling_probs" they are the probabilities that the sampler has made of them.

section .bss
        alignb  8
pb_rows         resq 1                  ; LS of dwords.  For every token: its number, its value, how many follow - a number and
pb_n            resd 1                  ;   a value for each.  This many of the most likely ones are wanted,
pb_on           resd 1                  ;   when they are wanted at all,
pb_post         resd 1                  ;   1 = after sampling
pb_told         resd 1                  ; so many dwords of the list are sent already
ids_list        resq 1                  ; LS of dwords: the tokens of the reply,
ids_told        resd 1                  ;   so many of them are sent already
ids_on          resd 1                  ;   1 = they are wanted
pb_shift        resq 1                  ; ln p = score + this, for all of them
pb_piece        resb 2048

PB_NOTHING      equ 0x7FC00000          ; instead of a value

section CODE

; edi = the token that has been chosen
probs_note:
        cmp     dword [ids_on], 0
        je      .no_ids
        push    rdi
        mov     rdi, [rp_arena]
        call    desk_take
        cmp     qword [ids_list], 0
        jne     .ids
        call    list_new
        mov     [ids_list], rdx
.ids:
        mov     rdi, [ids_list]
        mov     ecx, 2
        call    ls_grow
        mov     ecx, [rsp]
        mov     [rax], ecx
        call    desk_leave
        pop     rdi
.no_ids:
        cmp     dword [pb_on], 0
        je      .off
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     ebx, edi
        mov     rdi, [rp_arena]
        call    desk_take
        cmp     qword [pb_rows], 0
        jne     .begun
        call    list_new
        mov     [pb_rows], rdx
.begun:
        mov     esi, ebx
        call    .add
        cmp     dword [pb_post], 0
        jne     .post

        mov     r12, [logits]
        mov     r13d, [hp_vocab]
        mov     ebp, [pb_n]
        mov     eax, 1
        cmp     ebp, eax
        cmovl   ebp, eax
        cmp     ebp, r13d
        cmova   ebp, r13d
        cmp     ebp, HEAP_MAX
        ja      .sort
        call    heap_best
        jmp     .sorted
.sort:
        call    sort_all
.sorted:
        mov     rdi, [cd_work]
        mov     rsi, r12
        mov     ecx, r13d
        rep     movsd
        mov     rdi, [cd_work]
        mov     esi, r13d
        call    [k_softmax]
        mov     rax, [cd_id]            ; the probability of the best one says where the logarithms are
        mov     eax, [rax]
        mov     rcx, [cd_work]
        cvtss2sd xmm0, [rcx+rax*4]
        call    ln_d
        mov     rax, [cd_score]
        cvtss2sd xmm1, [rax]
        subsd   xmm0, xmm1
        movsd   [pb_shift], xmm0
        mov     esi, 0xFF7FFFFF         ; the lowest number there is
        cmp     ebx, r13d
        jae     .chosen
        lea     rax, [r12+rbx*4]
        call    .value
.chosen:
        call    .add
        cmp     ebp, [pb_n]
        cmova   ebp, [pb_n]
        mov     esi, ebp
        call    .add
        xor     r14d, r14d
.next:
        cmp     r14d, ebp
        jae     .done
        mov     rax, [cd_id]
        mov     esi, [rax+r14*4]
        call    .add
        mov     rax, [cd_score]
        lea     rax, [rax+r14*4]
        call    .value
        call    .add
        inc     r14d
        jmp     .next

.post:
        mov     ebp, [cd_left]
        mov     r12, [cd_left_id]
        mov     r13, [cd_p]
        test    ebp, ebp
        jz      .alone
        xor     esi, esi
        xor     ecx, ecx
.post_find:
        cmp     [r12+rcx*4], ebx
        je      .post_found
        inc     ecx
        cmp     ecx, ebp
        jb      .post_find
        jmp     .post_chosen
.post_found:
        mov     esi, [r13+rcx*4]
.post_chosen:
        call    .add
        cmp     ebp, [pb_n]
        cmova   ebp, [pb_n]
.post_zeros:                            ; those that cannot be chosen are left out
        test    ebp, ebp
        jz      .post_count
        cmp     dword [r13+rbp*4-4], 0
        jne     .post_count
        dec     ebp
        jmp     .post_zeros
.post_count:
        mov     esi, ebp
        call    .add
        xor     r14d, r14d
.post_next:
        cmp     r14d, ebp
        jae     .done
        mov     esi, [r12+r14*4]
        call    .add
        mov     esi, [r13+r14*4]
        call    .add
        inc     r14d
        jmp     .post_next
.alone:                                 ; there was no choice
        mov     esi, 0x3F800000
        call    .add
        xor     esi, esi
        cmp     dword [pb_n], 0
        setne   sil
        mov     ebp, esi
        call    .add
        test    ebp, ebp
        jz      .done
        mov     esi, ebx
        call    .add
        mov     esi, 0x3F800000
        call    .add
.done:
        mov     dword [cd_left], 0
        call    desk_leave
        RESTORE rbx, rbp, r12, r13, r14, r15
.off:
        ret
.add:                                   ; esi = the next dword of the list
        mov     rdi, [pb_rows]
        mov     ecx, 2
        call    ls_grow
        mov     [rax], esi
        ret
.value:                                 ; [rax] = a score -> esi = its logarithm of the probability
        cvtss2sd xmm0, [rax]
        addsd   xmm0, [pb_shift]
        cvtsd2ss xmm0, xmm0
        xorps   xmm1, xmm1
        minss   xmm0, xmm1
        maxss   xmm0, [pb_lowest]
        movd    esi, xmm0
        ret

probs_first:                            ; edi = the first token of a prompt: nothing says how likely it is
        SAVE    rbx
        mov     ebx, edi
        mov     rdi, [rp_arena]
        call    desk_take
        call    list_new
        mov     [pb_rows], rdx
        mov     esi, ebx
        call    probs_note.add
        mov     esi, PB_NOTHING
        call    probs_note.add
        xor     esi, esi
        call    probs_note.add
        call    desk_leave
        RESTORE rbx
        ret

section .rdata
        align   4, db 0
pb_lowest:      dd 0xFF7FFFFF
section CODE

; The last edi bytes of the text were a word that ends the reply: the tokens that have made them do not count
probs_cut:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [pb_rows]
        test    r12, r12
        jz      .ret
        push    rdi
        mov     r14d, 0x7FFFFFFF
        call    .walk                   ; -> ebp = all bytes
        pop     rdi
        sub     ebp, edi
        mov     r14d, ebp
        call    .walk
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.walk:                                  ; ends the list at the first token that begins at r14d or later, or counts all
        xor     ebp, ebp
        xor     ebx, ebx
        mov     r13d, [r12+LS.n]
.next:
        cmp     ebx, r13d
        jae     .walked
        cmp     ebp, r14d
        jge     .cut
        mov     rax, [r12+LS.at]
        mov     edi, [rax+rbx*4]
        lea     rax, [pb_piece]
        call    piece_at
        add     ebp, edx
        mov     rax, [r12+LS.at]
        mov     eax, [rax+rbx*4+8]
        lea     ebx, [rbx+rax*2+3]
        jmp     .next
.cut:
        mov     [r12+LS.n], ebx
.walked:
        ret

put_ids:                                ; ,"tokens":[...]: those that have not been sent yet
        SAVE    r12, r13, r14
        PUT     ',"tokens":['
        mov     r12, [ids_list]
        test    r12, r12
        jz      .end
        mov     r13d, [ids_told]
        mov     eax, [r12+LS.n]
        mov     [ids_told], eax
        mov     r14d, r13d
.next:
        cmp     r13d, [r12+LS.n]
        jae     .end
        cmp     r13d, r14d
        je      .first
        PUT     ','
.first:
        mov     rax, [r12+LS.at]
        mov     edi, [rax+r13*4]
        inc     r13d
        call    put_int
        jmp     .next
.end:
        PUT     ']'
        RESTORE r12, r13, r14
        ret

probs_new:                              ; -> ZF clear: there are tokens that have not been sent
        cmp     dword [pb_on], 0
        je      .ret
        cmp     dword [pb_hide], 0
        jne     .none
        mov     rax, [pb_rows]
        test    rax, rax
        jz      .ret
        mov     eax, [rax+LS.n]
        cmp     eax, [pb_told]
        jbe     .none
        ret                             ; (above: ZF is clear)
.none:
        cmp     eax, eax
.ret:
        ret

; Tokens that have not been sent and are not in the piece that is sent now count as sent.  rdi = bytes of the piece
probs_skip:
        SAVE    rbx, rbp, r12, r14
        mov     r12, [pb_rows]
        test    r12, r12
        jz      .ret
        mov     r14, rdi
        xor     ebp, ebp                ; bytes of all of them
        mov     ebx, [pb_told]
.sum:
        cmp     ebx, [r12+LS.n]
        jae     .summed
        call    .token
        add     ebp, edx
        jmp     .sum
.summed:
        mov     ebx, [pb_told]
.next:
        cmp     ebx, [r12+LS.n]
        jae     .ret
        call    .token
        sub     ebp, edx
        cmp     rbp, r14                ; is the piece in those behind it?
        jb      .ret
        mov     [pb_told], ebx
        jmp     .next
.ret:
        RESTORE rbx, rbp, r12, r14
        ret
.token:                                 ; ebx = place of a token -> edx = its bytes, ebx = place of the next one
        mov     rax, [r12+LS.at]
        mov     edi, [rax+rbx*4]
        lea     rax, [pb_piece]
        call    piece_at
        mov     rax, [r12+LS.at]
        mov     eax, [rax+rbx*4+8]
        lea     ebx, [rbx+rax*2+3]
        ret

put_probs:                              ; the tokens that have not been sent yet, as a list
        SAVE    rbx, rbp, r12, r13, r14
        PUT     "["
        mov     r12, [pb_rows]
        test    r12, r12
        jz      .end
        mov     ebx, [pb_told]
        mov     r13d, [r12+LS.n]
        mov     r12, [r12+LS.at]
        cmp     ebx, r13d
        jae     .end
        mov     [pb_told], r13d
.row:
        PUT     "{"
        lea     r14, [r12+rbx*4]
        mov     edi, [r14]
        mov     esi, [r14+4]
        xor     edx, edx
        call    .token
        cmp     dword [pb_post], 0
        jne     .row_post
        PUT     ',"top_logprobs":['
        jmp     .row_top
.row_post:
        PUT     ',"top_probs":['
.row_top:
        mov     ebp, [r14+8]
        lea     ebx, [rbx+rbp*2+3]
        add     r14, 12
        test    ebp, ebp
        jz      .top_end
.top:
        PUT     "{"
        mov     edi, [r14]
        mov     esi, [r14+4]
        mov     edx, 1
        call    .token
        PUT     "}"
        add     r14, 8
        dec     ebp
        jz      .top_end
        PUT     ","
        jmp     .top
.top_end:
        PUT     "]}"
        cmp     ebx, r13d
        jae     .end
        PUT     ","
        jmp     .row
.end:
        PUT     "]"
        RESTORE rbx, rbp, r12, r13, r14
        ret

.token:                                 ; edi = token, esi = its value, edx = 1: control tokens with their names
        SAVE    rbx, r12, r13, r14
        mov     ebx, edi
        mov     r12d, esi
        mov     r14d, edx
        PUT     '"id":'
        mov     edi, ebx
        call    put_int
        PUT     ',"token":'
        mov     edi, ebx
        lea     rax, [pb_piece]
        call    piece_at
        mov     r13, rax
        test    edx, edx
        jnz     .text
        test    r14d, r14d
        jz      .text
        mov     edi, ebx
        call    token_text
        mov     r13, rdx
        shr     rax, 32
        mov     edx, eax
.text:
        mov     r14d, edx               ; r13, r14 = the text
        mov     rdi, r13                ; a token can have a part of a character: that is only in the bytes
        lea     rsi, [r13+r14]
.whole:
        cmp     rdi, rsi
        jae     .whole_end
        call    utf8_len
        test    eax, eax
        jz      .whole_end
        add     rdi, rax
        jmp     .whole
.whole_end:
        mov     rsi, rdi
        sub     rsi, r13
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r13
        call    json_text
        PUT     ',"bytes":['
        test    r14d, r14d
        jz      .bytes_end
.byte:
        movzx   edi, byte [r13]
        call    put_int
        inc     r13
        dec     r14d
        jz      .bytes_end
        mov     dil, ','
        call    put_char
        jmp     .byte
.bytes_end:
        cmp     dword [pb_post], 0
        jne     .prob
        PUT     '],"logprob":'
        jmp     .number
.prob:
        PUT     '],"prob":'
.number:
        cmp     r12d, PB_NOTHING
        jne     .value
        PUT     "null"
        jmp     .number_end
.value:
        movd    xmm0, r12d
        cvtss2sd xmm0, xmm0
        movq    rdi, xmm0
        call    put_float
.number_end:
        RESTORE rbx, r12, r13, r14
        ret

; The same tokens in the older form of OpenAI, for /v1/completions:
; "tokens":[...],"token_logprobs":[...],"top_logprobs":[{...}, ...],"text_offset":[...]; before put_probs
put_old_probs:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [pb_rows]
        xor     r14d, r14d              ; which of the four lists
.list:
        lea     rax, [.names]
        mov     edi, [rax+r14*8]
        lea     rcx, [image_base]
        add     rdi, rcx
        mov     esi, [rax+r14*8+4]
        call    put
        mov     ebx, [pb_told]
.row:
        cmp     ebx, [r12+LS.n]
        jae     .list_end
        cmp     ebx, [pb_told]
        je      .first
        mov     dil, ','
        call    put_char
.first:
        mov     r13, [r12+LS.at]
        lea     r13, [r13+rbx*4]
        cmp     r14d, 1
        je      .value
        cmp     r14d, 2
        je      .top
        mov     edi, [r13]
        lea     rax, [pb_piece]
        call    piece_at
        test    r14d, r14d
        jz      .token
        mov     r8, rax                 ; how many characters
        xor     ecx, ecx
        xor     ebp, ebp
.char:
        cmp     ecx, edx
        jae     .chars
        mov     al, [r8+rcx]
        inc     ecx
        and     al, 0xC0
        cmp     al, 0x80
        je      .char
        inc     ebp
        jmp     .char
.chars:
        mov     edi, [rq_chars]
        add     [rq_chars], ebp
        call    put_int
        jmp     .next
.token:
        mov     rcx, rax
        mov     esi, edx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rcx
        call    put_text
        jmp     .next
.value:
        mov     esi, [r13+4]
        call    .number
        jmp     .next
.top:
        cmp     dword [r13+4], PB_NOTHING
        jne     .some
        PUT     'null'
        jmp     .next
.some:
        PUT     '{'
        xor     ebp, ebp
.top_next:
        cmp     ebp, [r13+8]
        jae     .top_end
        test    ebp, ebp
        jz      .top_first
        PUT     ','
.top_first:
        mov     edi, [r13+rbp*8+12]
        lea     rax, [pb_piece]
        call    piece_at
        mov     rcx, rax
        test    edx, edx
        jnz     .top_text
        mov     edi, [r13+rbp*8+12]
        call    token_text
        mov     rcx, rdx
        shr     rax, 32
        mov     edx, eax
.top_text:
        mov     esi, edx
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, rcx
        call    put_text
        PUT     ':'
        mov     esi, [r13+rbp*8+16]
        call    .number
        inc     ebp
        jmp     .top_next
.top_end:
        PUT     '}'
.next:
        mov     eax, [r13+8]
        lea     ebx, [rbx+rax*2+3]
        jmp     .row
.list_end:
        PUT     ']'
        inc     r14d
        cmp     r14d, 4
        jb      .list
        RESTORE rbx, rbp, r12, r13, r14
        ret
.number:                                ; esi = value
        cmp     esi, PB_NOTHING
        je      .nothing
        movd    xmm0, esi
        cvtss2sd xmm0, xmm0
        movq    rdi, xmm0
        jmp     put_float
.nothing:
        PUT     'null'
        ret

section .rdata
old_names:      db ',"tokens":[', ',"token_logprobs":[', ',"top_logprobs":[', ',"text_offset":['
        align   4, db 0
put_old_probs.names:
        dd      old_names, 11, old_names + 11, 19, old_names + 30, 17, old_names + 47, 16
section CODE
