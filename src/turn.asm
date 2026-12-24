; ======================================================================
; turn.asm - matrices whose rows were mixed before their numbers were rounded
;
; Weights of one or two bits lose less when the numbers of a row are mixed first:
;       W' = W D H
; D changes the signs of some columns, and H is the transform of Walsh and Hadamard for every
; block of a row, with the scale that makes H H = 1.  D D = 1 as well, and so
;       W x = W' (H (D x)):
; a vector is turned in the same way before it is multiplied.  The keys prism.hadamard.* of the
; file say which matrices are made like that.
; ======================================================================

TURNS_MAX       equ 16

struc TU                                ; a way of turning
  .factors      resq 1                  ; for every number its sign, times the scale of H
  .width        resd 1                  ; numbers of a vector
  .block        resd 1                  ;   and of a block
  .times        resd 1                  ; not 0: before that the heads change their places.  They come as
  .groups       resd 1                  ;   this many times all groups, and leave as groups of that many
  .head         resd 1                  ; numbers of a head
                resd 1
endstruc

section .mbss
        alignb  8
turns           resb TURNS_MAX * TU_size
turns_n         resd 1
turn_block      resd 1
turn_heads      resd 1                  ; heads and groups of recurrent layers whose heads change places,
turn_groups     resd 1                  ;   0 = they stay
turn_widths     resq 1                  ; the lists of the signs, 0 = there are none
turn_signs      resq 1

section .text

turns_load:                             ; after bind_tensors
        SAVE    rbx, rbp, r12, r13
        LSTR    rdi, esi, "prism.hadamard.version"
        call    kv_find
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_int
        dec     rax                     ; 1, or 2 when the embedding is used for the scores too
        cmp     rax, 1
        ja      turn_unknown
        LSTR    rdi, esi, "prism.hadamard.transform"
        LSTR    rdx, ecx, "normalized-sylvester-walsh-hadamard"
        call    turn_text
        jne     turn_unknown
        LSTR    rdi, esi, "prism.hadamard.axis"
        LSTR    rdx, ecx, "input-last-dimension"
        call    turn_text
        jne     turn_unknown
        LSTR    rdi, esi, "prism.hadamard.block_size"
        call    turn_number
        lea     ecx, [rax-1]
        cmp     ecx, 1 << 20
        jae     turn_unknown
        test    eax, ecx                ; a power of 2
        jnz     turn_unknown
        mov     [turn_block], eax
        LSTR    rdi, esi, "prism.hadamard.sign_mode"
        LSTR    rdx, ecx, "identity"
        call    turn_text
        je      .no_signs
        LSTR    rdi, esi, "prism.hadamard.sign_mode"
        LSTR    rdx, ecx, "explicit"
        call    turn_text
        jne     turn_unknown
        LSTR    rdi, esi, "prism.hadamard.sign_widths"
        call    turn_list
        mov     [turn_widths], rax
        LSTR    rdi, esi, "prism.hadamard.sign_values"
        call    turn_list
        mov     [turn_signs], rax
.no_signs:
        LSTR    rdi, esi, "prism.hadamard.gdn_v_grouped"
        call    turn_number
        test    eax, eax
        jz      .stay
        LSTR    rdi, esi, ".ssm.time_step_rank"
        call    kv_arch
        call    turn_value
        mov     [turn_heads], eax
        LSTR    rdi, esi, ".ssm.group_count"
        call    kv_arch
        call    turn_value
        mov     [turn_groups], eax
        test    eax, eax
        jz      turn_unknown
.stay:
        LSTR    rdi, esi, "prism.hadamard.weight_names"
        mov     ebp, TURN_IN
        call    .names
        LSTR    rdi, esi, "prism.hadamard.inverse_weight_names"
        mov     ebp, TURN_ROWS
        call    .names
        ; is the embedding used for the scores too?
        LSTR    rdi, esi, "prism.hadamard.tied_output"
        call    turn_number
        mov     rbx, [model_slots + G_EMBD + SL.w]
        test    rbx, rbx
        jz      .ret
        test    dword [rbx+TN.turned], TURN_ROWS
        jz      .plain_rows
        xor     ecx, ecx
        cmp     qword [model_slots + G_OUT + SL.w], 0
        setz    cl
        cmp     eax, ecx                ; the file says the same
        jne     turn_unknown
        test    ecx, ecx
        jz      .ret
        mov     ebp, TURN_IN
        call    .mark
        jmp     .ret
.plain_rows:
        test    eax, eax
        jnz     turn_unknown
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

.names:                                 ; rdi, esi = key of a list of tensors, ebp = what they are
        call    kv_find
        test    rax, rax
        jz      .names_done
        cmp     dword [rax+KV.type], GV_ARR
        jne     turn_unknown
        mov     r12, [rax+KV.val]
        cmp     dword [r12], GV_STR
        jne     turn_unknown
        mov     r13, [r12+4]
        add     r12, 12
.name:
        test    r13, r13
        jz      .names_done
        dec     r13
        mov     rsi, [r12]
        lea     rdi, [r12+8]
        lea     r12, [rdi+rsi]
        call    tensor_find
        test    rax, rax
        jz      .name                   ; if it is needed it will be missed
        mov     rbx, rax
        call    .mark
        jmp     .name
.names_done:
        ret
.mark:                                  ; rbx = TN
        or      [rbx+TN.turned], ebp
        call    turn_for
        mov     [rbx+TN.turn], rax
        ret

turn_unknown:
        DIE     "the way this model mixes its weights is not supported yet (prism.hadamard)"

turn_text:                              ; rdi, esi = key, rdx, ecx = text -> ZF set when that is its value
        SAVE    r12, r13
        mov     r12, rdx
        mov     r13d, ecx
        call    kv_find
        test    rax, rax
        jz      turn_unknown
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        mov     rdx, r12
        mov     ecx, r13d
        RESTORE r12, r13
        jmp     str_eq

turn_number:                            ; rdi, esi = key -> eax = its value, 0 without it
        call    kv_find
turn_value:                             ; rax = entry or 0
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        jmp     kv_int
.ret:
        ret

turn_list:                              ; rdi, esi = key of a list of integers -> rax = the list: type, length, numbers
        call    kv_find
        test    rax, rax
        jz      turn_unknown
        cmp     dword [rax+KV.type], GV_ARR
        jne     turn_unknown
        mov     rax, [rax+KV.val]
        cmp     dword [rax], GV_I32
        je      .ret
        cmp     dword [rax], GV_U32
        jne     turn_unknown
.ret:
        ret

; Finds or makes the way of turning vectors for a matrix.  rbx = TN -> rax = TU
turn_for:
        SAVE    r12, r13, r14
        mov     r12d, [rbx+TN.ne0]
        mov     eax, r12d
        xor     edx, edx
        div     dword [turn_block]
        test    edx, edx
        jnz     turn_unknown
        ; what recurrent layers give comes with its heads in another order
        xor     r13d, r13d
        cmp     dword [turn_groups], 0
        je      .order
        mov     rdi, [rbx+TN.name]
        mov     ecx, [rbx+TN.nlen]
        mov     rax, '.ssm_out'
.look:
        cmp     ecx, 8
        jb      .order
        cmp     [rdi], rax
        je      .heads
        inc     rdi
        dec     ecx
        jmp     .look
.heads:
        mov     eax, [turn_heads]
        xor     edx, edx
        div     dword [turn_groups]
        test    edx, edx
        jnz     turn_unknown
        cmp     eax, 1
        jb      turn_unknown
        je      .order                  ; one time: nothing changes
        mov     r13d, eax
.order:
        lea     r14, [turns]
        mov     ecx, [turns_n]
.next:
        test    ecx, ecx
        jz      .new
        cmp     [r14+TU.width], r12d
        jne     .other
        cmp     [r14+TU.times], r13d
        je      .found
.other:
        add     r14, TU_size
        dec     ecx
        jmp     .next
.new:
        cmp     dword [turns_n], TURNS_MAX
        jae     turn_unknown
        inc     dword [turns_n]
        mov     [r14+TU.width], r12d
        mov     [r14+TU.times], r13d
        mov     eax, [turn_block]
        mov     [r14+TU.block], eax
        test    r13d, r13d
        jz      .factors
        mov     eax, [turn_groups]
        mov     [r14+TU.groups], eax
        mov     eax, r12d
        xor     edx, edx
        div     dword [turn_heads]
        test    edx, edx
        jnz     turn_unknown
        mov     [r14+TU.head], eax
.factors:
        lea     rdi, [r12*4+64]
        call    mem_alloc
        mov     [r14+TU.factors], rax
        cvtsi2ss xmm0, dword [turn_block]
        sqrtss  xmm0, xmm0
        movss   xmm1, [f_one]
        divss   xmm1, xmm0
        xorps   xmm2, xmm2
        subss   xmm2, xmm1
        ; the signs of all widths stand one after the other
        mov     rsi, [turn_widths]
        test    rsi, rsi
        jz      .no_signs
        mov     rcx, [rsi+4]
        add     rsi, 12
        xor     edx, edx
.width:
        test    rcx, rcx
        jz      turn_unknown
        mov     edi, [rsi]
        cmp     edi, r12d
        je      .signs
        add     rdx, rdi
        add     rsi, 4
        dec     rcx
        jmp     .width
.signs:
        mov     rsi, [turn_signs]
        lea     rcx, [rdx+r12]
        cmp     rcx, [rsi+4]
        ja      turn_unknown
        lea     rsi, [rsi+rdx*4+12]
.no_signs:
        xor     ecx, ecx
.sign:
        movss   [rax+rcx*4], xmm1
        test    rsi, rsi
        jz      .sign_next
        cmp     dword [rsi+rcx*4], 1
        je      .sign_next
        cmp     dword [rsi+rcx*4], -1
        jne     turn_unknown
        movss   [rax+rcx*4], xmm2
.sign_next:
        inc     ecx
        cmp     ecx, r12d
        jb      .sign
.found:
        mov     rax, r14
        RESTORE r12, r13, r14
        ret

; ---- operations -------------------------------------------------------------

c_turn:                                 ; a = the vector b, turned in the way p
        AT      r12, to
        AT      rbp, from
        mov     r13, [r15+OP.p]
        mov     rsi, rbp
        cmp     dword [r13+TU.times], 0
        je      turn_vector
        ; head (group k, time t) goes from place k + groups * t to t + times * k
        xor     r8d, r8d                ; k
.group:
        xor     r9d, r9d                ; t
.time:
        mov     eax, [r13+TU.groups]
        imul    eax, r9d
        add     eax, r8d
        mov     ecx, [r13+TU.head]
        imul    eax, ecx
        lea     rsi, [rbp+rax*4]
        mov     eax, [r13+TU.times]
        imul    eax, r8d
        add     eax, r9d
        imul    eax, ecx
        lea     rdi, [r12+rax*4]
        rep     movsd
        inc     r9d
        cmp     r9d, [r13+TU.times]
        jb      .time
        inc     r8d
        cmp     r8d, [r13+TU.groups]
        jb      .group
        mov     rsi, r12
turn_vector:                            ; r12 = the vector rsi, turned in the way r13 (but the heads stay)
        mov     rdi, r12
        mov     rdx, [r13+TU.factors]
        mov     ecx, [r13+TU.width]
        mov     r8d, [r13+TU.block]
        jmp     [k_fold]

c_turn_back:                            ; a = the vector that was turned to a in the way p
        AT      r12, to
        mov     r13, [r15+OP.p]
        mov     rdi, r12
        mov     ecx, [r13+TU.width]
        mov     r8d, [r13+TU.block]
        call    [k_fwht]
        mov     rdi, r12
        mov     rsi, [r13+TU.factors]
        mov     ecx, [r13+TU.width]
        jmp     [k_mulv]
