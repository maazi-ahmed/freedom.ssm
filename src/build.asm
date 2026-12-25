; ======================================================================
; build.asm - writes the plan of a model: which operations, on which
;             buffers, with which tensors.  What differs between the
;             families of models is decided in arch.asm.
;
; In everything that builds a layer: r15 = the layer (LY), r14d = its number.
; ======================================================================

MATS_MAX        equ 16384

section .mbss
        alignb  8
model_slots     resb G_SLOTS
layers          resb LAYERS_MAX * LY_size
mats            resq 2 * MATS_MAX       ; (tensor, result) of every multiplication
mats_n          resd 1
wide_x          resd 1                  ; the widest vector that is multiplied or unpacked
g_turn          resq 1                  ; the multiplication that is being put together: how the
g_n             resd 1                  ;   vector is turned for some matrices, its floats,
g_src           resd 1                  ;   the vector,
g_kinds         resd 2                  ;   the kinds of weights that take it as it is, and turned,
g_rest          resd 1                  ;   0 or 1: which of these the experts take, -1 = no experts,
g_first         resd 1                  ;   its first entry in mats
g_slots         resq 16                 ;   and the slots
g_refs          resd 16                 ;   results
g_rows          resd 16                 ;   floats of them
name_buf        resb 160

section .rdata
; names of the slots
%macro SLOT 2
        dw      %1
        db      %%e - %%s
%%s:    db      %2
%%e:
%endmacro
layer_names:
        LAYER_SLOTS
        dw      0xFFFF
model_names:
        MODEL_SLOTS
        dw      0xFFFF

section CODE

; ---- tensors by name -------------------------------------------------------

; Every tensor of the file goes into its slot; which ones the plan really uses
; is checked at the end.
bind_tensors:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, [gg_tens]
        mov     r12, [gg_ntens]
.tensor:
        test    r12, r12
        jz      .done
        mov     rsi, [rbx+TN.name]
        mov     ebp, [rbx+TN.nlen]
        lea     r14, [model_names]
        lea     r15, [model_slots]
        cmp     ebp, 6
        jb      .suffix
        cmp     dword [rsi], 'blk.'
        jne     .suffix
        lea     rdi, [rsi+4]            ; the number of the layer
        call    parse_dec
        test    edx, edx
        jz      .next
        cmp     byte [rdi], '.'
        jne     .next
        cmp     eax, [hp_layers]
        jb      .layer
        cmp     eax, [hp_blocks]        ; layers that only predict further ahead
        jae     .next
        mov     dword [rbx+TN.used], 2
        jmp     .next
.layer:
        imul    rax, rax, LY_size
        lea     r15, [layers]
        add     r15, rax
        lea     r14, [layer_names]
        inc     rdi
        mov     rax, rdi
        sub     rax, [rbx+TN.name]
        sub     ebp, eax
        mov     rsi, rdi
.suffix:                                ; rsi, ebp = the rest of the name
        mov     r13d, SL.w
        cmp     ebp, 7
        jbe     .bias
        lea     rax, [rsi+rbp-7]
        cmp     dword [rax], '.wei'
        jne     .bias
        sub     ebp, 7
        jmp     .find
.bias:
        cmp     ebp, 5
        jbe     .scale
        lea     rax, [rsi+rbp-5]
        cmp     dword [rax], '.bia'
        jne     .scale
        sub     ebp, 5
        mov     r13d, SL.b
        jmp     .find
.scale:
        cmp     ebp, 6
        jbe     .find
        lea     rax, [rsi+rbp-6]
        cmp     dword [rax], '.sca'
        jne     .find
        sub     ebp, 6
        mov     r13d, SL.s
.find:
        movzx   r8d, word [r14]
        cmp     r8d, 0xFFFF
        je      .next
        movzx   ecx, byte [r14+2]
        lea     rdx, [r14+3]
        lea     r14, [rdx+rcx]
        push    rsi
        mov     rdi, rsi
        mov     esi, ebp
        call    str_eq
        pop     rsi
        jne     .find
        add     r8, r15
        mov     [r8+r13], rbx
.next:
        add     rbx, TN_size
        dec     r12
        jmp     .tensor
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Tensors that nobody asked for mean that the model has parts we do not know.
check_used:
        SAVE    rbx, r12
        mov     rbx, [gg_tens]
        mov     r12, [gg_ntens]
.tensor:
        test    r12, r12
        jz      .done
        cmp     dword [rbx+TN.used], 1
        ja      .next
        je      .used
        mov     rdi, [rbx+TN.name]
        mov     esi, [rbx+TN.nlen]
        call    .known
        je      .next
.missing:
        call    fail_begin
        PRINT   "this model has a part that is not supported yet: the tensor "
        mov     rdi, [rbx+TN.name]
        mov     esi, [rbx+TN.nlen]
        call    out_str
        jmp     fail_end
.used:                                  ; are its vectors turned as they have to be?
        mov     eax, [rbx+TN.turned]
        mov     ecx, eax
        shr     ecx, 2
        not     ecx
        and     eax, ecx
        test    eax, TURN_IN | TURN_ROWS
        jnz     .missing
.next:
        add     rbx, TN_size
        dec     r12
        jmp     .tensor
.done:
        RESTORE rbx, r12
        ret
.known:                                 ; -> ZF set when the tensor may be there without being used
        lea     rdx, [rdi+rsi]          ; contains "rope_freqs", "rope_factors" ...
        cmp     dword [rdi], 'cls.'     ; the head of a model that sorts search results
        je      .ret
        cmp     dword [rdi], 'dens'
        jne     .look
        cmp     word [rdi+4], 'e_'
        je      .ret
.look:
        lea     rax, [rdi+8]
        cmp     rax, rdx
        ja      .unknown
        mov     rcx, 'rope_fre'
        cmp     [rdi], rcx
        je      .ret
        mov     rcx, 'rope_fac'
        cmp     [rdi], rcx
        je      .ret
        mov     rcx, 'rot_embd'
        cmp     [rdi], rcx
        je      .ret
        mov     rcx, 'input_sc'
        cmp     [rdi], rcx
        je      .ret
        mov     rcx, '.k_scale'         ; for caches in 8 bits
        cmp     [rdi], rcx
        je      .ret
        mov     rcx, '.v_scale'
        cmp     [rdi], rcx
        je      .ret
        inc     rdi
        jmp     .look
.unknown:
        or      eax, 1
.ret:
        ret

; writes the name of a slot (rdi = its address) into the message
out_slot:
        SAVE    rbx, r12
        mov     rbx, rdi
        lea     rax, [layers]
        lea     r12, [model_names]
        cmp     rdi, rax
        jb      .model
        sub     rbx, rax
        mov     rax, rbx
        xor     edx, edx
        mov     ecx, LY_size
        div     rcx
        mov     rbx, rdx
        mov     edi, eax
        cmp     dword [t5_buckets], 0
        jne     .halves
        push    rdi
        PRINT   "blk."
        pop     rdi
        call    out_dec
        PRINT   "."
        jmp     .in_layer
.halves:                                ; reader and writer have layers of their own
        call    t5_layer_name
.in_layer:
        lea     r12, [layer_names]
        jmp     .find
.model:
        lea     rax, [model_slots]
        sub     rbx, rax
.find:
        movzx   eax, word [r12]
        movzx   esi, byte [r12+2]
        lea     rdi, [r12+3]
        lea     r12, [rdi+rsi]
        cmp     eax, 0xFFFF
        je      .ret
        cmp     eax, ebx
        jne     .find
        call    out_str
.ret:
        RESTORE rbx, r12
        ret

slot_missing:                           ; rdi = slot
        mov     rbx, rdi
        call    fail_begin
        PRINT   "the model file has no tensor "
        mov     rdi, rbx
        call    out_slot
        jmp     fail_end

; Marks a tensor as used and checks its size: rdi = TN, rsi = columns, rdx = rows (0 = any)
tn_check:
        mov     dword [rdi+TN.used], 1
        cmp     [rdi+TN.ne0], rsi
        jne     .size
        test    rdx, rdx
        jz      .rows_ok
        cmp     [rdi+TN.ne1], rdx
        jne     .size
.rows_ok:
        cmp     dword [rdi+TN.class], CL_NONE
        je      .type
        ret
.size:
        mov     rbx, rdi
        call    fail_begin
        PRINT   "a tensor has a size that does not fit the model: "
        jmp     .name
.type:
        mov     rbx, rdi
        call    fail_begin
        PRINT   "a tensor has a type of numbers that is not supported yet: "
.name:
        mov     rdi, [rbx+TN.name]
        mov     esi, [rbx+TN.nlen]
        call    out_str
        jmp     fail_end

vec_data:                               ; rdi = TN of a vector, esi = floats -> rax = the floats
        xor     edx, edx
rows_data:                              ;   (edx = rows, when there are several)
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdi
        mov     esi, esi
        call    tn_check
        mov     rax, [rbx+TN.data]
        cmp     dword [rbx+TN.type], T_F32
        je      .ret
        cmp     dword [rbx+TN.class], CL_F
        jne     .bad
        mov     r13, [rbx+TN.ne1]
        imul    r13, [rbx+TN.ne2]       ; rows
        mov     rdi, [rbx+TN.ne0]
        imul    rdi, r13
        add     rdi, [rbx+TN.ne0]
        lea     rdi, [rdi*4+256]
        call    mem_alloc
        push    rax
        mov     r12, rax
        mov     rcx, [rbx+TN.ne0]
        imul    rcx, r13
        lea     r14, [rax+rcx*4+127]
        and     r14, -64
        push    0
.row:
        mov     rdi, rbx
        mov     esi, [rsp]
        mov     rdx, r12
        call    tensor_row
        mov     rcx, [rbx+TN.ne0]
        lea     r12, [r12+rcx*4]
        inc     qword [rsp]
        cmp     [rsp], r13
        jb      .row
        pop     rcx
        pop     rax
.ret:
        RESTORE rbx, r12, r13, r14
        ret
.bad:
        mov     rdi, rbx
        jmp     tn_check.type

; ---- small steps ------------------------------------------------------------

; a = norm(b).  rdi = slot with the weights (0 = none are needed), esi = a, edx = b,
; ecx = n, r8d = times, r9d = step -> rax = the operation
e_norm:
        cmp     dword [rc_norm_groups], 1
        jbe     .whole
        test    rdi, rdi
        jz      .whole
        cmp     r8d, 1
        ja      .whole
        cmp     ecx, [hp_embd]
        je      .groups
.whole:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r13d, ecx
        lea     rdi, [c_norm]
        call    col_op
        mov     r12, rax
        mov     eax, [rc_eps]
        mov     [r12+OP.f], eax
        mov     eax, [rc_flags]
        and     eax, F_LN
        mov     [r12+OP.i], eax
        test    rbx, rbx
        jz      .done
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .weights
        test    dword [rc_flags], F_BARE
        jnz     .done
        mov     rdi, rbx
        jmp     slot_missing
.weights:
        mov     esi, r13d
        cmp     dword [r12+OP.m], 1
        jbe     .shared
        imul    esi, [r12+OP.m]         ; one vector with the weights of all heads?
        cmp     [rdi+TN.ne0], rsi
        je      .all_heads
        mov     esi, r13d
.shared:
        call    vec_data
        mov     [r12+OP.p], rax
        mov     rdi, [rbx+SL.w]
        cmp     qword [rdi+TN.ne1], 1
        jbe     .one_row
        mov     [r12+OP.j], r13d        ; every head has weights of its own
.one_row:
        mov     rdi, [rbx+SL.b]
        test    rdi, rdi
        jz      .done
        mov     esi, r13d
        call    vec_data
        mov     [r12+OP.q], rax
.done:
        mov     rax, r12
        RESTORE rbx, r12, r13
        ret
.all_heads:
        call    vec_data
        mov     [r12+OP.p], rax
        mov     [r12+OP.j], r13d
        jmp     .one_row
.groups:                                ; every part of the vector by itself, and then the weights
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, esi
        mov     r8d, edx
        mov     eax, ecx
        xor     edx, edx
        div     dword [rc_norm_groups]
        test    eax, 15
        jnz     not_supported
        test    edx, edx
        jnz     not_supported
        xor     edi, edi
        mov     edx, r8d
        mov     ecx, eax
        mov     r8d, [rc_norm_groups]
        mov     r9d, eax
        call    e_norm
        mov     r13, rax
        mov     rdi, rbx
        mov     rdx, [rbx+SL.w]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_mulp]
        mov     esi, r12d
        mov     ecx, [hp_embd]
        call    e_vector
        mov     rax, r13
        RESTORE rbx, r12, r13
        ret

e_add:                                  ; esi = a, edx = b, ecx = n:  a += b
        lea     rdi, [c_add]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

e_addf:                                 ; the same with a factor in xmm0:  a += b * f
        sub     rsp, 8
        movss   [rsp], xmm0
        lea     rdi, [c_addf]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.f], ecx
        ret

e_scale:                                ; esi = a, ecx = n, xmm0 = factor
        ucomiss xmm0, [f_one]
        je      .ret
        sub     rsp, 8
        movss   [rsp], xmm0
        lea     rdi, [c_scale]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [rsp]
        mov     [rax+OP.f], ecx
        add     rsp, 8
.ret:
        ret

e_vector:                               ; rdi = c_mulp or c_addp, esi = a, rdx = TN, ecx = n
        SAVE    rbx, r12, r13
        mov     rbx, rdx
        mov     r13d, ecx
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     r12, rax
        mov     rdi, rbx
        mov     esi, r13d
        call    vec_data
        mov     [r12+OP.p], rax
        RESTORE rbx, r12, r13
        ret

; esi = a, ecx = n:  a *= the weights in the slot rdi, n of them or one for all
e_weights:
        mov     rdx, [rdi+SL.w]
        test    rdx, rdx
        jz      slot_missing
        cmp     qword [rdx+TN.ne0], 1
        je      .one
        lea     rdi, [c_mulp]
        jmp     e_vector
.one:
        push    rsi
        push    rcx
        call    slot_number
        pop     rcx
        pop     rsi
        jmp     e_scale

slot_number:                            ; rdi = slot -> xmm0 = the only number of its tensor
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, 1
        call    vec_data
        movss   xmm0, [rax]
        ret

e_act:                                  ; esi = a, ecx = n, edi = activation
        push    rdi
        lea     rdi, [c_act]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        mov     [rax+OP.i], ecx
        mov     ecx, r14d
        shl     ecx, 4
        lea     rdx, [rc_xielu]
        add     rdx, rcx
        mov     [rax+OP.q], rdx
        ret

e_gate:                                 ; esi = a, edx = b, ecx = n, edi = activation:  a = act(a) * b
        push    rdi
        lea     rdi, [c_gate]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     rcx
        lea     rdx, [rc_limit_ffn]
e_limits:                               ; rax = operation, ecx = activation, rdx = limits of the layers
        cmp     ecx, ACT_SITU
        je      .situ
        lea     rdx, [rdx+r14*4]
        mov     [rax+OP.q], rdx
        test    ecx, ecx                ; ACT_SILU
        jnz     .set
        cmp     dword [rdx], 0x358637BD ; 1e-6
        jle     .set
        mov     ecx, [rc_clamp_act]
.set:
        mov     [rax+OP.i], ecx
        ret
.situ:
        lea     rdx, [rc_situ]
        mov     [rax+OP.q], rdx
        jmp     .set

; ---- multiplications ----------------------------------------------------------

g_begin:                                ; esi = the vector, edx = n
        mov     [g_src], esi
        mov     [g_n], edx
        cmp     edx, [wide_x]
        jbe     .wide
        mov     [wide_x], edx
.wide:
        mov     eax, [mats_n]
        mov     [g_first], eax
        xor     eax, eax
        mov     [g_turn], rax
        mov     [g_kinds], rax          ; both
        dec     eax
        mov     [g_rest], eax
        ret

; rdi = TN (kept): the vector is needed in the form for its weights -> eax = 1: and turned
g_kind:
        mov     ecx, [rdi+TN.class]
        lea     rdx, [g_kinds]
        xor     eax, eax
        test    dword [rdi+TN.turned], TURN_IN
        jz      .set
        inc     eax
        or      dword [rdi+TN.turned], TURN_IN * TURN_DONE
        mov     r8, [rdi+TN.turn]
        cmp     qword [g_turn], 0
        je      .first
        cmp     [g_turn], r8
        jne     turn_unknown
.first:
        mov     [g_turn], r8
.set:
        bts     [rdx+rax*4], ecx
        ret

; Plain rows whose length is no multiple of 16 are copied, with zeros behind them: the
; kernels read 16 numbers at a time.  rdi = TN, kept
tn_pad:
        cmp     dword [rdi+TN.class], CL_F
        jne     .ret
        test    byte [rdi+TN.ne0], 15
        jz      .ret
        mov     rax, [rdi+TN.ne0]
        add     rax, 15
        and     rax, -16
        shl     rax, 2
        cmp     [rdi+TN.rowb], rax
        je      .ret                    ; done already
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     rbp, rax                ; bytes of a row
        mov     r14, [rbx+TN.ne1]
        imul    r14, rax
        lea     rdi, [r14+rax*2+256]
        call    mem_alloc
        mov     r13, rax
        lea     r14, [r14+rax+63]       ; scratch memory for tensor_row
        and     r14, -64
        xor     r12d, r12d
.row:
        mov     rdi, rbx
        mov     esi, r12d
        mov     rdx, r12
        imul    rdx, rbp
        add     rdx, r13
        call    tensor_row
        inc     r12d
        cmp     r12, [rbx+TN.ne1]
        jb      .row
        mov     [rbx+TN.data], r13
        mov     [rbx+TN.rowb], rbp
        mov     dword [rbx+TN.type], T_F32
        mov     dword [rbx+TN.blkb], 4
        mov     dword [rbx+TN.blkn], 1
        mov     rdi, rbx
        RESTORE rbx, rbp, r12, r13, r14
.ret:
        ret

; rdi = slot of a tensor with several matrices -> rax = a slot with edx of them, one below the other; esi = the first
slot_part:
        SAVE    rbx, r12, r13
        mov     rbx, [rdi+SL.w]
        test    rbx, rbx
        jz      slot_missing
        mov     r12d, esi
        mov     r13d, edx
        mov     dword [rbx+TN.used], 1
        mov     edi, SL_size + TN_size
        call    mem_alloc
        lea     rdi, [rax+SL_size]
        mov     [rax+SL.w], rdi
        mov     rsi, rbx
        mov     ecx, TN_size / 8
        rep     movsq
        lea     rdi, [rax+SL_size]
        lea     ecx, [r12+r13]
        cmp     rcx, [rbx+TN.ne2]
        ja      tn_check.size
        mov     rcx, [rbx+TN.ne1]
        imul    rcx, [rbx+TN.rowb]      ; bytes of a matrix
        imul    r12, rcx
        add     [rdi+TN.data], r12
        imul    rcx, r13
        mov     [rdi+TN.bytes], rcx
        imul    r13, [rbx+TN.ne1]
        mov     [rdi+TN.ne1], r13
        mov     qword [rdi+TN.ne2], 1
        RESTORE rbx, r12, r13
        ret

; Adds a matrix.  rdi = slot, esi = where the result goes, edx = rows
g_slot:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, esi
        mov     r13d, edx
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .there
        mov     rdi, rbx
        jmp     slot_missing
.there:
        mov     esi, [g_n]
        call    tn_check
        call    tn_pad
        call    g_kind
        xor     eax, eax
        call    lora_next
        jz      .no_adapter
        or      dword [g_kinds], 1 << CL_F      ; the vector as it is, with zeros behind it
.no_adapter:
        mov     eax, [mats_n]
        cmp     eax, MATS_MAX
        jae     .full
        mov     ecx, eax
        sub     ecx, [g_first]
        cmp     ecx, 16
        jae     .full
        lea     rdx, [g_slots]
        mov     [rdx+rcx*8], rbx
        lea     rdx, [g_refs]
        mov     [rdx+rcx*4], r12d
        lea     rdx, [g_rows]
        mov     [rdx+rcx*4], r13d
        shl     eax, 4
        lea     rdx, [mats]
        mov     [rdx+rax], rdi
        mov     [rdx+rax+8], r12
        inc     dword [mats_n]
        mov     esi, r12d
        mov     ecx, r13d
        call    buf_use
        RESTORE rbx, r12, r13
        ret
.full:
        DIE     "the model has too many matrices"

; The multiplications: of the matrices that take the vector as it is, and of those for which it is
; turned.  Then what the slots add to the results.  The 8-bit forms of the vector stay as the last
; ones need them, so the ones that the experts take come last.
g_run:
        SAVE    rbx, r12, r13
        mov     r12d, [mats_n]
        sub     r12d, [g_first]
        xor     r13d, r13d              ; matrices that take the vector as it is
        call    .sort
        mov     ebx, [g_rest]
        and     ebx, 1
        xor     ebx, 1                  ; 1: the turned ones come first
        call    .part
        xor     ebx, 1
        call    .part
        test    r12d, r12d
        jz      .done
        xor     ebx, ebx
.next:
        lea     rax, [g_slots]
        mov     r13, [rax+rbx*8]
        mov     rdx, [r13+SL.s]
        test    rdx, rdx
        jz      .no_scale
        mov     dword [rdx+TN.used], 1
        mov     rdi, rdx
        cmp     dword [rdx+TN.type], T_F32
        jne     tn_check.type
        cmp     qword [rdx+TN.ne0], 1
        je      .one_scale
        call    .place                  ; a number for every row
        lea     rdi, [c_mulp]
        call    e_vector
        jmp     .no_scale
.one_scale:
        mov     rax, [rdx+TN.data]
        movss   xmm0, [rax]
        call    .place
        call    e_scale
.no_scale:
        mov     rdi, [r13+SL.w]
        call    .place
        mov     edx, [g_src]
        call    e_lora
        mov     rdx, [r13+SL.b]
        test    rdx, rdx
        jz      .no_bias
        call    .place
        lea     rdi, [c_addp]
        call    e_vector
.no_bias:
        inc     ebx
        cmp     ebx, r12d
        jb      .next
.done:
        RESTORE rbx, r12, r13
        ret
.place:                                 ; -> esi = result, ecx = floats
        lea     rax, [g_refs]
        mov     esi, [rax+rbx*4]
        lea     rax, [g_rows]
        mov     ecx, [rax+rbx*4]
        ret

.part:                                  ; ebx = 0: the matrices that take the vector as it is, 1: turned
        lea     rax, [g_kinds]
        cmp     dword [rax+rbx*4], 0
        je      .ret
        mov     esi, [g_src]
        test    ebx, ebx
        jz      .same_vector
        lea     rdi, [c_turn]
        mov     edx, esi
        mov     esi, REF(B_H, 0)
        call    .step
        mov     rcx, [g_turn]
        mov     [rax+OP.p], rcx
        mov     esi, REF(B_H, 0)
.same_vector:
        push    rsi
        lea     rdi, [c_quant]
        xor     edx, edx
        call    .step
        pop     rsi
        lea     rdx, [g_kinds]
        mov     ecx, [rdx+rbx*4]
        mov     [rax+OP.i], ecx
        ; r13d matrices of the first kind, then the others
        xor     edx, edx
        mov     ecx, r13d
        test    ebx, ebx
        jz      .counted
        mov     edx, r13d
        mov     ecx, r12d
        sub     ecx, r13d
.counted:
        test    ecx, ecx                ; only the experts want the vector
        jz      .ret
        add     edx, [g_first]
        push    rcx
        push    rdx
        push    rsi
        lea     rdi, [b_mul]
        call    wait_op
        pop     rcx
        mov     [rax+OP.to], ecx
        pop     rcx
        shl     ecx, 4
        lea     rdx, [mats]
        add     rdx, rcx
        mov     [rax+OP.p], rdx
        pop     rcx
        mov     [rax+OP.m], ecx
        mov     ecx, [g_n]
        mov     [rax+OP.n], ecx
.ret:
        ret
.step:
        mov     ecx, [g_n]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

; The matrices of the first kind go before the others: r12d of them -> r13d = those
.sort:
        cmp     r13d, r12d
        jae     .ret
        lea     rax, [g_slots]
        mov     rax, [rax+r13*8]
        mov     rax, [rax+SL.w]
        test    dword [rax+TN.turned], TURN_IN
        jnz     .look
        inc     r13d
        jmp     .sort
.look:                                  ; is there one behind this place?
        mov     ebx, r13d
.look_next:
        inc     ebx
        cmp     ebx, r12d
        jae     .ret
        lea     rax, [g_slots]
        mov     rax, [rax+rbx*8]
        mov     rax, [rax+SL.w]
        test    dword [rax+TN.turned], TURN_IN
        jnz     .look_next
        ; the two change places
        lea     rdx, [g_slots]
        mov     rax, [rdx+rbx*8]
        xchg    rax, [rdx+r13*8]
        mov     [rdx+rbx*8], rax
        lea     rdx, [g_refs]
        mov     eax, [rdx+rbx*4]
        xchg    eax, [rdx+r13*4]
        mov     [rdx+rbx*4], eax
        lea     rdx, [g_rows]
        mov     eax, [rdx+rbx*4]
        xchg    eax, [rdx+r13*4]
        mov     [rdx+rbx*4], eax
        mov     esi, [g_first]
        lea     edi, [rsi+rbx]
        add     esi, r13d
        shl     esi, 4
        shl     edi, 4
        lea     rdx, [mats]
        movups  xmm0, [rdx+rsi]
        movups  xmm1, [rdx+rdi]
        movups  [rdx+rsi], xmm1
        movups  [rdx+rdi], xmm0
        inc     r13d
        jmp     .sort

%macro GSLOT 3                          ; slot of the layer, result, rows
        lea     rdi, [r15+%1]
        mov     esi, %2
        mov     edx, %3
        call    g_slot
%endmacro
%macro NORM 4                           ; slot of the layer, result, input, n
        lea     rdi, [r15+%1]
        mov     esi, %2
        mov     edx, %3
        mov     ecx, %4
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
%endmacro
%macro HAS 2                            ; slot of the layer, where to go when it is empty
        cmp     qword [r15+%1+SL.w], 0
        je      %2
%endmacro

; ---- attention -------------------------------------------------------------------

section .mbss
at_in           resd 1                  ; input and result of the part being built
at_out          resd 1
at_raw          resd 1                  ; where the matrices leave queries, keys and values
at_qw           resd 1                  ; floats of all queries,
at_kw           resd 1                  ;   keys,
at_vw           resd 1                  ;   values,
at_kp           resd 1                  ;   and where keys
at_vp           resd 1                  ;   and values begin, with heads rounded up
at_qraw         resd 1                  ; floats that the matrix of the queries gives
at_rk           resd 1                  ; where the matrices leave the keys,
at_rv           resd 1                  ;   and the values
at_gate         resd 1                  ; floats of the gate in B_E, 0 = there is none
at_vin          resd 1                  ; what the values are made from, 0 = the same input
at_rel          resd 1                  ; what queries say about distances, then their sinks; 0 = nothing
moe_n           resd 1                  ; floats that the experts get and give
moe_out         resd 1
section CODE

; the layer looks at its caches from here on: sizes, and memory if they are its own
layer_heads:                            ; edi = heads, esi = heads of keys, edx = size of keys, ecx = of values
        mov     [r15+LY.heads], edi
        mov     [r15+LY.kv_heads], esi
        mov     [r15+LY.hk], edx
        mov     [r15+LY.hv], ecx
        add     edx, 15
        and     edx, -16
        mov     [r15+LY.hkp], edx
        add     ecx, 15
        and     ecx, -16
        mov     [r15+LY.hvp], ecx
        mov     eax, 2
        cmp     dword [kc_exact], 0
        je      .cells
        mov     eax, 4
.cells:
        imul    edx, eax
        mov     [r15+LY.kcell], edx
        imul    ecx, eax
        mov     [r15+LY.vcell], ecx
        ret

; Queries, keys and values are in B_Q; what follows is the same for all models:
; caches, attention, and the result in B_A, heads side by side.
attn_core:
        SAVE    rbx, r12, r13
        cmp     dword [r15+LY.caches], 0
        je      .shared
        lea     rdi, [c_store]
        mov     esi, [at_kp]
        mov     edx, [at_vp]
        mov     ecx, [r15+LY.hkp]
        mov     r8d, [r15+LY.kv_heads]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        call    plan_keeps
.shared:
        cmp     dword [rc_temp_scale], 0
        je      .no_temp
        cmp     dword [rc_temp_still], 0
        je      .temp
        cmp     qword [r15+LY.rope], 0
        jne     .no_temp
.temp:
        lea     rdi, [c_temp]
        mov     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, [r15+LY.hkp]
        imul    ecx, [r15+LY.heads]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
.no_temp:
        cmp     dword [r15+LY.block], 0
        je      .no_blocks
        call    blocks_keep
.no_blocks:
        lea     rdi, [c_query]
        mov     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, [r15+LY.hkp]
        mov     r8d, [r15+LY.heads]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        mov     edi, (1 << B_X) | (1 << B_T) | (1 << B_S) | (1 << B_Q) | (1 << B_E) | (1 << B_P) | (1 << B_C)
        call    layer_crop
        cmp     dword [r15+LY.block], 0
        je      .no_choice
        call    blocks_choose
.no_choice:
        mov     rax, [r15+S_SINKS+SL.w]
        test    rax, rax
        jz      .no_sinks
        mov     dword [rax+TN.used], 1
        cmp     dword [rax+TN.type], T_F32
        jne     ffn_dense.odd
.no_sinks:
        lea     rdi, [b_attn]
        call    wait_op
        mov     rbx, rax
        mov     dword [rbx+OP.to], REF(B_A, 0)
        mov     dword [rbx+OP.from], REF(B_Q, 0)
        mov     [rbx+OP.p], r15
        xor     eax, eax
        mov     ecx, [idx_runs]
        cmp     [r15+LY.block], eax
        cmovne  eax, ecx
        mov     [rbx+OP.i], eax
        mov     eax, [at_rel]
        mov     [rbx+OP.j], eax
        mov     esi, REF(B_A, 0)
        mov     ecx, [r15+LY.hvp]
        imul    ecx, [r15+LY.heads]
        call    buf_use
        mov     ecx, [r15+LY.hv]
        cmp     ecx, [r15+LY.hvp]
        je      .packed
        lea     rdi, [c_heads]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     r8d, [r15+LY.heads]
        mov     r9d, ecx
        call    col_op
        mov     ecx, [r15+LY.hvp]
        mov     [rax+OP.i], ecx
.packed:
        RESTORE rbx, r12, r13
        ret

layer_crop:                             ; edi = buffers that are still needed.  After the last layer
        cmp     dword [no_crop], 0
        jne     .ret
        cmp     r14d, [last_keeper]     ;   that remembers something, only the last token matters
        jne     .ret
        cmp     dword [cropped], 0
        jne     .ret
        mov     dword [cropped], 1
        push    rdi
        lea     rdi, [b_crop]
        call    wait_op
        pop     rcx
        mov     [rax+OP.i], ecx
.ret:
        ret

; Heads of queries and keys: r8d etc. as for a norm or rotation of all of them
%macro QHEADS 0                         ; esi = the queries, ecx = n, r8d = times, r9d = step
        mov     esi, REF(B_Q, 0)
        mov     ecx, [r15+LY.hk]
        mov     r8d, [r15+LY.heads]
        mov     r9d, [r15+LY.hkp]
%endmacro
%macro KHEADS 0
        mov     esi, [at_kp]
        mov     ecx, [r15+LY.hk]
        mov     r8d, [r15+LY.kv_heads]
        mov     r9d, [r15+LY.hkp]
%endmacro

head_norms:                             ; every query and key by itself; those without weights only
        cmp     dword [rc_norm_halves], 0       ;   where positions rotate
        jne     head_halves
        call    .queries
        cmp     dword [r15+LY.caches], 0
        je      .ret
        test    dword [rc_flags], F_BAREV
        jz      .no_v
        mov     esi, [at_vp]
        mov     edx, esi
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.kv_heads]
        mov     r9d, [r15+LY.hvp]
        xor     edi, edi
        call    e_norm
.no_v:
        HAS     S_K_NORM, .no_k
        KHEADS
        mov     edx, esi
        lea     rdi, [r15+S_K_NORM]
        jmp     e_norm
.queries:
        HAS     S_Q_NORM, .no_q
        QHEADS
        mov     edx, esi
        lea     rdi, [r15+S_Q_NORM]
        jmp     e_norm
.no_q:
        test    dword [rc_flags], F_BAREQ
        jnz     .bare_q
        test    dword [rc_flags], F_BAREQK
        jz      .ret
        cmp     qword [r15+LY.rope], 0
        je      .ret
.bare_q:
        QHEADS
        mov     edx, esi
        xor     edi, edi
        jmp     e_norm
.no_k:
        test    dword [rc_flags], F_BAREK
        jnz     .bare_k
        test    dword [rc_flags], F_BAREQK
        jz      .ret
        cmp     qword [r15+LY.rope], 0
        je      .ret
.bare_k:
        KHEADS
        mov     edx, esi
        xor     edi, edi
        jmp     e_norm
.ret:
        ret

head_ropes:                             ; rotation by position
        cmp     qword [r15+LY.rope], 0
        je      .ret
        lea     rdi, [c_rope]
        QHEADS
        xor     edx, edx
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
        cmp     dword [r15+LY.caches], 0
        je      .ret
        lea     rdi, [c_rope]
        KHEADS
        xor     edx, edx
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
.ret:
        ret

; where queries, keys and values are, and how large
attn_sizes:
        mov     eax, [r15+LY.heads]
        mov     ecx, [r15+LY.kv_heads]
        mov     edx, eax
        imul    edx, [r15+LY.hkp]
        add     edx, REF(B_Q, 0)
        mov     [at_kp], edx
        mov     esi, ecx
        imul    esi, [r15+LY.hkp]
        add     edx, esi
        mov     [at_vp], edx
        imul    eax, [r15+LY.hk]
        mov     [at_qw], eax
        mov     eax, ecx
        imul    eax, [r15+LY.hk]
        mov     [at_kw], eax
        imul    ecx, [r15+LY.hv]
        mov     [at_vw], ecx
        cmp     dword [r15+LY.caches], 0
        jne     .own
        mov     dword [at_kw], 0        ; keys and values of another layer
        mov     dword [at_vw], 0
.own:
        mov     eax, [at_qw]
        mov     [at_qraw], eax
        mov     dword [at_raw], REF(B_Q, 0)
        test    dword [rc_flags], F_QGATE
        jz      .no_gate
        add     eax, eax                ; every query has a gate behind it
        mov     [at_qraw], eax
        mov     dword [at_raw], REF(B_W, 0)
.no_gate:
        mov     eax, [r15+LY.hk]
        or      eax, [r15+LY.hv]
        test    eax, 15
        jz      .places
        mov     dword [at_raw], REF(B_W, 0)
.places:                                ; each of the three begins at a multiple of 16
        mov     eax, [at_raw]
        add     eax, [at_qraw]
        add     eax, 15
        and     eax, -16
        mov     [at_rk], eax
        add     eax, [at_kw]
        add     eax, 15
        and     eax, -16
        mov     [at_rv], eax
        ret

; One matrix that makes all three leaves no gaps: keys and values that begin somewhere else move
; behind the rest
attn_apart:
        HAS     S_QKV, .ret
        mov     edx, [at_raw]
        add     edx, [at_qraw]          ; where the keys are,
        mov     eax, edx
        add     eax, [at_kw]            ;   and the values
        cmp     edx, [at_rk]
        jne     .move
        cmp     eax, [at_rv]
        je      .ret
.move:
        push    rax
        add     eax, [at_vw]
        add     eax, 15
        and     eax, -16
        mov     [at_rk], eax
        mov     esi, eax
        mov     ecx, [at_kw]
        add     eax, ecx
        add     eax, 15
        and     eax, -16
        mov     [at_rv], eax
        call    e_copy
        pop     rdx
        mov     esi, [at_rv]
        mov     ecx, [at_vw]
        jmp     e_copy
.ret:
        ret

; when the size of a head is no multiple of 16: B_W -> B_Q, with zeros between
attn_spread:
        cmp     dword [at_raw], REF(B_Q, 0)
        je      .ret
        lea     rdi, [c_heads]
        mov     edx, [at_raw]
        QHEADS
        call    col_op
        mov     ecx, [r15+LY.hk]
        test    dword [rc_flags], F_QGATE
        jz      .q_step
        add     ecx, ecx
.q_step:
        mov     [rax+OP.i], ecx
        cmp     dword [r15+LY.caches], 0
        je      .gates
        lea     rdi, [c_heads]
        mov     edx, [at_rk]
        KHEADS
        call    col_op
        mov     ecx, [r15+LY.hk]
        mov     [rax+OP.i], ecx
        lea     rdi, [c_heads]
        mov     edx, [at_rv]
        mov     esi, [at_vp]
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.kv_heads]
        mov     r9d, [r15+LY.hvp]
        call    col_op
        mov     ecx, [r15+LY.hv]
        mov     [rax+OP.i], ecx
.gates:
        test    dword [rc_flags], F_QGATE
        jz      .ret
        lea     rdi, [c_heads]          ; and the gates
        mov     esi, REF(B_E, 0)
        mov     edx, [at_raw]
        mov     ecx, [r15+LY.hk]
        add     edx, ecx
        mov     r8d, [r15+LY.heads]
        mov     r9d, ecx
        call    col_op
        mov     ecx, [r15+LY.hk]
        add     ecx, ecx
        mov     [rax+OP.i], ecx
.ret:
        ret

; tensors that a file may have though the model does not need them
%macro UNUSED 1-*
  %rep %0
        lea     rdi, [r15+%1]
        call    slot_unused
    %rotate 1
  %endrep
%endmacro
slot_unused:                            ; rdi = slot
        mov     rax, [rdi+SL.w]
        call    .mark
        mov     rax, [rdi+SL.b]
        call    .mark
        mov     rax, [rdi+SL.s]
.mark:
        test    rax, rax
        jz      .ret
        mov     dword [rax+TN.used], 2
.ret:
        ret

; The attention of a layer: esi = input, edx = where the result goes
attn_std:
        SAVE    rbx, r12, r13
        mov     [at_in], esi
        mov     [at_out], edx
        call    attn_sizes
        mov     esi, [at_in]
        mov     edx, [hp_embd]
        call    g_begin
        mov     r12d, [at_raw]
        HAS     S_QKV, .three
        mov     ebx, [at_qraw]
        add     ebx, [at_kw]
        add     ebx, [at_vw]
        GSLOT   S_QKV, r12d, ebx
        jmp     .multiply
.three:
        GSLOT   S_Q, r12d, [at_qraw]
        cmp     dword [r15+LY.caches], 0
        jne     .own_keys
        UNUSED S_K, S_V, S_K_NORM   ; a file may have them all the same
        jmp     .multiply
.own_keys:
        GSLOT   S_K, [at_rk], [at_kw]
        test    dword [rc_flags], F_BAREV
        jz      .values
        HAS     S_V, .multiply          ; the values are the same as the keys, before their norms
.values:
        HAS     S_V_EXPS, .one_matrix
        call    values_in
        jmp     .multiply
.one_matrix:
        cmp     dword [at_vin], 0
        jne     .multiply
        GSLOT   S_V, [at_rv], [at_vw]
.multiply:
        cmp     qword [rc_more], 0
        je      .no_more
        call    [rc_more]
.no_more:
        call    attn_gate_in
        call    blocks_in
        call    g_run
        cmp     qword [rc_raw], 0
        je      .not_raw
        mov     edx, ebx
        call    [rc_raw]
.not_raw:
        call    attn_apart
        call    values_routed
        mov     esi, [at_vin]
        test    esi, esi
        jz      .same_input
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_V, [at_rv], [at_vw]
        call    g_run
.same_input:
        mov     rax, [r15+S_QKV+SL.w]
        or      rax, [r15+S_V+SL.w]
        or      rax, [r15+S_V_EXPS+SL.w]
        jnz     .has_values
        cmp     dword [r15+LY.caches], 0
        je      .has_values
        mov     esi, [at_rv]
        mov     edx, [at_rk]
        mov     ecx, [at_kw]
        cmp     ecx, [at_vw]
        jne     ffn_dense.odd
        call    e_copy
.has_values:
        cmp     dword [rc_clamp], 0
        je      .no_clamp
        lea     rdi, [c_clamp]
        mov     esi, r12d
        xor     edx, edx
        mov     ecx, [at_rv]
        add     ecx, [at_vw]
        sub     ecx, r12d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [rc_clamp]
        mov     [rax+OP.g], ecx
        xor     ecx, 0x80000000
        mov     [rax+OP.f], ecx
.no_clamp:
        test    dword [rc_flags], F_QKWHOLE
        jz      .not_whole
        HAS     S_Q_NORM, .whole_k
        NORM    S_Q_NORM, r12d, r12d, [at_qw]
.whole_k:
        HAS     S_K_NORM, .not_whole
        mov     ebx, [at_rk]
        NORM    S_K_NORM, ebx, ebx, [at_kw]
.not_whole:
        call    attn_spread
        cmp     qword [rc_values], 0
        je      .same_values
        call    [rc_values]
.same_values:
        test    dword [rc_flags], F_QKWHOLE | F_QKAFTER
        jnz     .no_norms
        call    head_norms
.no_norms:
        call    head_ropes
        test    dword [rc_flags], F_QKAFTER
        jz      .ready
        call    head_norms
.ready:
        call    attn_core
        cmp     qword [rc_heads], 0
        je      attn_finish
        call    [rc_heads]
        jmp     attn_finish

; In some models experts make the values, and a router chooses some of them for every token
values_in:
        mov     rdi, [r15+S_V_GATE+SL.w]
        lea     rax, [r15+S_V_GATE]
        test    rdi, rdi
        jz      .missing
        mov     rax, [r15+S_V_GATE+SL.b]        ; counts for the choice only
        test    rax, rax
        jz      .no_bias
        mov     [r15+S_V_EXPS+SL.b], rax
        mov     qword [r15+S_V_GATE+SL.b], 0
.no_bias:
        mov     eax, [rdi+TN.ne1]
        GSLOT   S_V_GATE, REF(B_R, 0), eax
        mov     rdi, [r15+S_V_EXPS+SL.w]
        jmp     moe_std.kind
.missing:
        mov     rdi, rax
        jmp     slot_missing
values_routed:
        HAS     S_V_EXPS, attn_gate_in.ret
        cmp     dword [r15+LY.caches], 0
        je      attn_gate_in.ret
        SAVE    rbx, r12
        mov     rax, [r15+S_V_GATE+SL.w]
        mov     ecx, [rax+TN.ne1]
        mov     edx, [rc_value_used]
        mov     rdi, [r15+S_V_EXPS+SL.b]
        call    e_route
        mov     edi, LY_size            ; to b_moe they are a layer with nothing but matrices that go in
        call    mem_alloc
        mov     rbx, rax
        mov     rdi, [r15+S_V_EXPS+SL.w]
        mov     [rbx+S_UP_EXPS+SL.w], rdi
        mov     rax, [r15+S_V_EXPS+SL.s]
        mov     [rbx+S_UP_EXPS+SL.s], rax
        mov     esi, [hp_embd]
        mov     edx, [at_vw]
        call    tn_check
        mov     rax, [r15+S_V_GATE+SL.w]
        mov     rcx, [rdi+TN.ne2]
        cmp     rcx, [rax+TN.ne1]
        jne     tn_check.size
        mov     r12d, [rdi+TN.class]
        lea     rdi, [rbx+S_UP_EXPS]
        call    moe_std.expert_scale
        lea     rdi, [b_moe]
        call    wait_op
        mov     [rax+OP.p], rbx
        bts     dword [rax+OP.j], r12d
        mov     ecx, [at_in]
        cmp     dword [g_rest], 1
        jne     .as_it_is
        mov     ecx, REF(B_H, 0)        ; turned for them
.as_it_is:
        mov     [rax+OP.from], ecx
        mov     ecx, [hp_embd]
        mov     [rax+OP.n], ecx
        mov     ecx, [rc_value_used]
        mov     [rax+OP.m], ecx
        mov     dword [rax+OP.i], ACT_SILU
        mov     ecx, [at_vw]
        mov     [rax+OP.step], ecx
        mov     esi, [at_rv]
        mov     [rax+OP.to], esi
        add     ecx, 15
        and     ecx, -16
        mov     ebx, ecx
        call    buf_use
        mov     esi, REF(B_MG, 0)
        mov     ecx, ebx
        call    buf_use
        mov     esi, REF(B_MD, 0)
        mov     ecx, [hp_embd]
        call    buf_use
        RESTORE rbx, r12
        ret

; the gate that the output of attention is multiplied with, made from its input
attn_gate_in:
        mov     dword [at_gate], 0
        test    dword [rc_flags], F_QGATE
        jz      .own
        mov     eax, [at_qw]
        mov     [at_gate], eax
.own:
        HAS     S_ATTN_GATE, .ret
        mov     rax, [r15+S_ATTN_GATE+SL.w]
        mov     edx, [rax+TN.ne1]
        mov     [at_gate], edx
        mov     rcx, [r15+S_ATTN_GATE+SL.b]
        test    rcx, rcx
        jz      .no_bias
        cmp     [rcx+TN.ne0], rdx
        je      .no_bias
        lea     rdi, [r15+S_ATTN_GATE+SL.b]     ; a number for all gates of a head
        mov     esi, [r15+LY.heads]
        mov     edx, [r15+LY.hv]
        call    heads_spread
.no_bias:
        GSLOT   S_ATTN_GATE, REF(B_E, 0), [at_gate]
.ret:
        ret

; rdi -> a tensor with a number for every head, esi = heads, edx = floats of a head.  Another one takes its place,
; that has the number of a head for each of its floats
heads_spread:
        SAVE    rbx, rbp, r12, r13
        mov     rbp, rdi
        mov     r12d, esi
        mov     r13d, edx
        mov     rdi, [rbp]
        call    heads_numbers
        push    rax
        mov     edi, TN_size
        call    mem_alloc
        pop     rcx
        mov     rdx, [rbp]
        mov     [rbp], rax
        mov     [rax+TN.data], rcx
        mov     rcx, [rdx+TN.name]
        mov     [rax+TN.name], rcx
        mov     ecx, [rdx+TN.nlen]
        mov     [rax+TN.nlen], ecx
        imul    r12d, r13d
        mov     [rax+TN.ne0], r12
        shl     r12, 2
        mov     [rax+TN.rowb], r12
        mov     [rax+TN.bytes], r12
        mov     dword [rax+TN.type], T_F32
        mov     dword [rax+TN.class], CL_F
        mov     dword [rax+TN.blkb], 4
        mov     ecx, 1
        mov     [rax+TN.blkn], ecx
        mov     [rax+TN.ne1], rcx
        mov     [rax+TN.ne2], rcx
        mov     [rax+TN.ne3], rcx
        RESTORE rbx, rbp, r12, r13
        ret

; rdi = TN with a number for every head, esi = heads, edx = floats of a head -> rax = each of them so many times
heads_numbers:
        SAVE    rbx, r12, r13, r14
        mov     r12d, esi
        mov     r13d, edx
        mov     rcx, [rdi+TN.ne0]       ; {1, heads} or {heads}
        mov     rsi, rcx
        imul    rcx, [rdi+TN.ne1]
        cmp     rcx, r12
        jne     tn_check.size
        call    vec_data
        mov     rbx, rax
        mov     edi, r12d
        imul    edi, r13d
        add     edi, 16
        shl     rdi, 2
        call    mem_alloc
        mov     r14, rax
        mov     rdi, rax
        xor     edx, edx
.head:
        mov     eax, [rbx+rdx*4]
        mov     ecx, r13d
        rep     stosd
        inc     edx
        cmp     edx, r12d
        jb      .head
        mov     rax, r14
        RESTORE rbx, r12, r13, r14
        ret

attn_finish:                            ; (goes on from attn_std)
        mov     ebx, [r15+LY.hv]
        imul    ebx, [r15+LY.heads]
        cmp     dword [rc_vscale], 0
        je      .no_vscale
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        movss   xmm0, [rc_vscale]
        call    e_scale
.no_vscale:
        HAS     S_SUB_NORM, .no_sub
        NORM    S_SUB_NORM, REF(B_A, 0), REF(B_A, 0), ebx
.no_sub:
        test    dword [rc_flags], F_BAREOUT
        jz      .no_bare
        xor     edi, edi
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.heads]
        mov     r9d, ecx
        call    e_norm
.no_bare:
        mov     r12d, [at_gate]
        test    r12d, r12d
        jz      .no_gate
        call    gate_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        cmp     r12d, ebx
        jne     .per_head
        lea     rdi, [c_mul]
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        jmp     .no_gate
.per_head:
        lea     rdi, [c_heads_mul]
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.heads]
        xor     r9d, r9d
        call    col_op
.no_gate:
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, r12, r13
        ret

gate_act:                               ; the r12d gates in B_E
        cmp     dword [rc_gate_beta], 0
        je      .act
        mov     esi, REF(B_E, 0)
        mov     ecx, r12d
        movss   xmm0, [rc_gate_beta]
        call    e_scale
.act:
        mov     edi, [rc_gate_act]
        mov     esi, REF(B_E, 0)
        mov     ecx, r12d
        call    e_act
        cmp     dword [rc_gate_beta], 0
        je      .ret
        mov     esi, REF(B_E, 0)
        mov     ecx, r12d
        movss   xmm0, [f_one]
        divss   xmm0, [rc_gate_beta]
        jmp     e_scale
.ret:
        ret

; ---- feed forward --------------------------------------------------------------------

; esi = input, edx = where the result goes
ffn_std:
        cmp     qword [r15+S_ROUTER+SL.w], 0
        jne     moe_std
ffn_dense:
        SAVE    rbx, r12, r13
        mov     r13d, edx
        lea     rdi, [r15+S_DOWN]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     r12d, [rax+TN.ne0]      ; width of the network
        lea     ebx, [r12+15]
        and     ebx, -16
        mov     edx, [hp_embd]
        call    g_begin
        HAS     S_GATE, .no_gate
        GSLOT   S_GATE, REF(B_G, 0), r12d
        lea     esi, [rbx+REF(B_G, 0)]
        GSLOT   S_UP, esi, r12d
        call    g_run
        cmp     qword [rc_gates], 0
        je      .gates_ready
        mov     ecx, r12d
        call    [rc_gates]
.gates_ready:
        mov     edi, [rc_act]
        mov     esi, REF(B_G, 0)
        lea     edx, [rbx+REF(B_G, 0)]
        mov     ecx, r12d
        call    e_gate
        jmp     .out
.no_gate:
        mov     rax, [r15+S_UP+SL.w]
        test    rax, rax
        jz      .plain
        lea     ecx, [r12*2]
        cmp     [rax+TN.ne1], ecx
        jne     .plain
        GSLOT   S_UP, REF(B_G, 0), ecx  ; gate and up in one matrix
        call    g_run
        cmp     ebx, r12d
        je      .halves
        lea     ebx, [r12*2+15]         ; up does not begin at a multiple of 16: it moves to one
        and     ebx, -16
        lea     esi, [rbx+REF(B_G, 0)]
        lea     edx, [r12+REF(B_G, 0)]
        mov     ecx, r12d
        call    e_copy
.halves:
        mov     edi, [rc_act]
        mov     esi, REF(B_G, 0)
        lea     edx, [rbx+REF(B_G, 0)]
        mov     ecx, r12d
        call    e_gate
        jmp     .out
.plain:
        GSLOT   S_UP, REF(B_G, 0), r12d
        call    g_run
        mov     edi, [rc_act]
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        call    e_act
        HAS     S_FFN_ACT, .out
        lea     rdi, [c_divp]
        mov     esi, REF(B_G, 0)
        mov     rdx, [r15+S_FFN_ACT+SL.w]
        mov     ecx, r12d
        call    e_vector
.out:
        HAS     S_FFN_SUB, .no_sub
        NORM    S_FFN_SUB, REF(B_G, 0), REF(B_G, 0), r12d
.no_sub:
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_DOWN, r13d, [hp_embd]
        call    g_run
        RESTORE rbx, r12, r13
        ret
.odd:
        DIE     "the width of the feed forward layers of this model is not supported"

; The operation of the experts in the layer r15.  ebx = the vector they get, r13d = where the result goes,
; ebp = how many of them a token asks, [moe_n] = floats
moe_op:
        SAVE    rbx, r12
        lea     rdi, [b_moe]
        call    wait_op
        push    rax
        mov     [rax+OP.to], r13d
        mov     [rax+OP.from], ebx
        mov     ecx, [moe_n]
        mov     [rax+OP.n], ecx
        mov     [rax+OP.m], ebp
        mov     [rax+OP.p], r15
        mov     ecx, [rc_moe_act]
        lea     rdx, [rc_limit_exp]
        call    e_limits
        mov     esi, r13d
        mov     ecx, [moe_n]
        call    buf_use
        lea     rdi, [r15+S_DOWN_EXPS]
        mov     r12, [rdi+SL.w]
        test    r12, r12
        jz      slot_missing
        mov     esi, [r12+TN.ne0]
        mov     edx, [moe_n]
        mov     rdi, r12
        call    tn_check
        mov     eax, [r12+TN.turned]
        and     eax, TURN_IN
        shl     eax, 2                  ; TURN_DONE: job_moe_act does so
        or      [r12+TN.turned], eax
        mov     ecx, [r12+TN.ne0]
        cmp     ecx, [wide_x]
        jbe     .wide
        mov     [wide_x], ecx
.wide:
        add     ecx, 15
        and     ecx, -16
        add     ecx, ecx
        mov     esi, REF(B_MG, 0)
        call    buf_use
        mov     esi, REF(B_MD, 0)
        mov     ecx, [moe_n]
        call    buf_use
        xor     ebx, ebx                ; kinds of what goes in
        mov     edx, [r12+TN.ne0]
        mov     rdi, [r15+S_GU_EXPS+SL.w]
        test    rdi, rdi
        jz      .apart
        test    edx, 15
        jnz     ffn_dense.odd
        add     edx, edx
        call    .matrix
        jmp     .in_known
.apart:
        mov     rdi, [r15+S_GATE_EXPS+SL.w]
        test    rdi, rdi
        jz      .no_gate
        call    .matrix
.no_gate:
        mov     rdi, [r15+S_UP_EXPS+SL.w]
        test    rdi, rdi
        jz      moe_std.bad
        call    .matrix
.in_known:
        call    lora_moe
        mov     ecx, [r12+TN.class]
        bts     ebx, ecx
        mov     eax, 1
        shl     eax, cl
        shl     eax, 8
        or      eax, ebx
        or      eax, [rc_moe_first]
        pop     rcx
        mov     [rcx+OP.j], eax
        mov     eax, [rc_post_eps]
        mov     [rcx+OP.f], eax
        lea     rdi, [r15+S_GATE_EXPS]
        call    moe_std.expert_more
        lea     rdi, [r15+S_UP_EXPS]
        call    moe_std.expert_more
        lea     rdi, [r15+S_GU_EXPS]
        call    moe_std.expert_more
        lea     rdi, [r15+S_DOWN_EXPS]
        call    moe_std.expert_more
        mov     rdi, [r15+S_EXP_NORM+SL.w]
        test    rdi, rdi
        jz      .done
        mov     esi, [moe_n]            ; the same weights for all, or a row for each
        mov     edx, 1
        cmp     [rdi+TN.ne1], rdx
        cmova   rdx, [r12+TN.ne2]
        call    tn_check
        cmp     dword [rdi+TN.type], T_F32
        jne     tn_check.type
.done:
        call    lora_moe_end
        RESTORE rbx, r12
        ret
.matrix:                                ; rdi = TN, edx = rows; ebx collects the kinds
        push    rdx
        mov     esi, [moe_n]
        call    tn_check
        mov     ecx, [rdi+TN.class]
        bts     ebx, ecx
        pop     rdx
        ret

; A mixture of experts, and the network that all tokens share.  [rc_router] = what the
; router looks at, 0 = the same input
moe_std:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, esi                ; input
        mov     r13d, edx               ; result
        mov     eax, [hp_embd]
        mov     [moe_n], eax
        mov     [moe_out], edx
        mov     rax, [r15+S_ROUTER+SL.w]
        mov     r12d, [rax+TN.ne1]      ; experts
        mov     rdi, [hp_used_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        cmp     eax, r12d
        cmova   eax, r12d
        test    eax, eax
        jz      .bad
        mov     ebp, eax                ; experts per token
        mov     ecx, [rc_router]
        test    ecx, ecx
        jz      .same_input
        cmp     ecx, ebx
        je      .same_input
        mov     esi, ecx                ; the router by itself
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_ROUTER, REF(B_R, 0), r12d
        call    .latent
        call    g_run
        call    .route
        mov     esi, ebx
        mov     edx, [hp_embd]
        call    g_begin
        call    .shared_in
        cmp     qword [r15+S_LAT_DOWN+SL.w], 0
        je      .same_vector
        call    g_run
        mov     ebx, REF(B_Q, 0)
        mov     r13d, REF(B_A, 0)
        jmp     .no_norm
.same_vector:
        call    .kinds
        call    g_run
        jmp     .experts
.same_input:
        mov     esi, ebx
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_ROUTER, REF(B_R, 0), r12d
        call    .shared_in
        cmp     qword [r15+S_LAT_DOWN+SL.w], 0
        jne     .smaller
        call    .kinds
        call    g_run
        call    .route
        jmp     .experts
.smaller:
        call    .latent
        call    g_run
        call    .route
        mov     ebx, REF(B_Q, 0)
        mov     r13d, REF(B_A, 0)
        HAS     S_LAT_NORM, .no_norm
        NORM    S_LAT_NORM, ebx, ebx, [moe_n]
.no_norm:
        mov     esi, ebx
        mov     edx, [moe_n]
        call    g_begin
        call    .kinds
        call    g_run
.experts:
        cmp     dword [g_rest], 1       ; does the vector have to be turned for them?
        jne     .vector_known
        mov     ebx, REF(B_H, 0)
.vector_known:
        call    moe_op
        HAS     S_ROUTED_NORM, .routed_normed
        NORM    S_ROUTED_NORM, r13d, r13d, [moe_n]
.routed_normed:
        cmp     qword [r15+S_LAT_DOWN+SL.w], 0
        je      .full
        mov     esi, r13d
        mov     edx, [moe_n]
        call    g_begin
        mov     r13d, [moe_out]
        GSLOT   S_LAT_UP, r13d, [hp_embd]
        call    g_run
.full:

        ; the shared network
        HAS     S_DOWN_SH, .done
        mov     rax, [r15+S_DOWN_SH+SL.w]
        mov     r12d, [rax+TN.ne0]
        lea     ebx, [r12+15]
        and     ebx, -16
        mov     edi, [rc_act]
        mov     esi, REF(B_G, 0)
        mov     ecx, r12d
        lea     edx, [rbx+REF(B_G, 0)]
        cmp     qword [r15+S_GATE_SH+SL.w], 0
        jne     .gated
        lea     eax, [r12*2]
        mov     r8, [r15+S_UP_SH+SL.w]
        cmp     [r8+TN.ne1], rax        ; gate and up in one matrix
        jne     .plain
        cmp     ebx, r12d
        jne     ffn_dense.odd
.gated:
        call    e_gate
        jmp     .shared_out
.plain:
        call    e_act
.shared_out:
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_DOWN_SH, REF(B_E, 0), [hp_embd]
        call    g_run
        HAS     S_SH_NORM, .no_shared_norm
        NORM    S_SH_NORM, REF(B_E, 0), REF(B_E, 0), [hp_embd]
.no_shared_norm:
        HAS     S_ROUTER_SH, .add
        mov     edi, ACT_SIGMOID        ; it has a gate of its own
        mov     esi, REF(B_R, 1024)
        mov     ecx, 1
        call    e_act
        lea     rdi, [c_heads_mul]
        mov     esi, REF(B_E, 0)
        mov     edx, REF(B_R, 1024)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
.add:
        mov     esi, r13d
        mov     edx, REF(B_E, 0)
        mov     ecx, [hp_embd]
        call    e_add
        cmp     dword [rc_moe_half], 0
        je      .done
        mov     esi, r13d
        mov     ecx, [hp_embd]
        movss   xmm0, [f_half]
        call    e_scale
.done:
        RESTORE rbx, rbp, r12, r13
        ret
.bad:
        DIE     "the experts of this model are not described completely"

.latent:                                ; the experts may work with a smaller vector
        mov     rax, [r15+S_LAT_DOWN+SL.w]
        test    rax, rax
        jz      .no_shared
        mov     eax, [rax+TN.ne1]
        mov     [moe_n], eax
        GSLOT   S_LAT_DOWN, REF(B_Q, 0), eax
        ret
.shared_in:                             ; gate and up of the shared network
        HAS     S_DOWN_SH, .no_shared
        mov     rax, [r15+S_DOWN_SH+SL.w]
        mov     eax, [rax+TN.ne0]
        push    rax
        HAS     S_GATE_SH, .no_shared_gate
        GSLOT   S_GATE_SH, REF(B_G, 0), eax
        mov     eax, [rsp]
        lea     esi, [rax+REF(B_G, 0)+15]
        and     esi, -16
        GSLOT   S_UP_SH, esi, [rsp]
        jmp     .shared_done
.no_shared_gate:
        lea     ecx, [rax*2]
        mov     rdx, [r15+S_UP_SH+SL.w]
        test    rdx, rdx
        jz      .one_width
        cmp     [rdx+TN.ne1], rcx
        cmove   eax, ecx
.one_width:
        GSLOT   S_UP_SH, REF(B_G, 0), eax
.shared_done:
        pop     rax
        HAS     S_ROUTER_SH, .no_shared
        GSLOT   S_ROUTER_SH, REF(B_R, 1024), 1
.no_shared:
        ret
.kinds:                                 ; the experts take the same vector
        mov     rdi, [r15+S_GU_EXPS+SL.w]
        call    .kind
        mov     rdi, [r15+S_GATE_CH+SL.w]
        call    .kind
        mov     rdi, [r15+S_UP_CH+SL.w]
        call    .kind
        mov     rdi, [r15+S_GATE_EXPS+SL.w]
        call    .kind
        mov     rdi, [r15+S_UP_EXPS+SL.w]
.kind:
        test    rdi, rdi
        jz      .no_shared
        call    g_kind
        cmp     dword [g_rest], 0
        jl      .first_kind
        cmp     [g_rest], eax           ; all of them take the same one
        jne     turn_unknown
.first_kind:
        mov     [g_rest], eax
        ret
.expert_more:                           ; rdi = slot: is what stands beside the matrices as it should be?
        mov     rax, [rdi+SL.b]
        test    rax, rax
        jz      .expert_scale
        mov     dword [rax+TN.used], 1
        cmp     dword [rax+TN.type], T_F32
        jne     .bad
.expert_scale:                          ; one number, one for every expert, or one for all rows of each
        mov     rax, [rdi+SL.s]
        mov     rdx, [rdi+SL.w]
        test    rax, rax
        jz      .no_shared
        test    rdx, rdx
        jz      .no_shared
        mov     dword [rax+TN.used], 1
        cmp     dword [rax+TN.type], T_F32
        jne     .bad
        mov     rcx, [rax+TN.ne0]
        cmp     qword [rax+TN.ne1], 1
        ja      .scale_rows
        cmp     rcx, 1
        je      .no_shared
        cmp     rcx, [rdx+TN.ne2]
        jne     .bad
        ret
.scale_rows:
        cmp     rcx, [rdx+TN.ne1]
        jne     .bad
        mov     rcx, [rax+TN.ne1]
        cmp     rcx, [rdx+TN.ne2]
        jne     .bad
        ret
.route:                                 ; r12d = experts, ebp = how many a token asks
        mov     rdi, [r15+S_EXP_BIAS+SL.b]
        test    rdi, rdi
        cmovz   rdi, [r15+S_EXP_BIAS+SL.w]
        mov     ecx, r12d
        mov     edx, ebp
        call    e_route
        call    hash_route
        mov     ecx, [rc_groups]
        cmp     ecx, 1
        jbe     .no_shared
        mov     [rax+OP.g], ecx
        cmp     ecx, 64
        ja      .bad
        mov     r9, rax
        mov     eax, r12d
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     .bad
        cmp     eax, 2
        jb      .bad
        mov     edx, [rc_groups_used]
        mov     [r9+OP.step], edx
        imul    eax, edx
        cmp     ebp, eax
        ja      .bad                    ; not so many are left
        dec     edx
        dec     ecx
        cmp     edx, ecx
        jae     .bad
        ret

; The scores in B_R become a choice.  ecx = experts, edx = how many a token asks, rdi = TN of numbers that
; count for the choice only, or 0 -> rax = the operation
e_route:
        SAVE    rbx, rbp, r12
        mov     rbx, rdi
        mov     r12d, ecx
        mov     ebp, edx
        cmp     ecx, 1024
        ja      moe_std.bad
        dec     edx
        cmp     edx, ecx
        jae     moe_std.bad
        cmp     r12d, [moe_experts]
        jbe     .experts_known
        mov     [moe_experts], r12d
.experts_known:
        cmp     ebp, [moe_used]
        jbe     .used_known
        mov     [moe_used], ebp
.used_known:
        lea     rdi, [c_route]
        mov     esi, REF(B_R, 0)
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.m], ebp
        mov     ecx, [rc_gating]
        mov     [rax+OP.i], ecx
        mov     ecx, [rc_moe_norm]
        mov     [rax+OP.j], ecx
        mov     ecx, [rc_moe_scale]
        mov     [rax+OP.f], ecx
        test    rbx, rbx
        jz      .routed
        mov     rdi, rbx
        mov     rbx, rax
        mov     esi, r12d
        call    vec_data
        mov     [rbx+OP.p], rax
        mov     rax, rbx
        mov     ecx, [rc_route_scores]
        mov     [rax+OP.q], rcx
.routed:
        RESTORE rbx, rbp, r12
        ret

section .rdata
        align   4, db 0
f_half:         dd 0.5
section CODE

; ---- a layer of the common kind ---------------------------------------------------------

; x += attention(norm(x)),  x += feed forward(norm(x)),  with the variants that rc_flags asks for
layer_std:
        SAVE    rbx, r12, r13
        mov     r12d, REF(B_T, 0)       ; input of attention
        mov     r13d, REF(B_T, 0)       ; its result
        test    dword [rc_flags], F_PAR
        jz      .not_beside
        mov     r13d, REF(B_S, 0)
.not_beside:
        cmp     dword [r15+LY.heads], 0
        je      .feed_forward           ; a layer without attention
        test    dword [rc_flags], F_POST
        jnz     .raw_input
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        HAS     S_ATTN_NORM_2, .input_ready
        mov     r12d, REF(B_S, 0)       ; attention has a norm of its own
        NORM    S_ATTN_NORM_2, REF(B_S, 0), REF(B_X, 0), [hp_embd]
        jmp     .input_ready
.raw_input:
        mov     r12d, REF(B_X, 0)
.input_ready:
        mov     esi, r12d
        mov     edx, r13d
        call    [rc_attn]
        test    dword [rc_flags], F_POSTFFN
        jnz     .no_post
        HAS     S_POST_ATTN, .no_post
        NORM    S_POST_ATTN, r13d, r13d, [hp_embd]
        call    .post_eps
.no_post:
        test    dword [rc_flags], F_PAR
        jnz     .feed_forward
        mov     esi, r13d
        xor     edi, edi
        call    [rc_add]
.feed_forward:
        RESTORE rbx, r12, r13
        jmp     layer_ffn
.post_eps:                              ; rax = norm
        mov     ecx, [rc_post_eps]
        test    ecx, ecx
        jz      .eps_set
        mov     [rax+OP.f], ecx
.eps_set:
        ret

layer_ffn:
        SAVE    rbx, r12
        mov     rdi, [r15+S_ROUTER+SL.w]
        or      rdi, [r15+S_DOWN+SL.w]
        jz      .done                   ; a layer without it
        mov     r12d, REF(B_T, 0)
        test    dword [rc_flags], F_POST
        jnz     .ffn_raw
        mov     ebx, S_FFN_NORM
        test    dword [rc_flags], F_POSTFFN
        jz      .ffn_slot
        mov     ebx, S_POST_ATTN
.ffn_slot:
        cmp     qword [r15+S_OUT_NORM+SL.w], 0
        je      .ffn_norm
        mov     ebx, S_OUT_NORM
.ffn_norm:
        test    dword [rc_flags], F_PAR
        jz      .ffn_normed
        cmp     qword [r15+rbx+SL.w], 0
        je      .ffn_ready              ; both parts have the same input
.ffn_normed:
        NORM    rbx, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        jmp     .ffn_ready
.ffn_raw:
        mov     r12d, REF(B_X, 0)
.ffn_ready:
        mov     esi, r12d
        mov     edx, REF(B_T, 0)
        call    [rc_ffn]
        HAS     S_POST_FFN, .no_post_ffn
        NORM    S_POST_FFN, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        call    layer_std.post_eps
.no_post_ffn:
        test    dword [rc_flags], F_PAR
        jz      .add_ffn
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_add
.add_ffn:
        mov     esi, REF(B_T, 0)
        mov     edi, 1
        call    [rc_add]
.done:
        RESTORE rbx, r12
        ret

add_std:                                ; x += the vector esi, scaled.  edi = 0: attention, 1: feed forward
        push    rsi
        mov     ecx, [hp_embd]
        movss   xmm0, [rc_residual]
        call    e_scale
        pop     rdx
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_add

; ---- the whole model -------------------------------------------------------------------------

plan_build:                             ; after bind_tensors; n_ctx and n_batch are set
        SAVE    rbx, r12, r13, r14, r15
        mov     rdi, PLAN_BYTES + 4096
        call    mem_alloc
        mov     [plan_base], rax
        mov     [plan_end], rax
        mov     [plan_keep], rax
        mov     [plan_text], rax
        xor     eax, eax
        mov     [mats_n], eax
        mov     [wide_x], eax
        mov     [cropped], eax
        mov     [moe_experts], eax
        mov     [moe_used], eax
        mov     [heads_mats], eax
        mov     [ropes_n], eax
        lea     rdi, [bufs]
        mov     ecx, BUFS * BF_size / 8
        rep     stosq

        ; what every layer is, before the first one is built
        lea     r15, [layers]
        xor     r14d, r14d
        mov     dword [last_keeper], 0
.look:
        call    [rc_shape]
        mov     eax, [r15+LY.caches]
        or      rax, [r15+LY.state_bytes]
        jnz     .keeper
        cmp     dword [r15+LY.block], 0 ; or only small keys of its own, see large4.asm
        je      .look_next
        cmp     dword [r15+LY.follows], 0
        jne     .look_next
.keeper:
        mov     [last_keeper], r14d
.look_next:
        add     r15, LY_size
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .look

        ; tokens to vectors
        lea     rdi, [model_slots + G_EMBD]
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    e_embed
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [rc_embd_scale]
        call    e_scale
        cmp     dword [vs_deep_n], 0
        je      .no_deep_begin
        call    vis_plan_deep_begin
.no_deep_begin:
        cmp     qword [model_slots + G_TYPES + SL.w], 0
        je      .no_types
        lea     rdi, [model_slots + G_TYPES]    ; all texts are of the first type
        mov     esi, 2
        call    .add_row
.no_types:
        test    dword [rc_flags], F_ABS
        jz      .no_positions
        lea     rdi, [model_slots + G_POS]
        mov     esi, 1
        call    .add_row
        mov     rax, [model_slots + G_POS + SL.w]
        mov     ecx, [n_ctx]
        cmp     [rax+TN.ne1], rcx
        jb      arch_load.bad
.no_positions:
        cmp     qword [model_slots + G_EMBD_NORM + SL.w], 0
        je      .no_embd_norm
        lea     rdi, [model_slots + G_EMBD_NORM]
        call    .norm_x
.no_embd_norm:
        test    dword [rc_flags], F_EMBDRMS
        jz      .no_embd_rms
        xor     edi, edi
        call    .norm_x
.no_embd_rms:
        cmp     qword [rc_begin], 0
        je      .begun
        call    [rc_begin]
.begun:
        lea     r15, [layers]
        xor     r14d, r14d
.layer:
        lea     rcx, [layer_ops]
        mov     rax, [plan_end]
        mov     [rcx+r14*8], rax
        call    [rc_layer]
        cmp     r14d, [vs_deep_n]
        jae     .no_deep_layer
        call    vis_plan_deep
.no_deep_layer:
        add     r15, LY_size
        inc     r14d
        cmp     r14d, [hp_layers]
        jb      .layer
        lea     rcx, [layer_ops]
        mov     rax, [plan_end]
        mov     [rcx+r14*8], rax
        cmp     qword [rc_finish], 0
        je      .finished
        call    [rc_finish]
.finished:
        mov     r14d, [last_keeper]     ; if no layer did it
        mov     edi, 1 << B_X
        call    layer_crop

        ; vectors to scores
        call    [rc_head]
        mov     rax, [plan_end]
        mov     [plan_embd], rax
        cmp     dword [rc_diffuse], 0
        jne     .scores
        cmp     dword [rc_both], BOTH_NONE
        jne     .no_scores              ; after which token would they be asked?
.scores:
        mov     esi, REF(B_T, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_OUT]
        cmp     qword [rdi+SL.w], 0     ; without it the embedding is used again
        jne     .own_output
        lea     rdi, [model_slots + G_EMBD]
.own_output:
        mov     edx, [hp_vocab]
        cmp     dword [rc_vocab], 0
        je      .rows_known
        mov     rax, [rdi+SL.w]         ; more rows than tokens
        test    rax, rax
        jz      slot_missing
        mov     edx, [rax+TN.ne1]
        cmp     edx, [hp_vocab]
        jb      ffn_dense.odd
.rows_known:
        mov     esi, REF(B_L, 0)
        call    g_slot
        call    g_run
        mov     esi, REF(B_L, 0)
        mov     ecx, [hp_vocab]
        movss   xmm0, [rc_logit_scale]
        call    e_scale
        cmp     dword [rc_final_cap], 0
        je      .no_cap
        lea     rdi, [c_softcap]
        mov     esi, REF(B_L, 0)
        xor     edx, edx
        mov     ecx, [hp_vocab]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        movss   xmm0, [rc_final_cap]
        movss   [rax+OP.f], xmm0
        movss   xmm1, [f_one]
        divss   xmm1, xmm0
        movss   [rax+OP.g], xmm1
.no_cap:
        cmp     qword [rc_scores], 0
        je      .scored
        call    [rc_scores]
.scored:
        call    head_build
        RESTORE rbx, r12, r13, r14, r15
        jmp     check_used
.no_scores:
        lea     rdi, [model_slots + G_OUT]
        call    slot_unused
        jmp     .scored
.add_row:                               ; rdi = slot of a matrix, esi = which row of it (as for c_row)
        push    rsi
        mov     esi, REF(B_T, 0)
        mov     edx, [hp_embd]
        call    e_embed
        pop     rcx
        mov     [rax+OP.i], ecx
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        jmp     e_add
.norm_x:
        mov     esi, REF(B_X, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

head_std:                               ; B_T = the vector that the scores are made from
        lea     rdi, [model_slots + G_OUT_NORM]
.norm:
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

; esi = the row of the matrix in slot rdi for this token; edx = floats
e_embed:
        SAVE    rbx, r12
        mov     rbx, [rdi+SL.w]
        test    rbx, rbx
        jz      slot_missing
        mov     r12d, esi
        mov     ecx, edx
        cmp     ecx, [wide_x]
        jbe     .wide
        mov     [wide_x], ecx
.wide:
        push    rcx
        mov     rdi, rbx
        mov     esi, edx
        xor     edx, edx
        call    tn_check
        pop     rcx
        lea     rdi, [c_row]
        mov     esi, r12d
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], rbx
        test    dword [rbx+TN.turned], TURN_ROWS
        jz      .done
        or      dword [rbx+TN.turned], TURN_ROWS * TURN_DONE
        push    rax
        lea     rdi, [c_turn_back]
        mov     esi, r12d
        mov     ecx, [rbx+TN.ne0]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     rcx, [rbx+TN.turn]
        mov     [rax+OP.p], rcx
        pop     rax
.done:
        mov     rdi, rbx
        mov     esi, r12d
        call    e_lora_words
        RESTORE rbx, r12
        ret
