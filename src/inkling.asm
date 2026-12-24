; ======================================================================
; inkling.asm - Inkling 2: every part of a layer chooses what it reads from
;               the states that the text had at several depths, and some of
;               the layers run more than once
;
; The layers form blocks.  The state that comes into the first layer of a
; block joins a list, and that layer begins a new one with its result
; alone.  What a part reads is a mixture of the states of the list and of
; the present one: each counts as much as it fits a query that was learned.
;
; Keys, values and the results of both parts go through short convolutions.
; Positions rotate nothing; for every distance there is a row of numbers,
; and each query says what they are worth to it.  A position that holds
; nothing takes part in the choice too, with a score made from the input.
;
; In a model with a loop the layers of the core run several times, always
; from the same input.  From the second time on each part also gets a
; message, a mixture of what the time before has left.  Such layers are
; there as often as they run, with the same tensors and caches of their own.
; ======================================================================

INK_LISTS       equ 68000               ; entries of all lists together

section .mbss
        alignb  8
ink_lists       resd INK_LISTS          ; places in B_P: the list, and a new one for every pass
ink_in          resd 3                  ; what queries, keys and values are made from
ink_list        resd 1                  ; the present list: its first entry,
ink_blocks      resd 1                  ;   and how many it has
ink_free        resd 1                  ; the next free place in B_P; the first one is for the present state
ink_size        resd 1                  ; layers of a block
ink_from        resd 1                  ; the core: its first layer,
ink_to          resd 1                  ;   the one behind it,
ink_passes      resd 1                  ;   and how often it runs
ink_input       resd 1                  ; what every pass begins with: the state,
ink_before      resd 1                  ;   and the blocks
ink_bank        resd 1                  ; what the pass before has left: its blocks,
ink_bank_n      resd 1                  ;   how many,
ink_bank_out    resd 1                  ;   and its result
ink_extent      resd 1                  ; distances that count in layers without a window
ink_rel         resd 1                  ; numbers in a row of the table
ink_far_at      resd 1                  ; where the numbers of the queries for them are
ink_qk_clip     resd 1                  ; queries and keys are not longer than this,
ink_rel_clip    resd 1                  ;   and those numbers
ink_tau_len     resd 1                  ; from this position on both grow with its logarithm
ink_tau         resd 1

section .text

; ---- operations on a column ---------------------------------------------------------

; m mixtures of the state b and of i others, whose places are listed at p.  For each one
; softmax(f * state . query) says how much of a state is in it; the queries are at q
c_mix:
        AT      r12, to
        mov     r13, [r15+OP.q]
        mov     ecx, [r15+OP.m]
.query:
        push    rcx
        xor     ebp, ebp
.score:
        call    .state
        mov     rdi, rax
        mov     rsi, r13
        mov     edx, 1
        lea     rcx, [r14+rbp*4]
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        movss   xmm0, [r14+rbp*4]
        mulss   xmm0, [r15+OP.f]
        movss   [r14+rbp*4], xmm0
        inc     ebp
        cmp     ebp, [r15+OP.i]
        jbe     .score
        mov     rdi, r14
        mov     esi, ebp
        call    [k_softmax]
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.sum:
        call    .state
        mov     rsi, rax
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r14+rbp*4]
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [r15+OP.i]
        jbe     .sum
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        pop     rcx
        dec     ecx
        jnz     .query
        ret
.state:                                 ; ebp = its number, the present one is the last -> rax = address
        mov     eax, [r15+OP.from]
        cmp     ebp, [r15+OP.i]
        jae     ref_at
        mov     rax, [r15+OP.p]
        mov     eax, [rax+rbp*4]
        jmp     ref_at

c_clip:                                 ; every head of a (times its numbers at p) is made no longer than f
        TIMES_BEGIN
        mov     rsi, [r15+OP.p]
        test    rsi, rsi
        jz      .no_scale
        mov     eax, [r15+OP.m]
        sub     eax, ebp
        imul    eax, [r15+OP.n]
        lea     rsi, [rsi+rax*4]
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_mulv]
.no_scale:
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        sqrtss  xmm1, xmm0
        movss   xmm0, [r15+OP.f]
        maxss   xmm1, xmm0
        divss   xmm0, xmm1
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_scale]
        TIMES_END

c_tau:                                  ; a *= 1 + f ln(max(1, (position + 1) / g))
        mov     eax, [d_pos]
        add     eax, [d_first]
        lea     eax, [rax+rbx+1]
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, dword [r15+OP.g]
        divsd   xmm0, xmm1
        maxsd   xmm0, [m_one]
        call    ln_d
        cvtss2sd xmm1, [r15+OP.f]
        mulsd   xmm0, xmm1
        addsd   xmm0, [m_one]
        cvtsd2ss xmm0, xmm0
        AT      rdi, to
        mov     esi, [r15+OP.n]
        jmp     [k_scale]

c_control:                              ; a = a - a * forget + message * gain;  b = gain and forget, i = message
        AT      r12, to
        AT      r13, from
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     rbp, rax
        mov     eax, [r15+OP.n]
        lea     rdi, [r13+rax*4]
        mov     rsi, r12
        mov     ecx, eax
        call    [k_mulv]
        mov     eax, [r15+OP.n]
        lea     rsi, [r13+rax*4]
        mov     rdi, r12
        mov     ecx, eax
        movss   xmm0, [f_minus_1]
        call    [k_axpy]
        mov     rdi, r12
        mov     rsi, r13
        mov     rdx, rbp
        mov     ecx, [r15+OP.n]
        jmp     [k_madd3]

; ---- settings --------------------------------------------------------------------------

su_inkling2_loop:
        KEY_INT ".loop.start", ink_from
        KEY_INT ".loop.end", ink_to
        KEY_INT ".loop.count", ink_passes
        KEY_INT ".attn_res.block_size", ink_size
        mov     r8d, [ink_from]
        mov     r9d, [ink_to]
        mov     r10d, [ink_passes]
        test    r8d, r8d
        jz      ink_odd
        cmp     r8d, r9d
        jae     ink_odd
        cmp     r9d, [hp_layers]
        ja      ink_odd
        lea     eax, [r10-1]
        cmp     eax, LAYERS_MAX
        jae     ink_odd
        mov     ecx, [ink_size]
        test    ecx, ecx
        jz      ink_odd
        mov     eax, r8d                ; it begins and ends with a block
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     ink_odd
        mov     eax, r9d
        div     ecx
        test    edx, edx
        jnz     ink_odd
        call    ink_number
        ; the layers behind the core move away, the last one first
        sub     r9d, r8d                ; layers of the core
        dec     r10d
        imul    r10d, r9d               ; and those that are added
        mov     eax, [hp_layers]
        add     eax, r10d
        cmp     eax, LAYERS_MAX
        ja      ink_odd
        mov     edx, [hp_layers]
        mov     [hp_layers], eax
.move:
        cmp     edx, [ink_to]
        jbe     .repeat
        dec     edx
        lea     eax, [rdx+r10]
        call    layer_copy
        jmp     .move
.repeat:                                ; every layer that is added is like the one a core before it
        mov     edx, [ink_from]
.layer:
        test    r10d, r10d
        jz      ink_settings
        dec     r10d
        lea     eax, [rdx+r9]
        call    layer_copy
        inc     edx
        jmp     .layer
layer_copy:                             ; the layer edx becomes the layer eax too
        lea     rdi, [layers]
        mov     rsi, rdi
        imul    rax, rax, LY_size
        add     rdi, rax
        imul    rax, rdx, LY_size
        add     rsi, rax
        mov     ecx, LY_size / 8
        rep     movsq
        ret

su_inkling2:
        mov     eax, [hp_layers]
        mov     [ink_from], eax
        mov     [ink_to], eax
        mov     dword [ink_passes], 1
        call    ink_number
ink_settings:
        KEY_INT ".attn_res.block_size",             ink_size
        KEY_INT ".shortconv.l_cache",               rc_conv
        KEY_INT ".attention.relative_length",       ink_rel
        KEY_INT ".attention.relative_extent",       ink_extent
        KEY_INT ".attention.log_scale_floor",       ink_tau_len
        KEY_FLT ".attention.log_scale_alpha",       ink_tau, f_zero
        KEY_FLT ".attention.qk_clip",               ink_qk_clip, f_zero
        KEY_FLT ".attention.relative_clip",         ink_rel_clip, f_zero
        KEY_INT ".vocab_size_unpadded",             rc_vocab
        KEY_FLT ".activation.situ_beta",            rc_situ, f_one
        KEY_FLT ".activation.situ_linear_beta",     rc_situ+4, f_zero
        KEY_FLT ".final_logit_softcapping",         rc_final_cap, f_zero
        call    situ_numbers
        mov     dword [rc_moe_norm], 2
        mov     eax, [hp_embd]
        test    eax, 15
        jnz     ink_odd
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      ink_odd
        mov     eax, [ink_rel]
        dec     eax
        cmp     eax, 4095
        ja      ink_odd
        add     eax, 16
        and     eax, -16
        mov     [rc_rel], eax
        mov     eax, [ink_extent]
        dec     eax
        cmp     eax, CTX_MAX * 16
        ja      ink_odd
        cmp     dword [ink_tau_len], 0
        jle     ink_odd
        cmp     dword [ink_size], 0
        je      ink_odd
        SETFN   rc_shape, ink_shape
        SETFN   rc_begin, ink_begin
        SETFN   rc_layer, ink_layer
        SETFN   rc_finish, ink_finish
        SETFN   rc_head, ink_head
        ret
ink_odd:
        DIE     "the sizes of the layers of this model are not supported"

ink_number:                             ; every layer knows its number in the file; keeps r8 r9 r10
        lea     rdi, [layers]
        xor     eax, eax
.next:
        mov     [rdi+LY.phys], eax
        add     rdi, LY_size
        inc     eax
        cmp     eax, [hp_layers]
        jb      .next
        ret

situ_numbers:                           ; one divided by both
        movss   xmm0, [f_one]
        divss   xmm0, [rc_situ]
        movss   [rc_situ+8], xmm0
        movss   xmm0, [f_one]
        divss   xmm0, [rc_situ+4]
        movss   [rc_situ+12], xmm0
        ret

; ---- what a layer is ---------------------------------------------------------------------

ink_shape:
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebx, r14d
        mov     r14d, [r15+LY.phys]
        call    shape_std
        cmp     dword [r15+LY.caches], 0
        je      ink_odd
        mov     eax, [r15+LY.hk]
        or      eax, [r15+LY.hv]
        test    eax, 15
        jnz     ink_odd
        ; the states of four convolutions
        call    ink_kv_floats
        mov     eax, [hp_embd]
        lea     eax, [rcx+rax*2]
        mov     ecx, [rc_conv]
        dec     ecx
        call    state_bytes_of
        mov     [r15+LY.state_bytes], rax
        ; the table for distances: the farthest first, and with zeros up to a multiple of 16
        mov     r12d, [r15+LY.window]
        test    r12d, r12d
        jnz     .extent
        mov     r12d, [ink_extent]
.extent:
        mov     [r15+LY.extent], r12d
        cmp     ebx, r14d               ; a layer that runs again
        je      .own_table
        cmp     r14d, [ink_to]
        jae     .own_table
        imul    rax, r14, LY_size
        lea     rcx, [layers]
        mov     rax, [rcx+rax+LY.rel]
        mov     [r15+LY.rel], rax
        jmp     .done
.own_table:
        lea     rdi, [r15+S_REL_BIAS]
        mov     rbx, [rdi+SL.w]
        test    rbx, rbx
        jz      slot_missing
        mov     rdi, rbx
        mov     esi, [ink_rel]
        mov     edx, r12d
        call    tn_check
        mov     rdi, rbx
        mov     esi, [ink_rel]
        call    vec_data
        mov     r13, rax
        mov     ebp, [rc_rel]
        shl     ebp, 2                  ; bytes of a row
        mov     edi, r12d
        imul    rdi, rbp
        call    mem_alloc
        mov     [r15+LY.rel], rax
        mov     rsi, r13
.row:
        dec     r12d
        js      .done
        mov     edi, r12d
        imul    rdi, rbp
        add     rdi, [r15+LY.rel]
        mov     ecx, [ink_rel]
        rep     movsd
        jmp     .row
.done:
        RESTORE rbx, rbp, r12, r13, r14
        ret

ink_kv_floats:                          ; -> ecx = floats of the keys and values of a token, eax = of the keys
        mov     eax, [r15+LY.hk]
        imul    eax, [r15+LY.kv_heads]
        mov     ecx, [r15+LY.hv]
        imul    ecx, [r15+LY.kv_heads]
        add     ecx, eax
        ret

; ---- small steps of the plan -----------------------------------------------------------------

ink_place:                              ; -> eax = a new place in B_P for a state
        mov     eax, [ink_free]
        mov     ecx, [hp_embd]
        add     ecx, eax
        cmp     ecx, 1 << 24
        jae     ink_odd
        mov     [ink_free], ecx
        add     eax, REF(B_P, 0)
        ret

ink_rms:                                ; esi = a, edx = b: a state with the mean square 1
        xor     edi, edi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     ecx, [f_1e_6]
        mov     [rax+OP.f], ecx
        ret

ink_present:                            ; the present state goes to its place among the others
        mov     esi, REF(B_P, 0)
        mov     edx, REF(B_X, 0)
        jmp     ink_rms

; Mixtures: rdi = slot with the queries, esi = result, edx = how many, ecx = the present state,
; r8d, r9d = the list of the others: first entry, and how many
ink_mix:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     ebp, edx
        mov     r12d, r8d
        mov     r13d, r9d
        lea     rdi, [c_mix]
        mov     edx, ecx
        mov     ecx, [hp_embd]
        mov     r8d, ebp
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.i], r13d
        lea     rcx, [ink_lists]
        lea     rcx, [rcx+r12*4]
        mov     [rax+OP.p], rcx
        cvtsi2ss xmm1, dword [hp_embd]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        mov     r12, rax
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .there
        mov     rdi, rbx
        jmp     slot_missing
.there:
        mov     rbx, rdi
        mov     esi, [hp_embd]
        mov     edx, ebp
        call    tn_check
        mov     rdi, rbx
        mov     esi, [hp_embd]
        call    vec_data
        mov     r13, rax
        test    eax, 63                 ; the kernels want whole cache lines
        jz      .aligned
        mov     ecx, [hp_embd]
        imul    ecx, ebp
        lea     rdi, [rcx*4]
        push    rcx
        call    mem_alloc
        pop     rcx
        mov     rsi, r13
        mov     r13, rax
        mov     rdi, rax
        rep     movsd
.aligned:
        mov     [r12+OP.q], r13
        RESTORE rbx, rbp, r12, r13
        ret

; The blocks of the present list and the present state, mixed: rdi = slot, esi = result, edx = how many times
ink_read:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, esi
        mov     r13d, edx
        call    ink_present
        mov     rdi, rbx
        mov     esi, r12d
        mov     edx, r13d
        mov     ecx, REF(B_P, 0)
        mov     r8d, [ink_list]
        mov     r9d, [ink_blocks]
        RESTORE rbx, r12, r13
        jmp     ink_mix

; a = (b + its convolution) / sqrt(tokens + 1).  rdi = slot with the weights, esi = a, edx = b,
; ecx = floats, r8d = floats that other convolutions of this layer remember of a token, r9d = more
; weights that each token chose for every head (then another / sqrt(2 * tokens + 1)), or 0
ink_convolve:
        SAVE    rbx, rbp, r12, r13
        mov     r12d, esi
        mov     r13d, edx
        mov     ebx, ecx
        mov     ebp, [rc_conv]
        lea     eax, [rbp-1]
        shl     eax, 2
        imul    r8d, eax
        mov     [conv_taps], r9d
        test    r9d, r9d
        jz      .same_for_all
        add     ebp, ebp
        mov     eax, [r15+LY.kv_heads]
        mov     [conv_heads], eax
.same_for_all:
        call    e_conv
        mov     esi, r12d
        mov     edx, r13d
        mov     ecx, ebx
        call    e_add
        inc     ebp
        cvtsi2ss xmm1, ebp
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     esi, r12d
        mov     ecx, ebx
        RESTORE rbx, rbp, r12, r13
        jmp     e_scale

; The state esi takes in its message.  edi = 0..3: for queries, keys, values, feed forward
ink_control:
        SAVE    rbx, rbp, r12, r13
        mov     ebx, esi
        imul    eax, edi, S_LOOP_QG - S_LOOP_CTRL
        lea     eax, [rax*3]
        lea     r12, [r15+rax+S_LOOP_CTRL]
        imul    edi, [hp_embd]
        lea     r13d, [rdi+REF(B_C, 0)]
        mov     esi, REF(B_S, 0)
        mov     edx, ebx
        call    ink_rms
        mov     esi, [hp_embd]
        add     esi, REF(B_S, 0)
        mov     edx, r13d
        call    ink_rms
        mov     rax, [r12+SL.w]
        mov     rdi, r12
        test    rax, rax
        jz      slot_missing
        mov     ebp, [rax+TN.ne1]
        mov     esi, REF(B_S, 0)
        mov     edx, [hp_embd]
        add     edx, edx
        call    g_begin
        mov     rdi, r12
        mov     esi, REF(B_R, 0)
        mov     edx, ebp
        call    g_slot
        call    g_run
        mov     esi, REF(B_R, 0)
        mov     edx, ebp
        call    g_begin
        lea     rdi, [r12 + S_LOOP_QG - S_LOOP_CTRL]
        mov     esi, REF(B_G, 0)
        mov     edx, [hp_embd]
        call    g_slot
        lea     rdi, [r12 + S_LOOP_QF - S_LOOP_CTRL]
        mov     esi, [hp_embd]
        mov     edx, esi
        add     esi, REF(B_G, 0)
        call    g_slot
        call    g_run
        lea     rdi, [c_softcap]        ; tanh
        mov     esi, REF(B_G, 0)
        xor     edx, edx
        mov     ecx, [hp_embd]
        add     ecx, ecx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        lea     rdi, [c_control]
        mov     esi, ebx
        mov     edx, REF(B_G, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.i], r13d
        RESTORE rbx, rbp, r12, r13
        ret

; ---- the plan ------------------------------------------------------------------------------

ink_begin:
        mov     dword [last_keeper], -1 ; the last layer needs all tokens to its end
        xor     eax, eax
        mov     [ink_list], eax
        mov     [ink_blocks], eax
        mov     eax, [hp_embd]
        mov     [ink_free], eax
        ret

ink_finish:                             ; here only the last token matters
        SAVE    r14
        mov     r14d, [last_keeper]
        mov     edi, (1 << B_X) | (1 << B_P)
        call    layer_crop
        RESTORE r14
        ret

ink_head:
        lea     rdi, [model_slots + G_MIX]
        mov     esi, REF(B_T, 0)
        mov     edx, 1
        call    ink_read
        lea     rdi, [model_slots + G_OUT_NORM]
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

; r14d = how many layers were there before -> eax = 1 when this one gets messages.
; The first layer of a pass goes back to the state and the blocks before the core.
ink_pass:
        cmp     dword [ink_passes], 1
        jbe     .no_message
        mov     ecx, [ink_to]
        sub     ecx, [ink_from]
        mov     eax, r14d
        sub     eax, [ink_from]
        jb      .no_message
        xor     edx, edx
        div     ecx                     ; eax = pass, edx = layer in it
        cmp     eax, [ink_passes]
        jae     .no_message
        test    edx, edx
        jnz     .inside
        test    eax, eax
        jnz     .again
        mov     eax, [ink_blocks]       ; the first pass: they are kept
        mov     [ink_before], eax
        call    ink_place
        mov     [ink_input], eax
        mov     esi, eax
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_copy
.no_message:
        xor     eax, eax
        ret
.inside:
        test    eax, eax
        setnz   al
        movzx   eax, al
        ret
.again:                                 ; its blocks without the first, which is the state before the core
        mov     ecx, [ink_before]
        mov     eax, [ink_list]
        lea     eax, [rax+rcx+1]
        mov     [ink_bank], eax
        mov     eax, [ink_blocks]
        sub     eax, ecx
        dec     eax
        mov     [ink_bank_n], eax
        call    ink_place
        mov     [ink_bank_out], eax
        mov     esi, eax
        mov     edx, REF(B_X, 0)
        call    ink_rms
        mov     esi, REF(B_X, 0)
        mov     edx, [ink_input]
        mov     ecx, [hp_embd]
        call    e_copy
        lea     rdx, [ink_lists]        ; a new list that begins like the old one
        mov     eax, [ink_list]
        lea     rsi, [rdx+rax*4]
        add     eax, [ink_blocks]
        mov     [ink_list], eax
        lea     rdi, [rdx+rax*4]
        mov     ecx, [ink_before]
        mov     [ink_blocks], ecx
        add     eax, ecx
        cmp     eax, INK_LISTS
        jae     ink_odd
        rep     movsd
        mov     eax, 1
        ret

ink_layer:
        SAVE    rbx, rbp, r12, r13, r14
        call    ink_pass
        mov     ebx, eax                ; 1 = with messages
        mov     r14d, [r15+LY.phys]
        test    ebx, ebx
        jz      .no_message
        lea     rdi, [r15+S_LOOP_MIX]
        mov     esi, REF(B_C, 0)
        mov     edx, 4
        mov     ecx, [ink_bank_out]
        mov     r8d, [ink_bank]
        mov     r9d, [ink_bank_n]
        call    ink_mix
.no_message:
        call    .inputs
        call    .multiply
        call    .vectors
        call    .attend
        ; the result
        lea     rdi, [r15+S_ATTN_CONV]
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_T, 0)
        call    ink_kv_floats
        mov     r8d, ecx
        mov     ecx, [hp_embd]
        xor     r9d, r9d
        call    ink_convolve
        ; does a new block begin?
        mov     eax, r14d
        xor     edx, edx
        div     dword [ink_size]
        test    edx, edx
        jnz     .same_block
        call    ink_place
        mov     r12d, eax
        mov     esi, eax
        mov     edx, REF(B_X, 0)
        call    ink_rms
        lea     rdx, [ink_lists]
        mov     eax, [ink_list]
        add     eax, [ink_blocks]
        inc     dword [ink_blocks]
        cmp     eax, INK_LISTS - 1
        jae     ink_odd
        mov     [rdx+rax*4], r12d
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_A, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        jmp     .experts
.same_block:
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_A, 0)
        mov     ecx, [hp_embd]
        call    e_add
.experts:
        lea     rdi, [r15+S_FFN_MIX]
        mov     esi, REF(B_T, 0)
        mov     edx, 1
        call    ink_read
        test    ebx, ebx
        jz      .ffn_input
        mov     esi, REF(B_T, 0)
        mov     edi, 3
        call    ink_control
.ffn_input:
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        lea     rdi, [r15+S_ROUTER]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_T, 0)
        call    moe_std
        lea     rdi, [r15+S_FFN_CONV]
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_T, 0)
        call    ink_kv_floats
        mov     r8d, [hp_embd]
        add     r8d, ecx
        mov     ecx, [hp_embd]
        xor     r9d, r9d
        call    ink_convolve
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_A, 0)
        mov     ecx, [hp_embd]
        call    e_add
        RESTORE rbx, rbp, r12, r13, r14
        ret

; What queries, keys and values are made from: one vector in layers with a window, if there are no
; messages, else three.  They go to B_T, except in the first layer
.inputs:
        lea     rdi, [ink_in]
        mov     eax, REF(B_X, 0)
        mov     ecx, 3
        rep     stosd
        HAS     S_ATTN_MIX, .read
        mov     edx, 1
        mov     eax, [r15+LY.swa]
        xor     eax, 1
        lea     edx, [rdx+rax*2]
        lea     rdi, [r15+S_ATTN_MIX]
        mov     esi, REF(B_T, 0)
        call    ink_read
        mov     ecx, [r15+LY.swa]
        dec     ecx
        and     ecx, [hp_embd]          ; 0, or one behind the other
        mov     eax, REF(B_T, 0)
        mov     [ink_in], eax
        add     eax, ecx
        mov     [ink_in+4], eax
        add     eax, ecx
        mov     [ink_in+8], eax
.read:
        test    ebx, ebx
        jnz     .apart
        cmp     dword [r15+LY.swa], 0
        je      .norms
        NORM    S_ATTN_NORM, REF(B_T, 0), [ink_in], [hp_embd]
        lea     rdi, [ink_in]
        mov     eax, REF(B_T, 0)
        mov     ecx, 3
        rep     stosd
        ret
.apart:                                 ; the last one first: the first may be in all three places
        mov     r12d, 2
.message:
        mov     esi, r12d
        imul    esi, [hp_embd]
        add     esi, REF(B_T, 0)
        lea     rax, [ink_in]
        mov     edx, [rax+r12*4]
        mov     [rax+r12*4], esi
        cmp     edx, esi
        je      .in_place
        mov     ecx, [hp_embd]
        call    e_copy
.in_place:
        dec     r12d
        jns     .message
        xor     r12d, r12d
.controls:
        lea     rax, [ink_in]
        mov     esi, [rax+r12*4]
        mov     edi, r12d
        call    ink_control
        inc     r12d
        cmp     r12d, 3
        jb      .controls
.norms:                                 ; each has a norm of its own, but for a window it is the same
        xor     r12d, r12d
.norm:
        lea     rdi, [r15+S_ATTN_NORM]
        cmp     dword [r15+LY.swa], 0
        jne     .norm_known
        imul    eax, r12d, S_K_INP_NORM - S_Q_INP_NORM
        lea     rdi, [r15+rax+S_Q_INP_NORM]
.norm_known:
        mov     esi, r12d
        imul    esi, [hp_embd]
        add     esi, REF(B_T, 0)
        lea     rax, [ink_in]
        mov     edx, [rax+r12*4]
        mov     [rax+r12*4], esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        inc     r12d
        cmp     r12d, 3
        jb      .norm
        ret

; The matrices: queries -> B_Q; keys and values -> B_W, with weights for their convolutions -> B_R in
; layers without a window; the gate, the numbers for distances and the sinks -> B_E
.multiply:
        call    attn_sizes
        mov     eax, [r15+LY.hv]
        imul    eax, [r15+LY.heads]
        mov     [at_gate], eax
        add     eax, REF(B_E, 0)
        mov     [at_rel], eax
        mov     ecx, [r15+LY.heads]
        imul    ecx, [rc_rel]
        lea     r12d, [rax+rcx]         ; the sinks
        mov     r13d, eax
        mov     ecx, [ink_rel]
        cmp     ecx, [rc_rel]
        je      .rel_place
        mov     r13d, [at_kw]           ; with zeros between them later
        add     r13d, [at_vw]
        add     r13d, REF(B_W, 0)
.rel_place:
        mov     [ink_far_at], r13d
        mov     esi, [ink_in]
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_Q, REF(B_Q, 0), [at_qw]
        GSLOT   S_ATTN_GATE, REF(B_E, 0), [at_gate]
        mov     edx, [ink_rel]
        imul    edx, [r15+LY.heads]
        lea     rdi, [r15+S_REL]
        mov     esi, r13d
        call    g_slot
        GSLOT   S_SINK_PROJ, r12d, [r15+LY.heads]
        mov     eax, [ink_in+4]
        mov     ecx, [ink_in]
        call    .other_input
        GSLOT   S_K, REF(B_W, 0), [at_kw]
        mov     r13d, [r15+LY.kv_heads]
        imul    r13d, [rc_conv]
        cmp     dword [r15+LY.swa], 0
        jne     .no_key_taps
        GSLOT   S_K_TAPS, REF(B_R, 0), r13d
.no_key_taps:
        mov     eax, [ink_in+8]
        mov     ecx, [ink_in+4]
        call    .other_input
        mov     r12d, [at_kw]
        add     r12d, REF(B_W, 0)
        GSLOT   S_V, r12d, [at_vw]
        cmp     dword [r15+LY.swa], 0
        jne     .no_value_taps
        add     r13d, 15
        and     r13d, -16
        lea     r12d, [r13+REF(B_R, 0)]
        mov     r13d, [r15+LY.kv_heads]
        imul    r13d, [rc_conv]
        GSLOT   S_V_TAPS, r12d, r13d
.no_value_taps:
        jmp     g_run
.other_input:                           ; eax = the input that comes next, ecx = the one before
        cmp     eax, ecx
        je      .same_input
        push    rax
        call    g_run
        pop     rsi
        mov     edx, [hp_embd]
        jmp     g_begin
.same_input:
        ret

; What becomes of them before attention
.vectors:
        xor     r12d, r12d              ; the weights that tokens choose for the convolutions, or 0
        xor     r13d, r13d
        cmp     dword [r15+LY.swa], 0
        jne     .taps_known
        mov     r12d, REF(B_R, 0)
        mov     r13d, [r15+LY.kv_heads]
        imul    r13d, [rc_conv]
        add     r13d, 15
        and     r13d, -16
        add     r13d, REF(B_R, 0)
.taps_known:
        lea     rdi, [r15+S_K_CONV]
        mov     esi, [at_kp]
        mov     edx, REF(B_W, 0)
        mov     ecx, [at_kw]
        xor     r8d, r8d
        mov     r9d, r12d
        call    ink_convolve
        lea     rdi, [r15+S_V_CONV]
        mov     esi, [at_vp]
        mov     edx, [at_kw]
        mov     r8d, edx
        add     edx, REF(B_W, 0)
        mov     ecx, [at_vw]
        mov     r9d, r13d
        call    ink_convolve
        ; queries and keys that are not too long, and values with a norm
        QHEADS
        mov     edi, S_Q_CLIP
        movss   xmm0, [ink_qk_clip]
        call    .clip
        KHEADS
        xor     edi, edi
        movss   xmm0, [ink_qk_clip]
        call    .clip
        mov     esi, [at_vp]
        mov     edx, esi
        mov     ecx, [r15+LY.hv]
        mov     r8d, [r15+LY.kv_heads]
        xor     r9d, r9d
        xor     edi, edi
        call    e_norm
        ; the numbers for distances
        mov     edx, [ink_far_at]
        cmp     edx, [at_rel]
        je      .rel_there
        lea     rdi, [c_heads]
        mov     esi, [at_rel]
        mov     ecx, [ink_rel]
        mov     r8d, [r15+LY.heads]
        mov     r9d, [rc_rel]
        call    col_op
        mov     ecx, [ink_rel]
        mov     [rax+OP.i], ecx
.rel_there:
        mov     esi, [at_rel]
        mov     ecx, [ink_rel]
        mov     r8d, [r15+LY.heads]
        mov     r9d, [rc_rel]
        mov     edi, S_REL_CLIP
        movss   xmm0, [ink_rel_clip]
        call    .clip
        cmp     dword [r15+LY.swa], 0
        jne     .no_tau
        mov     esi, REF(B_Q, 0)
        mov     ecx, [at_qw]
        call    .grow
        mov     esi, [at_rel]
        mov     ecx, [r15+LY.heads]
        imul    ecx, [rc_rel]
        call    .grow
.no_tau:
        ret
.clip:                                  ; esi, ecx, r8d, r9d = the heads, edi = slot or 0, xmm0 = length
        push    rcx
        push    r8
        push    rdi
        sub     rsp, 8
        movss   [rsp], xmm0
        lea     rdi, [c_clip]
        xor     edx, edx
        call    col_op
        mov     r12, rax
        mov     eax, [rsp]
        mov     [r12+OP.f], eax
        add     rsp, 8
        pop     rdi
        pop     rdx
        pop     rsi
        test    edi, edi
        jz      .no_tau
        add     rdi, r15
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     r13, rax
        push    rsi
        call    tn_check
        pop     rsi
        mov     rdi, r13
        call    vec_data
        mov     [r12+OP.p], rax
        ret
.grow:                                  ; esi = vector, ecx = floats
        lea     rdi, [c_tau]
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [ink_tau]
        mov     [rax+OP.f], ecx
        mov     ecx, [ink_tau_len]
        mov     [rax+OP.g], ecx
        ret

.attend:
        SAVE    rbx, r12, r13
        mov     dword [at_out], REF(B_T, 0)
        call    attn_core
        jmp     attn_finish
