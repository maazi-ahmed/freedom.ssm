; ======================================================================
; recur.asm - layers that remember a state of fixed size instead of every
;             token: short convolutions and the gated delta net
;
; A state only goes forward.  To continue a conversation from an earlier
; place, copies of all states are kept ("snapshots") for the places where a
; batch of tokens began; the nearest one before is taken.
; ======================================================================

SNAPS_MAX       equ 8
SNAP_BYTES      equ 384 << 20           ; no more memory than this for them (but at least one)

section .mbss
        alignb  8
state_base      resq 1                  ; the states of all layers, side by side
state_total     resq 1                  ; bytes
snap_base       resq 1
snap_count      resd 1                  ; how many there is room for
snap_next       resd 1                  ; the one that is written next
snap_pos        resd SNAPS_MAX          ; tokens before it, 0 = empty
snap_due        resd 1

rc_conv         resd 1                  ; tokens that a convolution sees
rc_inner        resd 1                  ; floats inside a recurrent layer
rc_state        resd 1                  ; size of a state, or of a head
rc_rank         resd 1                  ; heads of values, or floats of the time step
rc_group        resd 1                  ; heads of keys, or groups
rc_every        resd 1                  ; every n-th layer looks at all tokens
rc_delta_eps    resd 1                  ; for the length of its queries and keys, 0 = as for all norms
rc_delta_act    resd 1                  ; what the gates of a delta net go through
        alignb  8
rc_recur_kv     resq 1                  ; or the model file says it for every layer
conv_taps       resd 1                  ; for the next convolution: where every token has weights of its own for each
conv_heads      resd 1                  ;   head, or 0, and the heads
conv_ahead      resd 1                  ; so many of the tokens that a convolution sees follow its own

section CODE

; ---- states ---------------------------------------------------------------

state_save:                             ; before every batch: a snapshot when many tokens follow, or did
        cmp     qword [state_total], 0
        je      .ret
        cmp     dword [n_past], 0
        jne     .goes_on
        xor     ecx, ecx                ; nothing at all: the devices have to know
        call    state_move
.goes_on:
        xor     eax, eax
        cmp     dword [d_n], 1
        seta    al
        mov     ecx, [snap_due]
        mov     [snap_due], eax
        or      eax, ecx
        jz      .ret
        mov     eax, [n_past]
        test    eax, eax
        jz      .ret
        lea     rdx, [snap_pos]
        xor     ecx, ecx
.known:
        cmp     [rdx+rcx*4], eax
        je      .ret
        inc     ecx
        cmp     ecx, [snap_count]
        jb      .known
        push    rax
        push    rdx
        mov     ecx, 1
        call    state_move
        pop     rdx
        pop     rax
        mov     ecx, [snap_next]
        mov     [rdx+rcx*4], eax
        mov     rdi, [state_total]
        imul    rdi, rcx
        add     rdi, [snap_base]
        inc     ecx
        cmp     ecx, [snap_count]
        jb      .next_set
        xor     ecx, ecx
.next_set:
        mov     [snap_next], ecx
        mov     rsi, [state_base]
        mov     rcx, [state_total]
        shr     rcx, 3
        rep     movsq
.ret:
        ret

state_clear:                            ; no tokens at all
        lea     rdi, [snap_pos]
        mov     ecx, SNAPS_MAX
        xor     eax, eax
        rep     stosd
        mov     [snap_next], eax
        mov     [snap_due], eax
        mov     rdi, [state_base]
        mov     rcx, [state_total]
        shr     rcx, 3
        rep     stosq
        ret

state_rewind:                           ; eax = position -> eax = the nearest one before it that can be taken up
        cmp     qword [state_total], 0
        je      .ret
        lea     rdx, [snap_pos]
        xor     ecx, ecx
        xor     r8d, r8d                ; the best position,
        xor     r9d, r9d                ;   and its number
.look:
        mov     r10d, [rdx+rcx*4]
        cmp     r10d, eax
        jbe     .before
        mov     dword [rdx+rcx*4], 0    ; it belongs to a text that is gone
        jmp     .next
.before:
        cmp     r10d, r8d
        jbe     .next
        mov     r8d, r10d
        mov     r9d, ecx
.next:
        inc     ecx
        cmp     ecx, [snap_count]
        jb      .look
        mov     eax, r8d
        test    eax, eax
        jz      .ret                    ; from the beginning
        mov     rsi, [state_total]
        imul    rsi, r9
        add     rsi, [snap_base]
        mov     rdi, [state_base]
        mov     rcx, [state_total]
        shr     rcx, 3
        rep     movsq
        push    rax
        push    rax
        xor     ecx, ecx
        call    state_move
        pop     rax
        pop     rax
.ret:
        ret

; ---- operations --------------------------------------------------------------

; a = every float of b with the same float of m-1 tokens before, each times its weight.
; n = floats, m = tokens, step = how far they are apart, p = weights: m rows of n;
; q = the layer, j = where in its state the last (m-1)*step rows of b are kept.
; i = more weights, or 0: every column of i has m of them for each of g heads of f floats, the newest first
b_conv:
        SAVE    r12, r13, r14
        mov     [run_from], r15
        lea     rdi, [job_conv]
        mov     esi, [d_cols]
        call    pool_run
        mov     r12d, [r15+OP.m]
        dec     r12d
        imul    r12d, [r15+OP.step]     ; rows of the state
        xor     r13d, r13d
.row:
        mov     ebx, [d_cols]
        sub     ebx, r12d
        add     ebx, r13d
        call    conv_row
        mov     rsi, rax
        mov     ebx, r13d
        sub     ebx, r12d
        call    conv_row
        mov     rdi, rax
        mov     ecx, [r15+OP.n]
        rep     movsd
        inc     r13d
        cmp     r13d, r12d
        jb      .row
        RESTORE r12, r13, r14
        ret

conv_row:                               ; ebx = column (negative: in the state) -> rax = the row of b
        test    ebx, ebx
        js      .state
        AT      rax, from
        ret
.state:
        mov     eax, [r15+OP.m]
        dec     eax
        imul    eax, [r15+OP.step]
        add     eax, ebx
        mov     ecx, [r15+OP.n]
        add     ecx, 15
        and     ecx, -16
        shl     ecx, 2
        imul    rax, rcx
        mov     rcx, [r15+OP.q]
        add     rax, [rcx+LY.state]
        mov     ecx, [r15+OP.j]
        add     rax, rcx
        ret

job_conv:                               ; one chunk per column
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
.next:
        CHUNK   ebx, .done
        AT      r12, to
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        add     ecx, 15
        and     ecx, -16
        xor     eax, eax
        rep     stosd
        mov     r13, [r15+OP.p]
        mov     eax, [r15+OP.m]
        dec     eax
        imul    eax, [r15+OP.step]
        mov     r14d, ebx
        sub     r14d, eax
        add     r14d, [conv_ahead]
.token:
        cmp     r14d, [d_cols]
        jge     .tapped                 ; behind the end of the text there is nothing
        push    rbx
        mov     ebx, r14d
        call    conv_row
        pop     rbx
        mov     rbp, rax
        mov     rsi, rax
        mov     rdi, r12
        mov     rdx, r13
        mov     ecx, [r15+OP.n]
        call    [k_madd3]
        cmp     dword [r15+OP.i], 0
        jne     .taps
.tapped:
        mov     eax, [r15+OP.n]
        add     eax, 15
        and     eax, -16
        lea     r13, [r13+rax*4]
        add     r14d, [r15+OP.step]
        mov     eax, ebx
        add     eax, [conv_ahead]
        cmp     r14d, eax
        jle     .token
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.taps:                                  ; rbp = the row of the token r14d
        SAVE    r12, r13
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     r13, rax
        mov     eax, ebx
        sub     eax, r14d
        lea     r13, [r13+rax*4]
        push    qword [r15+OP.g]        ; (its lower half counts)
.head:
        movss   xmm0, [r13]
        mov     rdi, r12
        mov     rsi, rbp
        mov     ecx, [r15+OP.f]
        call    [k_axpy]
        mov     eax, [r15+OP.f]
        lea     r12, [r12+rax*4]
        lea     rbp, [rbp+rax*4]
        mov     eax, [r15+OP.m]
        lea     r13, [r13+rax*4]
        dec     dword [rsp]
        jnz     .head
        pop     rax
        RESTORE r12, r13
        jmp     .tapped

; The gated delta net.  Every head has a matrix S; for each token  S = S * decay,
; S += beta (v - S k) k',  and the result is S q.
; b = queries, keys (step heads of each), values (m heads), n = size of a head;
; i = decay: a float per head, g = 1: a head of floats;  j = beta, a float per head;
; p = the layer, f = where in its state the matrices are; q = 1: neighbours use the same key
b_delta:
        mov     [run_from], r15
        lea     rdi, [job_delta]
        mov     esi, [r15+OP.m]
        jmp     pool_run

struc D                                 ; working variables of job_delta
  .decay        resq 1
  .k            resq 1
  .q            resq 1
  .v            resq 1
  .out          resq 1
  .beta         resd 1
  .khead        resd 1
endstruc

job_delta:                              ; one chunk per head of values
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, D_size
        mov     r15, [run_from]
        mov     r14d, edi
        imul    r14, [scr_bytes]
        add     r14, [scr_base]
.next:
        CHUNK   ebp, .done
        mov     r13d, [r15+OP.n]
        mov     eax, ebp
        xor     edx, edx
        cmp     qword [r15+OP.q], 0
        jne     .neighbours
        div     dword [r15+OP.step]
        mov     eax, edx
        jmp     .khead_set
.neighbours:
        mul     dword [r15+OP.step]
        div     dword [r15+OP.m]
.khead_set:
        mov     [rsp+D.khead], eax
        xor     ebx, ebx                ; token
.token:
        AT      rcx, from
        mov     eax, [rsp+D.khead]
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+D.q], rcx
        mov     edx, [r15+OP.step]
        imul    edx, r13d               ; floats of all queries
        lea     r8, [rcx+rdx*4]
        mov     [rsp+D.k], r8
        AT      rcx, from
        lea     rcx, [rcx+rdx*8]
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+D.v], rcx
        AT      rcx, to
        mov     eax, ebp
        imul    eax, r13d
        lea     rcx, [rcx+rax*4]
        mov     [rsp+D.out], rcx
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     eax, [rax+rbp*4]
        mov     [rsp+D.beta], eax
        mov     eax, [r15+OP.i]
        call    ref_at
        cmp     dword [r15+OP.g], 0
        je      .one_decay
        mov     ecx, ebp
        imul    ecx, r13d
        lea     rax, [rax+rcx*4]
        mov     [rsp+D.decay], rax
        jmp     .decay_set
.one_decay:
        mov     eax, [rax+rbp*4]
        mov     rdi, r14
        mov     [rsp+D.decay], rdi
        mov     ecx, r13d
        rep     stosd
.decay_set:
        mov     r12d, ebp               ; the matrix of this head
        imul    r12d, r13d
        imul    r12, r13
        shl     r12, 2
        mov     rax, [r15+OP.p]
        add     r12, [rax+LY.state]
        mov     eax, [r15+OP.f]
        add     r12, rax
        push    rbx
        xor     ebx, ebx
.row:
        mov     rdi, r12
        mov     rsi, [rsp+8+D.k]
        mov     rdx, [rsp+8+D.q]
        mov     r8, [rsp+8+D.decay]
        mov     rax, [rsp+8+D.v]
        movss   xmm1, [rax+rbx*4]
        movss   xmm2, [rsp+8+D.beta]
        mov     ecx, r13d
        call    [k_delta]
        mov     rax, [rsp+8+D.out]
        movss   [rax+rbx*4], xmm0
        lea     r12, [r12+r13*4]
        inc     ebx
        cmp     ebx, r13d
        jb      .row
        pop     rbx
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        jmp     .next
.done:
        add     rsp, D_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- settings -------------------------------------------------------------------

recur_settings:
        KEY_INT ".ssm.conv_kernel",         rc_conv, 4
        KEY_INT ".ssm.inner_size",          rc_inner, 0
        KEY_INT ".ssm.state_size",          rc_state, 0
        KEY_INT ".ssm.time_step_rank",      rc_rank, 0
        KEY_INT ".ssm.group_count",         rc_group, 1
        KEY_INT ".full_attention_interval", rc_every, 4
        KEY_ENTRY ".attention.recurrent_layers", rc_recur_kv
        ret

layer_recurrent:                        ; r14d = number of the layer -> eax = 0 if it has attention
        mov     rdi, [rc_recur_kv]
        test    rdi, rdi
        jz      .interval
        mov     esi, r14d
        xor     edx, edx
        jmp     hp_layer
.interval:
        mov     ecx, [rc_every]
        mov     eax, 1
        test    ecx, ecx
        jz      .ret
        lea     eax, [r14+1]
        xor     edx, edx
        div     ecx
        mov     eax, edx
.ret:
        ret

state_bytes_of:                         ; ecx = rows, eax = floats -> rax = bytes
        add     eax, 15
        and     eax, -16
        shl     rax, 2
        imul    rax, rcx
        ret

not_supported:
        DIE     "the sizes of the recurrent layers of this model are not supported"

; ---- short convolutions (LFM2) ------------------------------------------------------

su_lfm3:                                ; the layers with a window rotate with other angles
        mov     dword [rc_swa_plain], 1
        jmp     su_lfm2.convolution
su_lfm2:
        SWA_DEFAULT 0, 0                ; if there is a window, then for every layer
        mov     qword [hp_swa_kv], 0
        lea     rax, [model_slots]
        cmp     qword [rax+G_OUT_NORM+SL.w], 0
        jne     .convolution
        mov     rcx, [rax+G_EMBD_NORM+SL.w]     ; the name that the files really have
        mov     [rax+G_OUT_NORM+SL.w], rcx
        mov     qword [rax+G_EMBD_NORM+SL.w], 0
.convolution:
        call    recur_settings
        KEY_INT ".shortconv.l_cache", rc_conv
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      not_supported
        test    dword [hp_embd], 15
        jnz     not_supported
        SETFN   rc_shape, .shape
        SETFN   rc_attn, attn_conv
        ret
.shape:                                 ; layers without heads for keys have a convolution
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        test    eax, eax
        jnz     shape_std
        mov     dword [r15+LY.heads], 1
        mov     ecx, [rc_conv]
        dec     ecx
        mov     eax, [hp_embd]
        call    state_bytes_of
        mov     [r15+LY.state_bytes], rax
        ret

conv_weights:                           ; rdi = TN of esi weights for each of edx channels -> rax = rows of channels
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     r14d, esi
        mov     r12d, edx
        mov     rcx, [rbx+TN.ne1]
        cmp     rcx, 1                  ; {m, 1, n} is written too
        jne     .channels
        mov     rcx, [rbx+TN.ne2]
.channels:
        cmp     rcx, r12
        jne     tn_check.size
        call    vec_data                ; checks m
        mov     rbp, rax
        lea     r13d, [r12+15]
        and     r13d, -16
        mov     edi, r13d
        imul    rdi, r14
        shl     rdi, 2
        call    mem_alloc
        xor     edx, edx                ; channel
.channel:
        xor     ecx, ecx                ; token
        lea     rdi, [rax+rdx*4]
.weight:
        mov     esi, [rbp]
        mov     [rdi], esi
        add     rbp, 4
        lea     rdi, [rdi+r13*4]
        inc     ecx
        cmp     ecx, r14d
        jb      .weight
        inc     edx
        cmp     edx, r12d
        jb      .channel
        RESTORE rbx, rbp, r12, r13, r14
        ret

; esi = result, edx = input, ecx = floats, r8d = where in the state, rdi = slot with the weights
e_conv:
        mov     r9d, [rc_conv]
        mov     r10d, 1
e_conv_far:                             ; r9d = tokens, r10d = how far they are apart
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     r12d, esi
        mov     r13d, edx
        mov     r14d, ecx
        mov     ebp, r9d
        push    r10
        push    r8
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jnz     .there
        mov     rdi, rbx
        jmp     slot_missing
.there:
        mov     esi, ebp
        mov     edx, r14d
        call    conv_weights
        push    rax
        lea     rdi, [b_conv]
        call    wait_op
        pop     rcx
        mov     [rax+OP.p], rcx
        pop     rcx
        mov     [rax+OP.j], ecx
        pop     rcx
        mov     [rax+OP.step], ecx
        mov     [rax+OP.to], r12d
        mov     [rax+OP.from], r13d
        mov     [rax+OP.n], r14d
        mov     [rax+OP.m], ebp
        mov     [rax+OP.q], r15
        xor     ecx, ecx
        xchg    ecx, [conv_taps]
        mov     [rax+OP.i], ecx
        jecxz   .no_taps
        mov     r8, rax
        mov     ecx, [conv_heads]
        mov     [r8+OP.g], ecx
        mov     eax, r14d
        xor     edx, edx
        div     ecx
        mov     [r8+OP.f], eax
.no_taps:
        mov     esi, r12d
        mov     ecx, r14d
        call    buf_use
        mov     esi, r13d
        mov     ecx, r14d
        call    buf_use
        mov     rdx, [rbx+SL.b]
        test    rdx, rdx
        jz      .no_bias
        lea     rdi, [c_addp]
        mov     esi, r12d
        mov     ecx, r14d
        call    e_vector
.no_bias:
        call    plan_keeps
        RESTORE rbx, rbp, r12, r13, r14
        ret

e_copy:                                 ; esi = a, edx = b, ecx = n:  a = b
        lea     rdi, [c_copy]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

e_mul:                                  ; esi = a, edx = b, ecx = n:  a *= b
        lea     rdi, [c_mul]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

attn_conv:                              ; esi = input, edx = result: the part of a layer that looks back
        cmp     qword [r15+LY.state_bytes], 0
        je      attn_std
        SAVE    rbx, r12
        mov     r12d, edx
        mov     ebx, [hp_embd]
        mov     edx, ebx
        call    g_begin
        lea     edx, [rbx*3]
        GSLOT   S_CONV_IN, REF(B_W, 0), edx
        call    g_run
        mov     esi, REF(B_W, 0)        ; three parts: b, c and x
        lea     edx, [rbx*2+REF(B_W, 0)]
        mov     ecx, ebx
        call    e_mul
        xor     eax, eax
        cmp     dword [rc_both], BOTH_NONE
        je      .ahead
        mov     eax, [rc_conv]          ; the token stands in the middle of what it sees
        shr     eax, 1
.ahead:
        mov     [conv_ahead], eax
        lea     rdi, [r15+S_CONV]
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, ebx
        xor     r8d, r8d
        call    e_conv
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_W)
        call    layer_crop
        mov     esi, REF(B_A, 0)
        lea     edx, [rbx+REF(B_W, 0)]
        mov     ecx, ebx
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_CONV_OUT, r12d, ebx
        call    g_run
        RESTORE rbx, r12
        ret

; ---- the gated delta net (Qwen 3.5, Qwen3-Next) ----------------------------------------

su_clover:                              ; the same with a number of its own
        SETF    rc_delta_eps, f_1e_6
su_qwen35:
        or      dword [rc_flags], F_QGATE
        mov     dword [rc_delta_act], ACT_SILU
        call    recur_settings
        SETFN   rc_shape, .shape
        SETFN   rc_attn, attn_delta
        mov     eax, [rc_state]
        dec     eax
        cmp     eax, 1023
        ja      not_supported
        inc     eax
        test    eax, 15
        jnz     not_supported
        mov     ecx, [rc_rank]
        dec     ecx
        cmp     ecx, 255
        ja      not_supported
        inc     ecx
        imul    eax, ecx
        cmp     eax, [rc_inner]
        jne     not_supported
        mov     eax, ecx
        mov     ecx, [rc_group]
        test    ecx, ecx
        jz      not_supported
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
        mov     eax, [rc_conv]
        sub     eax, 2
        cmp     eax, 62
        ja      not_supported
        ret
.shape:
        call    layer_recurrent
        test    eax, eax
        jz      shape_std
        mov     dword [r15+LY.heads], 1
        call    delta_floats
        mov     ecx, [rc_conv]
        dec     ecx
        call    state_bytes_of
        mov     ecx, [rc_state]
        imul    ecx, [rc_inner]
        lea     rax, [rax+rcx*4]
        mov     [r15+LY.state_bytes], rax
        ret

delta_floats:                           ; -> eax = floats of queries, keys and values
        mov     eax, [rc_state]
        imul    eax, [rc_group]
        add     eax, eax
        add     eax, [rc_inner]
        ret

attn_delta:                             ; esi = input, edx = result
        cmp     dword [r15+LY.caches], 0
        jne     attn_std
        SAVE    rbx, rbp, r12, r13
        mov     [at_out], edx
        mov     ebx, [rc_state]         ; size of a head
        mov     ebp, [rc_rank]          ; heads of values
        call    delta_floats
        mov     r13d, eax
        mov     edx, [hp_embd]
        call    g_begin
        HAS     S_SSM_IN, .apart
        lea     edx, [r13]
        add     edx, [rc_inner]
        GSLOT   S_SSM_IN, REF(B_W, 0), edx
        jmp     .steps
.apart:
        HAS     S_QKV_GATE, .two_matrices
        lea     edx, [r13]
        add     edx, [rc_inner]
        GSLOT   S_QKV_GATE, REF(B_C, 0), edx
        jmp     .steps
.two_matrices:
        GSLOT   S_QKV, REF(B_C, 0), r13d
        GSLOT   S_ATTN_GATE, REF(B_E, 0), [rc_inner]
.steps:
        HAS     S_SSM_BA, .two
        lea     edx, [rbp*2]
        GSLOT   S_SSM_BA, REF(B_R, 0), edx
        jmp     .multiply
.two:
        HAS     S_SSM_BETAS, .alpha
        lea     edx, [rbp*2]
        GSLOT   S_SSM_BETAS, REF(B_R, 2048), edx
        jmp     .multiply
.alpha:
        GSLOT   S_SSM_ALPHA, REF(B_R, 1024), ebp
        GSLOT   S_SSM_BETA, REF(B_R, 2048), ebp
.multiply:
        call    g_run
        HAS     S_QKV_GATE, .no_gate_rows       ; the gates come after everything else,
        mov     esi, REF(B_E, 0)
        lea     edx, [r13+REF(B_C, 0)]
        mov     ecx, [rc_inner]
        call    e_copy
.no_gate_rows:
        HAS     S_SSM_BETAS, .no_alpha_rows     ;   the alphas after all betas
        mov     esi, REF(B_R, 1024)
        lea     edx, [rbp+REF(B_R, 2048)]
        mov     ecx, ebp
        call    e_copy
.no_alpha_rows:
        cmp     qword [r15+S_SSM_BA+SL.w], 0
        je      .steps_apart
        ; every head of keys has its betas, then its alphas
        mov     eax, ebp
        xor     edx, edx
        div     dword [rc_group]
        mov     r12d, eax
        lea     rdi, [c_heads]
        mov     esi, REF(B_R, 2048)
        mov     edx, REF(B_R, 0)
        mov     ecx, r12d
        mov     r8d, [rc_group]
        mov     r9d, r12d
        call    col_op
        lea     ecx, [r12*2]
        mov     [rax+OP.i], ecx
        lea     rdi, [c_heads]
        mov     esi, REF(B_R, 1024)
        lea     edx, [r12+REF(B_R, 0)]
        mov     ecx, r12d
        mov     r8d, [rc_group]
        mov     r9d, r12d
        call    col_op
        lea     ecx, [r12*2]
        mov     [rax+OP.i], ecx
.steps_apart:
        cmp     qword [r15+S_SSM_IN+SL.w], 0
        je      .vectors_apart
        ; and its query, its key, its values and their gates
        mov     eax, [rc_inner]
        xor     edx, edx
        div     dword [rc_group]
        mov     r12d, eax
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, ebx
        call    .part
        mov     esi, ebx
        imul    esi, [rc_group]
        add     esi, REF(B_C, 0)
        lea     edx, [rbx+REF(B_W, 0)]
        mov     ecx, ebx
        call    .part
        mov     esi, ebx
        imul    esi, [rc_group]
        lea     esi, [rsi*2+REF(B_C, 0)]
        lea     edx, [rbx*2+REF(B_W, 0)]
        mov     ecx, r12d
        call    .part
        mov     esi, REF(B_E, 0)
        lea     edx, [rbx*2+REF(B_W, 0)]
        add     edx, r12d
        mov     ecx, r12d
        call    .part
.vectors_apart:
        ; how much of the state stays: e^(softplus(alpha + bias) * a)
        mov     rdx, [r15+S_SSM_DT+SL.b]
        lea     rdi, [r15+S_SSM_DT]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_addp]
        mov     esi, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_vector
        mov     edi, ACT_SOFTPLUS
        mov     esi, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_act
        mov     rdx, [r15+S_SSM_A+SL.w]
        lea     rdi, [r15+S_SSM_A]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_mulp]
        mov     esi, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_vector
        mov     edi, ACT_EXP
        mov     esi, REF(B_R, 1024)
        mov     ecx, ebp
        call    e_act
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_R, 2048)
        mov     ecx, ebp
        call    e_act
        lea     rdi, [r15+S_SSM_CONV]
        mov     esi, REF(B_Q, 0)
        mov     edx, REF(B_C, 0)
        mov     ecx, r13d
        mov     r8d, [rc_state]         ; after the matrices
        imul    r8d, [rc_inner]
        shl     r8d, 2
        call    e_conv
        mov     edi, ACT_SILU
        mov     esi, REF(B_Q, 0)
        mov     ecx, r13d
        call    e_act
        ; queries and keys get the length 1, and queries are divided by the root of their size
        xor     edi, edi
        mov     esi, REF(B_Q, 0)
        mov     edx, esi
        mov     ecx, ebx
        mov     r8d, [rc_group]
        add     r8d, r8d
        mov     r9d, ebx
        call    e_norm
        cvtsi2ss xmm1, ebx
        movss   xmm0, [rax+OP.f]
        cmp     dword [rc_delta_eps], 0
        je      .usual_eps
        movss   xmm0, [rc_delta_eps]
.usual_eps:
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        mov     r12d, ebx
        imul    r12d, [rc_group]
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     esi, REF(B_Q, 0)
        mov     ecx, r12d
        call    e_scale
        cvtsi2ss xmm1, ebx
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        lea     esi, [r12+REF(B_Q, 0)]
        mov     ecx, r12d
        call    e_scale
        lea     rdi, [b_delta]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     dword [rax+OP.i], REF(B_R, 1024)
        mov     dword [rax+OP.j], REF(B_R, 2048)
        mov     [rax+OP.n], ebx
        mov     [rax+OP.m], ebp
        mov     ecx, [rc_group]
        mov     [rax+OP.step], ecx
        mov     [rax+OP.p], r15
        cmp     qword [r15+S_SSM_BA+SL.w], 0
        setne   [rax+OP.q]              ; Qwen3-Next
        mov     esi, REF(B_A, 0)
        mov     ecx, [rc_inner]
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_E) | (1 << B_P)
        call    layer_crop
        lea     rdi, [r15+S_SSM_NORM]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, ebx
        mov     r8d, ebp
        mov     r9d, ebx
        call    e_norm
        mov     edi, [rc_delta_act]
        mov     esi, REF(B_E, 0)
        mov     ecx, [rc_inner]
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, [rc_inner]
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, [rc_inner]
        call    g_begin
        GSLOT   S_SSM_OUT, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret
.part:                                  ; ecx floats of every group at edx, packed at esi
        lea     rdi, [c_heads]
        mov     r8d, [rc_group]
        mov     r9d, ecx
        call    col_op
        lea     ecx, [rbx+r12]
        add     ecx, ecx
        mov     [rax+OP.i], ecx
        ret
