; ======================================================================
; gemma3n.asm - Gemma 3n: every token has four streams.  A layer works
;               with the first one; small matrices, chosen by what it
;               holds, mix all four before the layer and say how much
;               each of them learns from its result.
; ======================================================================

N3_STREAMS      equ 4
N3_SPARSE       equ 10                  ; the first layers: only the gates far above the others are open
N3_CACHES       equ 20                  ; the layers after these look into the caches of the last two

section .text

su_gemma3n:
        SWA_DEFAULT 0, 5
        KEY_FLT ".rope.freq_base_swa", rope_base_swa, f_1e4
        mov     dword [rc_swa_plain], 1
        SETF    rc_final_cap, f_30
        SETF    rc_kq, f_one
        KEY_INT ".embedding_length_per_layer_input", rc_pl, 256
        mov     eax, [rc_pl]
        or      eax, [hp_embd]
        test    eax, 15
        jnz     arch_load.bad
        cmp     dword [rc_pl], 0
        je      arch_load.bad
        mov     dword [hc_streams], N3_STREAMS
        mov     eax, [hp_layers]
        sub     eax, N3_CACHES
        jbe     .own_caches
        mov     [rc_shared], eax
.own_caches:
        SETFN   rc_shape, shape_shared
        SETFN   rc_begin, .begin
        SETFN   rc_layer, .layer
        SETFN   rc_head, .head
        SETFN   rc_gates, .gates
        ret

.begin:                                 ; three matrices make the other streams, as long as the first one
        call    layer_inputs
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_ALTUP_PROJ]
        xor     esi, esi
        mov     edx, N3_STREAMS - 1
        call    slot_part
        mov     rdi, rax
        mov     esi, [hp_embd]
        imul    edx, esi, N3_STREAMS - 1
        add     esi, REF(B_X, 0)
        call    g_slot
        call    g_run
        mov     esi, [hp_embd]
        add     esi, REF(B_X, 0)
.as_long:                               ; esi = three vectors that get the length of the first stream
        lea     rdi, [c_as_long]
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        mov     r8d, N3_STREAMS - 1
        mov     r9d, ecx
        jmp     col_op

.head:                                  ; the mean of the streams, after a matrix for each of the others
        SAVE    rbx, r12
        xor     ebx, ebx
        xor     r12d, r12d
.other:
        lea     esi, [r12+REF(B_X, 0)]
        add     esi, [hp_embd]
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_ALTUP_UN]
        mov     esi, ebx
        mov     edx, 1
        call    slot_part
        mov     rdi, rax
        lea     esi, [r12+REF(B_S, 0)]
        mov     edx, [hp_embd]
        call    g_slot
        call    g_run
        add     r12d, [hp_embd]
        inc     ebx
        cmp     ebx, N3_STREAMS - 1
        jb      .other
        mov     esi, REF(B_S, 0)
        call    .as_long
.sum:
        sub     r12d, [hp_embd]
        mov     esi, REF(B_X, 0)
        lea     edx, [r12+REF(B_S, 0)]
        mov     ecx, [hp_embd]
        call    e_add
        dec     ebx
        jnz     .sum
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [f_quarter]
        call    e_scale
        RESTORE rbx, r12
        jmp     head_std

.gates:                                 ; ecx gates
        cmp     r14d, N3_SPARSE
        jae     .ret
        lea     rdi, [c_sparse]
        mov     esi, REF(B_G, 0)
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_sparse]
        mov     [rax+OP.f], ecx
.ret:
        ret

; What the vector esi says about the streams: rdi = slot of a matrix with four numbers in each of its edx rows;
; the results go to REF(B_R, 64)
.decide:
        push    rdi
        push    rdx
        lea     rdi, [r15+S_ALTUP_RNORM]
        mov     edx, esi
        mov     esi, REF(B_A, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        movss   xmm0, [f_one]
        cvtsi2ss xmm1, dword [hp_embd]
        divss   xmm0, xmm1
        mov     esi, REF(B_A, 0)
        mov     ecx, [hp_embd]
        call    e_scale
        mov     esi, REF(B_A, 0)
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_ALTUP_ROUT, REF(B_R, 0), N3_STREAMS
        call    g_run
        lea     rdi, [c_softcap]
        mov     esi, REF(B_R, 0)
        xor     edx, edx
        mov     ecx, N3_STREAMS
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        mov     rdi, [rsp+8]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, N3_STREAMS
        mov     edx, [rsp]
        call    tn_check
        mov     esi, N3_STREAMS
        call    vec_data
        pop     r8
        mov     [rsp], rax
        lea     rdi, [c_small_mul]
        mov     esi, REF(B_R, 64)
        mov     edx, REF(B_R, 0)
        mov     ecx, N3_STREAMS
        mov     r9d, 1
        call    col_op
        pop     qword [rax+OP.p]
        ret

.layer:
        SAVE    rbx
        mov     esi, REF(B_X, 0)
        lea     rdi, [r15+S_ALTUP_PRE]
        mov     edx, N3_STREAMS * N3_STREAMS
        call    .decide
        lea     rdi, [c_streams_blend]
        mov     esi, REF(B_X, 0)
        xor     edx, edx
        mov     ecx, [hp_embd]
        mov     r8d, N3_STREAMS
        mov     r9d, ecx
        call    col_op
        mov     dword [rax+OP.i], REF(B_R, 64)
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]

        ; beside attention: two small matrices
        mov     esi, REF(B_T, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [r15+S_LAUREL_L]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     ebx, [rax+TN.ne1]
        GSLOT   S_LAUREL_L, REF(B_G, 0), ebx
        call    g_run
        mov     esi, REF(B_G, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_LAUREL_R, REF(B_C, 0), [hp_embd]
        call    g_run
        NORM    S_LAUREL_NORM, REF(B_C, 0), REF(B_C, 0), [hp_embd]
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_T, 0)
        call    .add
        mov     esi, REF(B_C, 0)
        mov     edx, REF(B_X, 0)
        call    .add
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    attn_std
        NORM    S_POST_ATTN, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_C, 0)
        call    .add
        mov     esi, REF(B_T, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [f_root_half]
        call    e_scale

        NORM    S_FFN_NORM, REF(B_S, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_S, 0)
        mov     edx, esi
        call    ffn_dense
        NORM    S_POST_FFN, REF(B_S, 0), REF(B_S, 0), [hp_embd]
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_T, 0)
        call    .add

        ; every stream += what is new in the first one, times 1 + its number
        mov     esi, REF(B_S, 0)
        lea     rdi, [r15+S_ALTUP_COR]
        mov     edx, N3_STREAMS
        call    .decide
        lea     rdi, [c_shift]
        mov     esi, REF(B_R, 64)
        xor     edx, edx
        mov     ecx, N3_STREAMS
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        mov     esi, REF(B_S, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [f_minus_1]
        call    e_addf
        lea     rdi, [c_streams_add]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        mov     r8d, N3_STREAMS
        mov     r9d, ecx
        call    col_op
        mov     dword [rax+OP.i], REF(B_R, 64)

        ; the second input is for the others
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        call    e_copy
        lea     rdi, [r15+S_ALTUP_CORS]
        mov     rdx, [rdi+SL.w]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_mulp]
        mov     esi, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_vector
        mov     esi, REF(B_T, 0)
        call    second_input
        mov     ebx, N3_STREAMS - 1
.others:
        mov     esi, ebx
        imul    esi, [hp_embd]
        add     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    .add
        dec     ebx
        jnz     .others
        RESTORE rbx
        ret
.add:
        mov     ecx, [hp_embd]
        jmp     e_add

c_as_long:                              ; each of the m vectors at a gets the length of b
        AT      r12, to
        AT      rdi, from
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        mov     ebp, [r15+OP.m]
        push    rax
        sqrtss  xmm0, xmm0
        movss   [rsp], xmm0
.vector:
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        sqrtss  xmm1, xmm0
        movss   xmm0, [rsp]
        divss   xmm0, xmm1
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_scale]
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        dec     ebp
        jnz     .vector
        pop     rax
        ret

c_streams_blend:                        ; each of the m streams at a += all of them times a row of the numbers at i
        AT      r12, to
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     r13, rax
        mov     rdi, r14
        mov     rsi, r12
        mov     ecx, [r15+OP.n]
        imul    ecx, [r15+OP.m]
        rep     movsd
        jmp     streams_mixed

c_small_mul:                            ; a = the matrix p (m rows of n floats) times b
        AT      r12, to
        AT      r13, from
        mov     rsi, [r15+OP.p]
        xor     edx, edx
.row:
        xorps   xmm0, xmm0
        xor     ecx, ecx
.next:
        movss   xmm1, [rsi+rcx*4]
        mulss   xmm1, [r13+rcx*4]
        addss   xmm0, xmm1
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .next
        lea     rsi, [rsi+rcx*4]
        movss   [r12+rdx*4], xmm0
        inc     edx
        cmp     edx, [r15+OP.m]
        jb      .row
        ret

c_sparse:                               ; a = relu(a - mean - f * deviation)
        AT      r12, to
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_total]
        cvtsi2ss xmm1, dword [r15+OP.n]
        divss   xmm0, xmm1
        call    .less
        call    c_norm.clear
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        mov     eax, [r15+OP.n]
        dec     eax
        cvtsi2ss xmm1, eax
        divss   xmm0, xmm1
        sqrtss  xmm0, xmm0
        mulss   xmm0, [r15+OP.f]
        call    .less
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        jmp     [k_relu]
.less:                                  ; a -= xmm0
        xorps   xmm1, xmm1
        subss   xmm1, xmm0
        movss   xmm0, [f_one]
        mov     rdi, r12
        mov     rsi, r12
        mov     ecx, [r15+OP.n]
        jmp     [k_shifted]

section .rdata
        align   4, db 0
f_sparse:       dd 1.6448533535003662   ; 95 of 100 numbers are below this, when they are spread normally
f_quarter:      dd 0.25
section .text
