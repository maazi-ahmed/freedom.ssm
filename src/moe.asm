; ======================================================================
; moe.asm - mixture of experts: a layer has many feed forward networks, and
;           every token goes through the few that suit it best
;
; The router gives every token a score for each expert.  All tokens that ask
; the same expert are multiplied together: they get neighbouring "slots", one
; for every token and expert it asks, in buffers of their own.
; ======================================================================

GATE_SOFTMAX    equ 1                   ; how scores become weights (numbers of the file format)
GATE_SIGMOID    equ 2
GATE_CHOSEN     equ 3                   ; softmax over the chosen ones only
GATE_SOFTPLUS   equ 4                   ; square root of softplus

MOE_FIRST       equ 1                   ; the weights scale what goes in, not what comes out

section .mbss
        alignb  8
moe_sel         resq 1                  ; the experts of every column,
moe_w           resq 1                  ;   their weights,
moe_slot        resq 1                  ;   and their slots
moe_col         resq 1                  ; of every slot: its column
moe_exp         resq 1                  ;   and its expert
moe_cnt         resq 1                  ; of every expert: how many slots,
moe_at          resq 1                  ;   and the first
buf_mk          resq 1                  ; the activations of slots in 8 bits
buf_mb          resq 1
moe_used        resd 1                  ; experts per token, the most of all layers,
moe_row         resd 1                  ;   rounded up: numbers per column in the first three
moe_experts     resd 1
moe_slots       resd 1
heads_mats      resd 1                  ; matrices of one multiplication if every head has its own

section CODE

; The scores a (n of them) become choices.  m = experts per token, p = numbers added
; for the choice only (q = 1: before the scores become weights), i = GATE_*, j = 1: the weights add up
; to 1 (2: tiny ones too), f = scale of them,
; g = groups of experts, step = how many of them stay
c_route:
        AT      r12, to
        mov     r13d, [moe_row]
        imul    r13d, ebx
        shl     r13, 2
        mov     rbp, r13
        add     r13, [moe_sel]
        add     rbp, [moe_w]
        cmp     qword [r15+OP.q], 0
        je      .weigh
        call    .decide
.weigh:
        mov     eax, [r15+OP.i]
        cmp     eax, GATE_SOFTMAX
        jne     .not_softmax
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_softmax]
        jmp     .scored
.not_softmax:
        cmp     eax, GATE_SIGMOID
        jne     .not_sigmoid
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_sigmoid]
        jmp     .scored
.not_sigmoid:
        cmp     eax, GATE_SOFTPLUS
        jne     .scored
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_softplus]
        mov     ecx, [r15+OP.n]
.root:
        sqrtss  xmm0, [r12+rcx*4-4]
        movss   [r12+rcx*4-4], xmm0
        dec     ecx
        jnz     .root
.scored:
        cmp     qword [r15+OP.q], 0
        jne     .decided
        call    .decide
.decided:
        cmp     dword [r15+OP.g], 1
        jbe     .one_group
        call    route_groups
.one_group:
        ; the best ones, one after the other
        xor     edx, edx
.choose:
        xor     eax, eax
        movss   xmm0, [r14]
        mov     ecx, 1
        cmp     ecx, [r15+OP.n]
        jae     .chosen
.look:
        ucomiss xmm0, [r14+rcx*4]
        jae     .not_better
        movss   xmm0, [r14+rcx*4]
        mov     eax, ecx
.not_better:
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .look
.chosen:
        mov     dword [r14+rax*4], 0xFF800000   ; not again
        mov     [r13+rdx*4], eax
        mov     eax, [r12+rax*4]
        mov     [rbp+rdx*4], eax
        inc     edx
        cmp     edx, [r15+OP.m]
        jb      .choose

        cmp     dword [r15+OP.i], GATE_CHOSEN
        jne     .weighted
        mov     rdi, rbp
        mov     esi, [r15+OP.m]
        call    [k_softmax]
.weighted:
        movss   xmm1, [r15+OP.f]
        cmp     dword [r15+OP.j], 0
        je      .factor
        xorps   xmm0, xmm0
        xor     ecx, ecx
.sum:
        addss   xmm0, [rbp+rcx*4]
        inc     ecx
        cmp     ecx, [r15+OP.m]
        jb      .sum
        cmp     dword [r15+OP.j], 1
        jne     .tiny
        maxss   xmm0, [f_tiny_sum]
.divide:
        divss   xmm1, xmm0
.factor:
        xor     ecx, ecx
.scale:
        movss   xmm0, [rbp+rcx*4]
        mulss   xmm0, xmm1
        movss   [rbp+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.m]
        jb      .scale
        ret
.tiny:
        addss   xmm0, [f_1e_20]
        jmp     .divide
.decide:                                ; what decides: the numbers at r12 and a bias
        mov     rsi, [r15+OP.p]
        xor     ecx, ecx
.copy:
        movss   xmm0, [r12+rcx*4]
        test    rsi, rsi
        jz      .no_bias
        addss   xmm0, [rsi+rcx*4]
.no_bias:
        movss   [r14+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .copy
        ret

; Only the experts of the best groups may be chosen.  A group is as good as its two best experts
; together.  r14 = what decides, a float per expert
route_groups:
        mov     eax, [r15+OP.n]
        lea     r9, [r14+rax*4]         ; how good the groups are
        xor     edx, edx
        div     dword [r15+OP.g]
        mov     r8d, eax                ; experts of a group
        mov     rsi, r14
        xor     r10d, r10d
.group:
        movss   xmm0, [f_minus_inf]     ; the best one
        movaps  xmm1, xmm0              ;   and the second
        xor     ecx, ecx
.expert:
        movss   xmm2, [rsi+rcx*4]
        movaps  xmm3, xmm2
        minss   xmm3, xmm0
        maxss   xmm0, xmm2
        maxss   xmm1, xmm3
        inc     ecx
        cmp     ecx, r8d
        jb      .expert
        addss   xmm0, xmm1
        movss   [r9+r10*4], xmm0
        lea     rsi, [rsi+r8*4]
        inc     r10d
        cmp     r10d, [r15+OP.g]
        jb      .group
        mov     r11d, [r15+OP.g]
        sub     r11d, [r15+OP.step]
.leave:                                 ; the worst of those that are left goes
        xor     eax, eax
        movss   xmm0, [r9]
        mov     ecx, 1
.look:
        movss   xmm1, [r9+rcx*4]
        ucomiss xmm1, xmm0
        ja      .better
        movaps  xmm0, xmm1
        mov     eax, ecx
.better:
        inc     ecx
        cmp     ecx, [r15+OP.g]
        jb      .look
        mov     dword [r9+rax*4], 0x7F800000
        imul    eax, r8d
        lea     rdi, [r14+rax*4]
        mov     ecx, r8d
        mov     eax, 0xFF800000
        rep     stosd
        dec     r11d
        jnz     .leave
        ret

section .rdata
        align   4, db 0
f_tiny_sum:     dd 6.103515625e-5
f_1e_20:        dd 1.0e-20
section CODE

; a = the weighted sum of what the chosen experts make of b.  n = floats, m = experts per
; token, p = the layer, i = activation, q = its numbers, j = kinds of weights: of the matrices that go in
; (bits 0-7) and out (bits 8-15), and MOE_FIRST in bit 16;  f = epsilon of the norm of what each expert says;
; step = floats that come out if the experts have only matrices that go in (0: they have both)
b_moe:
        SAVE    r12, r13, r14
        mov     r12, [r15+OP.p]
        mov     [run_from], r15
        ; how many tokens ask each expert
        mov     rdi, [moe_cnt]
        mov     ecx, [moe_experts]
        xor     eax, eax
        rep     stosd
        mov     r8, [moe_sel]
        mov     r9, [moe_cnt]
        xor     r10d, r10d              ; column
.count_column:
        xor     ecx, ecx
.count:
        mov     eax, [r8+rcx*4]
        inc     dword [r9+rax*4]
        inc     ecx
        cmp     ecx, [r15+OP.m]
        jb      .count
        mov     eax, [moe_row]
        lea     r8, [r8+rax*4]
        inc     r10d
        cmp     r10d, [d_cols]
        jb      .count_column
        ; the first slot of each
        mov     r10, [moe_at]
        xor     eax, eax
        xor     ecx, ecx
.first:
        mov     [r10+rcx*4], eax
        add     eax, [r9+rcx*4]
        inc     ecx
        cmp     ecx, [moe_experts]
        jb      .first
        ; the slots
        mov     rsi, [moe_sel]
        mov     rdi, [moe_slot]
        mov     r8, [moe_col]
        mov     r9, [moe_exp]
        xor     r11d, r11d
.slot_column:
        xor     ecx, ecx
.slot:
        mov     eax, [rsi+rcx*4]
        mov     edx, [r10+rax*4]
        inc     dword [r10+rax*4]
        mov     [rdi+rcx*4], edx
        mov     [r8+rdx*4], r11d
        mov     [r9+rdx*4], eax
        inc     ecx
        cmp     ecx, [r15+OP.m]
        jb      .slot
        mov     eax, [moe_row]
        lea     rsi, [rsi+rax*4]
        lea     rdi, [rdi+rax*4]
        inc     r11d
        cmp     r11d, [d_cols]
        jb      .slot_column
        mov     r9, [moe_cnt]           ; back to the first ones
        xor     ecx, ecx
.back:
        mov     eax, [r9+rcx*4]
        sub     [r10+rcx*4], eax
        inc     ecx
        cmp     ecx, [moe_experts]
        jb      .back
        mov     r14d, [d_cols]
        imul    r14d, [r15+OP.m]        ; slots
        mov     [moe_slots], r14d

        lea     rdi, [job_moe_in]
        mov     esi, r14d
        call    pool_run
        ; the matrices that go in: gate and up, or both in one
        mov     eax, REF(B_MD, 0)
        call    .begin
        mov     r13, [r12+S_GU_EXPS+SL.w]
        xor     r14d, r14d              ; first float of the result
        test    r13, r13
        jnz     .one
        mov     r13, [r12+S_GATE_EXPS+SL.w]
        test    r13, r13
        jz      .only_up
        call    .experts                ; (and then there is a matrix that goes out)
        mov     r14, [r12+S_DOWN_EXPS+SL.w]
        mov     r14d, [r14+TN.ne0]
        add     r14d, 15
        and     r14d, -16
.only_up:
        mov     r13, [r12+S_UP_EXPS+SL.w]
.one:
        call    .experts
        call    mm_run
        lea     rdi, [job_moe_act]
        mov     esi, [moe_slots]
        call    pool_run
        cmp     dword [r15+OP.step], 0
        jne     .sum
        ; and the one that goes out
        mov     eax, REF(B_MG, 0)
        call    .begin
        mov     r13, [r12+S_DOWN_EXPS+SL.w]
        xor     r14d, r14d
        lea     rax, [bufs + B_MD*BF_size]
        call    .experts_to
        call    mm_run
.sum:
        lea     rdi, [job_moe_sum]
        mov     esi, [d_cols]
        call    pool_run
        RESTORE r12, r13, r14
        ret

.begin:                                 ; eax = the buffer that has the activations as floats
        call    buf_ref
        mov     rdi, rax
        mov     esi, edx
        xor     edx, edx
        call    mm_begin
        mov     rax, [buf_mk]
        mov     [jb_xk], rax
        mov     rax, [buf_mb]
        mov     [jb_xb], rax
        ret

.experts:                               ; r13 = the matrices of all experts, r14d = first float of the results
        lea     rax, [bufs + B_MG*BF_size]
.experts_to:                            ; rax = the buffer for them
        SAVE    rbx, rbp
        mov     rbp, rax
        xor     ebx, ebx                ; expert
.expert:
        mov     r8, [moe_cnt]
        mov     ecx, [r8+rbx*4]
        test    ecx, ecx
        jz      .nobody
        mov     [jb_cols], ecx
        mov     r8, [moe_at]
        mov     ecx, [r8+rbx*4]
        mov     [jb_first], ecx
        mov     rax, [r13+TN.rowb]
        imul    rax, [r13+TN.ne1]
        imul    rax, rbx
        mov     [jb_skip], rax
        mov     edx, [rbp+BF.stride]
        mov     rsi, rdx
        imul    rsi, rcx
        add     rsi, [rbp+BF.ptr]
        lea     rsi, [rsi+r14*4]
        mov     rdi, r13
        call    mm_add
.nobody:
        inc     ebx
        cmp     ebx, [moe_experts]
        jae     .all
        mov     eax, ebx                ; fewer experts in this tensor than the most?
        cmp     rax, [r13+TN.ne2]
        jb      .expert
.all:
        RESTORE rbx, rbp
        ret

; r12 = the vector in 8 bits for the slot ebx, for the kinds of weights in r13d; ecx = floats
moe_quant:
        push    rcx
        test    r13d, 1 << CL_K
        jz      .not_k
        mov     rdi, r12
        mov     rsi, rbx
        imul    rsi, [xk_stride]
        add     rsi, [buf_mk]
        call    [k_quant_k]
.not_k:
        pop     rcx
        test    r13d, (1 << CL_B) | (1 << CL_O)
        jz      .ret
        mov     rdi, r12
        mov     rsi, rbx
        imul    rsi, [xb_stride]
        add     rsi, [buf_mb]
        mov     rdx, rsi
        add     rdx, [xb_dist]
        jmp     [k_quant_b]
.ret:
        ret

job_moe_in:                             ; one chunk per slot: the activations of its token
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
        mov     r13d, [r15+OP.j]
.next:
        CHUNK   ebx, .done
        mov     rax, [moe_col]
        mov     ebp, [rax+rbx*4]        ; column
        test    r13d, MOE_FIRST << 16
        jnz     .scaled
        test    r13d, 1 << CL_K
        jz      .not_k
        mov     rcx, [xk_stride]
        mov     rsi, rcx
        imul    rsi, rbp
        add     rsi, [buf_xk]
        mov     rdi, rcx
        imul    rdi, rbx
        add     rdi, [buf_mk]
        shr     ecx, 3
        rep     movsq
.not_k:
        test    r13d, (1 << CL_B) | (1 << CL_O)
        jz      .not_b
        mov     rcx, [xb_stride]
        mov     rsi, rcx
        imul    rsi, rbp
        add     rsi, [buf_xb]
        mov     rdi, rcx
        imul    rdi, rbx
        add     rdi, [buf_mb]
        shr     ecx, 3
        rep     movsq
.not_b:
        test    r13d, 1 << CL_F
        jz      .next
        call    .floats
        jmp     .next
.scaled:
        call    .floats
        ; its weight: the slot is one of those of the column
        mov     eax, [moe_row]
        imul    rax, rbp
        mov     rcx, [moe_slot]
        lea     rcx, [rcx+rax*4]
        mov     rdx, [moe_w]
        lea     rdx, [rdx+rax*4]
.find:
        cmp     [rcx], ebx
        je      .found
        add     rcx, 4
        add     rdx, 4
        jmp     .find
.found:
        movss   xmm0, [rdx]
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_scale]
        mov     ecx, [r15+OP.n]
        call    moe_quant
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.floats:                                ; -> r12 = the copy
        mov     eax, [r15+OP.from]
        call    buf_ref
        imul    rdx, rbp
        lea     rsi, [rax+rdx]
        mov     eax, REF(B_MD, 0)
        call    ref_at
        mov     r12, rax
        mov     rdi, rax
        mov     ecx, [r15+OP.n]
        add     ecx, 15
        and     ecx, -16
        rep     movsd
        ret

job_moe_act:                            ; one chunk per slot: act(gate) * up, in 8 bits
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
        mov     r14, [r15+OP.p]
        mov     ebp, [r15+OP.step]
        test    ebp, ebp
        jnz     .next
        mov     rax, [r14+S_DOWN_EXPS+SL.w]
        mov     ebp, [rax+TN.ne0]
.next:
        CHUNK   ebx, .done
        mov     eax, REF(B_MG, 0)
        call    ref_at
        mov     r12, rax
        lea     eax, [rbp+15]
        and     eax, -16
        lea     r13, [r12+rax*4]        ; up
        mov     rdi, r12
        lea     rsi, [r14+S_GATE_EXPS]
        mov     ecx, ebp
        call    moe_more
        mov     rdi, r12
        lea     rsi, [r14+S_GU_EXPS]
        lea     ecx, [rbp*2]
        call    moe_more
        mov     rdi, r13
        cmp     qword [r14+S_GATE_EXPS+SL.w], 0
        jne     .up
        mov     rdi, r12
.up:
        lea     rsi, [r14+S_UP_EXPS]
        mov     ecx, ebp
        call    moe_more
        mov     eax, [r15+OP.i]
        shl     eax, 4
        lea     r8, [act_kernels]
        add     r8, rax
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, ebp
        mov     rax, [r14+S_GATE_EXPS+SL.w]
        or      rax, [r14+S_GU_EXPS+SL.w]
        jz      .only
        mov     r9, [r15+OP.q]
        call    act_gated
        jmp     .quant
.only:
        call    act_plain
.quant:
        cmp     dword [r15+OP.step], 0
        jne     .next
        lea     rdi, [r12+rbp*4]        ; zeros up to a multiple of 16
        mov     ecx, ebp
        neg     ecx
        and     ecx, 15
        xor     eax, eax
        rep     stosd
        mov     rax, [r14+S_DOWN_EXPS+SL.w]
        mov     r13, [rax+TN.turn]
        test    r13, r13
        jz      .straight
        mov     rsi, r12
        call    turn_vector
.straight:
        mov     r13d, [r15+OP.j]
        shr     r13d, 8
        mov     ecx, ebp
        call    moe_quant
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; What stands beside the matrices of the experts: rdi = the result of one (slot rbx) with ecx floats,
; times its scale, plus its bias.  rsi = the matrices (SL)
moe_more:
        SAVE    r12, r13, r14
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, ecx
        mov     rax, [r13+SL.s]
        test    rax, rax
        jz      .no_scale
        mov     rcx, [moe_exp]
        mov     ecx, [rcx+rbx*4]
        mov     rsi, [rax+TN.data]
        cmp     qword [rax+TN.ne1], 1
        ja      .rows
        cmp     qword [rax+TN.ne0], 1
        je      .one                    ; the same for all
        lea     rsi, [rsi+rcx*4]
.one:
        movss   xmm0, [rsi]
        mov     esi, r14d
        call    [k_scale]
        jmp     .no_scale
.rows:
        imul    rcx, [rax+TN.rowb]
        add     rsi, rcx
        mov     ecx, r14d
        call    [k_mulv]
.no_scale:
        call    lora_slot
        mov     rax, [r13+SL.b]
        test    rax, rax
        jz      .ret
        mov     rcx, [moe_exp]
        mov     esi, [rcx+rbx*4]
        imul    rsi, [rax+TN.rowb]
        add     rsi, [rax+TN.data]
        mov     rdi, r12
        mov     ecx, r14d
        call    [k_addv]
.ret:
        RESTORE r12, r13, r14
        ret

job_moe_sum:                            ; one chunk per column
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [run_from]
.next:
        CHUNK   ebx, .done
        AT      r12, to
        mov     rdi, r12
        call    .floats
        add     ecx, 15
        and     ecx, -16
        xor     eax, eax
        rep     stosd
        mov     r13d, [moe_row]
        imul    r13, rbx
        xor     ebp, ebp
.expert:
        lea     r14, [r13+rbp]
        mov     rax, [moe_slot]
        mov     eax, [rax+r14*4]
        push    rbx
        mov     ebx, eax
        mov     eax, REF(B_MD, 0)
        cmp     dword [r15+OP.step], 0
        je      .out
        mov     eax, REF(B_MG, 0)
.out:
        call    ref_at
        push    rax
        mov     rdi, rax
        mov     rsi, [r15+OP.p]
        add     rsi, S_DOWN_EXPS
        mov     ecx, [r15+OP.n]
        call    moe_more
        mov     rcx, [moe_exp]
        mov     ecx, [rcx+rbx*4]        ; which expert it is
        pop     rbx
        movss   xmm0, [f_one]
        mov     rax, [r15+OP.p]
        mov     rax, [rax+S_EXP_NORM+SL.w]
        test    rax, rax
        jz      .no_norm
        mov     rsi, [rax+TN.data]
        cmp     qword [rax+TN.ne1], 1
        ja      .own_weights
        call    .weights                ; times weights, and then all have the same length
        call    .length
        jmp     .no_norm
.own_weights:                           ; every expert has weights of its own, and they come last
        imul    rcx, [rax+TN.rowb]
        add     rsi, rcx
        push    rsi
        call    .length
        pop     rsi
        push    rax
        movss   [rsp], xmm0
        call    .weights
        movss   xmm0, [rsp]
        pop     rax
.no_norm:
        mov     rsi, rbx
        pop     rbx
        test    dword [r15+OP.j], MOE_FIRST << 16
        jnz     .weighted
        mov     rax, [moe_w]
        mulss   xmm0, [rax+r14*4]
.weighted:
        mov     rdi, r12
        call    .floats
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .expert
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.weights:                               ; the vector at rbx, times the numbers at rsi
        mov     rdi, rbx
        mov     ecx, [r15+OP.n]
        jmp     [k_mulv]
.length:                                ; -> xmm0 = the factor that makes its mean square 1
        mov     ecx, [r15+OP.n]
        lea     rdi, [rbx+rcx*4]
        neg     ecx
        and     ecx, 15
        xor     eax, eax
        rep     stosd
        mov     rdi, rbx
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        cvtsi2ss xmm1, dword [r15+OP.n]
        divss   xmm0, xmm1
        addss   xmm0, [r15+OP.f]
        sqrtss  xmm1, xmm0
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        ret
.floats:                                ; -> ecx = floats of the result
        mov     ecx, [r15+OP.step]
        test    ecx, ecx
        cmovz   ecx, [r15+OP.n]
        ret

; ---- activation functions by number -----------------------------------------

ACT_SILU        equ 0
ACT_GELU        equ 1
ACT_RELU        equ 2
ACT_RELU2       equ 3
ACT_XIELU       equ 4
ACT_SIGMOID     equ 5
ACT_OAI         equ 6                   ; from here on only with a product: min(x,7) sigmoid(1.702 x) (y+1)
ACT_CLAMPED     equ 7                   ; min(silu(x), limit) * y, y within the limit
ACT_CLAMPED_IN  equ 8                   ; silu(min(x, limit)) * y, y within the limit
ACT_SOFTPLUS    equ 9                   ; and these only without
ACT_EXP         equ 10
ACT_GELU_ERF    equ 11                  ; ACT_GELU is an approximation of this one
ACT_SITU        equ 12                  ; with a product: b tanh(x/b) sigmoid(x) * c tanh(y/c)
ACT_RELU2_SOFT  equ 13                  ; alone again: the square of relu(16 tanh(x/16))
ACTS            equ 14

%macro ACTROW 2
        dd      k_%1
  %ifidn %2, none
        dd      0
  %else
        dd      k_%2
  %endif
%endmacro
section .rdata
        align   4, db 0
act_tab:
        ACTROW  silu, silu_mul
        ACTROW  gelu, gelu_mul
        ACTROW  relu, relu_mul
        ACTROW  relu2, none
        ACTROW  xielu, none
        ACTROW  sigmoid, none
section .mbss
section .bss
        alignb  8
act_kernels     resq 2*ACTS             ; the kernels: alone, and with a product (or 0)
opt_rough       resd 1                  ; --rough-gelu
section CODE

act_init:                               ; after cpu_detect
        lea     rsi, [act_tab]
        lea     rdi, [act_kernels]
        lea     rdx, [image_base]
        mov     ecx, 12
.next:
        mov     eax, [rsi]
        test    eax, eax
        jz      .set
        mov     rax, [rdx+rax]
.set:
        mov     [rdi], rax
        add     rsi, 4
        add     rdi, 8
        dec     ecx
        jnz     .next
        mov     rax, [k_softplus]
        mov     [act_kernels + ACT_SOFTPLUS*16], rax
        mov     rax, [k_exp]
        mov     [act_kernels + ACT_EXP*16], rax
        mov     rax, [k_gelu_erf]
        mov     [act_kernels + ACT_GELU_ERF*16], rax
        lea     rax, [act_relu2_soft]
        mov     [act_kernels + ACT_RELU2_SOFT*16], rax
        lea     rax, [act_oai]
        mov     [act_kernels + ACT_OAI*16 + 8], rax
        lea     rax, [act_clamped]
        mov     [act_kernels + ACT_CLAMPED*16 + 8], rax
        lea     rax, [act_clamped_in]
        mov     [act_kernels + ACT_CLAMPED_IN*16 + 8], rax
        lea     rax, [act_situ]
        mov     [act_kernels + ACT_SITU*16 + 8], rax
        cmp     dword [opt_rough], 0
        je      .ret
        lea     rax, [act_gelu_rough]
        mov     [act_kernels + ACT_GELU*16], rax
        mov     qword [act_kernels + ACT_GELU*16 + 8], 0
.ret:
        ret

act_gelu_rough:                         ; for exact comparisons with llama.cpp: its table knows only numbers of 16 bits
        SAVE    rbx, rbp, r12
        sub     rsp, 192
        lea     rbp, [rsp+63]
        and     rbp, -64
        mov     rbx, rdi
        mov     r12d, ecx
.next:
        movss   xmm0, [rbx]
        ucomiss xmm0, [f_10]
        jae     .known
        xorps   xmm1, xmm1
        subss   xmm1, xmm0
        ucomiss xmm1, [f_10]
        jae     .closed
        vcvtps2ph xmm0, xmm0, 0
        vcvtph2ps xmm0, xmm0
        movss   [rbp], xmm0
        call    .number
        vcvtps2ph xmm0, xmm0, 0
        vcvtph2ps xmm0, xmm0
        jmp     .known
.closed:
        xorps   xmm0, xmm0
.known:
        movss   [rbx], xmm0
        add     rbx, 4
        dec     r12d
        jnz     .next
        add     rsp, 192
        RESTORE rbx, rbp, r12
        ret

.number:                                ; x/2 (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x x))), rounded to a float after every step
        movss   xmm1, [f_gelu_a]
        mulss   xmm1, xmm0
        mulss   xmm1, xmm0
        addss   xmm1, [f_one]
        mulss   xmm0, [f_gelu_b]
        mulss   xmm0, xmm1
        cvtss2sd xmm0, xmm0
        addsd   xmm0, xmm0
        call    exp_d
        movsd   xmm1, xmm0              ; tanh(y) = (e - 1) / (e + 1), e = exp(2 y)
        subsd   xmm0, [m_one]
        addsd   xmm1, [m_one]
        divsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        addss   xmm0, [f_one]
        movss   xmm1, [rbp]
        mulss   xmm1, [f_half]
        mulss   xmm0, xmm1
        ret

act_relu2_soft:
        push    rdi
        push    rcx
        movss   xmm0, [f_16]
        movss   xmm1, [f_16th]
        call    [k_tanhs]
        pop     rcx
        pop     rdi
        jmp     [k_relu2]
act_oai:
        SAVE    rbx, rbp, r12
        mov     rbx, rdi
        mov     rbp, rsi
        mov     r12d, ecx
        movss   xmm0, [f_minus_inf]
        movss   xmm1, [f_7]
        call    [k_clamp]
        mov     rdi, rbx
        mov     esi, r12d
        movss   xmm0, [f_oai_slope]
        call    [k_scale]
        mov     rdi, rbp
        mov     ecx, r12d
        movss   xmm0, [f_minus_7]
        movss   xmm1, [f_7]
        call    [k_clamp]
        mov     rdi, rbp
        mov     rsi, rbp
        mov     ecx, r12d
        movss   xmm0, [f_one]
        movss   xmm1, xmm0
        divss   xmm0, [f_oai_slope]
        call    [k_shifted]
        mov     rdi, rbx
        mov     rsi, rbp
        mov     ecx, r12d
        RESTORE rbx, rbp, r12
        jmp     [k_silu_mul]

act_clamped:                            ; r9 = the limit
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     rbp, rsi
        mov     r12d, ecx
        mov     r13, r9
        call    [k_silu]
        mov     rdi, rbx
        mov     ecx, r12d
        movss   xmm0, [f_minus_inf]
        movss   xmm1, [r13]
        call    [k_clamp]
        call    act_limit_up
        mov     rdi, rbx
        mov     rsi, rbp
        mov     ecx, r12d
        RESTORE rbx, rbp, r12, r13
        jmp     [k_mulv]
act_limit_up:                           ; the numbers at rbp are held within the limit at r13
        mov     rdi, rbp
        mov     ecx, r12d
        movss   xmm1, [r13]
        xorps   xmm0, xmm0
        subss   xmm0, xmm1
        jmp     [k_clamp]
act_clamped_in:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     rbp, rsi
        mov     r12d, ecx
        mov     r13, r9
        movss   xmm0, [f_minus_inf]
        movss   xmm1, [r13]
        call    [k_clamp]
        call    act_limit_up
        mov     rdi, rbx
        mov     rsi, rbp
        mov     ecx, r12d
        RESTORE rbx, rbp, r12, r13
        jmp     [k_silu_mul]

SITU_PART       equ 256
act_situ:                               ; r9 = b, c (0 = y stays as it is), 1/b, 1/c
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, SITU_PART*4 + 72
        mov     rbx, rdi
        mov     rbp, rsi
        mov     r12d, ecx
        mov     r13, r9
        lea     r14, [rsp+71]
        and     r14, -64
.next:
        mov     ecx, SITU_PART
        cmp     ecx, r12d
        cmova   ecx, r12d
        mov     [rsp], ecx
        mov     rdi, r14
        mov     rsi, rbx
        rep     movsd
        mov     rdi, r14
        mov     ecx, [rsp]
        call    [k_sigmoid]
        mov     rdi, rbx
        mov     ecx, [rsp]
        movss   xmm0, [r13]
        movss   xmm1, [r13+8]
        call    [k_tanhs]
        mov     rdi, rbx
        mov     rsi, r14
        mov     ecx, [rsp]
        call    [k_mulv]
        cmp     dword [r13+4], 0
        je      .straight
        mov     rdi, rbp
        mov     ecx, [rsp]
        movss   xmm0, [r13+4]
        movss   xmm1, [r13+12]
        call    [k_tanhs]
.straight:
        mov     rdi, rbx
        mov     rsi, rbp
        mov     ecx, [rsp]
        call    [k_mulv]
        add     rbx, SITU_PART*4
        add     rbp, SITU_PART*4
        sub     r12d, SITU_PART
        ja      .next
        add     rsp, SITU_PART*4 + 72
        RESTORE rbx, rbp, r12, r13, r14
        ret

section .rdata
        align   4, db 0
f_minus_inf:    dd 0xFF800000
f_7:            dd 7.0
f_minus_7:      dd -7.0
f_oai_slope:    dd 1.702
f_10:           dd 10.0
f_16:           dd 16.0
f_gelu_a:       dd 0.044715
f_gelu_b:       dd 0.79788456080286535
f_16th:         dd 0.0625
section CODE

act_plain:                              ; rdi = act(rdi), ecx = n, r8 = row of act_kernels
        jmp     [r8]

act_gated:                              ; rdi = act(rdi) * rsi, r9 = numbers of the activation
        mov     rax, [r8+8]
        test    rax, rax
        jz      .two
        jmp     rax
.two:
        push    rdi
        push    rsi
        push    rcx
        call    [r8]
        pop     rcx
        pop     rsi
        pop     rdi
        jmp     [k_mulv]
