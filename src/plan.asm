; ======================================================================
; plan.asm - the calculation as a list of operations, and its execution
;
; When a model is loaded, arch.asm writes down what has to be done for a
; batch of tokens: the plan.  Most operations take one vector of one token
; (a "column") and leave another; those that follow each other are done by
; one job, column after column, on all threads.  The others - to multiply
; with a matrix, to look back at earlier tokens - wait until everything
; before them is finished, and share out their own work.
; ======================================================================

PLAN_BYTES      equ 8 << 20
ROPES_MAX       equ 32

section .mbss
        alignb  16
bufs            resb BUFS * BF_size
ropes           resb ROPES_MAX * RC_size
ropes_n         resd 1
        alignb  8
plan_base       resq 1
plan_end        resq 1
plan_text       resq 1                  ; the first one for every batch: those before are done once for a text, see t5.asm
plan_keep       resq 1                  ; after the last operation that remembers something
plan_embd       resq 1                  ; after the vector that the scores are made from
run_from        resq 1                  ; the operations of the job that is running
run_to          resq 1

d_tokens        resq 1
d_n             resd 1                  ; tokens in this batch
d_pos           resd 1                  ; position of the first one
d_cols          resd 1                  ; columns that are still calculated,
d_first         resd 1                  ;   and which token the first of them is
d_all           resd 1                  ; 1 = all of them are wanted,
d_pick          resd 1                  ;   else only this one in the end
n_past          resd 1                  ; tokens in the cache
n_high          resd 1                  ; the most there were since it was empty
cache_room      resd CTX_MAX            ; which tokens they are: cache_ids points here (keep.asm)

section CODE

; AT reg, field     reg = the place that the operation at r15 names, in column rbx.
;                   Changes rax r10 r11
%macro AT 2
        mov     eax, [r15+OP.%2]
        call    ref_at
        mov     %1, rax
%endmacro
ref_at:                                 ; eax = reference, rbx = column -> rax = address
        mov     r11d, eax
        shr     r11d, 24
        shl     r11d, 4
        lea     r10, [bufs]
        add     r11, r10
        and     eax, 0xFFFFFF
        mov     r10d, [r11+BF.stride]
        imul    r10, rbx
        add     r10, [r11+BF.ptr]
        lea     rax, [r10+rax*4]
        ret

; ---- writing the plan --------------------------------------------------

op_new:                                 ; rdi = function -> rax = a new operation
        mov     rax, [plan_end]
        lea     rcx, [rax+OP_size]
        mov     r10, rcx
        sub     r10, [plan_base]
        cmp     r10, PLAN_BYTES
        ja      .full
        mov     [plan_end], rcx
        mov     [rax+OP.fn], rdi
        ret
.full:
        DIE     "the model has too many layers"

buf_use:                                ; esi = reference, ecx = floats from there on
        mov     eax, esi
        shr     eax, 24
        shl     eax, 4
        lea     r10, [bufs]
        add     r10, rax
        and     esi, 0xFFFFFF
        lea     eax, [rsi+rcx+15]
        and     eax, -16
        cmp     eax, [r10+BF.width]
        jbe     .ret
        mov     [r10+BF.width], eax
.ret:
        ret

; An operation on every column.  rdi = function, esi = a, edx = b (0 = none),
; ecx = n, r8d = times (0 = 1), r9d = step (0 = n) -> rax = the operation
col_op:
        SAVE    rbx, r12, r13
        mov     r12d, ecx
        call    op_new
        mov     rbx, rax
        mov     [rbx+OP.to], esi
        mov     [rbx+OP.from], edx
        mov     [rbx+OP.n], r12d
        mov     eax, 1
        test    r8d, r8d
        cmovz   r8d, eax
        test    r9d, r9d
        cmovz   r9d, r12d
        mov     [rbx+OP.m], r8d
        mov     [rbx+OP.step], r9d
        dec     r8d                     ; how far it reaches
        imul    r8d, r9d
        lea     r13d, [r8+r12]
        mov     r12d, edx
        mov     ecx, r13d
        call    buf_use
        test    r12d, r12d
        jz      .ret
        mov     esi, r12d
        mov     ecx, r13d
        call    buf_use
.ret:
        mov     rax, rbx
        RESTORE rbx, r12, r13
        ret

wait_op:                                ; rdi = function -> rax = an operation that waits
        call    op_new
        mov     dword [rax+OP.wait], 1
        ret

plan_keeps:                             ; the last operation remembers something for later batches
        mov     rax, [plan_end]
        mov     [plan_keep], rax
        ret

; ---- operations on a column --------------------------------------------
; They get rbx = column, r14 = scratch memory, r15 = the operation, and may
; change every other register.

; Goes through the times: r12 = a, r13 = b, rbp = times left
%macro TIMES_BEGIN 0
        AT      r12, to
        mov     r13, r12
        cmp     dword [r15+OP.from], 0
        je      %%same
        AT      r13, from
%%same:
        mov     ebp, [r15+OP.m]
.time:
%endmacro
%macro TIMES_END 0
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        lea     r13, [r13+rax*4]
        dec     ebp
        jnz     .time
        ret
%endmacro

c_row:                                  ; a = the row of the matrix p for this token (i = 1: this position, 2: the first row)
        AT      r12, to
        mov     rdx, r12
        mov     rdi, [r15+OP.p]
        mov     esi, [d_pos]
        add     esi, ebx
        mov     eax, [r15+OP.i]
        cmp     eax, 1
        je      tensor_row
        mov     esi, 0                  ; (keeps the flags)
        ja      tensor_row
        mov     rax, [d_tokens]
        mov     esi, [rax+rbx*4]
        cmp     esi, IMG_BASE
        jae     vis_row                 ; a vector of a picture stands here
        jmp     tensor_row

c_norm:                                 ; a = norm(b) * p + q;  f = epsilon, i = 1: LayerNorm, 0: RMS,
                                        ; j = floats from the weights p of one time to the next
        TIMES_BEGIN
        test    dword [r15+OP.n], 15
        jnz     .odd
        call    .one
.after:
        TIMES_END
.odd:                                   ; what stands behind n floats may belong to something else
        push    r12
        push    r13
        mov     rsi, r13
        mov     rdi, r14
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     r12, r14
        mov     r13, r14
        call    .clear
        call    .one
        pop     r13
        pop     r12
        mov     rsi, r14
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     ecx, [r15+OP.n]         ; zeros up to a multiple of 16, or to the next time
        neg     ecx
        and     ecx, 15
        mov     eax, [r15+OP.step]
        sub     eax, [r15+OP.n]
        cmp     dword [r15+OP.m], 1
        je      .room
        cmp     ecx, eax
        cmova   ecx, eax
.room:
        xor     eax, eax
        rep     stosd
        jmp     .after
.one:
        mov     ecx, [r15+OP.n]
        cmp     dword [r15+OP.i], 0
        jne     .layer_norm
        call    .weights
        mov     rdx, rsi
        test    rdx, rdx
        jz      .plain
        test    ecx, 15
        jnz     .plain
        mov     rdi, r12
        mov     rsi, r13
        movss   xmm0, [r15+OP.f]
        call    [k_rmsnorm]
        jmp     .shift
.plain:
        mov     rdi, r13
        call    [k_sumsq]
        mov     rsi, r13
        xorps   xmm1, xmm1
        jmp     .divide
.layer_norm:
        mov     rdi, r13
        call    [k_total]
        cvtsi2ss xmm1, dword [r15+OP.n]
        divss   xmm0, xmm1
        xorps   xmm1, xmm1
        subss   xmm1, xmm0
        movss   xmm0, [f_one]
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        call    [k_shifted]             ; without the mean
        call    .clear
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        mov     rsi, r12
        xorps   xmm1, xmm1
.divide:                                ; xmm0 = sum of squares, rsi = numbers
        cvtsi2ss xmm2, dword [r15+OP.n]
        divss   xmm0, xmm2
        addss   xmm0, [r15+OP.f]
        sqrtss  xmm0, xmm0
        movss   xmm2, [f_one]
        divss   xmm2, xmm0
        movaps  xmm0, xmm2
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_shifted]
        call    .weights
        test    rsi, rsi
        jz      .shift
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_mulv]
.shift:
        mov     rsi, [r15+OP.q]
        test    rsi, rsi
        jz      .done
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        jmp     [k_addv]
.weights:                               ; -> rsi = the weights for this time
        mov     eax, [r15+OP.m]
        sub     eax, ebp
        imul    eax, [r15+OP.j]
        mov     rsi, [r15+OP.p]
        lea     rsi, [rsi+rax*4]
        ret
.clear:                                 ; zeros after a size that is no multiple of 16
        mov     ecx, [r15+OP.n]
        mov     eax, ecx
        neg     eax
        and     eax, 15
        lea     rdi, [r12+rcx*4]
        mov     ecx, eax
        xor     eax, eax
        rep     stosd
.done:
        ret

c_add:                                  ; a += b
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        jmp     [k_addto]

c_addf:                                 ; a += b * f
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        jmp     [k_axpy]

c_mul:                                  ; a *= b
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        jmp     [k_mulv]

c_copy:                                 ; a = b
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        rep     movsd
        ret

c_scale:                                ; a *= f
        AT      rdi, to
        mov     esi, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        jmp     [k_scale]

c_shift:                                ; a = (a + g) * f
        AT      rdi, to
        mov     rsi, rdi
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        movss   xmm1, [r15+OP.g]
        jmp     [k_shifted]

c_mulp:                                 ; a *= the numbers at p
        TIMES_BEGIN
        mov     rdi, r12
        mov     rsi, [r15+OP.p]
        mov     ecx, [r15+OP.n]
        call    [k_mulv]
        TIMES_END

c_addp:                                 ; a += the numbers at p
        TIMES_BEGIN
        mov     rdi, r12
        mov     rsi, [r15+OP.p]
        mov     ecx, [r15+OP.n]
        call    [k_addv]
        TIMES_END

c_divp:                                 ; a /= the numbers at p
        AT      rdi, to
        mov     rsi, [r15+OP.p]
        mov     ecx, [r15+OP.n]
.next:
        movss   xmm0, [rdi]
        divss   xmm0, [rsi]
        movss   [rdi], xmm0
        add     rdi, 4
        add     rsi, 4
        dec     ecx
        jnz     .next
        ret

c_clamp:                                ; a is held between f and g
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        movss   xmm1, [r15+OP.g]
        jmp     [k_clamp]

c_softcap:                              ; a = f * tanh(a * g)
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        movss   xmm1, [r15+OP.g]
        jmp     [k_tanhs]

c_act:                                  ; a = act(a);  i = which, q = its numbers
        mov     eax, [r15+OP.i]
        shl     eax, 4
        lea     r8, [act_kernels]
        add     r8, rax
        AT      rdi, to
        mov     rsi, [r15+OP.q]
        mov     ecx, [r15+OP.n]
        jmp     act_plain

c_gate:                                 ; a = act(a) * b;  i = which, q = its numbers
        mov     eax, [r15+OP.i]
        shl     eax, 4
        lea     r8, [act_kernels]
        add     r8, rax
        AT      rdi, to
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        mov     r9, [r15+OP.q]
        jmp     act_gated

c_heads_mul:                            ; every head (m, step) of a *= its number in b
        TIMES_BEGIN
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        movss   xmm0, [r13]
        test    dword [r15+OP.step], 15
        jnz     .odd
        call    [k_scale]
.scaled:
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        add     r13, 4
        dec     ebp
        jnz     .time
        ret
.odd:                                   ; the next head begins right behind it
        movss   xmm1, [rdi+rsi*4-4]
        mulss   xmm1, xmm0
        movss   [rdi+rsi*4-4], xmm1
        dec     esi
        jnz     .odd
        jmp     .scaled

c_heads:                                ; heads of n floats, every i floats at b -> every step floats at a,
        TIMES_BEGIN                     ;   with zeros between
        mov     rdi, r12
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     ecx, [r15+OP.step]
        sub     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        mov     r12, rdi
        mov     eax, [r15+OP.i]
        lea     r13, [r13+rax*4]
        dec     ebp
        jnz     .time
        ret

c_quant:                                ; the vector a as integers, for the kinds of weights in i
        AT      r12, to
        mov     ecx, [r15+OP.n]         ; zeros up to a multiple of 16
        mov     edx, ecx
        neg     edx
        and     edx, 15
        jz      .whole
        lea     rdi, [r12+rcx*4]
        mov     ecx, edx
        xor     eax, eax
        rep     stosd
.whole:
        test    dword [r15+OP.i], 1 << CL_K
        jz      .not_k
        mov     rdi, r12
        mov     rsi, rbx
        imul    rsi, [xk_stride]
        add     rsi, [buf_xk]
        mov     ecx, [r15+OP.n]
        call    [k_quant_k]
.not_k:
        test    dword [r15+OP.i], (1 << CL_B) | (1 << CL_O)
        jz      .not_b
        mov     rdi, r12
        mov     rsi, rbx
        imul    rsi, [xb_stride]
        add     rsi, [buf_xb]
        mov     rdx, rsi
        add     rdx, [xb_dist]
        mov     ecx, [r15+OP.n]
        jmp     [k_quant_b]
.not_b:
        ret

; ---- operations that wait ------------------------------------------------
; They get r15 = the operation, and may change rax rcx rdx rsi rdi rbx rbp r8-r11.

b_mul:                                  ; matrices with the vector a: p = list of (tensor, result), m of them
        SAVE    r12, r13
        mov     eax, [r15+OP.to]
        call    buf_ref
        mov     rdi, rax
        mov     esi, edx
        mov     edx, [d_cols]
        call    mm_begin
        mov     r12, [r15+OP.p]
        mov     r13d, [r15+OP.m]
.next:
        mov     eax, [r12+8]
        call    buf_ref
        mov     rsi, rax
        mov     rdi, [r12]
        call    mm_add
        add     r12, 16
        dec     r13d
        jnz     .next
        RESTORE r12, r13
        jmp     mm_run

buf_ref:                                ; eax = reference -> rax = address in the first column, edx = stride
        mov     r11d, eax
        shr     r11d, 24
        shl     r11d, 4
        lea     r10, [bufs]
        add     r11, r10
        and     eax, 0xFFFFFF
        shl     rax, 2
        add     rax, [r11+BF.ptr]
        mov     edx, [r11+BF.stride]
        ret

b_crop:                                 ; from here on only one token matters, d_pick: i = buffers it needs
        mov     eax, [all_logits]
        or      eax, [d_all]
        jnz     .ret
        mov     r8d, [d_pick]
        test    r8d, r8d
        jz      .there                  ; the first column is the right one
        lea     r9, [bufs]
        xor     edx, edx
.next:
        bt      [r15+OP.i], edx
        jnc     .skip
        mov     rdi, [r9+BF.ptr]
        mov     esi, [r9+BF.stride]
        mov     ecx, esi
        shr     ecx, 2
        imul    rsi, r8
        add     rsi, rdi
        rep     movsd
.skip:
        add     r9, BF_size
        inc     edx
        cmp     edx, BUFS
        jb      .next
.there:
        mov     [d_first], r8d
        mov     dword [d_cols], 1
.ret:
        ret

; ---- execution -------------------------------------------------------------

%ifdef TRACE    ; for tests/trace.py: every operation of the first column and what came out (with -t 1)
%ifndef TRACE_MAP
%define TRACE_MAP bin/trace.map
%endif
        [map symbols TRACE_MAP]
trace_op:
        test    ebx, ebx
        jnz     .ret
        SAVE    rbx, rbp, r12, r13, r14
        mov     rax, [r15+OP.fn]
        lea     rcx, [b_mul]
        cmp     rax, rcx
        je      .matrices
        mov     ebp, [r15+OP.to]
        call    .line
        jmp     .done
.matrices:
        mov     r12, [r15+OP.p]
        mov     r13d, [r15+OP.m]
.matrix:
        mov     ebp, [r12+8]
        call    .line
        mov     rcx, [r12]
        mov     rdi, [rcx+TN.name]
        mov     esi, [rcx+TN.nlen]
        call    out_str
        add     r12, 16
        dec     r13d
        jnz     .matrix
.done:
        RESTORE rbx, rbp, r12, r13, r14
.ret:
        ret
.line:                                  ; function, buffer, first float, n, m, floats
        mov     edi, 10
        call    out_char
        mov     edi, '@'
        call    out_char
        mov     rdi, [r15+OP.fn]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        mov     edi, ebp
        shr     edi, 24
        call    .number
        mov     edi, ebp
        and     edi, 0xFFFFFF
        call    .number
        mov     edi, [r15+OP.n]
        call    .number
        mov     edi, [r15+OP.m]
        call    .number
        mov     eax, ebp
        shr     eax, 24
        jz      .empty
        mov     eax, ebp
        call    ref_at
        mov     r14, rax
        xor     ebx, ebx
.float:
        mov     edi, ' '
        call    out_char
        movss   xmm0, [r14+rbx*4]
        mov     edi, 7
        call    out_f32
        inc     ebx
        cmp     ebx, 6
        jb      .float
.empty:
        xor     ebx, ebx
        mov     edi, ' '
        jmp     out_char
.number:
        push    rdi
        mov     edi, ' '
        call    out_char
        pop     rdi
        jmp     out_dec
%endif

job_columns:                            ; one chunk per column
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r14d, edi
        imul    r14, [scr_bytes]
        add     r14, [scr_base]
.next:
        CHUNK   ebx, .done
        mov     r15, [run_from]
.op:
        call    [r15+OP.fn]
%ifdef TRACE
        call    trace_op
%endif
        add     r15, OP_size
        cmp     r15, [run_to]
        jb      .op
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = tokens, esi = how many (1..n_batch), edx = what is wanted (DO_*)
; They continue the text in the cache.  Logits: those of the last token, or of
; every token of the batch if all_logits is set.
DO_KEEP         equ 0                   ; nothing but that they are remembered
DO_LOGITS       equ 1                   ; the scores for the next token
DO_VECTORS      equ 2                   ; the vectors in B_T that scores are made from: of all tokens,
DO_VECTOR       equ 3                   ;   or that of the last one,
DO_FIRST        equ 4                   ;   or that of the first; both are in the column d_pick, or in the only one

decode_alone:                           ; (decode is in seats.asm)
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [d_tokens], rdi
        mov     [d_n], esi
        mov     [d_cols], esi
        xor     eax, eax
        mov     [d_first], eax
        cmp     edx, DO_VECTORS
        sete    al
        mov     [d_all], eax
        mov     r13, [plan_end]
        cmovae  r13, [plan_embd]
        test    edx, edx
        cmovz   r13, [plan_keep]
        lea     eax, [rsi-1]
        xor     ecx, ecx
        cmp     edx, DO_FIRST
        cmove   eax, ecx
        mov     [d_pick], eax
        mov     eax, [n_past]
        mov     [d_pos], eax
        mov     ecx, esi
        mov     rsi, rdi
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+rax*4]
        rep     movsd
        call    state_save
        call    rope_prepare
        mov     r12, [plan_text]
        call    plan_run
        mov     eax, [d_n]
        add     eax, [n_past]
        mov     [n_past], eax
        cmp     eax, [n_high]
        jbe     .not_high
        mov     [n_high], eax
.not_high:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

plan_run:                               ; the operations from r12 to r13, for d_cols columns; changes rbx rbp r12 r15
.step:
        cmp     r12, r13
        jae     .done
        cmp     dword [r12+OP.wait], 0
        jne     .alone
        mov     [run_from], r12
.more:
        add     r12, OP_size
        cmp     r12, r13
        jae     .run
        cmp     dword [r12+OP.wait], 0
        je      .more
.run:
        mov     [run_to], r12
        lea     rdi, [job_columns]
        mov     esi, [d_cols]
        call    pool_run
        jmp     .step
.alone:
        mov     r15, r12
        call    [r12+OP.fn]
%ifdef TRACE
        xor     ebx, ebx
        call    trace_op
%endif
        add     r12, OP_size
        jmp     .step
.done:
        ret

; ---- rotary positions ------------------------------------------------------
; Pair i of a vector turns by  scale * base^(-2i/n) / factor(i)  per position.

; Finds or makes a kind of them.  rdi = factors or 0, xmm0 = base and xmm1 = scale
; (doubles), xmm2 = multiplier (float), esi = floats that turn, edx = 1 for
; neighbours, ecx = how much of YaRN (a float) or 0 -> rax = RC
rope_kind:
        SAVE    rbx
        sub     rsp, RC_size
        mov     [rsp+RC.fac], rdi
        movsd   [rsp+RC.base], xmm0
        movsd   [rsp+RC.scale], xmm1
        mov     [rsp+RC.n], esi
        mov     [rsp+RC.adj], edx
        mov     [rsp+RC.ext], ecx
        movss   [rsp+RC.mul], xmm2
        lea     rbx, [ropes]
        mov     edx, [ropes_n]
.next:
        test    edx, edx
        jz      .new
        lea     rsi, [rsp+RC.key]
        lea     rdi, [rbx+RC.key]
        mov     ecx, RC_size - RC.key
        repe    cmpsb
        je      .found
        add     rbx, RC_size
        dec     edx
        jmp     .next
.new:
        cmp     dword [ropes_n], ROPES_MAX
        jae     .too_many
        inc     dword [ropes_n]
        mov     rsi, rsp
        mov     rdi, rbx
        mov     ecx, RC_size
        rep     movsb
.found:
        mov     rax, rbx
        add     rsp, RC_size
        RESTORE rbx
        ret
.too_many:
        DIE     "the layers of this model use too many kinds of positions"

rope_init:                              ; the angles, after the memory for them is there
        SAVE    rbx, r12, r13
        sub     rsp, 40
        lea     rbx, [ropes]
        mov     r12d, [ropes_n]
.kind:
        test    r12d, r12d
        jz      .done
        movsd   xmm0, [rbx+RC.base]
        call    ln_d
        movsd   [rsp], xmm0             ; ln base
        call    .yarn_ends
        xor     r13d, r13d              ; pair
.pair:
        lea     eax, [r13*2]
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, dword [rbx+RC.n]
        divsd   xmm0, xmm1
        mulsd   xmm0, [rsp]
        xorpd   xmm0, [m_signbit]
        call    exp_d                   ; base^(-2i/n)
        mov     rax, [rbx+RC.fac]
        test    rax, rax
        jz      .no_factor
        cvtss2sd xmm1, [rax+r13*4]
        divsd   xmm0, xmm1
.no_factor:
        movsd   xmm1, xmm0              ; without the scale
        mulsd   xmm0, [rbx+RC.scale]
        cmp     dword [rbx+RC.ext], 0
        je      .store
        ; YaRN: pairs that turn fast keep their speed, slow ones are scaled
        cvtsi2sd xmm2, r13d
        subsd   xmm2, [rsp+8]
        movsd   xmm3, [rsp+16]
        subsd   xmm3, [rsp+8]
        maxsd   xmm3, [d_milli]
        divsd   xmm2, xmm3
        xorpd   xmm3, xmm3
        maxsd   xmm2, xmm3
        minsd   xmm2, [m_one]           ; 0 = fast .. 1 = slow
        movsd   xmm3, [m_one]
        subsd   xmm3, xmm2
        cvtss2sd xmm2, [rbx+RC.ext]
        mulsd   xmm3, xmm2
        subsd   xmm1, xmm0
        mulsd   xmm1, xmm3
        addsd   xmm0, xmm1
.store:
        mov     rax, [rbx+RC.inv]
        movsd   [rax+r13*8], xmm0
        inc     r13d
        lea     eax, [r13*2]
        cmp     eax, [rbx+RC.n]
        jb      .pair
        add     rbx, RC_size
        dec     r12d
        jmp     .kind
.done:
        add     rsp, 40
        RESTORE rbx, r12, r13
        ret
; [rsp+8] and [rsp+16] of the caller = the pairs where YaRN's ramp begins and ends:
; those that turn beta times within the length the model was trained for
.yarn_ends:
        movss   xmm0, [rope_fast]
        call    .turns
        call    floor_d
        maxsd   xmm0, [d_zero]
        movsd   [rsp+16], xmm0
        movss   xmm0, [rope_slow]
        call    .turns
        xorpd   xmm0, [m_signbit]
        call    floor_d
        xorpd   xmm0, [m_signbit]       ; rounded up
        mov     eax, [rbx+RC.n]
        dec     eax
        cvtsi2sd xmm1, eax
        minsd   xmm0, xmm1
        movsd   [rsp+24], xmm0
        ret
.turns:                                 ; n ln(length / (2 pi beta)) / (2 ln base)
        cvtss2sd xmm0, xmm0
        mulsd   xmm0, [m_two]
        mulsd   xmm0, [m_pi]
        cvtsi2sd xmm1, dword [rope_orig]
        divsd   xmm1, xmm0
        movsd   xmm0, xmm1
        call    ln_d
        cvtsi2sd xmm1, dword [rbx+RC.n]
        mulsd   xmm0, xmm1
        movsd   xmm1, [rsp+16]          ; ln base (two return addresses further up)
        addsd   xmm1, xmm1
        divsd   xmm0, xmm1
        ret

section .rdata
        align   8, db 0
d_milli:        dq 0.001
d_zero:         dq 0.0
section CODE

rope_prepare:                           ; cosines and sines for the tokens of this batch
        SAVE    r12, r13, r14, r15
        lea     r15, [ropes]
        mov     r14d, [ropes_n]
.kind:
        test    r14d, r14d
        jz      .done
        mov     r13, [r15+RC.tab]
        xor     r12d, r12d
.token:
        mov     rdi, r15
        mov     esi, [d_pos]
        add     esi, r12d
        mov     rdx, r13
        cmp     dword [vs_mrope], 0
        jne     .three
        call    rope_row
        jmp     .turned
.three:                                 ; positions with three numbers, when there are pictures
        call    vis_rope_row
.turned:
        add     r13, [r15+RC.stride]
        inc     r12d
        cmp     r12d, [d_n]
        jb      .token
        add     r15, RC_size
        dec     r14d
        jmp     .kind
.done:
        RESTORE r12, r13, r14, r15
        ret

rope_row:                               ; rdi = RC, esi = position (also less than 0), rdx = where its cosines and sines go
        SAVE    rbx, rbp, r12, r13, r15
        mov     r15, rdi
        movsxd  r12, esi
        mov     r13, rdx
        mov     ebp, [r15+RC.n]
        shr     ebp, 1                  ; pairs
        xor     ebx, ebx
.pair:
        cvtsi2sd xmm0, r12
        mov     rcx, [r15+RC.inv]
        mulsd   xmm0, [rcx+rbx*8]
        call    sincos_d
        cvtsd2ss xmm0, xmm0
        cvtsd2ss xmm1, xmm1
        mulss   xmm0, [r15+RC.mul]
        mulss   xmm1, [r15+RC.mul]
        lea     rcx, [r13+rbp*4]        ; the sines, after the cosines
        cmp     dword [r15+RC.adj], 0
        jne     .twice
        movss   [r13+rbx*4], xmm1
        movss   [rcx+rbx*4], xmm0
        jmp     .next
.twice:
        lea     rcx, [rcx+rbp*4]
        movss   [r13+rbx*8], xmm1
        movss   [r13+rbx*8+4], xmm1
        movss   [rcx+rbx*8+4], xmm0
        xorps   xmm0, [c_sign]
        movss   [rcx+rbx*8], xmm0
.next:
        inc     ebx
        cmp     ebx, ebp
        jb      .pair
        RESTORE rbx, rbp, r12, r13, r15
        ret

c_rope:                                 ; turns the heads (m, step) of a;  p = RC
        AT      r12, to
        mov     r13, [r15+OP.p]
        mov     rax, [r13+RC.stride]
        mov     ecx, [d_first]
        add     ecx, ebx
        imul    rax, rcx
        add     rax, [r13+RC.tab]
        mov     r13, rax                ; the cosines of this token
        mov     ebp, [r15+OP.m]
.head:
        mov     r8, [r15+OP.p]
        mov     rdi, r12
        mov     rsi, r13
        call    rope_turn
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        dec     ebp
        jnz     .head
        ret

rope_turn:                              ; rdi = a head, r8 = RC, rsi = cosines and sines of its position
        mov     ecx, [r8+RC.n]
        cmp     dword [r8+RC.adj], 0
        je      .halves
        lea     rdx, [rsi+rcx*4]
        test    ecx, 7
        jnz     .slow
        jmp     [k_rope2]
.halves:
        lea     rdx, [rsi+rcx*2]
        shr     ecx, 1
        test    ecx, 7
        jnz     .slow_halves
        jmp     [k_rope]
.slow:                                  ; pairs one by one: at rdi, cosines at rsi, sines at rdx
        shr     ecx, 1
.slow_next:
        movss   xmm0, [rdi]
        movss   xmm1, [rdi+4]
        movss   xmm2, [rsi]
        movss   xmm3, [rdx+4]
        call    .turn
        movss   [rdi], xmm0
        movss   [rdi+4], xmm1
        add     rdi, 8
        add     rsi, 8
        add     rdx, 8
        dec     ecx
        jnz     .slow_next
        ret
.slow_halves:
        lea     r8, [rdi+rcx*4]
.slow_half:
        movss   xmm0, [rdi]
        movss   xmm1, [r8]
        movss   xmm2, [rsi]
        movss   xmm3, [rdx]
        call    .turn
        movss   [rdi], xmm0
        movss   [r8], xmm1
        add     rdi, 4
        add     r8, 4
        add     rsi, 4
        add     rdx, 4
        dec     ecx
        jnz     .slow_half
        ret
.turn:                                  ; (xmm0, xmm1) by the angle with cosine xmm2 and sine xmm3
        movaps  xmm4, xmm0
        movaps  xmm5, xmm1
        mulss   xmm0, xmm2
        mulss   xmm5, xmm3
        subss   xmm0, xmm5
        mulss   xmm4, xmm3
        mulss   xmm1, xmm2
        addss   xmm1, xmm4
        ret
