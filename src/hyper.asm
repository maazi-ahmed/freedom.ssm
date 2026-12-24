; ======================================================================
; hyper.asm - hyper-connections: every token has several streams.  What a
;             part of a layer reads is a sum of them, and what it finds goes
;             to all of them.  How much of each, and how the streams mix,
;             says a small matrix that sees all of them (Raon 1, Xing 4,
;             DeepSeek 4, GLM 5.3, Hunyuan 4)
; ======================================================================

HY_NONE         equ 0                   ; the streams do not mix,
HY_SINKHORN     equ 1                   ;   or by a matrix whose rows and columns take turns to get the sum 1,
HY_HELMERT      equ 2                   ;   or by one that is made so that they have it
HY_MOST         equ 8                   ; streams

; what stands in B_P for a token
HY_READ         equ 0                   ; how much of every stream is read,
HY_WRITE        equ 16                  ;   and how much every stream gets
HY_MIX          equ 32                  ; for every new stream a number for each of the old ones
HY_RAW          equ 96                  ; what the small matrix says

section .mbss
        alignb  4
hy_kind         resd 1
hy_turned       resd 1                  ; 1 = the numbers for one new stream stand together in the file
hy_rounds       resd 1                  ; HY_SINKHORN: so many turns
hy_raw          resd 1                  ; numbers of the small matrix,
hy_factors      resd 1                  ;   and factors for them
hy_eps          resd 1                  ; for the length of all streams
hy_small        resd 1                  ; HY_SINKHORN: is added to every share, and to every sum
hy_read_add     resd 1                  ; is added to how much is read,
hy_write_add    resd 1                  ;   to how much is written,
hy_times        resd 1                  ;   after a multiplication by this
hy_basis        resd HY_MOST * HY_MOST  ; HY_HELMERT
hy_mean         resd HY_MOST            ; one divided by the number of streams, for each

section CODE

; ---- settings ---------------------------------------------------------------------

hyper_settings:                         ; edi = HY_*;  the numbers above that depend on the family stay zero
        mov     edx, edi
        lea     rdi, [hy_kind]
        mov     ecx, (hy_basis - hy_kind) / 4
        xor     eax, eax
        rep     stosd
        mov     [hy_kind], edx
        SETF    hy_times, f_2
        KEY_INT ".hyper_connection.count", hc_streams
        mov     ecx, [hc_streams]
        lea     eax, [rcx-2]
        cmp     eax, HY_MOST - 2
        ja      not_supported
        mov     eax, [hp_embd]
        test    eax, 15
        jnz     not_supported
        imul    eax, ecx
        cmp     eax, 1 << 20
        ja      not_supported
        mov     [hc_wide], eax
        mov     eax, [hy_kind]
        lea     edx, [rax+2]
        mov     [hy_factors], edx
        lea     edx, [rcx*2]
        cmp     eax, HY_NONE
        je      .numbers
        cmp     eax, HY_HELMERT
        mov     eax, ecx
        jne     .square
        dec     eax
.square:
        imul    eax, eax
        add     edx, eax
.numbers:
        mov     [hy_raw], edx
        movss   xmm0, [f_one]
        cvtsi2ss xmm1, ecx
        divss   xmm0, xmm1
        movd    eax, xmm0
        lea     rdi, [hy_mean]
        mov     ecx, HY_MOST
        rep     stosd
        ; column j of the basis: 1 in the rows up to j, -(j+1) below them, divided by its length
        xor     edx, edx                ; row
        lea     rdi, [hy_basis]
.row:
        xor     ecx, ecx                ; column
.column:
        xorps   xmm0, xmm0
        lea     eax, [rcx+1]
        cmp     edx, eax
        ja      .there
        je      .below
        movss   xmm0, [f_one]
        jmp     .there
.below:
        neg     eax
        cvtsi2ss xmm0, eax
.there:
        lea     eax, [rcx+1]
        lea     esi, [rcx+2]
        imul    eax, esi
        cvtsi2ss xmm1, eax
        sqrtss  xmm1, xmm1
        divss   xmm0, xmm1
        movss   [rdi+rcx*4], xmm0
        inc     ecx
        cmp     ecx, HY_MOST
        jb      .column
        add     rdi, HY_MOST * 4
        inc     edx
        cmp     edx, HY_MOST
        jb      .row
        SETFN   rc_begin, streams_begin
        SETFN   rc_layer, hyper_layer
        SETFN   rc_head, hyper_mean
        ret

sinkhorn_settings:                      ; for a family with HY_SINKHORN and four streams
        mov     edi, HY_SINKHORN
        call    hyper_settings
        cmp     dword [hc_streams], 4
        jne     not_supported
        KEY_FLT ".hyper_connection.epsilon", hy_small
        KEY_INT ".hyper_connection.sinkhorn_iterations", hy_rounds
        mov     eax, [hy_rounds]
        dec     eax
        cmp     eax, 1000
        ja      not_supported
        mov     eax, [rc_eps]
        mov     [hy_eps], eax
        ret

su_xing4:
        call    sinkhorn_settings
        mov     dword [hy_turned], 1
        jmp     su_mla

; ---- a layer ----------------------------------------------------------------------

hyper_layer:
        lea     rdi, [r15+S_HCA_FN]
        lea     rdx, [r15+S_ATTN_NORM]
        mov     esi, REF(B_T, 0)
        call    hyper_read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_attn]
        call    hyper_write
        lea     rdi, [r15+S_HCF_FN]
        lea     rdx, [r15+S_FFN_NORM]
        mov     esi, REF(B_T, 0)
        call    hyper_read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_ffn]
hyper_write:                            ; every stream = its mixture of all of them + its share of B_T
        lea     rdi, [c_streams_write]
        lea     rax, [c_streams_add]
        cmp     dword [hy_kind], HY_NONE
        cmove   rdi, rax
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    hyper_streams
        mov     dword [rax+OP.i], REF(B_P, HY_WRITE)
        ret

hyper_streams:                          ; rdi = an operation with all streams, esi = to, edx = from
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [hc_streams]
        mov     [rax+OP.m], ecx
        ret

; esi = norm of a sum of the streams.  rdi = three slots that belong together: the small matrix, what is added
; to its numbers, and factors for them;  rdx = slot of the norm
hyper_read:
        SAVE    rbx, r12
        mov     rbx, rdx
        mov     r12d, esi
        mov     esi, [hy_raw]
        mov     edx, [hy_factors]
        call    hyper_numbers
        mov     edx, REF(B_P, HY_READ)
        xor     eax, eax
hyper_sum:                              ; edx = numbers of the token, or rax -> numbers for all tokens
        push    rax
        push    rdx
        lea     rdi, [c_streams_read]
        mov     esi, r12d
        mov     edx, REF(B_X, 0)
        call    hyper_streams
        pop     rdx
        mov     [rax+OP.i], edx
        pop     qword [rax+OP.p]
        mov     rdi, rbx
        mov     esi, r12d
        mov     edx, r12d
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        RESTORE rbx, r12
        jmp     e_norm

hyper_mean:                             ; the end of a model: the mean of the streams,
        SAVE    rbx, r12
        lea     rbx, [model_slots + G_OUT_NORM]
        mov     r12d, REF(B_T, 0)
        lea     rax, [hy_mean]
        jmp     hyper_sum

hyper_head:                             ;   or a sum like that of a layer
        lea     rdi, [model_slots + G_HC_FN]
        mov     esi, [hc_streams]
        mov     edx, 1
        call    hyper_numbers
        SAVE    rbx, r12
        lea     rbx, [model_slots + G_OUT_NORM]
        mov     r12d, REF(B_T, 0)
        mov     edx, REF(B_P, HY_READ)
        xor     eax, eax
        jmp     hyper_sum

hyper_numbers:                          ; rdi = three slots, esi = numbers of the small matrix, edx = factors -> B_P
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, esi
        push    rdx
        mov     esi, REF(B_X, 0)
        mov     edx, [hc_wide]
        call    g_begin
        mov     rdi, rbx
        mov     esi, REF(B_P, HY_RAW)
        mov     edx, r12d
        call    g_slot
        call    g_run
        lea     rdi, [c_hyper]
        mov     esi, REF(B_P, 0)
        xor     edx, edx
        mov     ecx, HY_RAW
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     r13, rax
        mov     dword [r13+OP.from], REF(B_X, 0)
        mov     ecx, [hc_wide]
        mov     [r13+OP.n], ecx
        mov     ecx, [hc_streams]
        mov     [r13+OP.m], ecx
        mov     [r13+OP.j], r12d
        lea     rdi, [rbx+SL_size]
        mov     esi, r12d
        call    slot_floats
        mov     [r13+OP.p], rax
        lea     rdi, [rbx+SL_size*2]
        pop     rsi
        push    rsi
        call    slot_floats
        mov     [r13+OP.q], rax
        pop     rcx
        cmp     ecx, 4
        jne     .done
        cvtss2sd xmm1, [rax+12]         ; the last factor: how much of the mixing there is
        xorps   xmm0, xmm0
        subsd   xmm0, xmm1
        call    exp_d
        cvtsd2ss xmm0, xmm0
        addss   xmm0, [f_one]
        movss   xmm1, [f_one]
        divss   xmm1, xmm0
        movss   [r13+OP.f], xmm1
.done:
        RESTORE rbx, r12, r13
        ret

; The numbers of the small matrix (HY_RAW) say what is read, written and mixed.  a = the place in B_P, b = the m
; streams, n floats together;  j = how many numbers, p is added to them, q = the factors for what is read, for what
; is written, and for the rest;  j = m: only the first are there
c_hyper:
        AT      r12, to
        AT      rdi, from
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        cvtsi2ss xmm1, dword [r15+OP.n]
        divss   xmm0, xmm1
        addss   xmm0, [hy_eps]
        sqrtss  xmm0, xmm0
        lea     r13, [r12+HY_RAW*4]
        mov     ebp, [r15+OP.m]
        mov     rsi, [r15+OP.p]
        mov     rdx, [r15+OP.q]
        xor     ecx, ecx
        xor     edi, edi
.factor:
        mov     r8d, ebp
        cmp     edi, 2
        jb      .number
        mov     r8d, [r15+OP.j]
        sub     r8d, ecx
.number:
        movss   xmm1, [r13+rcx*4]
        divss   xmm1, xmm0
        mulss   xmm1, [rdx+rdi*4]
        addss   xmm1, [rsi+rcx*4]
        movss   [r13+rcx*4], xmm1
        inc     ecx
        dec     r8d
        jnz     .number
        inc     edi
        cmp     ecx, [r15+OP.j]
        jb      .factor
        mov     rsi, r13
        mov     rdi, r12
        call    .gates
        xor     ecx, ecx
.read:
        movss   xmm0, [r12+rcx*4]
        addss   xmm0, [hy_read_add]
        movss   [r12+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .read
        cmp     ebp, [r15+OP.j]
        je      .ret
        lea     rsi, [r13+rbp*4]
        lea     rdi, [r12+HY_WRITE*4]
        call    .gates
        xor     ecx, ecx
.write:
        movss   xmm0, [r12+rcx*4+HY_WRITE*4]
        mulss   xmm0, [hy_times]
        addss   xmm0, [hy_write_add]
        movss   [r12+rcx*4+HY_WRITE*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .write
        lea     r13, [r13+rbp*8]        ; the numbers for the mixing,
        add     r12, HY_MIX*4           ;   and where it goes
        cmp     dword [hy_kind], HY_SINKHORN
        je      .sinkhorn
        ja      .helmert
.ret:
        ret
.gates:                                 ; the m numbers at rsi, between 0 and 1 -> rdi
        push    rdi
        mov     ecx, ebp
        rep     movsd
        pop     rdi
        mov     ecx, ebp
        jmp     [k_sigmoid]

.sinkhorn:                              ; in the scratch memory, with room for 16 numbers in each of the m rows
        push    rbx
        xor     ebx, ebx
.softmax:
        mov     edi, ebx
        shl     edi, 6
        add     rdi, r14
        push    rdi
        mov     rsi, r13
        mov     ecx, ebp
        rep     movsd
        mov     r13, rsi
        mov     rdi, [rsp]
        mov     esi, ebp
        call    [k_softmax]
        pop     rdi
        mov     ecx, ebp
.small:
        movss   xmm0, [rdi]
        addss   xmm0, [hy_small]
        movss   [rdi], xmm0
        add     rdi, 4
        dec     ecx
        jnz     .small
        inc     ebx
        cmp     ebx, ebp
        jb      .softmax
        pop     rbx
        mov     edx, [hy_rounds]
.turn:
        mov     r8d, 64                 ; columns,
        mov     r9d, 4
        call    .sums
        dec     edx
        jle     .turned
        mov     r8d, 4                  ;   rows
        mov     r9d, 64
        call    .sums
        jmp     .turn
.turned:
        mov     rdi, r12
        xor     ecx, ecx                ; new stream
.new:
        xor     edx, edx                ; old stream
.old:
        mov     esi, edx
        mov     eax, ecx
        cmp     dword [hy_turned], 0
        je      .row
        xchg    eax, esi
.row:
        shl     esi, 4
        add     esi, eax
        mov     eax, [r14+rsi*4]
        stosd
        inc     edx
        cmp     edx, ebp
        jb      .old
        inc     ecx
        cmp     ecx, ebp
        jb      .new
        ret
.sums:                                  ; r8 bytes from one number of a line to the next, r9 from one line to the next
        mov     rsi, r14
        mov     edi, ebp
.line:
        movss   xmm0, [hy_small]
        mov     rax, rsi
        mov     ecx, ebp
.add:
        addss   xmm0, [rax]
        add     rax, r8
        dec     ecx
        jnz     .add
        movss   xmm1, [f_one]
        divss   xmm1, xmm0
        mov     rax, rsi
        mov     ecx, ebp
.divide:
        movss   xmm0, [rax]
        mulss   xmm0, xmm1
        movss   [rax], xmm0
        add     rax, r8
        dec     ecx
        jnz     .divide
        add     rsi, r9
        dec     edi
        jnz     .line
        ret

.helmert:                               ; e = basis * numbers * basis turned: its rows and columns have the sum 0
        lea     r9d, [rbp-1]
        lea     r8d, [r9*4]
        mov     rsi, r13
        mov     rdi, r14
        call    .products
        mov     r9d, ebp
        mov     r8d, HY_MOST*4
        mov     rsi, r14
        lea     rdi, [r14+HY_MOST*HY_MOST*4]
        call    .products
        ; b = 1/2 where a stream meets itself + 1/2 divided by their number:  so much of e that nothing is below 0
        cvtsi2ss xmm1, ebp
        movss   xmm5, [f_half]
        divss   xmm5, xmm1
        xorps   xmm4, xmm4              ; the lowest e / b
        lea     rsi, [r14+HY_MOST*HY_MOST*4]
        xor     edx, edx
.lowest:
        xor     ecx, ecx
.e:
        call    .b
        movss   xmm1, [rsi+rcx*4]
        divss   xmm1, xmm0
        minss   xmm4, xmm1
        inc     ecx
        cmp     ecx, ebp
        jb      .e
        add     rsi, HY_MOST*4
        inc     edx
        cmp     edx, ebp
        jb      .lowest
        movss   xmm3, [f_one]
        subss   xmm3, xmm4
        lea     rsi, [r14+HY_MOST*HY_MOST*4]
        mov     rdi, r12
        xor     edx, edx
.mixture:
        xor     ecx, ecx
.share:
        call    .b
        movss   xmm1, [rsi+rcx*4]
        divss   xmm1, xmm3
        addss   xmm0, xmm1
        cmp     ecx, edx
        jne     .other
        subss   xmm0, [f_one]
        mulss   xmm0, [r15+OP.f]
        addss   xmm0, [f_one]
        jmp     .shared
.other:
        mulss   xmm0, [r15+OP.f]
.shared:
        movss   [rdi], xmm0
        add     rdi, 4
        inc     ecx
        cmp     ecx, ebp
        jb      .share
        add     rsi, HY_MOST*4
        inc     edx
        cmp     edx, ebp
        jb      .mixture
        ret
.b:
        movaps  xmm0, xmm5
        cmp     ecx, edx
        jne     .ret
        addss   xmm0, [f_half]
        ret
.products:                              ; every row of the basis times each of the r9d rows at rsi (r8d bytes) -> rows at rdi
        lea     rdx, [hy_basis]
        mov     r10d, ebp
.first:
        push    rsi
        push    rdi
        mov     r11d, r9d
.second:
        xorps   xmm0, xmm0
        xor     ecx, ecx
.product:
        movss   xmm1, [rdx+rcx*4]
        mulss   xmm1, [rsi+rcx*4]
        addss   xmm0, xmm1
        inc     ecx
        lea     eax, [rcx+1]
        cmp     eax, ebp
        jb      .product
        movss   [rdi], xmm0
        add     rdi, 4
        add     rsi, r8
        dec     r11d
        jnz     .second
        pop     rdi
        pop     rsi
        add     rdi, HY_MOST*4
        add     rdx, HY_MOST*4
        dec     r10d
        jnz     .first
        ret
