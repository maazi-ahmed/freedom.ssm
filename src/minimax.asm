; ======================================================================
; minimax.asm - MiniMax 1 and MiniMax M3
;
; In most layers of MiniMax 1 a token does not look at the tokens before it.
; Every head has a matrix: the sum of key times value of all tokens, each
; the smaller the longer ago it was.  The result is the query times it.
;
; In MiniMax M3 every token chooses the blocks of tokens that it looks at, and
; each group of heads (those that share a head of keys) does it for itself.  A
; block counts as much as its best token, by small keys and queries as in
; sparse.asm; the last blocks are always among the chosen ones.
; ======================================================================

section .mbss
        alignb  8
mm_types_kv     resq 1                  ; M3: which layers have an index
mm_scale        resd 1                  ; MiniMax 1: for what goes past the parts of a layer
mm_dense        resd 1                  ; M3: from this layer on they have one, when the file does not say it
mm_size         resd 1                  ;   tokens of a block,
mm_last         resd 1                  ;   and how many of the last blocks are always chosen

section CODE

; ---- MiniMax 1 --------------------------------------------------------------------

su_minimax01:
        call    recur_settings
        KEY_INT ".full_attention_interval", rc_every, 8
        KEY_FLT ".residual_scale", mm_scale
        cmp     dword [rc_every], 0
        jle     not_supported
        cmp     dword [hp_layers], 2
        jb      not_supported
        SETFN   rc_shape, .shape
        SETFN   rc_attn, attn_lightning
        SETFN   rc_layer, layer_minimax01
        ret
.shape:
        call    layer_recurrent
        test    eax, eax
        jz      shape_std
        mov     dword [r15+LY.heads], 1
        call    lightning_heads
        mov     ecx, [hp_hk]
        imul    eax, ecx
        imul    rax, rcx
        shl     rax, 2
        mov     [r15+LY.state_bytes], rax
        ret

lightning_heads:                        ; r14d = number of the layer -> eax = its heads
        mov     rdi, [hp_heads_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        lea     ecx, [rax-1]
        cmp     ecx, 1023
        ja      not_supported
        mov     ecx, [hp_hk]
        test    ecx, 15
        jnz     not_supported
        dec     ecx
        cmp     ecx, 1023
        ja      not_supported
        ret

; What goes past a part of the layer is its input after the norm, times a number
layer_minimax01:
        lea     rdi, [r15+S_ATTN_NORM]
        call    .norm
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_attn]
        call    .add
        lea     rdi, [r15+S_FFN_NORM]
        call    .norm
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_ffn]
.add:
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        movss   xmm0, [mm_scale]
        call    e_scale
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        jmp     e_add
.norm:
        mov     esi, REF(B_X, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

attn_lightning:                         ; esi = input, edx = result
        cmp     dword [r15+LY.caches], 0
        jne     attn_std
        SAVE    rbx, rbp, r12
        mov     [at_out], edx
        mov     r12d, esi
        call    lightning_heads
        mov     ebp, eax
        mov     ebx, eax
        imul    ebx, [hp_hk]            ; floats of all heads
        mov     esi, r12d
        mov     edx, [hp_embd]
        call    g_begin
        lea     edx, [rbx*3]
        GSLOT   S_QKV, REF(B_C, 0), edx
        GSLOT   S_ATTN_GATE, REF(B_E, 0), ebx
        call    g_run
        mov     edi, ACT_SILU
        mov     esi, REF(B_C, 0)
        lea     ecx, [rbx*3]
        call    e_act
        lea     rdi, [b_lightning]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_C, 0)
        mov     ecx, [hp_hk]
        mov     [rax+OP.n], ecx
        mov     [rax+OP.m], ebp
        mov     [rax+OP.p], r15
        ; the last layer forgets nothing, the first one most
        mov     r8, rax
        cvtsi2sd xmm0, r14d
        mov     ecx, [hp_layers]
        dec     ecx
        cvtsi2sd xmm1, ecx
        divsd   xmm0, xmm1
        cvtss2sd xmm1, [f_one]
        subsd   xmm1, xmm0
        addsd   xmm1, [mm_1e_5]
        cvtsd2ss xmm1, xmm1
        movss   [r8+OP.f], xmm1
        mov     esi, REF(B_A, 0)
        mov     ecx, ebx
        call    buf_use
        call    plan_keeps
        mov     edi, (1 << B_X) | (1 << B_A) | (1 << B_E) | (1 << B_P)
        call    layer_crop
        lea     rdi, [r15+S_ATTN_NORM_2]
        mov     esi, REF(B_A, 0)
        mov     edx, esi
        mov     ecx, ebx
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     edi, ACT_SIGMOID
        mov     esi, REF(B_E, 0)
        mov     ecx, ebx
        call    e_act
        mov     esi, REF(B_A, 0)
        mov     edx, REF(B_E, 0)
        mov     ecx, ebx
        call    e_mul
        mov     esi, REF(B_A, 0)
        mov     edx, ebx
        call    g_begin
        GSLOT   S_O, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12
        ret

; For every token  S = S * e^(-f * slope of the head) + key value',  and the result is query' S.
; b = query, key and value of the first of m heads, then of the next; n = floats of each; p = the layer
b_lightning:
        mov     [run_from], r15
        lea     rdi, [job_lightning]
        mov     esi, [r15+OP.m]
        jmp     pool_run

struc LN
  .q            resq 1
  .k            resq 1
  .v            resq 1
  .out          resq 1
  .stays        resd 1
                alignb 8
endstruc

job_lightning:                          ; one chunk per head
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, LN_size
        mov     r15, [run_from]
.next:
        CHUNK   ebp, .done
        mov     r13d, [r15+OP.n]
        ; the slope is 2^(-8 (head + 1) / heads)
        lea     eax, [rbp+1]
        imul    eax, eax, -8
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, dword [r15+OP.m]
        divsd   xmm0, xmm1
        mulsd   xmm0, [mm_ln2]
        call    exp_d
        cvtss2sd xmm1, [r15+OP.f]
        mulsd   xmm0, xmm1
        xorps   xmm1, xmm1
        subsd   xmm1, xmm0
        movsd   xmm0, xmm1
        call    exp_d
        cvtsd2ss xmm0, xmm0
        movss   [rsp+LN.stays], xmm0
        xor     ebx, ebx                ; token
.token:
        AT      rax, from
        lea     ecx, [r13+r13*2]
        imul    ecx, ebp
        lea     rax, [rax+rcx*4]
        mov     [rsp+LN.q], rax
        lea     rax, [rax+r13*4]
        mov     [rsp+LN.k], rax
        lea     rax, [rax+r13*4]
        mov     [rsp+LN.v], rax
        AT      rdi, to
        mov     ecx, r13d
        imul    ecx, ebp
        lea     rdi, [rdi+rcx*4]
        mov     [rsp+LN.out], rdi
        mov     ecx, r13d
        xor     eax, eax
        rep     stosd
        mov     r12d, ebp               ; the matrix of this head: a row for every float of the key
        imul    r12d, r13d
        imul    r12, r13
        shl     r12, 2
        mov     rax, [r15+OP.p]
        add     r12, [rax+LY.state]
        xor     r14d, r14d
.row:
        mov     rdi, r12
        mov     esi, r13d
        movss   xmm0, [rsp+LN.stays]
        call    [k_scale]
        mov     rax, [rsp+LN.k]
        movss   xmm0, [rax+r14*4]
        mov     rdi, r12
        mov     rsi, [rsp+LN.v]
        mov     ecx, r13d
        call    [k_axpy]
        mov     rax, [rsp+LN.q]
        movss   xmm0, [rax+r14*4]
        mov     rdi, [rsp+LN.out]
        mov     rsi, r12
        mov     ecx, r13d
        call    [k_axpy]
        lea     r12, [r12+r13*4]
        inc     r14d
        cmp     r14d, r13d
        jb      .row
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        jmp     .next
.done:
        add     rsp, LN_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- MiniMax M3 -------------------------------------------------------------------

su_minimax_m3:
        call    blocks_settings
        mov     qword [idx_ratios_kv], 0
        mov     dword [idx_best], 1
        KEY_INT ".attention.indexer.block_size",   mm_size
        KEY_INT ".attention.indexer.local_blocks", mm_last
        KEY_INT ".leading_dense_block_count", mm_dense, 0
        KEY_ENTRY ".attention.indexer.types", mm_types_kv
        SETFN   rc_shape, .shape
        ret
.shape:
        call    shape_std
        xor     edx, edx
        cmp     r14d, [mm_dense]
        setae   dl
        mov     rdi, [mm_types_kv]
        mov     esi, r14d
        call    hp_layer
        test    eax, eax
        jz      .ret
        mov     ecx, [mm_size]          ; so many tokens can be in the chosen blocks
        mov     eax, [idx_top]
        test    ecx, ecx
        jle     not_supported
        cmp     eax, [mm_last]
        jl      not_supported
        cmp     dword [mm_last], 0
        jle     not_supported
        imul    rcx, rax
        mov     edx, [n_ctx]
        cmp     rcx, rdx
        jae     .ret                    ; all of them
        mov     dword [r15+LY.block], 1
        mov     [r15+LY.blocks], eax
        lea     eax, [rax*2+4+15]
        and     eax, -16
        mov     [r15+LY.picks], eax
        mov     eax, [idx_heads]
        cmp     eax, [r15+LY.kv_heads]
        jne     not_supported
        call    blocks_shape.sizes
        mov     rdx, [r15+LY.rope]
        test    rdx, rdx
        jz      .ret
        mov     eax, [idx_size]
        cmp     [rdx+RC.n], eax
        ja      not_supported
.ret:
        ret

; Which positions the heads of each group look at: m lists, as c_choose makes them, each at the next LY.picks
; numbers of a.  b = small queries (m of n floats), p = the layer
c_pick:
        AT      r12, to
        AT      r13, from
        mov     rbp, [r15+OP.p]
        push    rbx
        mov     eax, [d_pos]
        add     eax, [d_first]
        lea     eax, [rax+rbx+1]
        push    rax                     ; [rsp+24] tokens,
        add     eax, [mm_size]
        dec     eax
        xor     edx, edx
        div     dword [mm_size]
        push    rax                     ; [rsp+16]   their blocks,
        sub     eax, [mm_last]
        push    rax                     ; [rsp+8]   and those among them that are not always chosen
        push    qword [r15+OP.m]        ; [rsp] groups left (and the step above it)
.group:
        mov     eax, [rsp+16]
        cmp     eax, [rbp+LY.blocks]
        ja      .choose
        mov     dword [r12], 1          ; everything
        mov     eax, [rsp+24]
        mov     [r12+4], eax
        mov     dword [r12+8], 0
        mov     [r12+12], eax
        jmp     .chosen
.choose:
        mov     rdi, r13
        mov     rsi, [rbp+LY.pool]
        mov     edx, [rsp+24]
        mov     rcx, r14
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        ; the largest number of every block, so that they can be compared as integers
        xor     ecx, ecx
        xor     esi, esi
        mov     r8d, [mm_size]
.block:
        cmp     ecx, [rsp+8]
        jge     .compared
        mov     r9d, 0x80000000
        mov     edx, r8d
.token:
        mov     eax, [r14+rsi*4]
        mov     edi, eax
        sar     edi, 31
        and     edi, 0x7FFFFFFF
        xor     eax, edi
        cmp     eax, r9d
        cmovg   r9d, eax
        inc     esi
        dec     edx
        jnz     .token
        mov     [r14+rcx*4], r9d
        inc     ecx
        jmp     .block
.compared:
        mov     ebx, [rbp+LY.blocks]
        sub     ebx, [mm_last]          ; so many may be chosen
        mov     r10d, 0x7FFFFFFF
        test    ebx, ebx
        jz      .limit
        mov     ecx, [rsp+8]
        lea     rdi, [r14+rcx*4]
        mov     rsi, r14
        push    rdi
        rep     movsd
        pop     rdi
        mov     esi, [rsp+8]
        mov     edx, ebx
        call    nth_largest
        mov     r10d, eax               ; the lowest that is chosen,
        xor     ecx, ecx
.count:
        xor     eax, eax
        cmp     [r14+rcx*4], r10d
        setg    al
        sub     ebx, eax                ;   and how many of just that number
        inc     ecx
        cmp     ecx, [rsp+8]
        jl      .count
.limit:
        lea     r9, [r12+8]             ; next run
        xor     edi, edi                ; tokens in all of them
        mov     r11d, -1                ; block after the last run
        xor     ecx, ecx
.run:
        cmp     ecx, [rsp+8]
        jge     .last
        cmp     [r14+rcx*4], r10d
        jl      .skip
        jg      .take
        test    ebx, ebx
        jz      .skip
        dec     ebx
.take:
        mov     esi, [mm_size]
        call    .longer
.skip:
        inc     ecx
        jmp     .run
.last:
        mov     eax, ecx
        imul    eax, [mm_size]
        mov     esi, [rsp+24]
        sub     esi, eax
        jbe     .listed
        call    .longer
.listed:
        mov     [r12+4], edi
        lea     rax, [r9-8]
        sub     rax, r12
        shr     eax, 3
        mov     [r12], eax
.chosen:
        mov     eax, [rbp+LY.picks]
        lea     r12, [r12+rax*4]
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        dec     dword [rsp]
        jnz     .group
        add     rsp, 32
        pop     rbx
        ret
.longer:                                ; esi tokens from the block ecx on belong to the list, too
        cmp     ecx, r11d
        je      .joined
        mov     eax, ecx
        imul    eax, [mm_size]
        mov     [r9], eax
        mov     dword [r9+4], 0
        add     r9, 8
.joined:
        add     [r9-4], esi
        add     edi, esi
        lea     r11d, [rcx+1]
        ret

section .data
        align   8, db 0
mm_ln2:         dq 0.6931471805599453
mm_1e_5:        dq 1.0e-5
section CODE
