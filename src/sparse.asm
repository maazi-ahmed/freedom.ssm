; ======================================================================
; sparse.asm - attention that looks only at chosen blocks of a long text
;
; The tokens are taken in blocks.  A block has one small key: the mean of
; the keys of its tokens.  Every token has a few small queries, and those
; blocks that answer them best are the ones it looks at, besides the
; tokens after the last whole block.
;
; Or single tokens are chosen: then each has a small key of its own, and a
; token also says how much each of its small queries counts.  With this kind of
; keys there are blocks too: their key is a mean in which every token has a
; weight of its own for every float (GLM 5.3).
; ======================================================================

section .mbss
        alignb  8
idx_ratios_kv   resq 1                  ; tokens of a block, for every layer
idx_heads       resd 1                  ; small queries of a token,
idx_size        resd 1                  ;   and their floats
idx_top         resd 1                  ; tokens that the chosen blocks have together
idx_at          resd 1                  ; where the small queries go; the key and the numbers that say how
                                        ;   much the queries count stand behind them
idx_runs        resd 1                  ; where the chosen places go
idx_tokens      resd 1                  ; 1 = single tokens are chosen, 2 = blocks with weights for their tokens,
idx_eps         resd 1                  ;   and the epsilon of the norms of small keys and queries
idx_pools       resd 1                  ; 1 = the block of a token itself is never whole, and the keys of blocks are made of
                                        ;   other numbers than those of tokens (Hunyuan 4 Flash)
idx_best        resd 1                  ; 1 = a block counts as much as its best token, see minimax.asm
idx_turn        resd 1                  ; the first float of them that rotates
idx_block       resd 1                  ; tokens of a block, when the layers do not differ
        alignb  8
idx_rope        resq 1                  ;   and how they rotate, 0 = not at all
idx_query       resq 1                  ;   and what makes the small queries, 0 = they are there already

section CODE

tokens_settings:
        call    blocks_settings
        mov     dword [idx_tokens], 1
        ret

blocks_settings:
        KEY_INT ".attention.indexer.head_count", idx_heads, 0
        KEY_INT ".attention.indexer.key_length", idx_size, 0
        KEY_INT ".attention.indexer.top_k",      idx_top, 0
        KEY_ENTRY ".attention.compress_ratios",  idx_ratios_kv
        mov     dword [idx_at], REF(B_C, 0)
        mov     dword [idx_runs], REF(B_R, 0)
        ret

weights_settings:
        call    blocks_settings
        mov     qword [idx_ratios_kv], 0
        mov     dword [idx_tokens], 2
        KEY_INT ".attention.indexer.kpool", idx_block
        KEY_INT ".attention.indexer.kpool_select_tail", rc_every, 1
        cmp     dword [rc_every], 0
        jne     .ret
        DIE     "the model file leaves out the tokens after the last whole block: that is not supported"
.ret:
        ret

tokens_shape:                           ; r15 = a layer with caches
        mov     dword [r15+LY.block], 0
        mov     dword [r15+LY.follows], 0
        mov     eax, [idx_top]
        cmp     [n_ctx], eax
        jbe     blocks_shape.ret        ; a token would choose all of them
        test    eax, eax
        jz      not_supported
        mov     dword [r15+LY.block], 1
        mov     [r15+LY.blocks], eax
        jmp     blocks_shape.sizes

blocks_shape:                           ; r15 = a layer with caches, r14d = its number
        mov     dword [r15+LY.block], 0
        mov     qword [r15+LY.state_bytes], 0
        mov     dword [r15+LY.follows], 0
        mov     rdi, [idx_ratios_kv]
        mov     esi, r14d
        mov     edx, [idx_block]
        call    hp_layer
        test    eax, eax
        jz      .ret
        mov     ecx, [n_ctx]
        cmp     ecx, [idx_top]
        jbe     .ret                    ; a token would choose all blocks
        mov     ecx, eax
        cmp     ecx, 2
        jb      not_supported
        mov     eax, [idx_top]
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
        test    eax, eax
        jz      not_supported
        sub     eax, [idx_pools]        ; (the one that is always there counts, too)
        jz      not_supported
        mov     [r15+LY.block], ecx
        mov     [r15+LY.blocks], eax
        call    .sizes
        mov     eax, [idx_size]
        mov     rdx, [r15+LY.rope]
        test    rdx, rdx
        jz      .turned
        cmp     [rdx+RC.n], eax
        ja      not_supported
.turned:
        cmp     dword [idx_tokens], 0
        je      .state
        cmp     ecx, 1 << 20
        ja      not_supported
        lea     ecx, [rcx*2+2]          ; and their weights, and place for two rows (see b_pool_weights)
.state:
        call    state_bytes_of          ; the keys of the tokens after the last whole block
        mov     [r15+LY.state_bytes], rax
.ret:
        ret
.sizes:
        mov     eax, [idx_size]
        test    eax, eax
        jz      not_supported
        test    eax, 15
        jnz     not_supported
        mov     edx, [idx_heads]
        dec     edx
        cmp     edx, 255
        ja      not_supported
        ret

; ---- the plan ------------------------------------------------------------------

%macro IDX_KEY 1                        ; register = reference of the small key
        mov     %1, [idx_heads]
        imul    %1, [idx_size]
        add     %1, [idx_at]
%endmacro

blocks_in:                              ; two more matrices for the input of attention
        cmp     dword [r15+LY.block], 0
        je      .all
        cmp     dword [r15+LY.follows], 0
        jne     .all
        cmp     dword [idx_tokens], 0
        jne     .tokens
        mov     edx, [idx_heads]
        imul    edx, [idx_size]
        GSLOT   S_IDX_Q, REF(B_C, 0), edx
        IDX_KEY esi
        GSLOT   S_IDX_K, esi, [idx_size]
        ret
.tokens:
        cmp     dword [idx_pools], 0
        jne     .pools
        IDX_KEY esi
        GSLOT   S_IDX_KA, esi, [idx_size]
        IDX_KEY esi
        add     esi, [idx_size]
        GSLOT   S_IDX_PROJ, esi, [idx_heads]
        cmp     dword [idx_tokens], 2
        jne     .ret
        call    idx_weights
        GSLOT   S_IDXC_GATE, esi, [idx_size]
.ret:
        ret
.pools:                                 ; the keys behind all the others
        call    idx_weights
        add     esi, [idx_size]
        GSLOT   S_IDX_KA, esi, [idx_size]
        IDX_KEY esi
        add     esi, [idx_size]
        GSLOT   S_IDX_PROJ, esi, [idx_heads]
        ret
.all:
        UNUSED S_IDXC_NORM, S_IDXC_VALUE
        UNUSED S_IDX_Q, S_IDX_K, S_IDX_Q_NORM, S_IDX_K_NORM, S_IDX_KA, S_IDX_QB, S_IDX_SSMAX, S_IDX_PROJ, S_IDXC_GATE, S_IDXC_APE
        ret

idx_weights:                            ; -> esi = where the weights of the token for its block are
        IDX_KEY esi
        add     esi, [idx_size]
        add     esi, [idx_heads]
        add     esi, 15
        and     esi, -16
        ret

blocks_keep:                            ; what later tokens need
        cmp     dword [r15+LY.follows], 0
        jne     small_rope.ret
        cmp     dword [idx_tokens], 0
        jne     .tokens
        cmp     dword [idx_best], 0
        jne     .best
        SAVE    rbx
        lea     rdi, [b_pool]
        call    wait_op
        mov     rbx, rax
        IDX_KEY eax
        mov     [rbx+OP.from], eax
        mov     [rbx+OP.p], r15
        mov     eax, [idx_size]
        mov     [rbx+OP.n], eax
        mov     eax, [rc_eps]
        mov     [rbx+OP.f], eax
        lea     rdi, [r15+S_IDX_K_NORM]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     rdi, [rdi+SL.w]
        mov     esi, [idx_size]
        call    vec_data
        mov     [rbx+OP.q], rax
        RESTORE rbx
        jmp     plan_keeps
.best:
        IDX_KEY edx
        lea     rdi, [r15+S_IDX_K_NORM]
        mov     esi, edx
        mov     ecx, [idx_size]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        IDX_KEY esi
        mov     r8d, 1
        call    blocks_choose.turn
        lea     rdi, [b_keep_keys]
        jmp     .keep
.pools:                                 ; made from the normed key: what a block has a mean of, and how much it counts
        SAVE    rbx
        call    idx_weights
        add     esi, [idx_size]
        mov     ebx, esi
        lea     rdi, [r15+S_IDX_K_NORM]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     edx, esi
        mov     ecx, [idx_size]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     esi, ebx
        mov     edx, [idx_size]
        call    g_begin
        IDX_KEY esi
        GSLOT   S_IDXC_VALUE, esi, [idx_size]
        call    idx_weights
        GSLOT   S_IDXC_GATE, esi, [idx_size]
        call    g_run
        lea     rdi, [r15+S_IDXC_NORM]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     rdi, [rdi+SL.w]
        mov     esi, [idx_size]
        call    vec_data
        mov     [r15+LY.pool_norm], rax
        RESTORE rbx
        jmp     .weights
.tokens:
        cmp     dword [idx_pools], 0
        jne     .pools
        IDX_KEY edx
        lea     rdi, [r15+S_IDX_K_NORM]
        mov     esi, edx
        mov     ecx, [idx_size]
        xor     r8d, r8d
        call    small_norm
        IDX_KEY esi
        mov     r8d, 1
        call    small_rope
        lea     rdi, [b_keep_keys]
        cmp     dword [idx_tokens], 2
        jne     .keep
.weights:
        lea     rdi, [r15+S_IDXC_APE]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     rdi, [rdi+SL.w]
        mov     esi, [idx_size]
        mov     edx, [r15+LY.block]
        call    rows_data
        push    rax
        lea     rdi, [b_pool_weights]
        call    wait_op
        pop     qword [rax+OP.q]
        call    idx_weights
        mov     [rax+OP.i], esi
        jmp     .keys
.keep:
        call    wait_op
.keys:
        IDX_KEY ecx
        mov     [rax+OP.from], ecx
        mov     [rax+OP.p], r15
        mov     ecx, [idx_size]
        mov     [rax+OP.n], ecx
        jmp     plan_keeps

small_norm:                             ; LayerNorm: as for e_norm
        xor     r9d, r9d
        call    e_norm
        mov     dword [rax+OP.i], 1
        mov     ecx, [idx_eps]
        mov     [rax+OP.f], ecx
        ret

small_rope:                             ; r8d small keys or queries at esi rotate, if they do so at all
        cmp     qword [idx_rope], 0
        je      .ret
        lea     rdi, [c_rope]
        add     esi, [idx_turn]
        xor     edx, edx
        mov     ecx, [idx_size]
        sub     ecx, [idx_turn]
        mov     r9d, [idx_size]
        call    col_op
        mov     rcx, [idx_rope]
        mov     [rax+OP.p], rcx
.ret:
        ret

blocks_choose:                          ; and which blocks a token looks at
        cmp     dword [r15+LY.follows], 0
        jne     small_rope.ret
        cmp     dword [idx_tokens], 0
        jne     .tokens
        lea     rdi, [r15+S_IDX_Q_NORM]
        mov     esi, REF(B_C, 0)
        mov     edx, esi
        mov     ecx, [idx_size]
        mov     r8d, [idx_heads]
        mov     r9d, ecx
        call    e_norm
        mov     esi, REF(B_C, 0)
        mov     r8d, [idx_heads]
        call    .turn
        xor     eax, eax
        jmp     .choose
.tokens:
        cmp     qword [idx_query], 0
        je      .asked
        call    [idx_query]
.asked:
        mov     esi, [idx_at]
        mov     r8d, [idx_heads]
        call    small_rope
        IDX_KEY esi                     ; how much the small queries count, / sqrt(their floats)
        add     esi, [idx_size]
        push    rsi
        mov     eax, [idx_heads]
        mov     ecx, eax
        imul    eax, [idx_size]
        cvtsi2ss xmm1, eax
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        call    e_scale
        pop     rax
.choose:
        push    rax
        lea     rdi, [c_choose]
        lea     rcx, [c_pick]
        cmp     dword [idx_best], 0
        cmovne  rdi, rcx
        mov     esi, [idx_runs]
        mov     edx, [idx_at]
        mov     ecx, [idx_size]
        mov     r8d, [idx_heads]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        pop     rcx
        mov     [rax+OP.i], ecx
        mov     esi, [idx_runs]
        mov     ecx, [r15+LY.blocks]
        lea     ecx, [rcx*2+4]          ; two numbers, and two for every run
        cmp     dword [r15+LY.picks], 0
        je      buf_use
        mov     ecx, [r15+LY.picks]
        imul    ecx, [r15+LY.kv_heads]
        jmp     buf_use
.turn:                                  ; r8d small keys or queries at esi rotate as the large ones do
        mov     rcx, [r15+LY.rope]
        test    rcx, rcx
        jz      small_rope.ret
        lea     rdi, [c_rope]
        xor     edx, edx
        mov     ecx, [idx_size]
        mov     r9d, ecx
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
        ret

; ---- operations ------------------------------------------------------------------

; Every block that this batch completes gets its key: the mean of those of its tokens, a norm,
; and the rotation of its first token.  b = the keys of the tokens, p = the layer, n = floats,
; q and f = weights and epsilon of the norm
b_pool:
        SAVE    r12, r13, r14
        mov     r14, [r15+OP.p]
        mov     eax, [d_pos]
        xor     edx, edx
        div     dword [r14+LY.block]
        mov     r12d, eax               ; block
.block:
        lea     eax, [r12+1]
        imul    eax, [r14+LY.block]
        mov     ecx, [d_pos]
        add     ecx, [d_cols]
        cmp     eax, ecx
        ja      .rest
        mov     r13d, [r15+OP.n]
        shl     r13, 2
        imul    r13, r12
        add     r13, [r14+LY.pool]
        mov     rdi, r13
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.token:
        mov     ebx, r12d
        imul    ebx, [r14+LY.block]
        add     ebx, ebp
        call    .key
        mov     rdi, r13
        mov     rsi, rax
        mov     ecx, [r15+OP.n]
        call    [k_addto]
        inc     ebp
        cmp     ebp, [r14+LY.block]
        jb      .token
        cvtsi2ss xmm1, ebp
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     rdi, r13
        mov     esi, [r15+OP.n]
        call    [k_scale]
        mov     rdi, r13
        mov     rsi, r13
        mov     rdx, [r15+OP.q]
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        call    [k_rmsnorm]
        mov     rdi, [r14+LY.rope]
        test    rdi, rdi
        jz      .turned
        mov     esi, r12d
        imul    esi, [r14+LY.block]
        mov     rdx, [scr_base]
        call    rope_row
        mov     rdi, r13
        mov     rsi, [scr_base]
        mov     r8, [r14+LY.rope]
        call    rope_turn
.turned:
        inc     r12d
        jmp     .block
.rest:                                  ; the block that goes on: its keys are kept
        mov     ebx, r12d
        imul    ebx, [r14+LY.block]
        cmp     ebx, [d_pos]
        jae     .keep
        mov     ebx, [d_pos]            ; the ones before are there already
.keep:
        mov     eax, [d_pos]
        add     eax, [d_cols]
        cmp     ebx, eax
        jae     .done
        call    .key
        mov     rsi, rax
        call    .kept
        mov     rdi, rax
        mov     ecx, [r15+OP.n]
        rep     movsd
        inc     ebx
        jmp     .keep
.done:
        RESTORE r12, r13, r14
        ret
.key:                                   ; ebx = position -> rax = its key
        cmp     ebx, [d_pos]
        jb      .kept
        push    rbx
        sub     ebx, [d_pos]
        AT      rax, from
        pop     rbx
        ret
.kept:                                  ; the same in the state of the layer
        mov     eax, ebx
        xor     edx, edx
        div     dword [r14+LY.block]
        mov     eax, [r15+OP.n]
        shl     eax, 2
        imul    rax, rdx
        add     rax, [r14+LY.state]
        ret

; The same with weights for the tokens: e^(their numbers at i + the numbers q for their place in the block),
; divided by the sum of them, for every float
b_pool_weights:
        SAVE    r12, r13, r14
        mov     r14, [r15+OP.p]
        mov     eax, [d_pos]
        xor     edx, edx
        div     dword [r14+LY.block]
        mov     r12d, eax               ; block
.block:
        mov     eax, r12d
        imul    eax, [r14+LY.block]
        mov     ecx, [d_pos]
        add     ecx, [d_cols]
        cmp     eax, ecx
        jae     .done
        mov     ebx, eax
        add     eax, [r14+LY.block]
        cmp     eax, ecx
        ja      .keep
        mov     r13d, [r15+OP.n]
        shl     r13, 2
        imul    r13, r12
        add     r13, [r14+LY.pool]      ; the key of the block
        mov     eax, [r15+OP.n]
        shl     eax, 2
        mov     ecx, [r14+LY.block]
        add     ecx, ecx
        imul    rcx, rax
        add     rcx, [r14+LY.state]
        mov     r10, rcx                ; the largest number for every float,
        lea     r11, [rcx+rax]          ;   and the sum of the weights
        mov     rdi, r13
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        mov     rdi, r11
        mov     ecx, [r15+OP.n]
        rep     stosd
        mov     rdi, r10
        mov     ecx, [r15+OP.n]
        mov     eax, __float32__(-__Infinity__)
        rep     stosd
        xor     ebp, ebp
.largest:
        call    .token
        xor     ecx, ecx
.larger:
        movss   xmm0, [rax+rcx*4]
        addss   xmm0, [r9+rcx*4]
        maxss   xmm0, [r10+rcx*4]
        movss   [r10+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .larger
        inc     ebp
        cmp     ebp, [r14+LY.block]
        jb      .largest
        xor     ebp, ebp
.add:
        call    .token
        push    rsi
        push    r10
        push    r11
        mov     rdi, [scr_base]
        xor     ecx, ecx
.number:
        movss   xmm0, [rax+rcx*4]
        addss   xmm0, [r9+rcx*4]
        subss   xmm0, [r10+rcx*4]
        movss   [rdi+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .number
        call    [k_exp]
        pop     r11
        pop     r10
        pop     rsi
        mov     rdi, [scr_base]
        xor     ecx, ecx
.weight:
        movss   xmm0, [rdi+rcx*4]
        movss   xmm1, xmm0
        addss   xmm1, [r11+rcx*4]
        movss   [r11+rcx*4], xmm1
        mulss   xmm0, [rsi+rcx*4]
        addss   xmm0, [r13+rcx*4]
        movss   [r13+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .weight
        inc     ebp
        cmp     ebp, [r14+LY.block]
        jb      .add
        xor     ecx, ecx
.divide:
        movss   xmm0, [r13+rcx*4]
        divss   xmm0, [r11+rcx*4]
        movss   [r13+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .divide
        mov     rdx, [r14+LY.pool_norm]
        test    rdx, rdx
        jz      .ready
        mov     rdi, r13                ; a norm, and the rotation of its first token
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        movss   xmm0, [rc_eps]
        call    [k_rmsnorm]
        mov     rdi, [idx_rope]
        mov     esi, r12d
        imul    esi, [r14+LY.block]
        mov     rdx, [scr_base]
        call    rope_row
        mov     eax, [idx_turn]
        lea     rdi, [r13+rax*4]
        mov     rsi, [scr_base]
        mov     r8, [idx_rope]
        call    rope_turn
.ready:
        inc     r12d
        jmp     .block
.keep:                                  ; the block that goes on: keys and numbers of its new tokens are kept
        cmp     ebx, [d_pos]
        jae     .kept
        mov     ebx, [d_pos]
.kept:
        mov     eax, [d_pos]
        add     eax, [d_cols]
        cmp     ebx, eax
        jae     .done
        mov     eax, ebx
        xor     edx, edx
        div     dword [r14+LY.block]
        mov     eax, [r15+OP.n]
        imul    rax, rdx
        lea     rax, [rax*8]
        add     rax, [r14+LY.state]
        push    rax
        push    rbx
        sub     ebx, [d_pos]
        AT      rsi, from
        mov     eax, [r15+OP.i]
        call    ref_at
        pop     rbx
        pop     rdi
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     rsi, rax
        mov     ecx, [r15+OP.n]
        rep     movsd
        inc     ebx
        jmp     .kept
.done:
        RESTORE r12, r13, r14
        ret
.token:                                 ; token ebp of the block r12d -> rsi = its key, rax = its numbers, r9 = those of its place
        mov     ebx, r12d
        imul    ebx, [r14+LY.block]
        add     ebx, ebp
        sub     ebx, [d_pos]
        jb      .earlier
        push    r10
        push    r11
        AT      rsi, from
        push    rsi
        mov     eax, [r15+OP.i]
        call    ref_at
        pop     rsi
        pop     r11
        pop     r10
        jmp     .place
.earlier:
        mov     eax, [r15+OP.n]
        imul    rax, rbp
        lea     rsi, [rax*8]
        add     rsi, [r14+LY.state]
        mov     eax, [r15+OP.n]
        lea     rax, [rsi+rax*4]
.place:
        mov     ecx, [r15+OP.n]
        imul    rcx, rbp
        mov     r9, [r15+OP.q]
        lea     r9, [r9+rcx*4]
        ret

; The same for single tokens: their keys are ready
b_keep_keys:
        xor     ebx, ebx
.token:
        AT      rsi, from
        mov     ecx, [r15+OP.n]
        mov     edi, [d_pos]
        add     edi, ebx
        imul    rdi, rcx
        shl     rdi, 2
        mov     rax, [r15+OP.p]
        add     rdi, [rax+LY.pool]
        rep     movsd
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .token
        ret

; Which positions a token looks at, for job_attention: a = the number of runs, the positions in all
; of them, then for each run where it begins and how long it is.
; b = small queries (m of n floats), p = the layer, i = how much every query counts, 0 = all the same
c_choose:
        AT      r12, to
        AT      r13, from
        mov     rbp, [r15+OP.p]
        mov     eax, [d_pos]
        add     eax, [d_first]
        lea     eax, [rax+rbx+1]
        xor     edx, edx
        cmp     dword [rbp+LY.ratio], 0
        je      .blocks
        div     dword [rbp+LY.ratio]    ; cells made of so many tokens
        xor     edx, edx
.blocks:
        sub     eax, [idx_pools]
        div     dword [rbp+LY.block]    ; whole blocks, and tokens after them
        add     edx, [idx_pools]
        cmp     eax, [rbp+LY.blocks]
        ja      .choose
        imul    eax, [rbp+LY.block]
        add     eax, edx
        mov     dword [r12], 1          ; everything
        mov     [r12+4], eax
        mov     dword [r12+8], 0
        mov     [r12+12], eax
        ret
.choose:
        push    rbx
        push    rdx                     ; [rsp+24] tokens after the blocks
        push    rax
        mov     eax, [r15+OP.i]
        test    eax, eax
        jz      .all_count
        call    ref_at
.all_count:
        pop     rbx
        push    rax                     ; [rsp+16] how much the queries count
        mov     eax, ebx
        add     eax, 15
        and     eax, -16
        lea     rcx, [r14+rax*4]
        push    rcx                     ; [rsp+8] a second list of numbers
        push    qword [r15+OP.m]        ; [rsp] queries left (and the step above it)
        mov     rdi, r14
        mov     ecx, eax
        xor     eax, eax
        rep     stosd
.query:                                 ; score of a block (or token) = sum of its positive answers
        mov     rsi, [rbp+LY.pool]
        cmp     dword [rbp+LY.ratio], 0
        je      .pool
        mov     rsi, [rbp+LY.maker]     ; the keys of the cells it looks at
        mov     rsi, [rsi+LY.pool]
.pool:
        mov     rdi, r13
        mov     edx, ebx
        mov     rcx, [rsp+8]
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        mov     rdi, [rsp+8]
        mov     ecx, ebx
        call    [k_relu]
        mov     rdi, r14
        mov     rsi, [rsp+8]
        mov     ecx, ebx
        mov     rax, [rsp+16]
        test    rax, rax
        jnz     .times
        call    [k_addto]
        jmp     .counted
.times:
        movss   xmm0, [rax]
        add     rax, 4
        mov     [rsp+16], rax
        call    [k_axpy]
.counted:
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        dec     dword [rsp]
        jnz     .query
        cmp     qword [rsp+16], 0
        je      .comparable
        xor     ecx, ecx                ; numbers less than 0 are compared as integers too
.negative:
        mov     edx, [r14+rcx*4]
        mov     eax, edx
        sar     eax, 31
        and     eax, 0x7FFFFFFF
        xor     eax, edx
        mov     [r14+rcx*4], eax
        inc     ecx
        cmp     ecx, ebx
        jb      .negative
        cmp     qword [cand_source], 0
        je      .comparable
        mov     r9, [rsp+8]
        mov     r8d, [rsp+32]
        call    candidates
.comparable:
        mov     rsi, r14
        mov     rdi, [rsp+8]
        mov     ecx, ebx
        rep     movsd
        mov     rdi, [rsp+8]
        mov     esi, ebx
        mov     edx, [rbp+LY.blocks]
        call    nth_largest
        mov     r13d, eax               ; the lowest score that is chosen
        mov     r8d, [rbp+LY.blocks]    ; how many blocks may have just that score
        xor     ecx, ecx
.count:
        xor     eax, eax
        cmp     [r14+rcx*4], r13d
        setg    al
        sub     r8d, eax
        inc     ecx
        cmp     ecx, ebx
        jb      .count
        lea     r9, [r12+8]             ; next run
        mov     r10d, -1                ; block after the last run
        mov     r11d, [rbp+LY.block]
        xor     ecx, ecx
.block:
        cmp     [r14+rcx*4], r13d
        jl      .skip
        jg      .take
        test    r8d, r8d
        jz      .skip
        dec     r8d
.take:
        cmp     ecx, r10d
        je      .longer
        mov     eax, ecx
        imul    eax, r11d
        mov     [r9], eax
        mov     dword [r9+4], 0
        add     r9, 8
.longer:
        add     [r9-4], r11d
        lea     r10d, [rcx+1]
.skip:
        inc     ecx
        cmp     ecx, ebx
        jb      .block
        mov     edx, [rsp+24]
        test    edx, edx
        jz      .no_rest
        cmp     ecx, r10d
        je      .rest_longer
        mov     eax, ecx
        imul    eax, r11d
        mov     [r9], eax
        mov     dword [r9+4], 0
        add     r9, 8
.rest_longer:
        add     [r9-4], edx
.no_rest:
        mov     eax, [rbp+LY.blocks]
        imul    eax, r11d
        add     eax, edx
        mov     [r12+4], eax
        lea     rax, [r9-8]
        sub     rax, r12
        shr     eax, 3
        mov     [r12], eax
        add     rsp, 32
        pop     rbx
        ret

; The number that is the edx-th largest (1 = the largest) of esi integers at rdi -> eax; their order changes
nth_largest:
        dec     edx
        xor     r8d, r8d                ; it is between r8
        lea     r9d, [rsi-1]            ;   and r9
.part:
        cmp     r8d, r9d
        jge     .found
        lea     eax, [r8+r9]
        shr     eax, 1
        mov     ecx, [rdi+rax*4]
        mov     r10d, r8d
        mov     r11d, r9d
.larger:
        cmp     [rdi+r10*4], ecx
        jle     .smaller
        inc     r10d
        jmp     .larger
.smaller:
        cmp     [rdi+r11*4], ecx
        jge     .both
        dec     r11d
        jmp     .smaller
.both:
        cmp     r10d, r11d
        jg      .parted
        mov     eax, [rdi+r10*4]
        mov     esi, [rdi+r11*4]
        mov     [rdi+r10*4], esi
        mov     [rdi+r11*4], eax
        inc     r10d
        dec     r11d
        cmp     r10d, r11d
        jle     .larger
.parted:                                ; r8..r11 are not smaller than r10..r9
        cmp     edx, r11d
        jg      .right
        mov     r9d, r11d
        jmp     .part
.right:
        cmp     edx, r10d
        jl      .found
        mov     r8d, r10d
        jmp     .part
.found:
        mov     eax, [rdi+rdx*4]
        ret
