; ======================================================================
; deepseek4.asm - DeepSeek 4: attention to the last tokens as they are, and
;                 to all of the text in a compressed form
;
; The key of a token is its value, too, and all heads share it.  In most
; layers some tokens (4 or 128) are melted into one cell, which looks like
; the key of a token: a mean in which every float has weights of its own.
; Those cells stand in the cache behind the ring of the last tokens.
; Where a cell has only 4 tokens it also gets a small key, and a token
; looks at the cells that an index finds with it (sparse.asm).
; ======================================================================

CELL_MOST       equ 128                 ; tokens of a cell

section .mbss
        alignb  8
d4_ratios_kv    resq 1                  ; tokens of a cell, for every layer
d4_base         resd 1                  ; how the layers with cells rotate
d4_groups       resd 1                  ; the results of so many groups of heads are made smaller first,
d4_rank         resd 1                  ;   to this many floats
d4_plain        resd 1                  ; 1 = queries have no norm
d4_hash         resd 1                  ; layers in which the token alone says which experts are asked
        alignb  8
d4_values       resq CELL_MOST          ; tokens that become a cell,
d4_scores       resq CELL_MOST          ;   and their weights before the softmax
        alignb  64
d4_line         resd CELL_MOST          ;   and those of one float

section CODE

; ---- settings ---------------------------------------------------------------------

su_deepseek4:
        call    sinkhorn_settings
        mov     eax, [hy_small]
        mov     [hy_read_add], eax
        SETFN   rc_head, hyper_head
        KEY_INT ".hash_layer_count", d4_hash
        KEY_ENTRY ".attention.compress_ratios", d4_ratios_kv
        call    cells_settings
        SETFN   rc_shape, shape_deepseek4
        SETFN   rc_attn, attn_deepseek4
        ret

cells_settings:                         ; what DeepSeek 4 and 4.1 have in common
        mov     dword [rc_limit_same], 1
        mov     dword [rc_clamp_act], ACT_CLAMPED_IN
        call    activation_limits
        cmp     dword [rc_gating], GATE_SOFTPLUS
        jne     not_supported
        KEY_FLT ".attention.compress_rope_freq_base", d4_base
        KEY_INT ".attention.output_group_count", d4_groups
        KEY_INT ".attention.output_lora_rank",   d4_rank
        call    tokens_settings
        mov     dword [idx_runs], REF(B_P, 128)
        cmp     dword [hp_swa], 0
        je      not_supported
        ret

; ---- what a layer is ----------------------------------------------------------------

shape_deepseek4:                        ; r15 = layer, r14d = its number
        mov     rdi, [d4_ratios_kv]
        mov     esi, r14d
        mov     edx, -1
        call    hp_layer
        test    eax, eax
        jz      .known
        cmp     eax, 4
        je      .known
        cmp     eax, 128
        jne     not_supported
.known:
        mov     [r15+LY.ratio], eax
        mov     [r15+LY.maker], r15
        call    cells_shape
        cmp     dword [r15+LY.ratio], 0
        je      .ret
        mov     ecx, [r15+LY.hk]        ; what goes into cells is kept until they are complete
        mov     eax, [r15+LY.ratio]
        call    .rows
        cmp     dword [r15+LY.ratio], 4
        jne     .small
        mov     eax, [n_ctx]
        shr     eax, 2
        cmp     eax, [idx_top]
        jbe     .small                  ; a token looks at all cells
        mov     dword [r15+LY.block], 1
        mov     eax, [idx_top]
        test    eax, eax
        jz      not_supported
        mov     [r15+LY.blocks], eax
        call    index_shape
        mov     ecx, [idx_size]
        mov     eax, 4
        call    .rows
.small:
.ret:
        ret
.rows:                                  ; eax = tokens of a cell, ecx = its floats
        cmp     eax, 4
        jne     .alone
        add     eax, eax                ; the tokens before are melted in, too, with numbers of their own
        add     ecx, ecx
.alone:
        imul    eax, ecx
        shl     rax, 3                  ; values, and what their weights are made from
        add     [r15+LY.state_bytes], rax
        ret

; r15 = layer; LY.ratio and LY.maker are known
cells_shape:
        mov     qword [r15+LY.state_bytes], 0
        mov     dword [r15+LY.block], 0
        mov     dword [r15+LY.follows], 0
        call    shape_std
        mov     dword [r15+LY.same], 1
        mov     eax, [hp_swa]
        mov     [r15+LY.window], eax
        cmp     dword [r15+LY.kv_heads], 1
        jne     not_supported
        mov     eax, [r15+LY.hk]
        cmp     eax, [r15+LY.hv]
        jne     not_supported
        test    eax, 15
        jnz     not_supported
        cmp     [hp_rot], eax
        ja      not_supported
        cmp     dword [hp_rot], 0
        je      not_supported
        ; the rotation: with cells everything has other angles
        xor     edi, edi
        mov     esi, [hp_rot]
        mov     edx, 1
        movss   xmm2, [f_one]
        movss   xmm0, [rope_base]
        cvtss2sd xmm0, xmm0
        movsd   xmm1, [m_one]
        xor     ecx, ecx
        cmp     dword [r15+LY.ratio], 0
        je      .angles
        movss   xmm0, [d4_base]
        cvtss2sd xmm0, xmm0
        movss   xmm1, [rope_scale]
        cvtss2sd xmm1, xmm1
        mov     ecx, [rope_yarn]
.angles:
        call    rope_kind
        mov     [r15+LY.rope], rax
        ; groups of heads
        mov     eax, [r15+LY.heads]
        mov     ecx, [d4_groups]
        test    ecx, ecx
        jz      not_supported
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     not_supported
        mov     eax, [d4_rank]
        test    eax, 15
        jnz     not_supported
        dec     eax
        cmp     eax, 1 << 16
        ja      not_supported
        mov     rax, [r15+S_OUT_A+SL.w] ; the rows of all groups may stand in one matrix
        test    rax, rax
        jz      .ret
        cmp     qword [rax+TN.ne2], 1
        jne     .ret
        mov     edx, [d4_rank]
        imul    rdx, rcx
        cmp     [rax+TN.ne1], rdx
        jne     .ret
        mov     [rax+TN.ne2], rcx
        mov     edx, [d4_rank]
        mov     [rax+TN.ne1], rdx
.ret:
        ret

index_shape:                            ; r15 = a layer with an index: its small keys and queries
        call    blocks_shape.sizes
        mov     rax, [r15+LY.rope]      ; they turn like the others
        mov     [idx_rope], rax
        mov     eax, [idx_size]
        sub     eax, [hp_rot]
        jb      not_supported
        mov     [idx_turn], eax
        mov     rax, [r15+S_Q_A+SL.w]
        test    rax, rax
        jz      not_supported
        mov     eax, [rax+TN.ne1]       ; the small queries go behind the vector they are made from
        cmp     eax, 1 << 16
        ja      not_supported
        add     eax, 15
        and     eax, -16
        add     eax, REF(B_C, 0)
        mov     [idx_at], eax
        ret

; ---- the plan of attention -------------------------------------------------------------

attn_deepseek4:                         ; esi = input, edx = result
        SAVE    rbx, rbp, r12, r13
        mov     [at_in], esi
        mov     [at_out], edx
        call    attn_sizes
        UNUSED  S_EXP_BIAS_VL           ; (for pictures)
        mov     eax, [at_kp]
        mov     [at_vp], eax
        mov     r12d, [r15+LY.hk]
        mov     esi, [at_in]
        mov     edx, [hp_embd]
        call    g_begin
        HAS     S_Q_A, .no_vector
        mov     rax, [r15+S_Q_A+SL.w]
        mov     r13d, [rax+TN.ne1]
        GSLOT   S_Q_A, REF(B_C, 0), r13d
        GSLOT   S_ATTN_KV, [at_kp], r12d
        mov     ebx, r12d               ; floats of a token for its cell
        mov     ebp, [idx_size]         ;   and for the small key of that
        cmp     dword [r15+LY.ratio], 0
        je      .no_cells
        cmp     dword [r15+LY.ratio], 4
        jne     .wide
        add     ebx, ebx
        add     ebp, ebp
.wide:
        GSLOT   S_COMP_KV, REF(B_W, 0), ebx
        lea     esi, [rbx+REF(B_W, 0)]
        GSLOT   S_COMP_GATE, esi, ebx
        cmp     dword [r15+LY.block], 0
        je      .no_index
        lea     esi, [rbx*2+REF(B_W, 0)]
        GSLOT   S_IDXC_KV, esi, ebp
        lea     esi, [rbx*2+rbp+REF(B_W, 0)]
        GSLOT   S_IDXC_GATE, esi, ebp
        IDX_KEY esi
        add     esi, [idx_size]
        GSLOT   S_IDX_PROJ, esi, [idx_heads]
        jmp     .no_cells
.no_index:
        UNUSED  S_IDXC_KV, S_IDXC_GATE, S_IDXC_APE, S_IDXC_NORM, S_IDX_PROJ, S_IDX_QB
.no_cells:
        call    g_run
        call    cells_queries
        cmp     dword [r15+LY.ratio], 0
        je      .looks
        lea     rdi, [r15+S_COMP_APE]
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        mov     ecx, r12d
        mov     r8, [r15+S_COMP_NORM+SL.w]
        call    e_cells
        cmp     dword [r15+LY.block], 0
        je      .looks
        lea     rdi, [r15+S_IDXC_APE]
        lea     esi, [rbx*2+REF(B_W, 0)]
        mov     edx, ebp
        mov     ecx, [idx_size]
        mov     r8, [r15+S_IDXC_NORM+SL.w]
        call    e_cells
        mov     dword [rax+OP.j], 1
        mov     ecx, ebx                ; behind the tokens for the cells
        imul    ecx, [r15+LY.ratio]
        shl     ecx, 4
        mov     [rax+OP.i], ecx
.looks:
        call    cells_look
        RESTORE rbx, rbp, r12, r13
        ret
.no_vector:
        lea     rdi, [r15+S_Q_A]
        jmp     slot_missing

; The vector for the queries is in B_C (r13d floats), the key of the token at [at_kp]: queries of all heads
; and of the index, rotations, and the key goes into the cache
cells_queries:
        HAS     S_Q_A_NORM, .no_norm
        NORM    S_Q_A_NORM, REF(B_C, 0), REF(B_C, 0), r13d
.no_norm:
        mov     esi, REF(B_C, 0)
        mov     edx, r13d
        call    g_begin
        mov     ecx, [r15+LY.heads]
        imul    ecx, [r15+LY.hk]
        GSLOT   S_Q_B, REF(B_Q, 0), ecx
        cmp     dword [r15+LY.block], 0
        je      .run
        cmp     dword [r15+LY.follows], 0
        jne     .run
        mov     ecx, [idx_heads]
        imul    ecx, [idx_size]
        GSLOT   S_IDX_QB, [idx_at], ecx
.run:
        call    g_run
        cmp     dword [d4_plain], 0
        jne     .queries
        QHEADS                          ; every query by itself, without weights
        mov     edx, esi
        xor     edi, edi
        call    e_norm
.queries:
        NORM    S_KV_A_NORM, [at_kp], [at_kp], [r15+LY.hk]
        QHEADS
        call    e_end_rope
        KHEADS
        call    e_end_rope
        lea     rdi, [c_store]
        mov     esi, [at_kp]
        xor     edx, edx
        mov     ecx, [r15+LY.hkp]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        jmp     plan_keeps

; The last floats of heads rotate.  esi = the first head, r8d = heads, r9d = floats of one -> rax = the operation
e_end_rope:
        lea     rdi, [c_rope]
e_end_turn:                             ;   (rdi = what turns them)
        mov     ecx, [hp_rot]
        add     esi, [r15+LY.hk]
        sub     esi, ecx
        xor     edx, edx
        call    col_op
        mov     rcx, [r15+LY.rope]
        mov     [rax+OP.p], rcx
        ret

; Tokens melt into cells.  esi = floats of a token, edx of them, and as many from which their weights are made;
; rdi = slot with numbers for each place in a cell, or 0;  r8 = TN of the norm, ecx = floats of a cell
; -> rax = the operation
e_cells:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, r8
        mov     ebp, esi
        mov     r12d, edx
        mov     r13d, ecx
        cmp     edx, [wide_x]
        jbe     .room
        mov     [wide_x], edx
.room:
        test    rdi, rdi
        jz      .no_places
        mov     rdx, [rdi+SL.w]
        test    rdx, rdx
        jz      slot_missing
        push    rdx
        mov     rdi, rdx
        mov     esi, r12d
        mov     edx, [r15+LY.ratio]
        call    tn_check
        lea     rdi, [c_places]
        lea     esi, [rbp+r12]
        xor     edx, edx
        mov     ecx, r12d
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     qword [rax+OP.p]
        mov     ecx, [r15+LY.ratio]
        mov     [rax+OP.i], ecx
.no_places:
        lea     rdi, [b_cells]
        call    wait_op
        mov     [rax+OP.from], ebp
        lea     ecx, [rbp+r12]
        mov     [rax+OP.to], ecx
        mov     [rax+OP.p], r15
        mov     [rax+OP.n], r13d
        mov     [rax+OP.m], r12d
        mov     ecx, [rc_eps]
        mov     [rax+OP.f], ecx
        mov     rdi, rbx
        mov     rbx, rax
        test    rdi, rdi
        jz      not_supported
        mov     esi, r13d
        call    vec_data
        mov     [rbx+OP.q], rax
        call    plan_keeps
        mov     rax, rbx
        RESTORE rbx, rbp, r12, r13
        ret

; Attention itself, and the way back to the size of the embedding
cells_look:
        SAVE    rbx, r12
        lea     rdi, [c_query]
        mov     esi, REF(B_Q, 0)
        xor     edx, edx
        mov     ecx, [r15+LY.hkp]
        mov     r8d, [r15+LY.heads]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        mov     edi, (1 << B_X) | (1 << B_T) | (1 << B_Q) | (1 << B_P) | (1 << B_C)
        call    layer_crop
        cmp     dword [r15+LY.block], 0
        je      .chosen
        call    blocks_choose
.chosen:
        lea     rdi, [c_cells]
        mov     esi, REF(B_R, 0)
        xor     edx, edx
        mov     ecx, 8
        cmp     dword [r15+LY.block], 0
        je      .list
        mov     edx, [idx_runs]
        mov     ecx, [r15+LY.blocks]
        lea     ecx, [rcx*2+8]          ; two numbers, and two for every run
.list:
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r15
        mov     rax, [r15+S_SINKS+SL.w]
        test    rax, rax
        jz      .no_sinks
        mov     rdi, rax
        mov     esi, [r15+LY.heads]
        xor     edx, edx
        push    rax
        call    tn_check
        pop     rax
        cmp     dword [rax+TN.type], T_F32
        jne     ffn_dense.odd
.no_sinks:
        lea     rdi, [b_attn]
        call    wait_op
        mov     dword [rax+OP.to], REF(B_A, 0)
        mov     dword [rax+OP.from], REF(B_Q, 0)
        mov     [rax+OP.p], r15
        mov     dword [rax+OP.i], REF(B_R, 0)
        mov     esi, REF(B_A, 0)
        mov     ecx, [r15+LY.hvp]
        imul    ecx, [r15+LY.heads]
        call    buf_use
        QHEADS                          ; what came out is turned back
        mov     esi, REF(B_A, 0)
        lea     rdi, [c_rope_back]
        call    e_end_turn
        mov     eax, [r15+LY.heads]
        imul    eax, [r15+LY.hk]
        xor     edx, edx
        mov     r11d, [d4_groups]
        div     r11d
        mov     ecx, eax
        mov     r8d, eax
        mov     r9d, [d4_rank]
        mov     r10d, r9d
        lea     rdi, [r15+S_OUT_A]
        mov     esi, REF(B_W, 0)
        mov     edx, REF(B_A, 0)
        call    e_some_mul
        mov     esi, REF(B_W, 0)
        mov     edx, [d4_rank]
        imul    edx, [d4_groups]
        call    g_begin
        GSLOT   S_OUT_B, [at_out], [hp_embd]
        call    g_run
        RESTORE rbx, r12
        ret

; ---- operations -------------------------------------------------------------------------

c_places:                               ; a += the row of the matrix p for the place of the token among i of them
        AT      r12, to
        mov     eax, [d_pos]
        add     eax, [d_first]
        add     eax, ebx
        xor     edx, edx
        div     dword [r15+OP.i]
        mov     esi, edx
        mov     rdi, [r15+OP.p]
        mov     eax, [wide_x]           ; the scratch memory has room for ROW_GROUP times so many floats
        lea     rdx, [r14+rax*4+63]
        and     rdx, -64
        push    rdx
        call    tensor_row
        pop     rsi
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        jmp     [k_addto]

c_rope_back:                            ; like c_rope, the other way round
        mov     rsi, [r15+OP.p]
        mov     rax, [rsi+RC.stride]
        mov     ecx, [d_first]
        add     ecx, ebx
        imul    rax, rcx
        add     rax, [rsi+RC.tab]
        mov     edx, [rsi+RC.n]         ; cosines,
        cmp     dword [rsi+RC.adj], 0
        jne     .sizes
        shr     edx, 1
.sizes:
        lea     r8d, [rdx*2]            ;   and sines
        xor     ecx, ecx
.copy:
        mov     esi, [rax+rcx*4]
        cmp     ecx, edx
        jb      .kept
        xor     esi, 0x80000000
.kept:
        mov     [r14+rcx*4], esi
        inc     ecx
        cmp     ecx, r8d
        jb      .copy
        AT      r12, to
        mov     r13, r14
        mov     ebp, [r15+OP.m]
        jmp     c_rope.head

; Every cell that this batch completes: p = the layer, n = its floats, b = m floats of a token, a = as many from
; which their weights are made.  With m = 2n the tokens of the cell before count, too: with the first half, the
; tokens of the cell itself with the second.  Then a norm (q, f) and the rotation of the first token.
; i = where the tokens of cells that are not complete are kept, in the state of the layer;
; j = 1: they are small keys for the index;  step = where a cell goes before it rotates, to its last token (or 0)
b_cells:
        SAVE    r12, r13, r14
        mov     r14, [r15+OP.p]
        cmp     dword [r15+OP.step], 0
        je      .begin
        xor     ebx, ebx
.clear:
        AT      rdi, step
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        inc     ebx
        cmp     ebx, [d_cols]
        jb      .clear
.begin:
        mov     eax, [d_pos]
        xor     edx, edx
        div     dword [r14+LY.ratio]
        mov     r12d, eax               ; the cell
.cell:
        lea     eax, [r12+1]
        imul    eax, [r14+LY.ratio]
        mov     ecx, [d_pos]
        add     ecx, [d_cols]
        cmp     eax, ecx
        ja      .keep
        xor     r13d, r13d              ; its tokens
        mov     ebx, r12d
        imul    ebx, [r14+LY.ratio]
        test    ebx, ebx
        jz      .first
        mov     eax, [r15+OP.m]
        cmp     eax, [r15+OP.n]
        je      .first
        sub     ebx, [r14+LY.ratio]
        xor     ebp, ebp
        call    .tokens
.first:
        mov     ebp, [r15+OP.m]
        sub     ebp, [r15+OP.n]
        call    .tokens
        cmp     r13d, 1
        jne     .several
        mov     rsi, [d4_values]
        mov     rdi, [scr_base]
        mov     ecx, [r15+OP.n]
        rep     movsd
        jmp     .melted
.several:
        mov     rdi, [scr_base]
        xor     ecx, ecx
        lea     r9, [d4_scores]
        lea     r10, [d4_values]
.float:
        push    rcx
        push    rdi
        lea     rdi, [d4_line]
        xor     edx, edx
.gather:
        mov     rax, [r9+rdx*8]
        mov     eax, [rax+rcx*4]
        mov     [rdi+rdx*4], eax
        inc     edx
        cmp     edx, r13d
        jb      .gather
        mov     esi, r13d
        call    [k_softmax]
        pop     rdi
        pop     rcx
        lea     rsi, [d4_line]
        lea     r9, [d4_scores]
        lea     r10, [d4_values]
        xorps   xmm0, xmm0
        xor     edx, edx
.mean:
        mov     rax, [r10+rdx*8]
        movss   xmm1, [rax+rcx*4]
        mulss   xmm1, [rsi+rdx*4]
        addss   xmm0, xmm1
        inc     edx
        cmp     edx, r13d
        jb      .mean
        movss   [rdi+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .float
.melted:
        mov     rdi, [scr_base]
        mov     rsi, rdi
        mov     rdx, [r15+OP.q]
        mov     ecx, [r15+OP.n]
        movss   xmm0, [r15+OP.f]
        call    [k_rmsnorm]
        cmp     dword [r15+OP.step], 0
        je      .stored
        lea     ebx, [r12+1]
        imul    ebx, [r14+LY.ratio]
        dec     ebx
        sub     ebx, [d_pos]
        AT      rdi, step
        mov     rsi, [scr_base]
        mov     ecx, [r15+OP.n]
        rep     movsd
.stored:
        mov     esi, r12d
        call    cell_done
        inc     r12d
        jmp     .cell
.keep:                                  ; the tokens for the next cells
        mov     ecx, [r14+LY.ratio]
        cmp     ecx, 1
        je      .done
        mov     eax, [r15+OP.m]
        cmp     eax, [r15+OP.n]
        je      .short
        add     ecx, ecx
.short:
        mov     ebx, [d_pos]
        add     ebx, [d_cols]
        sub     ebx, ecx
        cmp     ebx, [d_pos]
        jge     .token
        mov     ebx, [d_pos]
.token:
        mov     eax, [d_pos]
        add     eax, [d_cols]
        cmp     ebx, eax
        jae     .done
        call    .place
        push    rax
        push    rdx
        call    .kept
        pop     r8
        pop     rsi
        mov     rdi, rax
        mov     ecx, [r15+OP.m]
        rep     movsd
        mov     rsi, r8
        mov     ecx, [r15+OP.m]
        rep     movsd
        inc     ebx
        jmp     .token
.done:
        RESTORE r12, r13, r14
        ret
.tokens:                                ; LY.ratio tokens from position ebx on, their floats from ebp on: r13d counts them
        call    .place
        lea     rax, [rax+rbp*4]
        lea     rdx, [rdx+rbp*4]
        lea     rcx, [d4_values]
        mov     [rcx+r13*8], rax
        lea     rcx, [d4_scores]
        mov     [rcx+r13*8], rdx
        inc     r13d
        inc     ebx
        mov     eax, ebx
        xor     edx, edx
        div     dword [r14+LY.ratio]
        test    edx, edx
        jnz     .tokens
        ret
.place:                                 ; ebx = position -> rax = its floats, rdx = what their weights are made from
        cmp     ebx, [d_pos]
        jb      .kept
        push    rbx
        sub     ebx, [d_pos]
        AT      rdx, to
        push    rdx
        AT      rax, from
        pop     rdx
        pop     rbx
        ret
.kept:                                  ; the same in the state of the layer
        mov     ecx, [r14+LY.ratio]
        mov     r8d, [r15+OP.m]
        cmp     r8d, [r15+OP.n]
        je      .ring
        add     ecx, ecx
.ring:
        mov     eax, ebx
        xor     edx, edx
        div     ecx
        shl     r8, 2
        lea     rax, [r8*2]
        imul    rax, rdx
        mov     ecx, [r15+OP.i]
        add     rax, rcx
        add     rax, [r14+LY.state]
        lea     rdx, [rax+r8]
        ret

; The cell esi of the layer r14 is at [scr_base], OP.n floats: it rotates, and is stored
cell_done:
        SAVE    rbx, r12
        mov     r12d, esi
        mov     eax, [r15+OP.n]
        mov     rdx, [scr_base]
        lea     rbx, [rdx+rax*4]
        mov     rdi, [r14+LY.rope]
        imul    esi, [r14+LY.ratio]
        mov     rdx, rbx
        call    rope_row
        mov     r8, [r14+LY.rope]
        mov     eax, [r8+RC.n]
        shl     eax, 2
        mov     rdi, rbx
        sub     rdi, rax
        mov     rsi, rbx
        call    rope_turn
        mov     rsi, [scr_base]
        mov     ecx, [r15+OP.n]
        cmp     dword [r15+OP.j], 0
        jne     .index
        mov     edi, [r14+LY.ring]
        add     edi, r12d
        mov     eax, [r14+LY.kcell]
        imul    rdi, rax
        add     rdi, [r14+LY.kcache]
        cmp     dword [kc_exact], 0
        jne     .floats
        call    [k_store_b]
        jmp     .stored
.index:
        mov     edi, r12d
        imul    rdi, rcx
        shl     rdi, 2
        add     rdi, [r14+LY.pool]
.floats:
        rep     movsd
.stored:
        RESTORE rbx, r12
        ret

; The list of cells for job_attention: b = what c_choose has found (none: all), p = the layer.  First the cells made
; of several tokens, then the last tokens
c_cells:
        mov     rbp, [r15+OP.p]
        AT      r12, to
        lea     rdi, [r12+8]            ; next run
        xor     r8d, r8d                ; cells
        mov     eax, [d_pos]
        add     eax, [d_first]
        lea     r9d, [rax+rbx]          ; position of the token
        mov     rcx, [rbp+LY.maker]
        mov     r10d, [rbp+LY.ratio]
        test    r10d, r10d
        jz      .tokens
        mov     r13d, [rcx+LY.ring]     ; where the first of them is, seen from the cache of this layer
        cmp     rcx, rbp
        je      .own
        mov     rax, [rcx+LY.kcache]
        sub     rax, [rbp+LY.kcache]
        cqo
        mov     esi, [rbp+LY.kcell]
        idiv    rsi
        add     r13d, eax
.own:
        lea     eax, [r9+1]
        xor     edx, edx
        div     r10d
        cmp     dword [r15+OP.from], 0
        jne     .chosen
        test    eax, eax
        jz      .tokens
        mov     [rdi], r13d
        mov     [rdi+4], eax
        add     rdi, 8
        mov     r8d, eax
        jmp     .tokens
.chosen:
        push    r9
        AT      rsi, from
        pop     r9
        xor     r8d, r8d
        mov     ecx, [rsi]
.run:
        add     rsi, 8
        mov     edx, [rsi+4]
        test    edx, edx
        jz      .next
        mov     eax, [rsi]
        add     eax, r13d
        mov     [rdi], eax
        mov     [rdi+4], edx
        add     rdi, 8
        add     r8d, edx
.next:
        dec     ecx
        jnz     .run
.tokens:
        xor     eax, eax                ; the first token of the window
        mov     ecx, r9d
        sub     ecx, [rbp+LY.window]
        inc     ecx
        cmovns  eax, ecx
        mov     ecx, r9d
        sub     ecx, eax
        inc     ecx                     ; so many
        add     r8d, ecx
        xor     edx, edx
        mov     esi, [rbp+LY.ring]
        div     esi
        sub     esi, edx                ; cells until the ring wraps around
        cmp     esi, ecx
        cmova   esi, ecx
        mov     [rdi], edx
        mov     [rdi+4], esi
        add     rdi, 8
        sub     ecx, esi
        jz      .listed
        mov     dword [rdi], 0
        mov     [rdi+4], ecx
        add     rdi, 8
.listed:
        mov     [r12+4], r8d
        lea     rax, [rdi-8]
        sub     rax, r12
        shr     eax, 3
        mov     [r12], eax
        ret

; ---- experts that the token chooses ---------------------------------------------------------

; rax = the operation that would choose the experts, ebp of them: in the first layers a table does it -> rax
hash_route:
        cmp     r14d, [d4_hash]
        jae     .ret
        SAVE    rbx, r12, r13
        mov     rbx, rax
        mov     rdi, [r15+S_TID2EID+SL.w]
        test    rdi, rdi
        jnz     .there
        lea     rdi, [r15+S_TID2EID]
        jmp     slot_missing
.there:
        mov     dword [rdi+TN.used], 1
        cmp     dword [rdi+TN.type], T_I32
        jne     tn_check.type
        cmp     [rdi+TN.ne0], rbp
        jne     tn_check.size
        mov     rax, [model_slots + G_EMBD + SL.w]
        mov     rcx, [rax+TN.ne1]
        cmp     [rdi+TN.ne1], rcx
        jne     tn_check.size
        cmp     dword [rbx+OP.g], 1
        ja      not_supported
        mov     rdx, [rdi+TN.data]
        imul    rcx, rbp
        mov     eax, [rbx+OP.n]
.expert:
        cmp     [rdx+rcx*4-4], eax
        jae     tn_check.size
        dec     rcx
        jnz     .expert
        mov     [rbx+OP.p], rdx
        lea     rax, [c_route_token]
        mov     [rbx+OP.fn], rax
        mov     rax, rbx
        RESTORE rbx, r12, r13
.ret:
        ret

c_route_token:                          ; like c_route, p = m numbers of experts for every token
        AT      r12, to
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        call    [k_softplus]
        mov     r13d, [moe_row]
        imul    r13d, ebx
        shl     r13, 2
        mov     rbp, r13
        add     r13, [moe_sel]
        add     rbp, [moe_w]
        mov     rax, [d_tokens]
        mov     ecx, [d_first]
        add     ecx, ebx
        mov     eax, [rax+rcx*4]
        mov     ecx, [r15+OP.m]
        imul    rax, rcx
        shl     rax, 2
        add     rax, [r15+OP.p]
        xor     ecx, ecx
.expert:
        mov     edx, [rax+rcx*4]
        mov     [r13+rcx*4], edx
        sqrtss  xmm0, [r12+rdx*4]
        movss   [rbp+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.m]
        jb      .expert
        jmp     c_route.weighted
