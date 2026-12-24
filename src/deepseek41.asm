; ======================================================================
; deepseek41.asm - DeepSeek 4.1: like DeepSeek 4, but a few layers make
;                  the cells (of 1 or 2 tokens) that those after them look
;                  at, too, and the choice of an index counts for several
;                  layers.  One layer chooses blocks of cells, and the later
;                  indexes only search in these.  What is read from the
;                  streams was decided one part earlier.  Some layers look
;                  up the last tokens in a table (engram.asm)
; ======================================================================

section .mbss
        alignb  8
d41_makers_kv   resq 1                  ; the layers that make cells,
d41_index_kv    resq 1                  ;   and those with an index
d41_maker       resq 1                  ; the last ones so far, or 0
d41_index       resq 1
cand_source     resq 1                  ; the layer that chooses blocks of cells, or 0
cand_layer      resd 1                  ;   its number, or -1
cand_top        resd 1                  ; so many of them,
cand_size       resd 1                  ;   and their cells
cand_at         resd 1                  ; where a token has a bit for every block

section CODE

su_deepseek41:
        call    sinkhorn_settings
        mov     eax, [hy_small]
        mov     [hy_read_add], eax
        KEY_ENTRY ".attention.compress_ratios",       d4_ratios_kv
        KEY_ENTRY ".attention.kv_source_layers",      d41_makers_kv
        KEY_ENTRY ".attention.indexer.source_layers", d41_index_kv
        call    cells_settings
        mov     dword [d4_plain], 1
        cmp     dword [idx_top], 0
        je      not_supported
        KEY_INT ".attention.indexer.candidate_source_layer", cand_layer, -1
        cmp     dword [cand_layer], 0
        jl      .all
        KEY_INT ".attention.indexer.candidate_top_k_blocks", cand_top
        KEY_INT ".attention.indexer.candidate_block_size",   cand_size
        mov     eax, [cand_top]
        dec     eax
        cmp     eax, 1 << 24
        jae     not_supported
        mov     eax, [cand_size]
        dec     eax
        cmp     eax, 1 << 24
        jae     not_supported
.all:
        xor     edx, edx
        mov     rdi, [hp_used_kv]
        xor     esi, esi
        call    hp_layer
        cmp     eax, 1
        jne     .several
        mov     dword [rc_moe_norm], 0  ; the weight of one expert stays as it is
.several:
        call    engram_settings
        SETFN   rc_shape, shape_deepseek41
        SETFN   rc_attn, attn_deepseek41
        SETFN   rc_layer, layer_deepseek41
        SETFN   rc_head, head_deepseek41
        ret

in_list:                                ; rdi = entry, esi = number -> eax = 1: it is in the list
        SAVE    rbx, rbp, r12
        xor     eax, eax
        test    rdi, rdi
        jz      .ret
        cmp     dword [rdi+KV.type], GV_ARR
        jne     not_supported
        mov     rbx, rdi
        mov     ebp, esi
        xor     r12d, r12d
.next:
        xor     eax, eax
        mov     rcx, [rbx+KV.val]
        cmp     [rcx+4], r12
        jbe     .ret
        mov     rdi, rbx
        mov     esi, r12d
        xor     edx, edx
        call    hp_layer
        inc     r12d
        cmp     eax, ebp
        jne     .next
        mov     eax, 1
.ret:
        RESTORE rbx, rbp, r12
        ret

shape_deepseek41:                       ; r15 = layer, r14d = its number
        SAVE    rbx, r12
        test    r14d, r14d
        jnz     .later
        xor     eax, eax
        mov     [d41_maker], rax
        mov     [d41_index], rax
        mov     [cand_source], rax
.later:
        mov     rdi, [d4_ratios_kv]
        mov     esi, r14d
        mov     edx, -1
        call    hp_layer
        cmp     eax, 2
        ja      not_supported
        mov     [r15+LY.ratio], eax
        mov     rdi, [d41_makers_kv]
        mov     esi, r14d
        call    in_list
        mov     ebx, eax
        test    eax, eax
        jz      .not_maker
        mov     [d41_maker], r15
.not_maker:
        mov     rdi, [d41_index_kv]
        mov     esi, r14d
        call    in_list
        mov     r12d, eax
        test    eax, eax
        jz      .not_index
        mov     [d41_index], r15
.not_index:
        mov     rax, [d41_maker]
        cmp     dword [r15+LY.ratio], 0
        jne     .cells
        or      ebx, r12d
        jnz     not_supported
        xor     eax, eax
.cells:
        mov     [r15+LY.maker], rax
        call    cells_shape
        mov     ecx, [r15+LY.ratio]
        test    ecx, ecx
        jz      .ret
        mov     rax, [r15+LY.maker]     ; those it looks at were made before, and so was the choice
        mov     rdx, [d41_index]
        test    rax, rax
        jz      not_supported
        cmp     rdx, rax
        jb      not_supported
        cmp     [rax+LY.ratio], ecx
        jne     not_supported
        cmp     [rdx+LY.ratio], ecx
        jne     not_supported
        mov     edx, [rax+LY.kcell]     ; (one cache is a multiple of cells away from the other)
        cmp     [r15+LY.kcell], edx
        jne     not_supported
        test    ebx, ebx
        jz      .kept
        cmp     ecx, 1
        je      .kept
        mov     eax, [r15+LY.hk]
        imul    eax, ecx
        shl     rax, 3
        mov     [r15+LY.state_bytes], rax
.kept:
        mov     eax, [n_ctx]
        xor     edx, edx
        div     ecx
        mov     ebx, eax                ; the most cells there can be
        cmp     r14d, [cand_layer]
        jne     .not_source
        test    r12d, r12d
        jz      not_supported
        mov     [cand_source], r15
.not_source:
        cmp     ebx, [idx_top]
        jbe     .ret                    ; a token looks at all of them
        mov     dword [r15+LY.block], 1
        mov     eax, [idx_top]
        mov     [r15+LY.blocks], eax
        test    r12d, r12d
        jnz     .index
        mov     dword [r15+LY.follows], 1
        jmp     .ret
.index:
        call    index_shape
        cmp     qword [cand_source], 0
        je      .ret
        mov     rax, [cand_source]
        mov     ecx, [r15+LY.ratio]
        cmp     [rax+LY.ratio], ecx
        jne     not_supported
        mov     eax, [cand_top]         ; the blocks have as many cells as the index chooses, even if the last one
        dec     eax                     ;   has only one
        mov     ecx, [cand_size]
        imul    rax, rcx
        inc     rax
        mov     ecx, [idx_top]
        cmp     rax, rcx
        jb      not_supported
        mov     eax, [idx_top]          ; the bits stand behind the runs of cells
        lea     eax, [rax*2+4+15]
        and     eax, -16
        add     eax, [idx_runs]
        mov     [cand_at], eax
.ret:
        RESTORE rbx, r12
        ret

; ---- the plan -------------------------------------------------------------------------------

layer_deepseek41:
        call    engram_module
        test    eax, eax
        js      .no_table
        call    engram_deepseek41
.no_table:
        lea     rdi, [r15+S_ATTN_NORM]
        test    r14d, r14d
        jnz     .streams
        mov     esi, REF(B_T, 0)        ; the first one reads the first stream,
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        jmp     .read
.streams:                               ;   the others what feed forward before them has decided
        call    hyper_again
.read:
        lea     rdi, [r15+S_HCA_FN]
        call    .numbers
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_attn]
        call    hyper_write
        lea     rdi, [r15+S_FFN_NORM]
        call    hyper_again
        lea     rdi, [r15+S_HCF_FN]
        call    .numbers
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_ffn]
        jmp     hyper_write
.numbers:
        mov     esi, [hy_raw]
        mov     edx, [hy_factors]
        jmp     hyper_numbers

head_deepseek41:
        lea     rdi, [model_slots + G_OUT_NORM]
hyper_again:                            ; B_T = norm (slot rdi) of the sum of streams that the last hyper_numbers says
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, REF(B_T, 0)
        mov     edx, REF(B_P, HY_READ)
        xor     eax, eax
        jmp     hyper_sum

engram_deepseek41:                      ; eax = number of the table's part: the streams += what is found there
        SAVE    rbx
        mov     esi, REF(B_W, 0)
        call    e_engram
        mov     esi, REF(B_W, 0)
        mov     edx, [en_heads]
        imul    edx, [en_row]
        call    g_begin
        mov     ebx, [hc_wide]          ; a key for every stream, and a value
        mov     edx, ebx
        add     edx, [hp_embd]
        GSLOT   S_ENGRAM_KV, REF(B_S, 0), edx
        call    g_run
        lea     rdi, [r15+S_ENGRAM_GATE]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_S, 0)
        call    engram_fit
        lea     rdi, [c_ple]
        mov     esi, REF(B_G, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        xor     r9d, r9d
        call    col_op
        lea     ecx, [rbx+REF(B_S, 0)]
        mov     [rax+OP.i], ecx
        mov     dword [rax+OP.j], 1
        cvtsi2ss xmm1, dword [hp_embd]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        movss   [rax+OP.f], xmm0
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_G, 0)
        mov     ecx, ebx
        RESTORE rbx
        jmp     e_add

attn_deepseek41:                        ; esi = input, edx = result
        SAVE    rbx, r12, r13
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
        lea     rdi, [r15+S_Q_A]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     r13d, [rax+TN.ne1]
        GSLOT   S_Q_A, REF(B_C, 0), r13d
        GSLOT   S_ATTN_KV, [at_kp], r12d
        xor     ebx, ebx
        cmp     [r15+LY.maker], r15     ; does it make cells?
        jne     .no_cells
        inc     ebx
        GSLOT   S_COMP_KV, REF(B_W, 0), r12d
        cmp     dword [r15+LY.ratio], 1
        je      .no_cells
        lea     esi, [r12+REF(B_W, 0)]
        GSLOT   S_COMP_GATE, esi, r12d
.no_cells:
        cmp     dword [r15+LY.block], 0
        je      .no_index
        cmp     dword [r15+LY.follows], 0
        jne     .index_known
        IDX_KEY esi
        add     esi, [idx_size]
        GSLOT   S_IDX_PROJ, esi, [idx_heads]
        jmp     .index_known
.no_index:
        UNUSED  S_IDX_PROJ, S_IDX_QB, S_IDX_KA, S_IDX_K_NORM
.index_known:
        call    g_run
        call    cells_queries
        test    ebx, ebx
        jz      .looks
        xor     edi, edi
        mov     esi, REF(B_W, 0)
        mov     edx, r12d
        mov     ecx, r12d
        mov     r8, [r15+S_COMP_NORM+SL.w]
        call    e_cells
        cmp     dword [r15+LY.block], 0
        je      .looks
        mov     dword [rax+OP.step], REF(B_S, 0)        ; the small keys are made from cells that do not rotate yet
        mov     esi, REF(B_S, 0)
        mov     ecx, r12d
        call    buf_use
        mov     esi, REF(B_S, 0)
        mov     edx, r12d
        call    g_begin
        IDX_KEY esi
        GSLOT   S_IDX_KA, esi, [idx_size]
        call    g_run
        IDX_KEY esi
        mov     edx, esi
        lea     rdi, [r15+S_IDX_K_NORM]
        mov     ecx, [idx_size]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        lea     rdi, [b_cell_keys]
        call    wait_op
        IDX_KEY ecx
        mov     [rax+OP.from], ecx
        mov     [rax+OP.p], r15
        mov     ecx, [idx_size]
        mov     [rax+OP.n], ecx
        mov     dword [rax+OP.j], 1
        call    plan_keeps
.looks:
        call    cells_look
        RESTORE rbx, r12, r13
        ret

; ---- operations -------------------------------------------------------------------------------

; The small keys of the cells that this batch completes are at b, n floats, with the last token of each: they rotate
; and are kept.  p = the layer, j = 1
b_cell_keys:
        SAVE    r12, r13, r14
        mov     r14, [r15+OP.p]
        mov     eax, [d_pos]
        xor     edx, edx
        div     dword [r14+LY.ratio]
        mov     r12d, eax
.cell:
        lea     ebx, [r12+1]
        imul    ebx, [r14+LY.ratio]
        dec     ebx
        sub     ebx, [d_pos]
        cmp     ebx, [d_cols]
        jge     .done
        AT      rsi, from
        mov     rdi, [scr_base]
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     esi, r12d
        call    cell_done
        inc     r12d
        jmp     .cell
.done:
        RESTORE r12, r13, r14
        ret

; For c_choose: the layer rbp has the scores r14 for ebx cells.  The one that chooses blocks notes them for the token
; in column r8d, those after it forget all other cells.  A block is as good as its best cell, the last one is always
; chosen;  r9 = room for as many numbers.  Changes all registers but rbx, rbp, r12, r14, r15
candidates:
        cmp     rbp, [cand_source]
        jb      .ret
        push    r9
        push    rbx
        mov     ebx, r8d
        mov     eax, [cand_at]
        call    ref_at
        pop     rbx
        pop     r9
        mov     r13, rax                ; the bits
        lea     eax, [rbx-1]
        xor     edx, edx
        div     dword [cand_size]
        lea     r10d, [rax+1]           ; blocks
        cmp     rbp, [cand_source]
        jne     .only
        lea     ecx, [r10+31]
        shr     ecx, 5
        mov     rdi, r13
        mov     eax, -1                 ; all of them,
        rep     stosd
        cmp     r10d, [cand_top]
        jbe     .ret
        lea     ecx, [r10+31]           ;   or only the best
        shr     ecx, 5
        mov     rdi, r13
        xor     eax, eax
        rep     stosd
        push    r10
        xor     ecx, ecx
.note:
        call    .best
        mov     [r9+rcx*4], eax
        inc     ecx
        cmp     ecx, r10d
        jb      .note
        mov     rdi, r9
        mov     esi, r10d
        mov     edx, [cand_top]
        call    nth_largest
        pop     r10
        mov     r11d, eax               ; the lowest score that is chosen
        mov     edi, [cand_top]         ; how many blocks may have just that score
        xor     ecx, ecx
.count:
        call    .best
        cmp     eax, r11d
        setg    al
        movzx   eax, al
        sub     edi, eax
        inc     ecx
        cmp     ecx, r10d
        jb      .count
        xor     ecx, ecx
.block:
        call    .best
        cmp     eax, r11d
        jl      .skip
        jg      .take
        test    edi, edi
        jz      .skip
        dec     edi
.take:
        bts     dword [r13], ecx
.skip:
        inc     ecx
        cmp     ecx, r10d
        jb      .block
.ret:
        ret
.best:                                  ; -> eax = the best score of block ecx
        lea     eax, [rcx+1]
        cmp     eax, r10d
        mov     eax, 0x7FFFFFFF
        jae     .best_known
        mov     eax, ecx
        mov     r8d, [cand_size]
        imul    eax, r8d
        lea     rsi, [r14+rax*4]
        mov     eax, 0x80000000
.cell:
        mov     edx, [rsi]
        cmp     eax, edx
        cmovl   eax, edx
        add     rsi, 4
        dec     r8d
        jnz     .cell
.best_known:
        ret
.only:                                  ; the scores of cells in other blocks
        xor     ecx, ecx
        xor     edx, edx
.other:
        mov     eax, [cand_size]
        bt      dword [r13], edx
        jc      .stays
.forget:
        cmp     ecx, ebx
        jae     .ret
        mov     dword [r14+rcx*4], 0x80000000
        inc     ecx
        dec     eax
        jnz     .forget
        jmp     .other_next
.stays:
        add     ecx, eax
.other_next:
        inc     edx
        cmp     edx, r10d
        jb      .other
        ret
