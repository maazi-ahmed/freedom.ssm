; ======================================================================
; engine.asm - the memory for a calculation: buffers, caches, scratch
; ======================================================================

section .mbss
        alignb  8
logits          resq 1                  ; the scores after the last batch
n_ctx           resd 1
n_batch         resd 1
ctx_auto        resd 1                  ; 1 = n_ctx may be made smaller, to what fits
section .bss
        alignb  8
all_logits      resd 1                  ; keep the logits of every token of a batch
                resd 1
opt_kv          resq 1                  ; --kv f32 keeps the cache exact, for tests

section CODE

; Hands out rdi bytes at r12, rounded up to whole cache lines.
%macro CARVE 1
        mov     [%1], r12
        add     rdi, 63
        and     rdi, -64
        add     r12, rdi
%endmacro

engine_init:                            ; after model_load; n_ctx, n_batch, n_threads are set
        ; keys and values are kept as BF16, unless --kv says f32
        xor     eax, eax
        mov     rcx, [k_dots_b]
        mov     rdx, [k_wsum_b]
        mov     rdi, [opt_kv]
        test    rdi, rdi
        jz      .kv_unsaid
        cmp     dword [rdi], 'bf16'
        je      .kv_set
        cmp     dword [rdi], 'f32'      ; with the 0 at its end
        jne     .kv_bad
.kv_exact:
        inc     eax
        mov     rcx, [k_dots]
        mov     rdx, [k_wsum]
.kv_set:
        mov     [kc_exact], eax
        mov     [kc_dots], rcx
        mov     [kc_wsum], rdx
        xor     eax, eax
        mov     [n_past], eax
        mov     [n_high], eax
.plan:
        call    lora_fit
        call    plan_build
        call    lora_used
        jne     .plan
        call    net_cut                 ; layers of other computers
        call    gpu_choose
        call    gpu_tight
        test    eax, eax
        jnz     .plan
.size:
        xor     edi, edi
        call    engine_layout           ; how much is needed
        cmp     dword [ctx_auto], 0
        je      .fits
        push    rax
        call    plat_memory
        shr     rax, 2                  ; a quarter of the memory for what the model keeps in mind
        mov     rcx, [kv_total]
        cmp     dword [rc_whole], 0
        je      .compare
        mov     rcx, [rsp]              ; all of it grows with the text that is read at once
.compare:
        cmp     rcx, rax
        jbe     .fits_pop
        mov     r8d, [n_ctx]
        cmp     r8d, CTX_LEAST
        jbe     .fits_pop
        mul     r8
        div     rcx                     ; so many tokens would fit if all of it grew with them
        and     eax, -256
        lea     ecx, [r8-256]
        cmp     eax, ecx
        cmova   eax, ecx
        mov     ecx, CTX_LEAST
        cmp     eax, ecx
        cmovb   eax, ecx
        mov     [n_ctx], eax
        cmp     dword [rc_whole], 0
        je      .smaller
        mov     [n_batch], eax
.smaller:
        pop     rcx
        cmp     r8d, [rope_orig]        ; some models rotate in another way from a certain length on
        jbe     .size
        cmp     eax, [rope_orig]
        ja      .size
        jmp     .plan
.fits_pop:
        pop     rax
.fits:
        mov     rdi, rax
        call    mem_alloc
        mov     rdi, rax
        call    engine_layout
        mov     rax, [bufs + B_L*BF_size + BF.ptr]
        mov     [logits], rax
        call    seq_batch
        call    rope_init
        call    gpu_ready
        jmp     net_setup
.kv_unsaid:                             ; what is forgotten after every text needs little room
        cmp     dword [rc_whole], 0
        jne     .kv_exact
        jmp     .kv_set
.kv_bad:
        DIE     "--kv knows only bf16 and f32"

engine_layout:                          ; rdi = address of the memory (0 to measure) -> rax = bytes
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13, rdi
        mov     eax, [moe_used]         ; columns of the experts
        add     eax, 7
        and     eax, -8
        mov     [moe_row], eax
        mov     ebp, [n_batch]
        imul    ebp, [moe_used]

        ; buffers
        lea     rbx, [bufs]
        xor     r14d, r14d
.buffer:
        mov     edi, [rbx+BF.width]
        shl     rdi, 2
        mov     [rbx+BF.stride], edi
        mov     ecx, [n_batch]
        cmp     r14d, B_MG
        jb      .columns
        mov     ecx, ebp
.columns:
        cmp     r14d, B_L
        jne     .many
        cmp     dword [all_logits], 0
        jne     .many
        mov     ecx, [logit_cols]
.many:
        imul    rdi, rcx
        CARVE   rbx+BF.ptr
        add     rbx, BF_size
        inc     r14d
        cmp     r14d, BUFS
        jb      .buffer

        ; activations in 8 bits
        mov     ebx, [wide_x]
        lea     edi, [rbx+255]
        shr     edi, 8
        imul    rdi, rdi, XB_SIZE
        mov     [xk_stride], rdi
        mov     r14d, [n_batch]
        mov     r15, rdi
        imul    rdi, r14
        CARVE   buf_xk
        mov     rdi, r15
        imul    rdi, rbp
        CARVE   buf_mk
        lea     edi, [rbx+63]
        and     edi, -64
        mov     [xb_dist], rdi
        mov     eax, edi
        shr     eax, 2                  ; a record of 8 bytes for every 32
        lea     rdi, [rdi+rax+63]
        and     rdi, -64
        mov     [xb_stride], rdi
        mov     r15, rdi
        imul    rdi, r14
        CARVE   buf_xb
        mov     rdi, r15
        imul    rdi, rbp
        CARVE   buf_mb

        ; the choice of experts
        mov     r15d, [moe_row]
        imul    r15, r14
        shl     r15, 2
        mov     rdi, r15
        CARVE   moe_sel
        mov     rdi, r15
        CARVE   moe_w
        mov     rdi, r15
        CARVE   moe_slot
        mov     rdi, r15
        CARVE   moe_col
        mov     rdi, r15
        CARVE   moe_exp
        mov     r15d, [moe_experts]
        shl     r15, 2
        mov     rdi, r15
        CARVE   moe_cnt
        mov     rdi, r15
        CARVE   moe_at
        ; one entry for each matrix of a multiplication: at most three for each expert that is
        ; asked, and there can be no more of those than slots
        mov     edi, [moe_experts]
        cmp     edi, ebp
        cmova   edi, ebp
        lea     edi, [rdi*2+17]
        cmp     edi, [heads_mats]
        jae     .mats
        mov     edi, [heads_mats]
.mats:
        imul    rdi, rdi, MM_size
        CARVE   mm_list

        ; rotary positions
        lea     r15, [ropes]
        mov     r14d, [ropes_n]
.rope:
        test    r14d, r14d
        jz      .ropes_done
        mov     edi, [r15+RC.n]
        shl     rdi, 2                  ; n/2 doubles
        CARVE   r15+RC.inv
        mov     edi, [r15+RC.n]
        shl     rdi, 2
        cmp     dword [r15+RC.adj], 0
        je      .halves
        add     rdi, rdi
.halves:
        add     rdi, 31
        and     rdi, -32
        mov     [r15+RC.stride], rdi
        mov     eax, [n_batch]
        imul    rdi, rax
        CARVE   r15+RC.tab
        add     r15, RC_size
        dec     r14d
        jmp     .rope
.ropes_done:

        ; Scratch per thread: ROW_GROUP rows unpacked (as floats at most) and
        ; their records; or two numbers for every position, or one for every expert
        mov     edi, ebx
        shl     rdi, 2
        imul    rdi, rdi, ROW_GROUP
        add     rdi, 64
        and     rdi, -64
        mov     [scr_desc], rdi
        lea     eax, [rbx+31]
        shr     eax, 5                  ; enough for one record of 96 bytes per 256 weights,
        imul    rax, rax, 16 * 8        ; for up to 8 rows
        lea     rdi, [rdi+rax+63]
        and     rdi, -64
        mov     [scr_result], rdi
        add     rdi, 4 * 32
        mov     [scr_panel], rdi
        lea     eax, [rbx+255]
        shr     eax, 8
        imul    rax, rax, PANEL_MAX
        add     rdi, rax
        mov     eax, [n_ctx]
        lea     rax, [rax*8+256]
        cmp     rax, rdi
        cmova   rdi, rax
        mov     eax, [moe_experts]
        lea     rax, [rax*4+256]
        cmp     rax, rdi
        cmova   rdi, rax
        add     rdi, 4096 + 63          ; apart, so that threads do not share lines
        and     rdi, -64
        mov     [scr_bytes], rdi
        mov     eax, [n_threads]
        imul    rdi, rax
        CARVE   scr_base

        ; what the layers remember
        mov     rbx, r12
        lea     r15, [layers]
        mov     r14d, [hp_layers]
.layer:
        cmp     dword [r15+LY.caches], 0
        je      .no_cache
        mov     eax, [n_ctx]
        mov     edx, [r15+LY.window]
        cmp     dword [rc_both], BOTH_NONE
        jne     .both
        test    edx, edx
        jz      .ring
        ; A sliding window layer keeps the window and room for one batch, and
        ; for half a window at least: that far cache_rewind can go back.
        mov     ecx, edx
        shr     ecx, 1
        cmp     ecx, [n_batch]
        jae     .room
        mov     ecx, [n_batch]
.room:
        add     ecx, edx
        cmp     eax, ecx
        cmova   eax, ecx
.ring:
        mov     [r15+LY.ring], eax
        cmp     dword [r15+LY.away], 0  ; its memory is elsewhere
        jne     .cached
        cmp     dword [r15+LY.same], 0
        jne     .same
        cmp     dword [r15+LY.sees], SEES_TEXT
        je      .text
.own:
        cmp     dword [r15+LY.dev], 0
        je      .cells_here
        cmp     dword [opt_gpu_check], 0
        je      .cached                 ; (gpu_ready has memory for them)
.cells_here:
        mov     ecx, [r15+LY.kv_heads]
        imul    rax, rcx
        mov     ecx, [r15+LY.kcell]
        imul    rcx, rax
        mov     rdi, rcx
        CARVE   r15+LY.kcache
        mov     ecx, [r15+LY.vcell]
        imul    rcx, rax
        mov     rdi, rcx
        CARVE   r15+LY.vcache
.pool:
        mov     ecx, [r15+LY.block]
        test    ecx, ecx
        jz      .cached
        cmp     dword [r15+LY.ratio], 0
        cmovne  ecx, [r15+LY.ratio]
        cmp     dword [r15+LY.follows], 0
        jne     .cached
        mov     eax, [n_ctx]            ; and the keys of whole blocks
        xor     edx, edx
        div     ecx
        inc     eax
        mov     ecx, [idx_size]
        imul    rax, rcx
        lea     rdi, [rax*4]
        cmp     dword [r15+LY.same], 0
        je      .pool_size
        call    .round
.pool_size:
        CARVE   r15+LY.pool
        jmp     .cached
.same:                                  ; keys that are values, too (of one head), and behind them cells made of
        cmp     [r15+LY.maker], r15     ;   several tokens each
        jne     .no_cells
        mov     ecx, [r15+LY.ratio]     ; (the keys for the index belong to the same layer)
        test    ecx, ecx
        jz      .no_cells
        mov     eax, [n_ctx]
        xor     edx, edx
        div     ecx
        add     eax, [r15+LY.ring]
.no_cells:
        mov     ecx, [r15+LY.kcell]
        mov     edi, eax
        imul    rdi, rcx
        call    .round
        CARVE   r15+LY.kcache
        mov     rax, [r15+LY.kcache]
        mov     [r15+LY.vcache], rax
        cmp     [r15+LY.maker], r15
        je      .pool
        jmp     .cached
.round:                                 ; the distance between two such caches is a multiple of the cells
        mov     ecx, [r15+LY.kcell]
        shl     ecx, 6
        lea     rax, [rdi+rcx-1]
        xor     edx, edx
        div     rcx
        imul    rax, rcx
        mov     rdi, rax
        ret
.text:                                  ; the layers of an encoder take turns with the memory of the first one
        lea     rcx, [layers]
        cmp     r15, rcx
        je      .own
        mov     edx, [rcx+LY.kv_heads]
        cmp     [r15+LY.kv_heads], edx
        jne     .own
        mov     rax, [rcx+LY.kcache]
        mov     [r15+LY.kcache], rax
        mov     rax, [rcx+LY.vcache]
        mov     [r15+LY.vcache], rax
        jmp     .cached
.both:                                  ; a text is read at once and then forgotten,
        cmp     dword [rc_shared], 0
        jne     .ring
        mov     [r15+LY.ring], eax      ;   so the layers can take turns with the same memory
        mov     ecx, [r15+LY.kv_heads]
        imul    rax, rcx
        mov     ecx, [r15+LY.kcell]
        imul    rcx, rax
        lea     rcx, [rcx+rbx+63]
        and     rcx, -64
        mov     [r15+LY.kcache], rbx
        mov     [r15+LY.vcache], rcx
        mov     edx, [r15+LY.vcell]
        imul    rax, rdx
        lea     rax, [rax+rcx+63]
        and     rax, -64
        cmp     rax, r12
        cmova   r12, rax
        jmp     .cached
.no_cache:
        mov     rcx, [r15+LY.source]
        test    rcx, rcx
        jz      .cached
        mov     rax, [rcx+LY.kcache]
        mov     [r15+LY.kcache], rax
        mov     rax, [rcx+LY.vcache]
        mov     [r15+LY.vcache], rax
        mov     eax, [rcx+LY.ring]
        mov     [r15+LY.ring], eax
        jmp     .pool                   ; (its index can be its own nevertheless)
.cached:
        add     r15, LY_size
        dec     r14d
        jnz     .layer
        mov     [state_base], r12
        mov     qword [state_all], 0
        lea     r15, [layers]
        mov     r14d, [hp_layers]
.state:
        mov     rdi, [r15+LY.state_bytes]
        test    rdi, rdi
        jz      .no_state
        lea     rax, [rdi+63]
        and     rax, -64
        add     [state_all], rax        ; (also of layers that are away: operations before the first one can
        CARVE   r15+LY.state            ;   keep something there, and states are small)
.no_state:
        add     r15, LY_size
        dec     r14d
        jnz     .state
        mov     rdi, r12
        sub     rdi, [state_base]
        mov     [state_total], rdi
        mov     rdi, [state_all]        ; (all computers count the same copies)
        test    rdi, rdi
        jz      .no_states
        xor     edx, edx                ; and copies of them
        mov     eax, SNAP_BYTES
        div     rdi
        mov     ecx, SNAPS_MAX
        cmp     rax, rcx
        cmova   rax, rcx
        cmp     rax, 1
        adc     eax, 0
        mov     [snap_count], eax
        mov     rdi, [state_total]
        imul    rdi, rax
        CARVE   snap_base
.no_states:
        mov     rax, r12
        sub     rax, rbx
        mov     [kv_total], rax
        mov     [kv_base], rbx
        mov     rax, r12
        sub     rax, r13
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
