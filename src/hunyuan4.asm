; ======================================================================
; hunyuan4.asm - Hunyuan 4: streams that do not mix (hyper.asm), attention
;                through small vectors with an index of tokens (mla.asm,
;                sparse.asm), a gate for all that attention finds, and
;                limits for the gates of the experts.  Hunyuan 4 Flash has
;                an index of blocks, layers with a sliding window, and a
;                table for the last few tokens (engram.asm)
; ======================================================================

section CODE

hunyuan_streams:
        mov     edi, HY_NONE
        call    hyper_settings
        KEY_FLT ".hyper_connection.epsilon",   hy_read_add
        KEY_FLT ".hyper_connection.magnitude", hy_times
        mov     eax, [hy_read_add]
        mov     [hy_write_add], eax
        mov     eax, [rc_eps]
        mov     [hy_eps], eax
        SETFN   rc_head, hyper_head
        ; limits for the experts only
        mov     dword [rc_clamp_act], ACT_CLAMPED_IN
        call    activation_limits
        lea     rdi, [rc_limit_ffn]
        mov     ecx, LAYERS_MAX
        xor     eax, eax
        rep     stosd
        ret

su_hy_v4:
        call    hunyuan_streams
        mov     eax, [rope_mul]
        push    rax
        KEY_INT ".attention.indexer.top_k", idx_top, 0
        cmp     dword [idx_top], 0
        jne     .index
        call    su_mla
        jmp     .rope
.index:
        KEY_ENTRY ".attention.indexer.types", dsa_types_kv
        mov     dword [idx_runs], REF(B_P, 128)         ; (the numbers of the streams stand before them)
        call    su_dsa
        mov     eax, [rc_eps]
        mov     [idx_eps], eax
        SETFN   rc_shape, .shape
.rope:
        pop     rax
        mov     [rope_mul], eax         ; YaRN changes the angles, but not how much the scores count
        SETF    rc_kq_mul, f_one
        ret
.shape:
        call    shape_mla
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        call    index_place
        call    tokens_shape
        call    index_shared
index_turns_last:                       ; the last floats of small keys and queries rotate, as the others do
        cmp     dword [r15+LY.block], 0
        je      .ret
        mov     rax, [r15+LY.rope]
        test    rax, rax
        jz      not_supported
        mov     [idx_rope], rax
        mov     ecx, [idx_size]
        sub     ecx, [rax+RC.n]
        jbe     not_supported
        mov     [idx_turn], ecx
.ret:
        ret

; ---- Hunyuan 4 Flash -----------------------------------------------------------------------

su_hy_v4_flash:
        call    hunyuan_streams
        call    engram_settings
        mov     dword [en_only], 1
        mov     eax, [f_en_eps]
        mov     [en_eps], eax
        call    weights_settings
        mov     dword [idx_pools], 1
        mov     dword [idx_runs], REF(B_P, 128)
        cmp     dword [idx_top], 0
        je      not_supported
        cmp     dword [hp_swa], 0
        jle     not_supported
        mov     eax, [rope_mul]
        push    rax
        call    su_mla
        pop     rax
        mov     [rope_mul], eax
        SETF    rc_kq_mul, f_one
        ; the layers with a window have more heads, but these have the same sizes
        KEY_INT ".attention.key_length_mla_swa",   rc_every, [hp_hk]
        mov     eax, [rc_every]
        cmp     eax, [hp_hk]
        jne     not_supported
        KEY_INT ".attention.value_length_mla_swa", rc_every, [hp_hv]
        mov     eax, [rc_every]
        cmp     eax, [hp_hv]
        jne     not_supported
        mov     eax, [hp_rot]
        cmp     eax, [hp_rot_swa]
        jne     not_supported
        SETFN   rc_shape, .shape
        SETFN   rc_attn, .attn
        SETFN   rc_ffn, .ffn
        SETFN   rc_layer, .layer
        ret

.shape:
        call    routed_names
        mov     dword [r15+LY.block], 0
        call    shape_mla
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        cmp     dword [r15+LY.swa], 0
        jne     index_turns_last.ret
        call    index_place
        call    blocks_shape
        jmp     index_turns_last

.layer:
        call    engram_module
        test    eax, eax
        js      hyper_layer
        call    engram_hunyuan
        jmp     hyper_layer
.attn:
        call    attn_mla
        lea     rdi, [r15+S_POST_ATTN]
        jmp     .post
.ffn:
        call    ffn_std
        lea     rdi, [r15+S_POST_FFN]
.post:
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm

engram_hunyuan:                         ; eax = number of the table's part: the streams += what is found there
        SAVE    rbx, r12
        mov     esi, REF(B_W, 0)
        call    e_engram
        xor     edi, edi                ; every row gets the length 1, and weights
        mov     esi, REF(B_W, 0)
        mov     edx, esi
        mov     ecx, [en_row]
        mov     r8d, [en_heads]
        xor     r9d, r9d
        call    e_norm
        mov     ecx, [en_eps]
        mov     [rax+OP.f], ecx
        lea     rdi, [r15+S_ENGRAM_ROWS]
        mov     esi, [en_row]
        mov     edx, [en_heads]
        call    .rows
        lea     rdi, [c_mulp]
        mov     esi, REF(B_W, 0)
        mov     ecx, [en_heads]
        imul    ecx, [en_row]
        call    .with
        mov     esi, REF(B_W, 0)
        mov     edx, [en_heads]
        imul    edx, [en_row]
        call    g_begin
        mov     ebx, [hc_wide]          ; a key for every stream, and a value
        mov     edx, ebx
        add     edx, [hp_embd]
        GSLOT   S_ENGRAM_KV, REF(B_S, 0), edx
        call    g_run
        lea     rdi, [r15+S_ENGRAM_KV_B]
        mov     esi, [hp_embd]
        mov     edx, [hc_streams]
        inc     edx
        call    .rows
        lea     rdi, [c_addp]
        mov     esi, REF(B_S, 0)
        mov     ecx, ebx
        add     ecx, [hp_embd]
        call    .with
        lea     rdi, [r15+S_ENGRAM_GATE]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_S, 0)
        call    engram_fit
        xor     edi, edi                ; the value has the length 1, and weights
        lea     esi, [rbx+REF(B_S, 0)]
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     ecx, [en_eps]
        mov     [rax+OP.f], ecx
        lea     rdi, [r15+S_ENGRAM_GAMMA]
        mov     esi, [hp_embd]
        mov     edx, 1
        call    .rows
        lea     rdi, [c_mulp]
        lea     esi, [rbx+REF(B_S, 0)]
        mov     ecx, [hp_embd]
        call    .with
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
        lea     rdi, [r15+S_ENGRAM_SCALE]
        mov     esi, [hp_embd]
        mov     edx, [hc_streams]
        call    .rows
        lea     rdi, [c_engram_scale]
        mov     esi, REF(B_G, 0)
        lea     edx, [rbx+REF(B_S, 0)]
        mov     ecx, [hp_embd]
        mov     r8d, [hc_streams]
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r12
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_G, 0)
        mov     ecx, ebx
        RESTORE rbx, r12
        jmp     e_add
.rows:                                  ; the numbers in the slot rdi, edx rows of esi -> r12
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        call    rows_data
        mov     r12, rax
        ret
.with:                                  ; the operation rdi with ecx floats at esi and the numbers at r12
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r12
        ret

c_engram_scale:                         ; every stream (m) of a += the vector b times its numbers p;
        mov     eax, [d_pos]            ;   nothing at all, if the token has no number
        add     eax, [d_first]
        add     eax, ebx
        mov     rcx, [cache_ids]
        mov     eax, [rcx+rax*4]
        mov     rcx, [en_map]
        mov     ebp, [rcx+rax*4]
        AT      rdi, to
        push    rdi
        AT      rsi, from
        pop     rdi
        mov     rdx, [r15+OP.p]
        mov     r8d, [r15+OP.m]
.stream:
        xor     ecx, ecx
.float:
        xorps   xmm0, xmm0
        test    ebp, ebp
        js      .set
        movss   xmm0, [rsi+rcx*4]
        mulss   xmm0, [rdx+rcx*4]
        addss   xmm0, [rdi+rcx*4]
.set:
        movss   [rdi+rcx*4], xmm0
        inc     ecx
        cmp     ecx, [r15+OP.n]
        jb      .float
        lea     rdi, [rdi+rcx*4]
        lea     rdx, [rdx+rcx*4]
        dec     r8d
        jnz     .stream
        ret

section .rdata
        align   4, db 0
f_en_eps:       dd 1.1920929e-07
section CODE
