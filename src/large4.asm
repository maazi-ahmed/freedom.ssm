; ======================================================================
; large4.asm - Mistral Large 4: attention through small vectors with an
;              index of tokens (mla.asm, sparse.asm), and more besides:
;              the scores of a head grow with the logarithm of the
;              position, as fast as the head has learned; in some layers
;              nothing rotates; some layers use the short vectors of an
;              earlier one, or look where it has looked
; ======================================================================

section .mbss
        alignb  8
large_source_kv resq 1                  ; whose short vectors a layer uses
large_rot       resd 1                  ; floats that rotate, in the layers where some do

section CODE

su_large4:
        KEY_ENTRY ".attention.indexer.types", dsa_types_kv
        KEY_ENTRY ".attention.kv_source_map", large_source_kv
        KEY_FLT ".final_logit_softcapping", rc_final_cap, f_zero
        mov     dword [idx_runs], REF(B_P, 0)
        mov     eax, [rope_mul]
        push    rax
        call    su_dsa
        pop     rax
        mov     [rope_mul], eax         ; YaRN changes the angles, but not how much the scores count
        SETF    rc_kq_mul, f_one
        cmp     dword [rope_yarn], 0
        je      .no_yarn
        KEY_FLT ".rope.scaling.yarn_log_multiplier", rope_logmul, f_zero
        movss   xmm0, [rope_logmul]
        call    yarn_mul.m
        movss   xmm1, [rope_mul]
        divss   xmm1, xmm0
        movss   [rope_mul], xmm1
.no_yarn:
        mov     dword [rc_temp_scale], 0
        KEY_FLT ".attention.layer_norm_epsilon", idx_eps
        KEY_ENTRY ".attention.rope_pattern", rc_rope_kv
        mov     eax, [hp_rot]
        mov     [large_rot], eax
        test    eax, eax
        jz      not_supported
        SETFN   rc_shape, .shape
        SETFN   rc_attn, .attn
        SETFN   idx_query, .small_queries
        ret

.shape:
        mov     rdi, [rc_rope_kv]
        mov     esi, r14d
        mov     edx, 1
        call    hp_layer
        call    .turns
        call    shape_mla
        cmp     qword [r15+S_K_B+SL.w], 0
        je      not_supported
        cmp     qword [r15+S_Q_A+SL.w], 0
        jne     not_supported
        mov     eax, [hp_embd]          ; the small queries go behind what they are made from
        add     eax, 15
        and     eax, -16
        add     eax, REF(B_C, 0)
        mov     [idx_at], eax
        call    tokens_shape
        call    index_shared
        cmp     dword [r15+LY.block], 0
        je      .indexed
        mov     eax, [hp_rot]
        cmp     eax, [idx_size]
        ja      not_supported
.indexed:
        mov     rdi, [large_source_kv]
        mov     esi, r14d
        mov     edx, r14d
        call    hp_layer
        cmp     eax, r14d
        je      .ret
        ja      not_supported
        imul    eax, eax, LY_size
        lea     rcx, [layers]
        add     rcx, rax
        cmp     dword [rcx+LY.caches], 0
        je      not_supported
        mov     rax, [rcx+LY.rope]      ; (the same or none for all layers)
        cmp     rax, [r15+LY.rope]
        jne     not_supported
        mov     [r15+LY.source], rcx
        mov     dword [r15+LY.caches], 0
.ret:
        ret
.turns:                                 ; eax = does anything rotate in this layer?
        xor     ecx, ecx
        test    eax, eax
        cmovnz  ecx, [large_rot]
        mov     [hp_rot], ecx
        ret

.attn:
        mov     rax, [r15+LY.rope]
        mov     [idx_rope], rax         ; small keys and queries as the others
        test    rax, rax
        setnz   al
        movzx   eax, al
        call    .turns
        jmp     attn_mla

.small_queries:                         ; made from the input of attention
        lea     rdi, [r15+S_IDX_Q_NORM]
        mov     esi, REF(B_C, 0)
        mov     edx, [at_in]
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        call    small_norm
        mov     esi, REF(B_C, 0)
        mov     edx, [hp_embd]
        call    g_begin
        mov     ecx, [idx_heads]
        imul    ecx, [idx_size]
        GSLOT   S_IDX_QB, [idx_at], ecx
        call    g_run
        lea     rdi, [r15+S_IDX_SSMAX]
        mov     esi, [idx_at]
        mov     ecx, [idx_size]
        mov     r8d, [idx_heads]
        mov     r9d, ecx

; Every head grows with the position: rdi = slot with a number and a bias for each,
; esi = heads, ecx = floats, r8d = heads, r9d = from one to the next
e_ssmax:
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, r8d
        lea     rdi, [c_ssmax]
        xor     edx, edx
        call    col_op
        push    rax
        mov     rdi, [rbx+SL.w]
        test    rdi, rdi
        jz      .missing
        mov     esi, r12d
        call    vec_data
        mov     rcx, [rsp]
        mov     [rcx+OP.p], rax
        mov     rdi, [rbx+SL.b]
        test    rdi, rdi
        jz      .missing
        mov     esi, r12d
        call    vec_data
        pop     rcx
        mov     [rcx+OP.q], rax
        RESTORE rbx, r12
        ret
.missing:
        mov     rdi, rbx
        jmp     slot_missing

c_ssmax:                                ; every head (m of n floats, step) of a *= p ln(position + 1) + q
        mov     eax, [d_pos]
        add     eax, [d_first]
        lea     eax, [rax+rbx+1]
        cvtsi2sd xmm0, eax
        call    ln_d
        cvtsd2ss xmm0, xmm0
        push    rax
        movss   [rsp], xmm0
        AT      r12, to
        xor     ebp, ebp
.head:
        mov     rax, [r15+OP.p]
        movss   xmm0, [rsp]
        mulss   xmm0, [rax+rbp*4]
        mov     rax, [r15+OP.q]
        addss   xmm0, [rax+rbp*4]
        mov     rdi, r12
        mov     esi, [r15+OP.n]
        call    [k_scale]
        mov     eax, [r15+OP.step]
        lea     r12, [r12+rax*4]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .head
        pop     rax
        ret
