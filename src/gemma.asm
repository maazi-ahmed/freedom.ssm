; ======================================================================
; gemma.asm - Gemma 4: layers that share their caches, a second input for
;             every layer, experts beside a dense network
; ======================================================================

section .mbss
        alignb  4
rc_shared       resd 1                  ; the last layers without caches of their own
rc_pl           resd 1                  ; floats of the second input of a layer, 0 = there is none

section .text

su_gemma4:
        SWA_DEFAULT 0, 0
        mov     dword [rc_swa_plain], 1
        KEY_FLT ".final_logit_softcapping",             rc_final_cap, f_30
        KEY_INT ".attention.shared_kv_layers",          rc_shared, 0
        KEY_INT ".embedding_length_per_layer_input",    rc_pl, 0
        test    dword [rc_pl], 15
        jnz     arch_load.bad
        SETF    rc_kq, f_one
        SETFN   rc_shape, shape_shared
        SETFN   rc_layer, layer_gemma4
        SETFN   rc_begin, layer_inputs
        ret

shape_shared:                           ; the last layers look into the caches of the last layer of their
        call    shape_std               ;   kind that has some
        mov     eax, [hp_layers]
        sub     eax, [rc_shared]
        cmp     r14d, eax
        jl      .ret
        sub     eax, 2
        js      arch_load.bad
        mov     ecx, [r15+LY.swa]
        xor     ecx, 1
        add     eax, ecx
        imul    eax, eax, LY_size
        lea     rcx, [layers]
        add     rcx, rax
        mov     eax, [rcx+LY.swa]
        cmp     eax, [r15+LY.swa]
        jne     arch_load.bad
        mov     eax, [rcx+LY.kv_heads]
        mov     [r15+LY.kv_heads], eax
        mov     eax, [rcx+LY.hk]
        cmp     eax, [r15+LY.hk]
        jne     arch_load.bad
        mov     [r15+LY.source], rcx
        mov     dword [r15+LY.caches], 0
.ret:
        ret

; The second input: a row of its own table for every token, plus what a matrix makes of the first
layer_inputs:
        cmp     dword [rc_pl], 0
        je      .ret
        SAVE    rbx
        mov     ebx, [rc_pl]
        imul    ebx, [hp_layers]
        lea     rdi, [model_slots + G_PL_EMBD]
        mov     esi, REF(B_P, 0)
        mov     edx, ebx
        call    e_embed
        mov     esi, REF(B_P, 0)
        mov     ecx, ebx
        cvtsi2ss xmm0, dword [rc_pl]
        sqrtss  xmm0, xmm0
        call    e_scale
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_PL_PROJ]
        mov     esi, REF(B_W, 0)
        mov     edx, ebx
        call    g_slot
        call    g_run
        mov     esi, REF(B_W, 0)
        mov     ecx, ebx
        call    e_scale_embd
        lea     rdi, [model_slots + G_PL_NORM]
        mov     esi, REF(B_W, 0)
        mov     edx, esi
        mov     ecx, [rc_pl]
        mov     r8d, [hp_layers]
        mov     r9d, ecx
        call    e_norm
        mov     esi, REF(B_P, 0)
        mov     edx, REF(B_W, 0)
        mov     ecx, ebx
        call    e_add
        mov     esi, REF(B_P, 0)
        mov     ecx, ebx
        movss   xmm0, [f_half]
        sqrtss  xmm0, xmm0
        call    e_scale
        RESTORE rbx
.ret:
        ret

e_scale_embd:                           ; esi = a, ecx = n:  a /= root of the size of the embedding
        cvtsi2ss xmm1, dword [hp_embd]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        jmp     e_scale

layer_gemma4:
        NORM    S_ATTN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    attn_std
        NORM    S_POST_ATTN, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        NORM    S_FFN_NORM, REF(B_T, 0), REF(B_X, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    ffn_dense
        HAS     S_ROUTER, .dense

        ; experts beside it; the router looks at the layer's own input
        NORM    S_POST_FFN_1, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        NORM    S_PRE_FFN_2, REF(B_S, 0), REF(B_X, 0), [hp_embd]
        xor     edi, edi
        mov     esi, REF(B_Q, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     esi, REF(B_Q, 0)
        mov     ecx, [hp_embd]
        call    e_scale_embd
        mov     rdx, [r15+S_ROUTER+SL.s]
        test    rdx, rdx
        jz      .no_scale
        mov     qword [r15+S_ROUTER+SL.s], 0    ; it is for what goes in
        lea     rdi, [c_mulp]
        mov     esi, REF(B_Q, 0)
        mov     ecx, [hp_embd]
        call    e_vector
.no_scale:
        mov     dword [rc_router], REF(B_Q, 0)
        mov     esi, REF(B_S, 0)
        mov     edx, esi
        call    moe_std
        NORM    S_POST_FFN_2, REF(B_S, 0), REF(B_S, 0), [hp_embd]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_S, 0)
        mov     ecx, [hp_embd]
        call    e_add
.dense:
        NORM    S_POST_FFN, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add

        cmp     dword [rc_pl], 0
        je      .no_input
        mov     esi, REF(B_X, 0)
        call    second_input
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
.no_input:
        mov     rdi, [r15+S_LAYER_SCALE+SL.w]
        test    rdi, rdi
        jz      second_input.ret
        mov     esi, 1
        call    vec_data
        movss   xmm0, [rax]
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_scale

second_input:                           ; B_T = what the layer makes of its second input; esi = the vector that decides
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_INP_GATE, REF(B_G, 0), [rc_pl]
        call    g_run
        mov     edi, ACT_GELU
        mov     esi, REF(B_G, 0)
        mov     ecx, [rc_pl]
        call    e_act
        mov     esi, REF(B_G, 0)
        mov     edx, [rc_pl]
        mov     ecx, edx
        imul    edx, r14d
        add     edx, REF(B_P, 0)
        call    e_mul
        mov     esi, REF(B_G, 0)
        mov     edx, [rc_pl]
        call    g_begin
        GSLOT   S_PROJ, REF(B_T, 0), [hp_embd]
        call    g_run
        NORM    S_POST_NORM, REF(B_T, 0), REF(B_T, 0), [hp_embd]
.ret:
        ret
