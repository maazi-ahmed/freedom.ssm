; ======================================================================
; encoder.asm - models that read a text at once and make vectors of it:
;               BERT and its relatives, and Gemma's models for embeddings
; ======================================================================
;
; Every token sees those that follow, too, so a whole text has to stand in
; one batch, and nothing is kept for later.  These models do not write.

section CODE

; Every token sees all the others.  A file can say it for other models, too, or say the opposite
su_both:
        mov     dword [rc_both], BOTH_ALL
        ret

su_bert:
        call    su_both
        SETFN   rc_layer, layer_bert
        SETFN   rc_head, head_none
        ret

su_neo_bert:
        call    su_both
        SETFN   rc_head, head_enc
        ret

su_modern_bert:                         ; one of three layers sees everything, the others a window around the token
        SWA_DEFAULT 0, 3
        KEY_FLT ".rope.freq_base_swa",      rope_base_swa, f_1e4
        mov     dword [rc_swa_plain], 1
        mov     dword [rc_both], BOTH_WINDOW
        SETFN   rc_layer, layer_modern
        mov     dword [rc_cls_from], POOL_MEAN
        mov     dword [rc_cls_act], ACT_GELU_ERF + 1
        KEY_INT ".decision.block_count",    en_decision, 0
        cmp     dword [en_decision], 0
        je      act_named
        DIE     "models that take decisions are not supported yet"

su_gemma_embedding:
        KEY_INT ".attention.sliding_window", hp_swa
        mov     dword [rc_swa_n], 6
        KEY_FLT ".rope.freq_base_swa",      rope_base_swa, f_1e4
        mov     dword [rc_swa_plain], 1
        mov     dword [rc_both], BOTH_WINDOW
        ret

su_gemma_embedding2:                    ; the layers of Gemma 4, but their second input comes from the first alone
        call    su_gemma_embedding
        KEY_INT ".embedding_length_per_layer_input", rc_pl
        mov     eax, [rc_pl]
        test    eax, 15
        jnz     arch_load.bad
        dec     eax
        cmp     eax, 1 << 16
        jae     arch_load.bad
        SETF    rc_kq, f_one
        SETFN   rc_layer, layer_gemma4
        SETFN   rc_begin, second_inputs
        SETFN   rc_head, head_project
        ret

section .mbss
        alignb  4
en_decision     resd 1                  ; layers of a head that takes decisions
section CODE

; x = norm(x + attention(x)),  x = norm(x + feed forward(x))
layer_bert:
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_attn]
        call    .add_input
        HAS     S_ATTN_NORM_2, .one_norm
        NORM    S_OUT_NORM, REF(B_T, 0), REF(B_T, 0), [hp_embd]
        call    .add_input              ; once more
        NORM    S_ATTN_NORM_2, REF(B_X, 0), REF(B_T, 0), [hp_embd]
        jmp     .feed_forward
.one_norm:
        NORM    S_OUT_NORM, REF(B_X, 0), REF(B_T, 0), [hp_embd]
.feed_forward:
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_ffn]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        mov     ecx, [hp_embd]
        call    e_add
        NORM    S_LAYER_NORM, REF(B_X, 0), REF(B_X, 0), [hp_embd]
        ret
.add_input:
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_add

layer_modern:                           ; the first layer may have no norm before its attention
        test    r14d, r14d
        jnz     layer_std
        cmp     qword [r15+S_ATTN_NORM+SL.w], 0
        jne     layer_std
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    [rc_attn]
        mov     esi, REF(B_T, 0)
        xor     edi, edi
        call    [rc_add]
        jmp     layer_ffn

must_write:                             ; an error when the model only makes vectors
        cmp     dword [rc_both], BOTH_NONE
        jne     .no
        ret
.no:
        cmp     dword [rc_diffuse], 0
        je      .vectors
        cmp     dword [serving], 0
        jne     .alone
        ret
.alone:
        DIE     "this model does not write from left to right, it fills in a whole text at once: ", \
                "that works only with freedom run MODEL -p TEXT so far"
.vectors:
        DIE     "this model does not write, it makes vectors of texts: ask for them with freedom embed, ", \
                "or at /v1/embeddings and /v1/rerank of the server"

; What the layers leave becomes a vector for every token in B_T:
head_none:                              ; as it is,
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_copy

head_enc:                               ; after a norm with another name,
        lea     rdi, [model_slots + G_ENC_NORM]
        jmp     head_std.norm

head_project:                           ; or after a norm and a matrix that gives it another size
        lea     rdi, [model_slots + G_OUT_NORM]
        mov     esi, REF(B_X, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    e_norm
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_OUT]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     edx, [rax+TN.ne1]
        mov     [rc_vector], edx
        mov     esi, REF(B_T, 0)
        call    g_slot
        jmp     g_run

second_inputs:                          ; B_P = a second input for every layer
        SAVE    rbx
        mov     ebx, [rc_pl]
        imul    ebx, [hp_layers]
        mov     esi, REF(B_X, 0)
        mov     edx, [hp_embd]
        call    g_begin
        lea     rdi, [model_slots + G_PL_PROJ]
        mov     esi, REF(B_P, 0)
        mov     edx, ebx
        call    g_slot
        call    g_run
        mov     esi, REF(B_P, 0)
        mov     ecx, ebx
        call    e_scale_embd
        lea     rdi, [model_slots + G_PL_NORM]
        mov     esi, REF(B_P, 0)
        mov     edx, esi
        mov     ecx, [rc_pl]
        mov     r8d, [hp_layers]
        mov     r9d, ecx
        call    e_norm
        RESTORE rbx
        ret
