; ======================================================================
; metis.asm - Metis 16: the same few layers run several times.  Every token
;             has streams that fixed numbers mix, and a memory of its own
;             that goes along with it through the depth of the model.
;
; After every attention, and at the end of every pass, a token writes an
; entry: a key and a value made of its streams, of the experts it asked
; and how sure the router was.  Before every layer each of its streams asks
; the memory and gets a part of the answer.  Out of all that come a few
; "features", which the router sees beside the vector of the token.
; Nothing of this is kept for later tokens.
; ======================================================================

section .mbss
        alignb  4
mt_passes       resd 1
mt_phys         resd 1                  ; layers of a pass
mt_mem          resd 1                  ; floats of a key and of a value,
mt_route        resd 1                  ;   and of the features
mt_most         resd 1                  ; entries when all are written,
mt_count        resd 1                  ;   and so far
mt_limit        resd 1                  ; the number that says how likely it goes on is held within this
; places in B_P; the keys are at its beginning
mt_values       resd 1                  ; the values of the entries
mt_ask          resd 1                  ; a question, a key or the like,
mt_answer       resd 1                  ;   and an answer
mt_answers      resd 1                  ; what comes out of it for every stream
mt_seen         resd 1                  ; the mean of them
mt_now          resd 1                  ; the mean of the streams,
mt_before       resd 1                  ;   that at the end of the last pass,
mt_change       resd 1                  ;   and the difference
mt_feats        resd 1                  ; the features
mt_more         resd 1                  ; parts of sums
mt_past         resd 1                  ; the experts of the layers before
mt_meta         resd 1                  ; the last experts, then three numbers: entropy, the best share, and
                                        ;   how likely the text goes on

section CODE

%macro MSLOT 3                          ; slot of the model, result, rows
        lea     rdi, [model_slots+%1]
        mov     esi, %2
        mov     edx, %3
        call    g_slot
%endmacro
%macro ONE_MATRIX 4                     ; slot of the model, input, its floats, result (its rows: ecx)
        push    rcx
        mov     esi, %2
        mov     edx, %3
        call    g_begin
        pop     rdx
        lea     rdi, [model_slots+%1]
        mov     esi, %4
        call    g_slot
        call    g_run
%endmacro

; ---- settings ---------------------------------------------------------------------

su_metis:
        call    su_hybrid
        KEY_FLT ".ssm.norm_epsilon", rc_ssm_eps
        mov     edi, HY_NONE
        call    hyper_settings
        KEY_INT ".metis.pass_count",    mt_passes
        KEY_INT ".metis.memory_length", mt_mem
        KEY_INT ".metis.route_length",  mt_route
        KEY_FLT ".metis.continuation_logit_limit", mt_limit
        xorps   xmm0, xmm0
        ucomiss xmm0, [mt_limit]
        ja      not_supported
        mov     eax, [hp_layers]
        xor     edx, edx
        mov     ecx, [mt_passes]
        test    ecx, ecx
        jz      .bad
        div     ecx
        test    edx, edx
        jnz     .bad
        test    eax, eax
        jz      .bad
        mov     [mt_phys], eax
        mov     eax, [mt_mem]
        mov     ecx, [mt_route]
        lea     edx, [rax-1]
        cmp     edx, 4095
        ja      not_supported
        lea     edx, [rcx-1]
        cmp     edx, 4095
        ja      not_supported
        or      eax, ecx
        test    eax, 15
        jnz     not_supported
        SETFN   rc_begin, metis_begin
        SETFN   rc_layer, metis_layer
        SETFN   rc_ffn, metis_ffn
        SETFN   rc_raw, metis_lora

        ; the layers of later passes have the same matrices, and memory of their own
        xor     r8d, r8d                ; layers with attention
        xor     r9d, r9d
.kind:
        mov     rdi, [hp_kvheads_kv]
        mov     esi, r9d
        mov     edx, 1
        push    r8
        push    r9
        call    hp_layer
        pop     r9
        pop     r8
        push    rax
        mov     rdi, [hp_kvheads_kv]
        mov     eax, r9d
        xor     edx, edx
        div     dword [mt_phys]
        mov     esi, edx
        mov     edx, 1
        push    r8
        push    r9
        call    hp_layer
        pop     r9
        pop     r8
        pop     rcx
        cmp     eax, ecx
        jne     .bad
        cmp     eax, 1
        sbb     r8d, -1
        mov     eax, r9d
        xor     edx, edx
        div     dword [mt_phys]         ; edx = the layer that it repeats
        cmp     edx, r9d
        je      .itself
        mov     eax, r9d
        call    layer_copy
.itself:
        inc     r9d
        cmp     r9d, [hp_layers]
        jb      .kind
        test    r8d, r8d
        jz      .bad
        add     r8d, [mt_passes]
        mov     [mt_most], r8d

        ; the places
        mov     r10d, REF(B_P, 0)
        mov     eax, r8d
        mul     dword [mt_mem]          ; (not more than 2 * LAYERS_MAX * 4096)
        add     r10d, eax
        mov     [mt_values], r10d
        add     r10d, eax
        mov     eax, [mt_mem]
        cmp     eax, [mt_route]
        cmovb   eax, [mt_route]
        mov     [mt_ask], r10d
        add     r10d, eax
        mov     [mt_answer], r10d
        add     r10d, eax
        mov     [mt_more], r10d
        add     r10d, eax
        mov     [mt_answers], r10d
        add     r10d, [hc_wide]
        mov     eax, [hp_embd]
        mov     [mt_seen], r10d
        add     r10d, eax
        mov     [mt_now], r10d
        add     r10d, eax
        mov     [mt_before], r10d
        add     r10d, eax
        mov     [mt_change], r10d
        add     r10d, eax
        mov     eax, [mt_route]
        mov     [mt_feats], r10d
        add     r10d, eax
        mov     [mt_past], r10d
        add     r10d, eax
        mov     [mt_meta], r10d
        lea     eax, [r10+rax+16-REF(B_P, 0)]
        cmp     eax, 1 << 23
        ja      not_supported
        ret
.bad:
        DIE     "the passes given in the model file are not supported"

; ---- the plan -----------------------------------------------------------------------

metis_begin:                            ; every stream begins with the vector of the token and one of its own
        SAVE    rbx, r12, r13
        mov     dword [mt_count], 0
        mov     eax, [hc_wide]
        cmp     eax, [wide_x]
        jbe     .wide
        mov     [wide_x], eax
.wide:
        call    streams_begin
        mov     rdi, [model_slots+G_STREAMS+SL.w]
        test    rdi, rdi
        jnz     .there
        lea     rdi, [model_slots+G_STREAMS]
        jmp     slot_missing
.there:
        mov     esi, [hc_streams]
        mov     edx, [hp_embd]
        call    rows_data
        mov     r12, rax
        mov     edi, [hc_wide]
        shl     rdi, 2
        add     rdi, 64
        call    mem_alloc
        lea     r13, [rax+63]
        and     r13, -64
        xor     edx, edx                ; the numbers for a stream side by side
.float:
        xor     ecx, ecx
        lea     rdi, [r13+rdx*4]
.stream:
        mov     eax, [r12]
        mov     [rdi], eax
        add     r12, 4
        mov     eax, [hp_embd]
        lea     rdi, [rdi+rax*4]
        inc     ecx
        cmp     ecx, [hc_streams]
        jb      .stream
        inc     edx
        cmp     edx, [hp_embd]
        jb      .float
        lea     rdi, [c_addp]
        mov     esi, REF(B_X, 0)
        xor     edx, edx
        mov     ecx, [hc_wide]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r13
        mov     esi, [mt_before]
        call    metis_mean
        lea     rdi, [c_empty]          ; no experts yet, and nothing has been said about going on
        mov     esi, [mt_past]
        mov     ecx, [mt_route]
        lea     ecx, [rcx*2+16]
        call    .column
        RESTORE rbx, r12, r13
        ret
.column:                                ; an operation without b
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

metis_mean:                             ; esi = the mean of the streams
        lea     rdi, [c_streams_read]
        mov     edx, REF(B_X, 0)
        call    hyper_streams
        lea     rcx, [hy_mean]
        mov     [rax+OP.p], rcx
        ret

metis_layer:
        SAVE    rbx, r12, r13
        mov     eax, r14d
        xor     edx, edx
        div     dword [mt_phys]
        mov     ebx, eax                ; the pass
        lea     r12d, [rdx+1]
        cmp     dword [mt_count], 0
        je      .nothing_yet
        call    metis_recall
.nothing_yet:
        mov     esi, [mt_now]
        call    metis_mean
        xor     edi, edi
        call    metis_features

        lea     rdi, [r15+S_HC_A_READ]
        lea     rdx, [r15+S_ATTN_NORM]
        call    .read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_attn]
        lea     rdi, [r15+S_HC_A_MIX]
        call    .write
        lea     rdi, [r15+S_HC_F_READ]
        lea     rdx, [r15+S_FFN_NORM]
        call    .read
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        call    [rc_ffn]
        lea     rdi, [r15+S_HC_F_MIX]
        call    .write

        mov     esi, [mt_past]          ; half of the experts before, and half of these
        mov     edx, [mt_meta]
        mov     ecx, [mt_route]
        call    e_add
        mov     esi, [mt_past]
        mov     ecx, [mt_route]
        movss   xmm0, [f_half]
        call    e_scale
        cmp     qword [r15+LY.state_bytes], 0
        jne     .no_attention
        mov     esi, [mt_now]
        call    metis_mean
        call    metis_write
.no_attention:
        cmp     r12d, [mt_phys]
        jne     .ret
        call    metis_pass
.ret:
        RESTORE rbx, r12, r13
        ret

.read:                                  ; B_T = norm of a sum of the streams.  rdi = slot of the numbers, rdx = of the norm
        push    rdx
        mov     esi, 1
        call    .numbers
        push    rax
        lea     rdi, [c_streams_read]
        mov     esi, REF(B_T, 0)
        mov     edx, REF(B_X, 0)
        call    hyper_streams
        pop     qword [rax+OP.p]
        pop     rdi
        mov     esi, REF(B_T, 0)
        mov     edx, esi
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     e_norm
.write:                                 ; the streams = a mixture of all of them + a number times B_T.  rdi = two slots
        push    rdi
        mov     esi, [hc_streams]
        call    .numbers
        pop     rdi
        push    rax
        add     rdi, SL_size
        mov     esi, 1
        call    .numbers
        push    rax
        lea     rdi, [c_streams_write]
        mov     esi, REF(B_X, 0)
        mov     edx, REF(B_T, 0)
        call    hyper_streams
        pop     qword [rax+OP.q]
        pop     qword [rax+OP.p]
        ret
.numbers:                               ; rdi = slot, esi = rows for a pass -> rax = those of this one, ebx
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        push    rsi
        mov     rdi, rax
        mov     eax, [mt_passes]
        mov     edx, eax                ; {streams, passes}, or {streams, streams, passes}
        cmp     esi, 1
        je      .size_known
        cmp     [rdi+TN.ne2], rax
        jne     tn_check.size
        mov     edx, esi
.size_known:
        mov     esi, [hc_streams]
        call    rows_data
        pop     rcx
        imul    ecx, ebx
        imul    ecx, [hc_streams]
        lea     rax, [rax+rcx*4]
        ret

; The answers of the memory to all streams: a part of them goes into the streams, their mean to mt_seen
metis_recall:
        SAVE    rbx
        xor     ebx, ebx
.stream:
        mov     edx, [hp_embd]
        mov     esi, ebx
        imul    esi, edx
        add     esi, REF(B_X, 0)
        call    g_begin
        MSLOT   G_DM_QUERY, [mt_ask], [mt_mem]
        call    g_run
        lea     rdi, [c_recall]
        mov     esi, [mt_answer]
        mov     edx, [mt_ask]
        mov     ecx, [mt_mem]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [mt_count]
        mov     [rax+OP.m], ecx
        mov     ecx, [mt_values]
        mov     [rax+OP.i], ecx
        mov     esi, [mt_answer]
        mov     edx, [mt_mem]
        call    g_begin
        mov     esi, ebx
        imul    esi, [hp_embd]
        add     esi, [mt_answers]
        lea     rdi, [model_slots+G_DM_OUT]
        mov     edx, [hp_embd]
        call    g_slot
        call    g_run
        inc     ebx
        cmp     ebx, [hc_streams]
        jb      .stream
        lea     rdi, [c_streams_gated]
        mov     esi, REF(B_X, 0)
        mov     edx, [mt_answers]
        call    hyper_streams
        mov     rbx, rax
        mov     ecx, [mt_seen]
        mov     [rbx+OP.i], ecx
        lea     rdi, [model_slots+G_DM_GATE]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        cmp     qword [rdi+SL.b], 0
        je      slot_missing
        push    rdi
        mov     rdi, [rdi+SL.w]
        mov     esi, [hp_embd]
        mov     edx, [hc_streams]
        call    rows_data
        mov     [rbx+OP.p], rax
        pop     rdi
        mov     rdi, [rdi+SL.b]
        mov     esi, [hc_streams]
        call    vec_data
        mov     [rbx+OP.q], rax
        RESTORE rbx
        ret

; What the router sees: tanh of a sum of matrices with the state mt_now, the answer of the memory, the change
; since the last pass (edi = 1: that is known), and the experts before
metis_features:
        SAVE    rbx
        mov     ebx, edi
        mov     ecx, [mt_route]
        ONE_MATRIX G_DM_STATE, [mt_now], [hp_embd], [mt_feats]
        cmp     dword [mt_count], 0
        je      .no_answer
        mov     ecx, [mt_route]
        ONE_MATRIX G_DM_SEEN, [mt_seen], [hp_embd], [mt_more]
        call    .add
.no_answer:
        test    ebx, ebx
        jz      .no_change
        mov     ecx, [mt_route]
        ONE_MATRIX G_DM_CHANGE, [mt_change], [hp_embd], [mt_more]
        call    .add
.no_change:
        or      ebx, r14d               ; (the first layer has none)
        jz      .no_past
        mov     ecx, [mt_route]
        ONE_MATRIX G_DM_PAST, [mt_past], [mt_route], [mt_more]
        call    .add
.no_past:
        lea     rdi, [model_slots+G_DM_ROUTE]
        mov     rdx, [rdi+SL.b]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_addp]
        mov     esi, [mt_feats]
        mov     ecx, [mt_route]
        call    e_vector
        lea     rdi, [c_softcap]
        mov     esi, [mt_feats]
        xor     edx, edx
        mov     ecx, [mt_route]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [f_one]
        mov     [rax+OP.f], ecx
        mov     [rax+OP.g], ecx
        RESTORE rbx
        ret
.add:
        mov     esi, [mt_feats]
.add_to:
        mov     edx, [mt_more]
        mov     ecx, [mt_route]
        jmp     e_add

metis_write:                            ; an entry, made of mt_now and mt_meta
        SAVE    rbx, r12
        mov     ecx, [mt_mem]
        ONE_MATRIX G_DM_WRITE, [mt_now], [hp_embd], [mt_ask]
        mov     eax, [mt_route]
        lea     r12d, [rax+3]
        mov     ecx, [mt_mem]
        ONE_MATRIX G_DM_META, [mt_meta], r12d, [mt_more]
        mov     esi, [mt_ask]
        mov     edx, [mt_more]
        mov     ecx, [mt_mem]
        call    e_add
        lea     rdi, [model_slots+G_DM_ENTRY]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, [mt_mem]
        mov     edx, [mt_most]
        call    rows_data
        mov     ecx, [mt_count]
        imul    ecx, [mt_mem]
        lea     rbx, [rax+rcx*4]
        lea     rdi, [c_addp]
        mov     esi, [mt_ask]
        xor     edx, edx
        mov     ecx, [mt_mem]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], rbx
        mov     ebx, [mt_count]
        imul    ebx, [mt_mem]
        mov     esi, [mt_ask]
        mov     edx, [mt_mem]
        call    g_begin
        lea     r12d, [rbx+REF(B_P, 0)]
        MSLOT   G_DM_KEY, r12d, [mt_mem]
        add     ebx, [mt_values]
        MSLOT   G_DM_VALUE, ebx, [mt_mem]
        call    g_run
        inc     dword [mt_count]
        RESTORE rbx, r12
        ret

metis_pass:                             ; the end of a pass
        call    metis_recall
        mov     esi, [mt_now]
        call    metis_mean
        mov     esi, [mt_change]
        mov     edx, [mt_now]
        mov     ecx, [hp_embd]
        call    e_copy
        mov     esi, [mt_change]
        mov     edx, [mt_before]
        mov     ecx, [hp_embd]
        movss   xmm0, [f_one]
        xorps   xmm1, xmm1
        subss   xmm1, xmm0
        movaps  xmm0, xmm1
        call    e_addf
        mov     edi, 1
        call    metis_features
        ; does the text go on?
        mov     ecx, [mt_route]
        ONE_MATRIX G_GO_STATE, [mt_now], [hp_embd], [mt_ask]
        mov     ecx, [mt_route]
        ONE_MATRIX G_GO_SEEN, [mt_seen], [hp_embd], [mt_more]
        call    .add
        mov     ecx, [mt_route]
        ONE_MATRIX G_GO_CHANGE, [mt_change], [hp_embd], [mt_more]
        call    .add
        mov     ecx, [mt_route]
        ONE_MATRIX G_GO_ROUTE, [mt_feats], [mt_route], [mt_more]
        call    .add
        lea     rdi, [model_slots+G_GO_HIDDEN]
        mov     rdx, [rdi+SL.b]
        test    rdx, rdx
        jz      slot_missing
        lea     rdi, [c_addp]
        mov     esi, [mt_ask]
        mov     ecx, [mt_route]
        call    e_vector
        mov     edi, ACT_SILU
        mov     esi, [mt_ask]
        mov     ecx, [mt_route]
        call    e_act
        mov     ecx, 1
        ONE_MATRIX G_GO_OUT, [mt_ask], [mt_route], [mt_answer]
        lea     rdi, [c_go_on]
        mov     esi, [mt_now]
        mov     edx, [mt_change]
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     ecx, [mt_meta]
        add     ecx, [mt_route]
        add     ecx, 2
        mov     [rax+OP.i], ecx
        mov     ecx, [mt_answer]
        mov     [rax+OP.j], ecx
        mov     ecx, [mt_limit]
        mov     [rax+OP.f], ecx
        call    metis_write
        mov     esi, [mt_before]
        mov     edx, [mt_now]
        mov     ecx, [hp_embd]
        jmp     e_copy
.add:
        mov     esi, [mt_ask]
        jmp     metis_features.add_to

; Attention has the same matrix in every pass, and a small one beside it that counts differently in each:
; edx = floats of queries, keys and values, that stand at [at_raw]
metis_lora:
        SAVE    rbx, r12
        mov     ebx, edx
        lea     rdi, [r15+S_QKV]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        HAS     S_PASS_DOWN, .missing
        mov     rax, [r15+S_PASS_DOWN+SL.w]
        mov     r12d, [rax+TN.ne1]
        mov     esi, [at_in]
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_PASS_DOWN, REF(B_G, 0), r12d
        call    g_run
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_PASS_UP, REF(B_A, 0), ebx
        call    g_run
        lea     rdi, [r15+S_PASS_GATE]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, [mt_passes]
        call    vec_data
        mov     rcx, rax
        mov     eax, r14d
        xor     edx, edx
        div     dword [mt_phys]
        movss   xmm0, [rcx+rax*4]
        mov     esi, [at_raw]
        mov     edx, REF(B_A, 0)
        mov     ecx, ebx
        RESTORE rbx, r12
        jmp     e_addf
.missing:
        lea     rdi, [r15+S_PASS_DOWN]
        jmp     slot_missing

; The experts and the network that all tokens share work with a smaller vector.  The router sees the features
; behind it.  esi = input, edx = result
metis_ffn:
        SAVE    rbx, rbp, r12, r13
        mov     [moe_out], edx
        mov     ebx, esi
        lea     rdi, [r15+S_LAT_DOWN]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     eax, [rax+TN.ne1]
        mov     [moe_n], eax
        test    eax, eax
        jz      moe_std.bad
        test    eax, 15
        jnz     not_supported
        lea     rdi, [r15+S_ROUTER]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     r12d, [rax+TN.ne1]      ; experts
        mov     rdi, [hp_used_kv]
        mov     esi, r14d
        xor     edx, edx
        call    hp_layer
        cmp     eax, r12d
        cmova   eax, r12d
        test    eax, eax
        jz      moe_std.bad
        mov     ebp, eax                ; experts per token
        mov     esi, ebx
        mov     edx, [hp_embd]
        call    g_begin
        GSLOT   S_LAT_DOWN, REF(B_Q, 0), [moe_n]
        call    g_run
        mov     esi, [moe_n]
        add     esi, REF(B_Q, 0)
        mov     edx, [mt_feats]
        mov     ecx, [mt_route]
        call    e_copy
        mov     esi, REF(B_Q, 0)
        mov     edx, [moe_n]
        add     edx, [mt_route]
        call    g_begin
        GSLOT   S_ROUTER, REF(B_R, 0), r12d
        call    g_run
        call    moe_std.route
        lea     rdi, [r15+S_EXP_EMBD]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        mov     rdi, rax
        mov     esi, [mt_route]
        mov     edx, r12d
        call    rows_data
        mov     r13, rax
        lea     rdi, [c_experts_asked]
        mov     esi, [mt_meta]
        mov     ecx, [mt_route]
        add     ecx, 16
        xor     edx, edx
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        mov     [rax+OP.p], r13
        mov     dword [rax+OP.from], REF(B_R, 0)
        mov     [rax+OP.n], r12d
        mov     [rax+OP.m], ebp
        mov     ecx, [mt_route]
        mov     [rax+OP.step], ecx

        mov     ebx, REF(B_Q, 0)
        mov     r13d, REF(B_A, 0)
        mov     esi, ebx
        mov     edx, [moe_n]
        call    g_begin
        call    moe_std.shared_in
        call    moe_std.kinds
        call    g_run
        cmp     dword [g_rest], 1       ; does the vector have to be turned for them?
        jne     .vector_known
        mov     ebx, REF(B_H, 0)
.vector_known:
        call    moe_op
        lea     rdi, [r15+S_DOWN_SH]
        mov     rax, [rdi+SL.w]
        test    rax, rax
        jz      slot_missing
        lea     rdi, [r15+S_GATE_SH]
        cmp     qword [rdi+SL.w], 0
        je      slot_missing
        mov     r12d, [rax+TN.ne0]
        mov     edi, [rc_act]
        mov     esi, REF(B_G, 0)
        lea     edx, [r12+REF(B_G, 0)+15]
        and     edx, -16
        mov     ecx, r12d
        call    e_gate
        mov     esi, REF(B_G, 0)
        mov     edx, r12d
        call    g_begin
        GSLOT   S_DOWN_SH, REF(B_E, 0), [moe_n]
        call    g_run
        mov     esi, r13d
        mov     edx, REF(B_E, 0)
        mov     ecx, [moe_n]
        call    e_add
        mov     esi, r13d
        mov     edx, [moe_n]
        call    g_begin
        GSLOT   S_LAT_UP, [moe_out], [hp_embd]
        call    g_run
        RESTORE rbx, rbp, r12, r13
        ret

; ---- operations -----------------------------------------------------------------------

c_empty:                                ; a = zeros
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        ret

; a = what the memory answers to the question b: the sum of the m values at i, each times its share
; softmax(key . b / sqrt(n)).  The keys are at the beginning of B_P
c_recall:
        AT      r12, to
        AT      r13, from
        mov     eax, REF(B_P, 0)
        call    ref_at
        mov     rdi, r13
        mov     rsi, rax
        mov     edx, [r15+OP.m]
        mov     rcx, r14
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        cvtsi2ss xmm1, dword [r15+OP.n]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        mov     rdi, r14
        mov     esi, [r15+OP.m]
        call    [k_scale]
        mov     rdi, r14
        mov     esi, [r15+OP.m]
        call    [k_softmax]
        mov     rdi, r12
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     r13, rax
        xor     ebp, ebp
.value:
        mov     rdi, r12
        mov     rsi, r13
        movss   xmm0, [r14+rbp*4]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.n]
        lea     r13, [r13+rax*4]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .value
        ret

; Each of the m streams a gets its own of the vectors b, times sigmoid(stream . its row of p + its number in q).
; i = the mean of all those vectors
c_streams_gated:
        AT      r12, to
        AT      r13, from
        xor     ebp, ebp
.gate:
        mov     eax, [r15+OP.n]
        imul    rax, rbp
        lea     rdi, [r12+rax*4]
        mov     rsi, [r15+OP.p]
        lea     rsi, [rsi+rax*4]
        mov     edx, 1
        lea     rcx, [r14+rbp*4]
        mov     r8d, [r15+OP.n]
        call    [k_dots]
        mov     rax, [r15+OP.q]
        movss   xmm0, [r14+rbp*4]
        addss   xmm0, [rax+rbp*4]
        movss   [r14+rbp*4], xmm0
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .gate
        mov     rdi, r14
        mov     ecx, ebp
        call    [k_sigmoid]
        mov     eax, [r15+OP.i]
        call    ref_at
        push    rax
        mov     rdi, rax
        mov     ecx, [r15+OP.n]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.stream:
        mov     rdi, r12
        mov     rsi, r13
        movss   xmm0, [r14+rbp*4]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     rdi, [rsp]
        mov     rsi, r13
        movss   xmm0, [hy_mean]
        mov     ecx, [r15+OP.n]
        call    [k_axpy]
        mov     eax, [r15+OP.n]
        lea     r12, [r12+rax*4]
        lea     r13, [r13+rax*4]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .stream
        pop     rax
        ret

; a = the sum of the rows p (step floats) of the m experts that the token asks, each times its weight.  Behind it:
; the entropy of softmax(b), n scores, and the largest share
c_experts_asked:
        AT      r12, to
        AT      r13, from
        mov     rdi, r12
        mov     ecx, [r15+OP.step]
        xor     eax, eax
        rep     stosd
        xor     ebp, ebp
.expert:
        mov     eax, [moe_row]
        imul    rax, rbx
        add     rax, rbp
        mov     rcx, [moe_w]
        movss   xmm0, [rcx+rax*4]
        mov     rcx, [moe_sel]
        mov     esi, [rcx+rax*4]
        mov     ecx, [r15+OP.step]
        imul    rsi, rcx
        shl     rsi, 2
        add     rsi, [r15+OP.p]
        mov     rdi, r12
        call    [k_axpy]
        inc     ebp
        cmp     ebp, [r15+OP.m]
        jb      .expert
        mov     rdi, r14
        mov     rsi, r13
        mov     ecx, [r15+OP.n]
        rep     movsd
        mov     rdi, r14
        mov     esi, [r15+OP.n]
        call    [k_softmax]
        xorpd   xmm5, xmm5              ; the entropy,
        xorps   xmm6, xmm6              ;   and the largest
        xor     ebp, ebp
.share:
        movss   xmm7, [r14+rbp*4]
        maxss   xmm6, xmm7
        movaps  xmm0, xmm7
        maxss   xmm0, [mt_low]
        minss   xmm0, [f_one]
        cvtss2sd xmm0, xmm0
        call    ln_d
        cvtss2sd xmm7, xmm7
        mulsd   xmm0, xmm7
        subsd   xmm5, xmm0
        inc     ebp
        cmp     ebp, [r15+OP.n]
        jb      .share
        cvtsd2ss xmm5, xmm5
        mov     eax, [r15+OP.step]
        movss   [r12+rax*4], xmm5
        movss   [r12+rax*4+4], xmm6
        ret

; How likely it goes on, at i: sigmoid(j + tanh(rms(b) / rms(a)) - 1/2), what is in it held within f.  n floats
c_go_on:
        AT      rdi, to
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        push    rax
        movss   [rsp], xmm0
        AT      rdi, from
        mov     ecx, [r15+OP.n]
        call    [k_sumsq]
        cvtsi2ss xmm2, dword [r15+OP.n]
        divss   xmm0, xmm2
        sqrtss  xmm0, xmm0
        movss   xmm1, [rsp]
        pop     rax
        divss   xmm1, xmm2
        sqrtss  xmm1, xmm1
        maxss   xmm1, [mt_least]
        divss   xmm0, xmm1
        movss   [r14], xmm0
        mov     rdi, r14
        mov     ecx, 1
        movss   xmm0, [f_one]
        movss   xmm1, xmm0
        call    [k_tanhs]
        mov     eax, [r15+OP.j]
        call    ref_at
        movss   xmm0, [r14]
        subss   xmm0, [f_half]
        addss   xmm0, [rax]
        movss   xmm1, [r15+OP.f]
        xorps   xmm2, xmm2
        subss   xmm2, xmm1
        minss   xmm0, xmm1
        maxss   xmm0, xmm2
        movss   [r14], xmm0
        mov     rdi, r14
        mov     ecx, 1
        call    [k_sigmoid]
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     ecx, [r14]
        mov     [rax], ecx
        ret

section .rdata
        align   4, db 0
mt_low:         dd 1.0e-9
mt_least:       dd 1.0e-6
section CODE
