; ======================================================================
; qwenvl.asm - the picture encoders of the Qwen vision models (Qwen2-VL,
; Qwen2.5-VL and Qwen3-VL / Qwen3.5), and the rotary positions with three
; numbers that their text models count (M-RoPE and interleaved M-RoPE).
;
; The encoder is a transformer over patches, taken in squares of 2 x 2
; that the end of it merges into one vector.  Its attention turns queries
; and keys by row and column; in Qwen2.5 most layers look only inside
; windows of 8 x 8 patches; Qwen3-VL adds learned position embeddings
; (resized bilinearly) and deepstack branches whose vectors are added to
; the early layers of the text model.  A picture keeps its proportions,
; so every picture has its own number of vectors.
;
; In the text model the vectors of a picture share one position "in time"
; and differ by row and column; what follows the picture goes on at the
; larger of the two sides.  These positions are worked out from the
; tokens in the cache alone, on the processor, where the tables of
; cosines and sines are made for every device.
; ======================================================================

QW_PATCHES      equ 20000               ; no picture has more
QW_ROPE_BYTES   equ 16384               ; of the cosines and sines of one token
VIS_DEEP        equ 16                  ; deepstack branches of Qwen3-VL

struc VD                                ; a deepstack feature branch
  .layer        resd 1                  ; encoder layer index
  .hid          resd 1                  ; hidden width of fc1 -> fc2
  .hpad         resd 1
  .pad          resd 1
  .norm         resq 1
  .normb        resq 1
  .fc1          resq 1
  .fc1b         resq 1
  .fc2          resq 1
  .fc2b         resq 1
endstruc

struc QV                                ; what one picture is encoded with: as VF, then more
  .vf           resb VF_size
  .m            resq 1                  ; the four patches of a square as one column
  .mh           resq 1
  .mo           resq 1
  .order        resq 1                  ; the patch of every column: row | column << 16
  .unit         resq 1                  ; the square of every four columns
  .win          resq 1                  ; windows: first column, columns
  .windows      resd 1
  .units        resd 1
  .cos          resq 1
  .sin          resq 1
  .gw           resd 1                  ; patches to a side
  .gh           resd 1
  .uw           resd 1                  ; squares to a row
  .result       resq 1
endstruc

section .rdata
        align   8, db 0
qw_theta_ln:    dq 9.210340371976184    ; ln 10000
qw_quick:       dd 1.702
qw_suffix_qkv:  db "attn_qkv", 0
qw_suffix_gate: db "ffn_gate", 0
qw_ds_norm:     db "norm", 0
qw_ds_fc1:      db "fc1", 0
qw_ds_fc2:      db "fc2", 0

section .bss
        alignb  8
vs_kind         resd 1                  ; VK_*
vs_square       resd 1                  ; 1 = the tokens of a picture see each other, and are read together
vs_hidden       resd 1                  ; of the projector
vs_hpad         resd 1
vs_hpad_max     resd 1                  ; largest hidden width across mm and deepstack
vs_mpad         resd 1                  ; four patches, rounded up
vs_opad         resd 1
vs_pattern      resd 1                  ; every how many layers one looks at everything, 0 = every layer
vs_min_px       resd 1
vs_max_px       resd 1
vs_mm0          resq 1
vs_mm0b         resq 1
vs_mm1          resq 1
vs_mm1b         resq 1
vs_pre          resq 1                  ; a norm before the layers, 0 = none
vs_pre_b        resq 1
vs_pos_f        resq 1                  ; Qwen3-VL learned position embeddings in floats (s * s * vs_dpad)
vs_pos_side     resd 1                  ; s (patches to a side)
vs_deep_n       resd 1                  ; deepstack branches of Qwen3-VL
vs_dslice       resd 1                  ; floats per deepstack slice in B_P, rounded up to 16
vs_act          resd 1                  ; of the network: 0 = quick GELU, 1 = GELU, 2 = SiLU
vs_mrope        resd 1                  ; 1 = positions with three numbers, 2 = interleaved
vs_sect         resd 4
vs_deep         resb VIS_DEEP * VD_size
vs_dims         resd 0x4000             ; of every picture: vectors to a row | rows << 16
qw_rows         resb 3 * QW_ROPE_BYTES
section CODE

; ---- the projector file ------------------------------------------------

; rdi, esi = name of a number that may be missing, edx = what it is then -> eax
qw_key:
        push    rdx
        call    kv_find
        pop     rdx
        test    rax, rax
        jz      .none
        mov     rdi, rax
        jmp     kv_int
.none:
        mov     eax, edx
        ret

; rdi, esi = name -> eax = 1 when it says so
qw_flag:
        xor     edx, edx
        jmp     qw_key

; rdi = suffix, esi = layer, edx = 1: the bias, ebx = floats it has -> rax, 0 when there is none
qw_bias:
        call    vis_block_name
qw_opt_vec:                             ; rdi, esi = name, ebx = floats -> rax or 0
        push    rdi
        push    rsi
        call    tensor_find
        pop     rsi
        pop     rdi
        test    rax, rax
        jz      .ret
        jmp     vis_vector
.ret:
        ret

; rdi = suffix ("norm", "fc1", "fc2"), esi = layer, edx = 0 (.weight) or 1 (.bias)
; -> vs_name = "v.deepstack.N.suffix.weight" or ".bias"; rdi = it, esi = bytes
qw_deep_name:
        SAVE    r12, r13
        mov     r12, rdi
        mov     r13d, edx
        lea     rdi, [vs_name]
        mov     dword [rdi], "v.de"
        mov     dword [rdi+4], "epst"
        mov     dword [rdi+8], "ack."
        add     rdi, 12
        mov     eax, esi
        cmp     eax, 10
        jb      .one
        xor     edx, edx
        mov     ecx, 10
        div     ecx
        add     al, '0'
        stosb
        mov     eax, edx
.one:
        add     al, '0'
        stosb
        mov     al, '.'
        stosb
.copy:
        mov     al, [r12]
        inc     r12
        test    al, al
        jz      .copied
        stosb
        jmp     .copy
.copied:
        test    r13d, r13d
        jnz     .bias
        mov     dword [rdi], ".wei"
        mov     dword [rdi+4], "ght"
        add     rdi, 7
        jmp     .done
.bias:
        mov     dword [rdi], ".bia"
        mov     byte [rdi+4], 's'
        add     rdi, 5
.done:
        lea     rax, [vs_name]
        sub     rdi, rax
        mov     esi, edi
        mov     rdi, rax
        RESTORE r12, r13
        ret

; rax = a TN of the file -> rax = my TN of its rows ebp .. ebp + ecx - 1, each of edx numbers
qw_rows_of:
        SAVE    rbx
        sub     rsp, TN_size + 8
        mov     rsi, rax
        mov     rdi, rsp
        mov     ebx, ecx
        mov     ecx, TN_size
        rep     movsb
        mov     eax, ebp
        imul    rax, [rsp+TN.rowb]
        add     [rsp+TN.data], rax
        mov     ecx, ebx
        mov     [rsp+TN.ne1], rcx
        mov     rax, rsp
        call    vis_fit
        add     rsp, TN_size + 8
        RESTORE rbx
        ret

; vs_kind is known.  Reads everything but the text model's side
qw_begin:
        SAVE    rbx, rbp, r12, r13, r14, r15
        VIS_KEY "clip.vision.embedding_length", vs_d
        VIS_KEY "clip.vision.attention.head_count", vs_heads
        VIS_KEY "clip.vision.feed_forward_length", vs_ff
        VIS_KEY "clip.vision.block_count", vs_layers
        VIS_KEY "clip.vision.patch_size", vs_patch
        VIS_KEY "clip.vision.projection_dim", vs_out
        LSTR    rdi, esi, "clip.vision.attention.layer_norm_epsilon"
        call    kv_find
        test    rax, rax
        jz      vis_bad
        mov     rdi, rax
        call    kv_flt
        movss   [vs_eps], xmm0
        LSTR    rdi, esi, "clip.vision.image_mean"
        lea     rdx, [vs_mean]
        call    vis_three
        LSTR    rdi, esi, "clip.vision.image_std"
        lea     rdx, [vs_std]
        call    vis_three
        LSTR    rdi, esi, "clip.vision.spatial_merge_size"
        mov     edx, 2
        call    qw_key
        cmp     eax, 2
        jne     vis_bad
        mov     dword [vs_merge], 2
        xor     eax, eax
        mov     [vs_pattern], eax
        cmp     dword [vs_kind], VK_QWEN25
        jne     .pattern_done
        LSTR    rdi, esi, "clip.vision.n_wa_pattern"
        call    vis_key
        cmp     eax, VIS_LAYERS
        ja      vis_bad
        mov     [vs_pattern], eax
.pattern_done:
        LSTR    rdi, esi, "clip.use_gelu"
        call    qw_flag
        mov     ebx, eax
        LSTR    rdi, esi, "clip.use_silu"
        call    qw_flag
        test    eax, eax
        setnz   al
        movzx   eax, al
        add     eax, eax
        test    ebx, ebx
        jz      .activation
        test    eax, eax
        jnz     vis_bad
        inc     eax
.activation:
        mov     [vs_act], eax
        ; the sizes that can be calculated with
        mov     eax, [vs_d]
        dec     eax
        cmp     eax, 8192
        jae     vis_bad
        mov     ecx, [vs_heads]
        test    ecx, ecx
        jz      vis_bad
        mov     eax, [vs_d]
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     vis_bad
        test    eax, 3                  ; a pair of pairs: rows and columns
        jnz     vis_bad
        mov     [vs_dh], eax
        add     eax, 15
        and     eax, -16
        mov     [vs_dhpad], eax
        mov     eax, [vs_d]
        add     eax, 15
        and     eax, -16
        mov     [vs_dpad], eax
        mov     eax, [vs_d]
        lea     eax, [rax*4+15]
        and     eax, -16
        mov     [vs_mpad], eax
        mov     eax, [vs_ff]
        dec     eax
        cmp     eax, 32768
        jae     vis_bad
        add     eax, 16
        and     eax, -16
        mov     [vs_ffpad], eax
        mov     eax, [vs_out]
        dec     eax
        cmp     eax, 32768
        jae     vis_bad
        test    dword [vs_out], 3
        jnz     vis_bad
        mov     eax, [vs_out]
        add     eax, 15
        and     eax, -16
        mov     [vs_opad], eax
        mov     eax, [vs_layers]
        dec     eax
        cmp     eax, VIS_LAYERS
        jae     vis_bad
        mov     eax, [vs_patch]
        sub     eax, 2
        cmp     eax, 62
        ja      vis_bad
        mov     eax, [vs_patch]
        imul    eax, eax
        lea     eax, [rax+rax*2+15]
        and     eax, -16
        mov     [vs_pp], eax
        ; the fewest and the most pixels, as llama.cpp chooses them: 8 to 4096 vectors, the file may say
        ; otherwise, and no more than 2116 vectors either way
        mov     ebx, [vs_patch]
        add     ebx, ebx
        imul    ebx, ebx                ; pixels of a vector
        LSTR    rdi, esi, "clip.vision.image_min_pixels"
        lea     edx, [rbx*8]
        call    qw_key
        cmp     rax, 0x3FFFFFFF
        ja      vis_bad
        mov     [vs_min_px], eax
        LSTR    rdi, esi, "clip.vision.image_max_pixels"
        mov     edx, ebx
        shl     edx, 12
        call    qw_key
        imul    ecx, ebx, 2116
        cmp     rax, rcx
        ja      .most
        test    eax, eax
        jnz     .most_set
.most:
        mov     eax, ecx
.most_set:
        mov     [vs_max_px], eax
        cmp     [vs_min_px], eax
        jbe     .least_set
        mov     [vs_min_px], eax
.least_set:

        ; the patches: two convolutions over the same picture (two frames of a video would differ), so
        ; one matrix that is their sum
        mov     eax, [vs_d]
        imul    eax, [vs_pp]
        lea     edi, [rax*4+256]
        call    plat_alloc
        mov     r14, rax                ; the sum
        mov     edi, [vs_pp]
        lea     edi, [rdi*4+256]
        call    plat_alloc
        mov     r15, rax                ; a row
        LSTR    rdi, esi, "v.patch_embd.weight"
        call    .patch
        LSTR    rdi, esi, "v.patch_embd.weight.1"
        call    .patch
        mov     ecx, [vs_d]
        mov     edx, [vs_pp]
        mov     r8, r14
        mov     r9d, T_F32
        call    vis_tn
        mov     [vs_patch_w], rax
        mov     rdi, r15
        call    plat_free
        mov     qword [vs_patch_b], 0
        mov     qword [vs_pos_f], 0
        mov     dword [vs_pos_side], 0
        mov     dword [vs_deep_n], 0
        mov     dword [vs_hpad_max], 0
        cmp     dword [vs_kind], VK_QWEN3
        jne     .pre_norm
        mov     ebx, [vs_d]
        LSTR    rdi, esi, "v.patch_embd.bias"
        call    vis_vector
        mov     [vs_patch_b], rax
        ; learned position embeddings, decoded to floats for bilinear resizing
        LSTR    rdi, esi, "v.position_embd.weight"
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     r14, rax
        mov     ecx, [vs_d]
        cmp     [r14+TN.ne0], rcx
        jne     vis_bad
        cmp     qword [r14+TN.ne2], 1
        jne     vis_bad
        mov     rax, [r14+TN.ne1]
        mov     ecx, 1
.sqrt:
        mov     edx, ecx
        imul    edx, ecx
        cmp     rdx, rax
        jae     .sqrtd
        inc     ecx
        cmp     ecx, 256
        jbe     .sqrt
        jmp     vis_bad
.sqrtd:
        cmp     rdx, rax
        jne     vis_bad
        mov     [vs_pos_side], ecx
        mov     ebp, eax                ; rows = s * s
        imul    eax, [vs_dpad]
        call    vis_floats
        mov     [vs_pos_f], rax
        mov     r15, rax
        xor     ebx, ebx
.pos_row:
        mov     rdi, r14
        mov     esi, ebx
        mov     eax, ebx
        imul    eax, [vs_dpad]
        lea     rdx, [r15+rax*4]
        push    r14
        mov     r14, [vs_scr]
        call    tensor_row
        pop     r14
        inc     ebx
        cmp     ebx, ebp
        jb      .pos_row
.pre_norm:

        ; the norm before the layers, when there is one
        mov     qword [vs_pre], 0
        mov     qword [vs_pre_b], 0
        LSTR    rdi, esi, "v.pre_ln.weight"
        call    tensor_find
        test    rax, rax
        jz      .layers
        mov     ebx, [vs_d]
        LSTR    rdi, esi, "v.pre_ln.weight"
        call    vis_vector
        mov     [vs_pre], rax
        LSTR    rdi, esi, "v.pre_ln.bias"
        call    tensor_find
        test    rax, rax
        jz      .layers
        LSTR    rdi, esi, "v.pre_ln.bias"
        call    vis_vector
        mov     [vs_pre_b], rax
.layers:
        xor     r12d, r12d
        lea     r13, [vs_layer]
.layer:
        ; queries, keys and values: one matrix, or three
        lea     rdi, [qw_suffix_qkv]
        mov     esi, r12d
        xor     edx, edx
        call    vis_block_name
        call    tensor_find
        test    rax, rax
        jz      .three
        mov     r14, rax
        mov     ecx, [vs_d]
        cmp     [r14+TN.ne0], rcx
        jne     vis_bad
        lea     ecx, [rcx+rcx*2]
        cmp     [r14+TN.ne1], rcx
        jne     vis_bad
        cmp     qword [r14+TN.ne2], 1
        jne     vis_bad
%macro QW_PART 2                        ; which third, field
        imul    ebp, dword [vs_d], %1
        mov     rax, r14
        mov     ecx, [vs_d]
        mov     edx, [vs_d]
        call    qw_rows_of
        mov     [r13+%2], rax
%endmacro
        QW_PART 0, VL.q
        QW_PART 1, VL.k
        QW_PART 2, VL.v
        lea     rdi, [qw_suffix_qkv]
        mov     esi, r12d
        mov     edx, 1
        imul    ebx, dword [vs_d], 3
        call    qw_bias
        mov     qword [r13+VL.qb], 0
        mov     qword [r13+VL.kb], 0
        mov     qword [r13+VL.vb], 0
        test    rax, rax
        jz      .joined
        mov     [r13+VL.qb], rax
        mov     ecx, [vs_d]
        lea     rax, [rax+rcx*4]
        mov     [r13+VL.kb], rax
        lea     rax, [rax+rcx*4]
        mov     [r13+VL.vb], rax
        jmp     .joined
.three:
        VIS_MATRIX vs_suffix_q, VL.q, vs_d, vs_d
        VIS_MATRIX vs_suffix_k, VL.k, vs_d, vs_d
        VIS_MATRIX vs_suffix_v, VL.v, vs_d, vs_d
%macro QW_BIAS 3                        ; suffix, field, floats
        lea     rdi, [%1]
        mov     esi, r12d
        mov     edx, 1
        mov     ebx, [%3]
        call    qw_bias
        mov     [r13+%2], rax
%endmacro
        QW_BIAS vs_suffix_q, VL.qb, vs_d
        QW_BIAS vs_suffix_k, VL.kb, vs_d
        QW_BIAS vs_suffix_v, VL.vb, vs_d
.joined:
        VIS_MATRIX vs_suffix_o, VL.o, vs_d, vs_d
        QW_BIAS vs_suffix_o, VL.ob, vs_d
        ; the two layers of the network in every block; files made by the first converter have their
        ; names the other way round: the one that takes vs_d numbers is the first
        mov     qword [r13+VL.gate], 0
        mov     qword [r13+VL.gateb], 0
        lea     rdi, [vs_suffix_up]
        mov     esi, r12d
        xor     edx, edx
        call    vis_block_name
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     ecx, [vs_d]
        cmp     [rax+TN.ne0], rcx
        je      .straight
        VIS_MATRIX vs_suffix_down, VL.up, vs_ff, vs_d
        VIS_MATRIX vs_suffix_up, VL.down, vs_d, vs_ff
        QW_BIAS vs_suffix_down, VL.upb, vs_ff
        QW_BIAS vs_suffix_up, VL.downb, vs_d
        jmp     .network
.straight:
        VIS_MATRIX vs_suffix_up, VL.up, vs_ff, vs_d
        VIS_MATRIX vs_suffix_down, VL.down, vs_d, vs_ff
        QW_BIAS vs_suffix_up, VL.upb, vs_ff
        QW_BIAS vs_suffix_down, VL.downb, vs_d
.network:
        lea     rdi, [qw_suffix_gate]
        mov     esi, r12d
        xor     edx, edx
        call    vis_block_name
        call    tensor_find
        test    rax, rax
        jz      .no_gate
        cmp     dword [vs_act], 2       ; (a gate goes with SiLU)
        jne     vis_bad
        VIS_MATRIX qw_suffix_gate, VL.gate, vs_ff, vs_d
        QW_BIAS qw_suffix_gate, VL.gateb, vs_ff
.no_gate:
        VIS_VECTOR vs_suffix_n1, VL.n1, vs_d, 0
        QW_BIAS vs_suffix_n1, VL.n1b, vs_d
        VIS_VECTOR vs_suffix_n2, VL.n2, vs_d, 0
        QW_BIAS vs_suffix_n2, VL.n2b, vs_d
        ; Qwen3-VL deepstack branch at this encoder layer, when present
        cmp     dword [vs_kind], VK_QWEN3
        jne     .layer_next
        lea     rdi, [qw_ds_fc1]
        mov     esi, r12d
        xor     edx, edx
        call    qw_deep_name
        call    tensor_find
        test    rax, rax
        jz      .layer_next
        mov     r14, rax                ; fc1.weight
        mov     eax, [vs_deep_n]
        cmp     eax, VIS_DEEP
        jae     vis_bad
        imul    eax, eax, VD_size
        lea     r15, [vs_deep]
        add     r15, rax
        mov     [r15+VD.layer], r12d
        imul    ecx, dword [vs_d], 4
        cmp     [r14+TN.ne0], rcx
        jne     vis_bad
        cmp     qword [r14+TN.ne2], 1
        jne     vis_bad
        mov     rax, [r14+TN.ne1]
        lea     rcx, [rax-1]
        cmp     rcx, 32768
        jae     vis_bad
        test    eax, 3
        jnz     vis_bad
        mov     [r15+VD.hid], eax
        mov     ebp, eax
        add     eax, 15
        and     eax, -16
        mov     [r15+VD.hpad], eax
        cmp     eax, [vs_hpad_max]
        jbe     .ds_hpad
        mov     [vs_hpad_max], eax
.ds_hpad:
        mov     rax, r14
        mov     ecx, ebp
        imul    edx, dword [vs_d], 4
        call    vis_fit
        mov     [r15+VD.fc1], rax
        lea     rdi, [qw_ds_fc1]
        mov     esi, r12d
        mov     edx, 1
        call    qw_deep_name
        mov     ebx, ebp
        call    qw_opt_vec
        mov     [r15+VD.fc1b], rax
        lea     rdi, [qw_ds_fc2]
        mov     esi, r12d
        xor     edx, edx
        call    qw_deep_name
        mov     ecx, [vs_out]
        mov     edx, ebp
        call    vis_matrix
        mov     [r15+VD.fc2], rax
        lea     rdi, [qw_ds_fc2]
        mov     esi, r12d
        mov     edx, 1
        call    qw_deep_name
        mov     ebx, [vs_out]
        call    qw_opt_vec
        mov     [r15+VD.fc2b], rax
        lea     rdi, [qw_ds_norm]
        mov     esi, r12d
        xor     edx, edx
        call    qw_deep_name
        imul    ebx, dword [vs_d], 4
        call    vis_vector
        mov     [r15+VD.norm], rax
        lea     rdi, [qw_ds_norm]
        mov     esi, r12d
        mov     edx, 1
        call    qw_deep_name
        imul    ebx, dword [vs_d], 4
        call    qw_opt_vec
        mov     [r15+VD.normb], rax
        inc     dword [vs_deep_n]
.layer_next:
        add     r13, VL_size
        inc     r12d
        cmp     r12d, [vs_layers]
        jb      .layer

        ; the end of the encoder and the projector
        mov     ebx, [vs_d]
        LSTR    rdi, esi, "v.post_ln.weight"
        call    vis_vector
        mov     [vs_post], rax
        mov     qword [vs_post_b], 0
        LSTR    rdi, esi, "v.post_ln.bias"
        call    tensor_find
        test    rax, rax
        jz      .post
        LSTR    rdi, esi, "v.post_ln.bias"
        call    vis_vector
        mov     [vs_post_b], rax
.post:
        LSTR    rdi, esi, "mm.0.weight"
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     rax, [rax+TN.ne1]
        lea     rcx, [rax-1]
        cmp     rcx, 32768
        jae     vis_bad
        test    eax, 3
        jnz     vis_bad
        mov     [vs_hidden], eax
        add     eax, 15
        and     eax, -16
        mov     [vs_hpad], eax
        cmp     eax, [vs_hpad_max]
        jbe     .hpad_ok
        mov     [vs_hpad_max], eax
.hpad_ok:
        mov     ecx, [vs_hidden]
        imul    edx, dword [vs_d], 4
        LSTR    rdi, esi, "mm.0.weight"
        call    vis_matrix
        mov     [vs_mm0], rax
        mov     ecx, [vs_out]
        mov     edx, [vs_hidden]
        LSTR    rdi, esi, "mm.2.weight"
        call    vis_matrix
        mov     [vs_mm1], rax
        mov     ebx, [vs_hidden]
        LSTR    rdi, esi, "mm.0.bias"
        call    vis_vector
        mov     [vs_mm0b], rax
        mov     ebx, [vs_out]
        LSTR    rdi, esi, "mm.2.bias"
        call    vis_vector
        mov     [vs_mm1b], rax
        mov     eax, [vs_deep_n]
        inc     eax
        imul    eax, [vs_out]
        mov     [vs_width], eax
        call    vis_detach
        mov     dword [vs_on], 1
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.patch:                                 ; rdi, esi = a convolution: added to r14, r15 = a row's room
        SAVE    rbx, rbp, r12
        sub     rsp, TN_size + 8
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     ecx, [vs_patch]
        cmp     [rax+TN.ne0], rcx
        jne     vis_bad
        cmp     [rax+TN.ne1], rcx
        jne     vis_bad
        cmp     qword [rax+TN.ne2], 3
        jne     vis_bad
        mov     ecx, [vs_d]
        cmp     [rax+TN.ne3], rcx
        jne     vis_bad
        cmp     dword [rax+TN.blkn], 1
        jne     vis_bad
        mov     rsi, rax
        mov     rdi, rsp
        mov     ecx, TN_size
        rep     movsb
        imul    eax, dword [vs_patch], 3
        imul    eax, [vs_patch]
        mov     [rsp+TN.ne0], rax
        mov     ecx, [vs_d]
        mov     [rsp+TN.ne1], rcx
        mov     ecx, [rsp+TN.blkb]
        imul    rcx, rax
        mov     [rsp+TN.rowb], rcx
        mov     ebp, eax                ; numbers in a row
        xor     ebx, ebx
        mov     r12, r14
.row:
        mov     rdi, rsp
        mov     esi, ebx
        mov     rdx, r15
        push    r14
        mov     r14, [vs_scr]
        call    tensor_row
        pop     r14
        xor     ecx, ecx
.add:
        movss   xmm0, [r12+rcx*4]
        addss   xmm0, [r15+rcx*4]
        movss   [r12+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .add
        mov     eax, [vs_pp]
        lea     r12, [r12+rax*4]
        inc     ebx
        cmp     ebx, [vs_d]
        jb      .row
        add     rsp, TN_size + 8
        RESTORE rbx, rbp, r12
        ret

; ---- the size of a picture ----------------------------------------------

; edi = width, esi = height -> eax, edx = those the encoder sees: whole squares of 2 x 2 patches
qw_size:
        mov     edx, [vs_patch]
        add     edx, edx
        mov     ecx, [vs_min_px]
        mov     r8d, [vs_max_px]
        mov     r9d, 1                  ; halves to even, as Python rounds
        jmp     pic_size

; ---- the encoder ---------------------------------------------------------

; r15 = QV: which patch stands in which column, the squares and the windows
qw_order:
        SAVE    rbx, rbp, r12, r13, r14
        mov     eax, 112                ; the side of a window in pixels
        xor     edx, edx
        div     dword [vs_patch]
        shr     eax, 1                  ; in squares
        cmp     dword [vs_pattern], 0
        jne     .side
        mov     eax, 0x10000            ; one window: everything
.side:
        test    eax, eax
        jnz     .sized
        inc     eax
.sized:
        mov     ebp, eax                ; squares to a side of a window
        xor     r12d, r12d              ; column
        xor     r13d, r13d              ; its window
        xor     ebx, ebx                ; square row of the window
.window_row:
        xor     r14d, r14d              ; square column of the window
.window:
        mov     r10, [r15+QV.win]
        mov     [r10+r13*8], r12d
        xor     r8d, r8d                ; row in the window
.row:
        lea     eax, [rbx+r8]
        mov     ecx, [r15+QV.gh]
        shr     ecx, 1
        cmp     eax, ecx
        jae     .rows_done
        xor     r9d, r9d                ; column in the window
.square:
        lea     ecx, [r14+r9]
        cmp     ecx, [r15+QV.uw]
        jae     .row_done
        lea     eax, [rbx+r8]           ; the square's place in the picture
        imul    eax, [r15+QV.uw]
        add     eax, ecx
        mov     r10, [r15+QV.unit]
        mov     edx, r12d
        shr     edx, 2
        mov     [r10+rdx*4], eax
        xor     r11d, r11d              ; patch of the square
.patch:
        lea     eax, [rbx+r8]
        add     eax, eax
        mov     edx, r11d
        shr     edx, 1
        add     eax, edx                ; row of the patch
        lea     edx, [r14+r9]
        add     edx, edx
        mov     ecx, r11d
        and     ecx, 1
        add     edx, ecx                ; its column
        shl     edx, 16
        or      eax, edx
        mov     r10, [r15+QV.order]
        mov     [r10+r12*4], eax
        inc     r12d
        inc     r11d
        cmp     r11d, 4
        jb      .patch
        inc     r9d
        cmp     r9d, ebp
        jb      .square
.row_done:
        inc     r8d
        cmp     r8d, ebp
        jb      .row
.rows_done:
        mov     r10, [r15+QV.win]
        mov     eax, r12d
        sub     eax, [r10+r13*8]
        mov     [r10+r13*8+4], eax
        inc     r13d
        add     r14d, ebp
        cmp     r14d, [r15+QV.uw]
        jb      .window
        add     ebx, ebp
        mov     eax, [r15+QV.gh]
        shr     eax, 1
        cmp     ebx, eax
        jb      .window_row
        mov     [r15+QV.windows], r13d
        RESTORE rbx, rbp, r12, r13, r14
        ret

; rdi = where, rsi = the pixels as floats, one colour after the other: the patches as columns
qw_patches:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, rsi
        mov     r13, rdi
        mov     r14d, [r15+QV.gw]
        imul    r14d, [vs_patch]        ; pixels in a line
        mov     ebp, [r15+QV.gh]
        imul    ebp, [vs_patch]
        imul    ebp, r14d               ; pixels of a colour
        xor     ebx, ebx
.column:
        mov     r10, [r15+QV.order]
        mov     r10d, [r10+rbx*4]
        mov     rdi, r13
        xor     r8d, r8d                ; colour
.colour:
        movzx   eax, r10w
        imul    eax, [vs_patch]
        imul    eax, r14d
        mov     ecx, r10d
        shr     ecx, 16
        imul    ecx, [vs_patch]
        add     eax, ecx
        mov     ecx, r8d
        imul    ecx, ebp
        add     eax, ecx
        lea     rsi, [r12+rax*4]
        xor     edx, edx                ; line
.line:
        mov     ecx, [vs_patch]
        rep     movsd
        mov     eax, r14d
        sub     eax, [vs_patch]
        lea     rsi, [rsi+rax*4]
        inc     edx
        cmp     edx, [vs_patch]
        jb      .line
        inc     r8d
        cmp     r8d, 3
        jb      .colour
        mov     eax, [vs_pp]
        lea     r13, [r13+rax*4]
        inc     ebx
        cmp     ebx, [r15+QV.vf+VF.n]
        jb      .column
        RESTORE rbx, rbp, r12, r13, r14
        ret

; the cosines and sines of every column: the first half of a head's pairs turns by the row, the second by
; the column
qw_angles:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 16
        mov     ebp, [vs_dh]
        shr     ebp, 1                  ; pairs of a head
        xor     ebx, ebx                ; pair of a half
        mov     r12d, ebp
        shr     r12d, 1
.pair:
        cvtsi2sd xmm0, ebx              ; 10000 ^ -(j / half)
        cvtsi2sd xmm1, r12d
        divsd   xmm0, xmm1
        mulsd   xmm0, [qw_theta_ln]
        xorpd   xmm0, [m_signbit]
        call    exp_d
        movsd   [rsp], xmm0
        xor     r13d, r13d              ; column
.column:
        mov     rax, [r15+QV.order]
        mov     eax, [rax+r13*4]
        movzx   ecx, ax                 ; row
        shr     eax, 16                 ; column of the patch
        mov     [rsp+8], eax
        mov     r14d, r13d
        imul    r14d, ebp
        add     r14d, ebx               ; this column's pair
        cvtsi2sd xmm0, ecx
        mulsd   xmm0, [rsp]
        call    sincos_d
        cvtsd2ss xmm0, xmm0
        cvtsd2ss xmm1, xmm1
        mov     rax, [r15+QV.sin]
        movss   [rax+r14*4], xmm0
        mov     rax, [r15+QV.cos]
        movss   [rax+r14*4], xmm1
        add     r14d, r12d
        cvtsi2sd xmm0, dword [rsp+8]
        mulsd   xmm0, [rsp]
        call    sincos_d
        cvtsd2ss xmm0, xmm0
        cvtsd2ss xmm1, xmm1
        mov     rax, [r15+QV.sin]
        movss   [rax+r14*4], xmm0
        mov     rax, [r15+QV.cos]
        movss   [rax+r14*4], xmm1
        inc     r13d
        cmp     r13d, [r15+QV.vf+VF.n]
        jb      .column
        inc     ebx
        cmp     ebx, r12d
        jb      .pair
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13, r14
        ret

section .bss
        alignb  8
qj_qv           resq 1                  ; for the jobs
qj_mat          resq 1
section CODE

job_qw_turn:                            ; the queries or keys (qj_mat) of one column per chunk
.next:
        CHUNK   eax, .done
        mov     r10, [qj_qv]
        mov     edx, [vs_dh]
        shr     edx, 1                  ; pairs of a head
        mov     ecx, eax
        imul    ecx, edx
        mov     r8, [r10+QV.cos]
        lea     r8, [r8+rcx*4]
        mov     r9, [r10+QV.sin]
        lea     r9, [r9+rcx*4]
        imul    eax, [vs_dpad]
        mov     rdi, [qj_mat]
        lea     rdi, [rdi+rax*4]
        mov     r11d, [vs_heads]
.head:
        lea     rsi, [rdi+rdx*4]
        xor     ecx, ecx
.pair:
        movss   xmm0, [rdi+rcx*4]
        movss   xmm1, [rsi+rcx*4]
        movaps  xmm2, xmm0
        movaps  xmm3, xmm1
        mulss   xmm0, [r8+rcx*4]        ; x0 cos - x1 sin
        mulss   xmm3, [r9+rcx*4]
        subss   xmm0, xmm3
        mulss   xmm2, [r9+rcx*4]        ; x0 sin + x1 cos
        mulss   xmm1, [r8+rcx*4]
        addss   xmm1, xmm2
        movss   [rdi+rcx*4], xmm0
        movss   [rsi+rcx*4], xmm1
        inc     ecx
        cmp     ecx, edx
        jb      .pair
        lea     rdi, [rsi+rdx*4]
        dec     r11d
        jnz     .head
        jmp     .next
.done:
        ret

job_qw_gate:                            ; h = silu(g) * h, one column per chunk
.next:
        CHUNK   eax, .done
        push    rax
        push    rax
        mov     edi, eax
        imul    rdi, [vj_stride]
        add     rdi, [vj_src]           ; g
        mov     ecx, [vj_n]
        call    [act_kernels + ACT_SILU*16]
        pop     rax
        pop     rax
        imul    rax, [vj_stride]
        mov     rsi, [vj_src]
        add     rsi, rax
        add     rax, [vj_dst]           ; h
        xor     ecx, ecx
.times:
        movups  xmm0, [rax+rcx*4]
        movups  xmm1, [rsi+rcx*4]
        mulps   xmm0, xmm1
        movups  [rax+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, [vj_n]
        jb      .times
        jmp     .next
.done:
        ret

job_qw_silu:                            ; h = silu(h), one column per chunk
.next:
        CHUNK   eax, .done
        push    rax
        push    rax
        mov     edi, eax
        imul    rdi, [vj_stride]
        add     rdi, [vj_dst]
        mov     ecx, [vj_n]
        call    [act_kernels + ACT_SILU*16]
        pop     rax
        pop     rax
        jmp     .next
.done:
        ret

job_qw_quick:                           ; h = h * sigmoid(1.702 h), with g for room
.next:
        CHUNK   eax, .done
        push    rax
        push    rax
        imul    rax, [vj_stride]
        mov     rsi, [vj_dst]
        add     rsi, rax
        mov     rdi, [vj_src]
        add     rdi, rax
        movss   xmm1, [qw_quick]
        shufps  xmm1, xmm1, 0
        xor     ecx, ecx
.scale:
        movups  xmm0, [rsi+rcx*4]
        mulps   xmm0, xmm1
        movups  [rdi+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, [vj_n]
        jb      .scale
        mov     ecx, [vj_n]
        call    [act_kernels + ACT_SIGMOID*16]
        pop     rax
        pop     rax
        imul    rax, [vj_stride]
        mov     rsi, [vj_src]
        add     rsi, rax
        add     rax, [vj_dst]
        xor     ecx, ecx
.times:
        movups  xmm0, [rax+rcx*4]
        movups  xmm1, [rsi+rcx*4]
        mulps   xmm0, xmm1
        movups  [rax+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, [vj_n]
        jb      .times
        jmp     .next
.done:
        ret

; rdi = a pool job over the columns of r15, with the stride for floats rows of ecx
qw_each:
        mov     eax, ecx
        shl     eax, 2
        mov     [vj_stride], rax
        mov     esi, [r15+QV.vf+VF.n]
        jmp     pool_run

; rbx = VL, r15 = QV, r14d = the layer
qw_layer:
        SAVE    r12, r13, rbp
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.t]
        mov     rsi, [r15+VF.x]
        mov     rdx, [rbx+VL.n1]
        mov     rcx, [rbx+VL.n1b]
        mov     r8d, [vs_d]
        mov     r9d, [r15+VF.n]
        call    vis_norm
        VIS_TIMES [rbx+VL.q], VF.t, VF.q, vs_dpad, vs_dpad
        VIS_TIMES [rbx+VL.k], VF.t, VF.k, vs_dpad, vs_dpad
        VIS_TIMES [rbx+VL.v], VF.t, VF.v, vs_dpad, vs_dpad
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.q]
        xor     esi, esi
        mov     rdx, [rbx+VL.qb]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     rdi, [r15+VF.k]
        xor     esi, esi
        mov     rdx, [rbx+VL.kb]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     rdi, [r15+VF.v]
        xor     esi, esi
        mov     rdx, [rbx+VL.vb]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     [qj_qv], r15
        mov     rax, [r15+VF.q]
        mov     [qj_mat], rax
        lea     rdi, [job_qw_turn]
        mov     ecx, [vs_dpad]
        call    qw_each
        mov     rax, [r15+VF.k]
        mov     [qj_mat], rax
        lea     rdi, [job_qw_turn]
        mov     ecx, [vs_dpad]
        call    qw_each

        ; attention: over everything, or window by window
        mov     ecx, [vs_pattern]
        test    ecx, ecx
        jz      .everything
        lea     eax, [r14+1]
        xor     edx, edx
        div     ecx
        test    edx, edx
        jz      .everything
        push    qword [r15+VF.q]
        push    qword [r15+VF.k]
        push    qword [r15+VF.v]
        push    qword [r15+VF.o]
        push    qword [r15+VF.n]        ; (n and npad)
        xor     r12d, r12d              ; window
.window:
        mov     rax, [r15+QV.win]
        mov     ecx, [rax+r12*8]        ; its first column
        mov     eax, [rax+r12*8+4]
        mov     [r15+VF.n], eax
        add     eax, 15
        and     eax, -16
        mov     [r15+VF.npad], eax
        imul    ecx, [vs_dpad]
        shl     rcx, 2
        mov     rax, [rsp+32]
        add     rax, rcx
        mov     [r15+VF.q], rax
        mov     rax, [rsp+24]
        add     rax, rcx
        mov     [r15+VF.k], rax
        mov     rax, [rsp+16]
        add     rax, rcx
        mov     [r15+VF.v], rax
        mov     rax, [rsp+8]
        add     rax, rcx
        mov     [r15+VF.o], rax
        call    vis_attention
        inc     r12d
        cmp     r12d, [r15+QV.windows]
        jb      .window
        pop     qword [r15+VF.n]
        pop     qword [r15+VF.o]
        pop     qword [r15+VF.v]
        pop     qword [r15+VF.k]
        pop     qword [r15+VF.q]
        jmp     .attended
.everything:
        call    vis_attention
.attended:
        VIS_TIMES [rbx+VL.o], VF.o, VF.t, vs_dpad, vs_dpad
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.x]
        mov     rsi, [r15+VF.t]
        mov     rdx, [rbx+VL.ob]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     rdi, [r15+VF.t]
        mov     rsi, [r15+VF.x]
        mov     rdx, [rbx+VL.n2]
        mov     rcx, [rbx+VL.n2b]
        mov     r8d, [vs_d]
        mov     r9d, [r15+VF.n]
        call    vis_norm

        ; the network
        VIS_TIMES [rbx+VL.up], VF.t, VF.h, vs_dpad, vs_ffpad
        mov     eax, [vs_ffpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.h]
        xor     esi, esi
        mov     rdx, [rbx+VL.upb]
        mov     ecx, [vs_ff]
        add     ecx, 3
        and     ecx, -4
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     rax, [r15+VF.h]
        mov     [vj_dst], rax
        mov     eax, [vs_ffpad]
        mov     [vj_n], eax
        cmp     qword [rbx+VL.gate], 0
        je      .quick
        VIS_TIMES [rbx+VL.gate], VF.t, VF.kh, vs_dpad, vs_ffpad
        mov     eax, [vs_ffpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.kh]
        xor     esi, esi
        mov     rdx, [rbx+VL.gateb]
        mov     ecx, [vs_ff]
        add     ecx, 3
        and     ecx, -4
        mov     r8d, [r15+VF.n]
        call    vis_add
        mov     rax, [r15+VF.kh]
        mov     [vj_src], rax
        lea     rdi, [job_qw_gate]
        mov     ecx, [vs_ffpad]
        call    qw_each
        jmp     .down
.quick:
        cmp     dword [vs_act], 1
        jb      .quickest
        lea     rdi, [job_vis_gelu]
        je      .activate
        lea     rdi, [job_qw_silu]
.activate:
        mov     ecx, [vs_ffpad]
        call    qw_each
        jmp     .down
.quickest:
        mov     rax, [r15+VF.kh]
        mov     [vj_src], rax
        lea     rdi, [job_qw_quick]
        mov     ecx, [vs_ffpad]
        call    qw_each
.down:
        VIS_TIMES [rbx+VL.down], VF.h, VF.g, vs_ffpad, vs_dpad
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.x]
        mov     rsi, [r15+VF.g]
        mov     rdx, [rbx+VL.downb]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        RESTORE r12, r13, rbp
        ret

; The four patches of every square of the matrix rsi (columns of vs_dpad) as one column of r15's .m
qw_merge:
        SAVE    rbx
        mov     rdi, [r15+QV.m]
        xor     ebx, ebx                ; square
.unit:
        mov     edx, 4
.patch:
        mov     ecx, [vs_d]
        push    rsi
        rep     movsd
        pop     rsi
        mov     eax, [vs_dpad]
        lea     rsi, [rsi+rax*4]
        dec     edx
        jnz     .patch
        mov     eax, [vs_mpad]          ; the next column of .m
        mov     ecx, [vs_d]
        shl     ecx, 2
        sub     eax, ecx
        lea     rdi, [rdi+rax*4]
        inc     ebx
        cmp     ebx, [r15+QV.units]
        jb      .unit
        RESTORE rbx
        ret

; .m through the two matrices rdi, rsi with their biases rdx, rcx and GELU between them -> the vectors of
; the squares, at their places in the result, slice r8d of every row, r9d = hidden width
qw_project:
        SAVE    rbx, r12, r13, r14, rbp
        sub     rsp, 16                 ; [rsp] hidden, [rsp+4] hpad
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        mov     r14, rcx
        mov     ebp, r8d
        mov     [rsp], r9d
        lea     eax, [r9+15]
        and     eax, -16
        mov     [rsp+4], eax
        mov     rsi, [r15+QV.m]
        mov     edx, [vs_mpad]
        shl     edx, 2
        mov     rcx, [r15+QV.mh]
        mov     r8d, [rsp+4]
        shl     r8d, 2
        mov     r9d, [r15+QV.units]
        call    vis_mul
        mov     eax, [rsp+4]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+QV.mh]
        xor     esi, esi
        mov     rdx, r13
        mov     ecx, [rsp]
        mov     r8d, [r15+QV.units]
        call    vis_add
        mov     rax, [r15+QV.mh]
        mov     [vj_dst], rax
        mov     eax, [rsp+4]
        mov     [vj_n], eax
        lea     rdi, [job_vis_gelu]
        mov     esi, [r15+QV.units]
        call    pool_run
        mov     rdi, r12
        mov     rsi, [r15+QV.mh]
        mov     edx, [rsp+4]
        shl     edx, 2
        mov     rcx, [r15+QV.mo]
        mov     r8d, [vs_opad]
        shl     r8d, 2
        mov     r9d, [r15+QV.units]
        call    vis_mul
        mov     eax, [vs_opad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+QV.mo]
        xor     esi, esi
        mov     rdx, r14
        mov     ecx, [vs_out]
        mov     r8d, [r15+QV.units]
        call    vis_add
        ; each to the place of its square
        xor     ebx, ebx
        mov     rsi, [r15+QV.mo]
.unit:
        mov     rax, [r15+QV.unit]
        mov     eax, [rax+rbx*4]
        imul    eax, [vs_width]
        mov     ecx, ebp
        imul    ecx, [vs_out]
        add     eax, ecx
        mov     rdi, [r15+QV.result]
        lea     rdi, [rdi+rax*4]
        mov     ecx, [vs_out]
        push    rsi
        rep     movsd
        pop     rsi
        mov     eax, [vs_opad]
        lea     rsi, [rsi+rax*4]
        inc     ebx
        cmp     ebx, [r15+QV.units]
        jb      .unit
        add     rsp, 16
        RESTORE rbx, r12, r13, r14, rbp
        ret

; Qwen3-VL: bilinear interpolation (align_corners) of vs_pos_f (s x s) to (gw x gh), added to VF.x
; r15 = QV
qw_add_pos:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, 24                 ; [rsp] sf_x, [rsp+4] sf_y, [rsp+8] s - 1
        mov     r12d, [vs_pos_side]     ; s
        lea     eax, [r12-1]
        mov     [rsp+8], eax
        ; sf_x = (gw > 1 && s > 1) ? float(gw - 1) / float(s - 1) : float(gw) / float(s)
        mov     eax, [r15+QV.gw]
        mov     ecx, r12d
        cmp     eax, 1
        jle     .sfx
        cmp     ecx, 1
        jle     .sfx
        dec     eax
        dec     ecx
.sfx:
        cvtsi2ss xmm0, eax
        cvtsi2ss xmm1, ecx
        divss   xmm0, xmm1
        movss   [rsp], xmm0
        mov     eax, [r15+QV.gh]
        mov     ecx, r12d
        cmp     eax, 1
        jle     .sfy
        cmp     ecx, 1
        jle     .sfy
        dec     eax
        dec     ecx
.sfy:
        cvtsi2ss xmm0, eax
        cvtsi2ss xmm1, ecx
        divss   xmm0, xmm1
        movss   [rsp+4], xmm0
        mov     r13, [vs_pos_f]
        xor     ebx, ebx                ; column
.col:
        mov     rax, [r15+QV.order]
        mov     eax, [rax+rbx*4]
        movzx   ecx, ax                 ; y
        shr     eax, 16                 ; x
        ; y0, y1, dy
        cvtsi2ss xmm0, ecx
        divss   xmm0, [rsp+4]
        cvttss2si r8d, xmm0             ; y0
        test    r8d, r8d
        jns     .y0_ge0
        xor     r8d, r8d
.y0_ge0:
        cmp     r8d, [rsp+8]
        cmovg   r8d, [rsp+8]
        lea     r9d, [r8+1]             ; y1
        cmp     r9d, [rsp+8]
        cmovg   r9d, [rsp+8]
        cvtsi2ss xmm1, r8d
        subss   xmm0, xmm1              ; dy
        xorps   xmm2, xmm2
        maxss   xmm0, xmm2
        minss   xmm0, [f_one]           ; xmm0 = dy
        ; x0, x1, dx
        cvtsi2ss xmm1, eax
        divss   xmm1, [rsp]
        cvttss2si r10d, xmm1            ; x0
        test    r10d, r10d
        jns     .x0_ge0
        xor     r10d, r10d
.x0_ge0:
        cmp     r10d, [rsp+8]
        cmovg   r10d, [rsp+8]
        lea     r11d, [r10+1]           ; x1
        cmp     r11d, [rsp+8]
        cmovg   r11d, [rsp+8]
        cvtsi2ss xmm3, r10d
        subss   xmm1, xmm3              ; dx
        maxss   xmm1, xmm2
        minss   xmm1, [f_one]           ; xmm1 = dx
        ; weights: w00=(1-dx)(1-dy), w01=dx(1-dy), w10=(1-dx)dy, w11=dx*dy
        movss   xmm2, [f_one]
        subss   xmm2, xmm1              ; 1 - dx
        movss   xmm3, [f_one]
        subss   xmm3, xmm0              ; 1 - dy
        movaps  xmm4, xmm2
        mulss   xmm4, xmm3              ; w00
        movaps  xmm5, xmm1
        mulss   xmm5, xmm3              ; w01
        movaps  xmm6, xmm2
        mulss   xmm6, xmm0              ; w10
        movaps  xmm7, xmm1
        mulss   xmm7, xmm0              ; w11
        shufps  xmm4, xmm4, 0
        shufps  xmm5, xmm5, 0
        shufps  xmm6, xmm6, 0
        shufps  xmm7, xmm7, 0
        ; four rows in vs_pos_f: r00 = y0*s+x0, r01 = y0*s+x1, r10 = y1*s+x0, r11 = y1*s+x1
        imul    r8d, r12d
        imul    r9d, r12d
        lea     eax, [r8+r10]
        imul    eax, [vs_dpad]
        lea     rsi, [r13+rax*4]        ; p00
        lea     eax, [r8+r11]
        imul    eax, [vs_dpad]
        lea     rdx, [r13+rax*4]        ; p01
        lea     eax, [r9+r10]
        imul    eax, [vs_dpad]
        lea     r8, [r13+rax*4]         ; p10
        lea     eax, [r9+r11]
        imul    eax, [vs_dpad]
        lea     r9, [r13+rax*4]         ; p11
        mov     eax, ebx
        imul    eax, [vs_dpad]
        mov     rdi, [r15+VF.x]
        lea     rdi, [rdi+rax*4]
        xor     ecx, ecx
.floats:
        movups  xmm0, [rsi+rcx*4]
        mulps   xmm0, xmm4
        movups  xmm1, [rdx+rcx*4]
        mulps   xmm1, xmm5
        addps   xmm0, xmm1
        movups  xmm1, [r8+rcx*4]
        mulps   xmm1, xmm6
        addps   xmm0, xmm1
        movups  xmm1, [r9+rcx*4]
        mulps   xmm1, xmm7
        addps   xmm0, xmm1
        addps   xmm0, [rdi+rcx*4]
        movups  [rdi+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, [vs_d]
        jb      .floats
        inc     ebx
        cmp     ebx, [r15+VF.n]
        jb      .col
        add     rsp, 24
        RESTORE rbx, rbp, r12, r13, r14
        ret

; rdi = the picture, fitted (qw_size); rsi = floats for its vectors: vs_width for every square
qw_encode:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, QV_size + 8
        mov     r15, rsp
        mov     r12, rdi
        mov     [r15+QV.result], rsi
        mov     eax, [r12+PIC.w]
        xor     edx, edx
        div     dword [vs_patch]
        mov     [r15+QV.gw], eax
        mov     ecx, eax
        shr     eax, 1
        mov     [r15+QV.uw], eax
        mov     eax, [r12+PIC.h]
        xor     edx, edx
        div     dword [vs_patch]
        mov     [r15+QV.gh], eax
        imul    eax, ecx
        mov     [r15+VF.n], eax
        mov     ecx, eax
        shr     ecx, 2
        mov     [r15+QV.units], ecx
        add     eax, 15
        and     eax, -16
        mov     [r15+VF.npad], eax

%macro QW_ROOM 3                        ; field, count, floats of each
        mov     eax, [%2]
        imul    eax, %3
        call    vis_floats
        mov     [r15+%1], rax
%endmacro
        QW_ROOM QV.order, r15+VF.n, 1
        QW_ROOM QV.unit, r15+QV.units, 1
        QW_ROOM QV.win, r15+QV.units, 2
        call    qw_order

        ; numbers between -1 and 1, rounded to 16 bits as llama.cpp's convolution takes them
        mov     eax, [r12+PIC.w]
        imul    eax, [r12+PIC.h]
        lea     eax, [rax+rax*2]
        mov     ebx, eax
        call    vis_floats
        mov     rbp, rax
        mov     rdi, rax
        mov     rsi, r12
        lea     rdx, [vs_mean]
        lea     rcx, [vs_std]
        call    pic_floats
.round:
        movss   xmm0, [rbp+rbx*4-4]
        movaps  xmm1, xmm0
        mulss   xmm1, [f_split]
        movaps  xmm2, xmm1
        subss   xmm2, xmm0
        subss   xmm1, xmm2
        movss   [rbp+rbx*4-4], xmm1
        dec     ebx
        jnz     .round
        mov     eax, [r15+VF.n]
        imul    eax, [vs_pp]
        call    vis_floats
        mov     rbx, rax
        mov     rdi, rax
        mov     rsi, rbp
        call    qw_patches
        mov     rdi, rbp
        call    plat_free

        QW_ROOM VF.x, r15+VF.n, [vs_dpad]
        QW_ROOM VF.t, r15+VF.n, [vs_dpad]
        QW_ROOM VF.q, r15+VF.n, [vs_dpad]
        QW_ROOM VF.k, r15+VF.n, [vs_dpad]
        QW_ROOM VF.v, r15+VF.n, [vs_dpad]
        QW_ROOM VF.o, r15+VF.n, [vs_dpad]
        QW_ROOM VF.g, r15+VF.n, [vs_dpad]
        QW_ROOM VF.h, r15+VF.n, [vs_ffpad]
        QW_ROOM VF.s, r15+VF.npad, VIS_CHUNK
        QW_ROOM VF.vh, r15+VF.npad, [vs_dh]
        ; the keys of a head, and the gate of the network: the larger of the two
        mov     eax, [vs_ffpad]
        cmp     eax, [vs_dhpad]
        cmovb   eax, [vs_dhpad]
        imul    eax, [r15+VF.n]
        call    vis_floats
        mov     [r15+VF.kh], rax
        mov     eax, [vs_dh]
        shr     eax, 1
        imul    eax, [r15+VF.n]
        mov     ebp, eax
        call    vis_floats
        mov     [r15+QV.cos], rax
        mov     eax, ebp
        call    vis_floats
        mov     [r15+QV.sin], rax
        call    qw_angles
        QW_ROOM QV.m, r15+QV.units, [vs_mpad]
        QW_ROOM QV.mh, r15+QV.units, [vs_hpad_max]
        QW_ROOM QV.mo, r15+QV.units, [vs_opad]

        mov     rdi, [vs_patch_w]
        mov     rsi, rbx
        mov     edx, [vs_pp]
        shl     edx, 2
        mov     rcx, [r15+VF.x]
        mov     r8d, [vs_dpad]
        shl     r8d, 2
        mov     r9d, [r15+VF.n]
        call    vis_mul
        mov     rdi, rbx
        call    plat_free
        cmp     qword [vs_patch_b], 0
        je      .no_pb
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.x]
        xor     esi, esi
        mov     rdx, [vs_patch_b]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
.no_pb:
        cmp     qword [vs_pos_f], 0
        je      .no_pos
        call    qw_add_pos
.no_pos:

        mov     eax, [vs_kind]
        cmp     eax, VK_QWEN25
        sete    al
        movzx   eax, al
        mov     [vj_rms], eax           ; Qwen2.5 has RMS norms
        cmp     qword [vs_pre], 0
        je      .layers
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.x]
        mov     rsi, [r15+VF.x]
        mov     rdx, [vs_pre]
        mov     rcx, [vs_pre_b]
        mov     r8d, [vs_d]
        mov     r9d, [r15+VF.n]
        call    vis_norm
.layers:
        xor     r13d, r13d              ; deepstack index
        xor     r14d, r14d
        lea     rbx, [vs_layer]
.layer:
        call    qw_layer
        cmp     r13d, [vs_deep_n]
        jae     .no_deep
        imul    eax, r13d, VD_size
        lea     rbp, [vs_deep]
        add     rbp, rax
        cmp     [rbp+VD.layer], r14d
        jne     .no_deep
        mov     rsi, [r15+VF.x]
        call    qw_merge
        mov     eax, [vs_mpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+QV.m]
        mov     rsi, rdi
        mov     rdx, [rbp+VD.norm]
        mov     rcx, [rbp+VD.normb]
        imul    r8d, dword [vs_d], 4
        mov     r9d, [r15+QV.units]
        call    vis_norm
        mov     rdi, [rbp+VD.fc1]
        mov     rsi, [rbp+VD.fc2]
        mov     rdx, [rbp+VD.fc1b]
        mov     rcx, [rbp+VD.fc2b]
        lea     r8d, [r13+1]
        mov     r9d, [rbp+VD.hid]
        call    qw_project
        inc     r13d
.no_deep:
        add     rbx, VL_size
        inc     r14d
        cmp     r14d, [vs_layers]
        jb      .layer

        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.t]
        mov     rsi, [r15+VF.x]
        mov     rdx, [vs_post]
        mov     rcx, [vs_post_b]
        mov     r8d, [vs_d]
        mov     r9d, [r15+VF.n]
        call    vis_norm
        mov     dword [vj_rms], 0
        mov     rsi, [r15+VF.t]
        call    qw_merge
        mov     rdi, [vs_mm0]
        mov     rsi, [vs_mm1]
        mov     rdx, [vs_mm0b]
        mov     rcx, [vs_mm1b]
        xor     r8d, r8d
        mov     r9d, [vs_hidden]
        call    qw_project

        xor     ebx, ebx
.free:
        mov     rdi, [r15+rbx*8]        ; the pieces of VF
        call    plat_free
        inc     ebx
        cmp     ebx, VF.n / 8
        jb      .free
%macro QW_FREE 1
        mov     rdi, [r15+%1]
        call    plat_free
%endmacro
        QW_FREE QV.m
        QW_FREE QV.mh
        QW_FREE QV.mo
        QW_FREE QV.order
        QW_FREE QV.unit
        QW_FREE QV.win
        QW_FREE QV.cos
        QW_FREE QV.sin
        add     rsp, QV_size + 8
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- the text model's side ----------------------------------------------

; After the text model was opened: its sections of rotary positions.  edi = 1 contiguous, 2 interleaved
qw_model:
        SAVE    rbx, r12
        mov     r12d, edi
        ; check deepstack layer count matches the projector
        xor     ebx, ebx
        LSTR    rdi, esi, ".n_deepstack_layers"
        call    kv_arch
        test    rax, rax
        jz      .deep_checked
        mov     rdi, rax
        call    kv_int
        mov     ebx, eax
.deep_checked:
        cmp     ebx, [vs_deep_n]
        jne     vis_model.other
        cmp     ebx, [hp_layers]
        ja      vis_bad
        LSTR    rdi, esi, ".rope.dimension_sections"
        call    kv_arch
        test    rax, rax
        jz      .none
        mov     rbx, rax
%macro QW_SECTION 1
        mov     rdi, rbx
        mov     esi, %1
        xor     edx, edx
        call    hp_layer
        cmp     eax, 4096
        ja      vis_bad
        mov     [vs_sect+%1*4], eax
%endmacro
        QW_SECTION 0
        QW_SECTION 1
        QW_SECTION 2
        QW_SECTION 3
        mov     eax, [vs_sect]
        or      eax, [vs_sect+4]
        or      eax, [vs_sect+8]
        jz      .none
        mov     [vs_mrope], r12d
.none:
        RESTORE rbx, r12
        ret

; Plan hooks for Qwen3-VL deepstack: fill B_P before layer 0, add one slice to B_X after each early layer
vis_plan_deep_begin:
        mov     eax, [hp_embd]
        add     eax, 15
        and     eax, -16
        mov     [vs_dslice], eax
        imul    eax, [vs_deep_n]
        lea     rdi, [vis_deep_load]
        mov     esi, REF(B_P, 0)
        xor     edx, edx
        mov     ecx, eax
        xor     r8d, r8d
        xor     r9d, r9d
        jmp     col_op

vis_plan_deep:                          ; r14d = layer (< vs_deep_n)
        mov     edx, r14d
        imul    edx, [vs_dslice]
        or      edx, REF(B_P, 0)
        mov     esi, REF(B_X, 0)
        mov     ecx, [hp_embd]
        jmp     e_add

; col_op: copies deepstack slices 1 .. vs_deep_n of picture token ebx into B_P, or zeros for text
vis_deep_load:
        AT      r12, to
        mov     rax, [d_tokens]
        mov     esi, [rax+rbx*4]
        cmp     esi, IMG_BASE
        jb      .zero
        mov     eax, esi
        sub     eax, IMG_BASE
        shr     eax, 16                 ; picture serial
        movzx   esi, si                 ; vector index
        lea     rdi, [vs_pics]
        mov     ecx, VI_MOST
.look:
        cmp     [rdi+VI.serial], eax
        jne     .other
        cmp     qword [rdi+VI.vec], 0
        je      .other
        cmp     esi, [rdi+VI.n]
        jae     .zero
        imul    esi, [vs_width]
        add     esi, [vs_out]           ; slice 1 begins behind the main vector
        mov     r8, [rdi+VI.vec]
        lea     rsi, [r8+rsi*4]
        mov     r9, r12
        mov     r10d, [vs_deep_n]
.slice:
        mov     rdi, r9
        mov     ecx, [vs_out]
        rep     movsd
        mov     ecx, [vs_dslice]
        sub     ecx, [vs_out]
        xor     eax, eax
        rep     stosd
        mov     eax, [vs_dslice]
        lea     r9, [r9+rax*4]
        dec     r10d
        jnz     .slice
        ret
.other:
        add     rdi, VI_size
        dec     ecx
        jnz     .look
.zero:
        mov     rdi, r12
        mov     ecx, [vs_dslice]
        imul    ecx, [vs_deep_n]
        xor     eax, eax
        rep     stosd
        ret

; The cosines and sines of the token at cache position esi: rdi = RC, rdx = where.  What rope_row does,
; but every pair of numbers turns by one of the three positions of the token
vis_rope_row:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 24
        mov     r12, rdi                ; RC
        mov     r13, rdx                ; where
        mov     r14d, esi               ; position in the cache
        mov     eax, [r12+RC.n]         ; (four bytes for each number of a table)
        shl     eax, 3
        cmp     eax, QW_ROPE_BYTES
        ja      vis_bad
        ; how far the positions are behind the places in the cache: every picture before counts only as
        ; many as the larger of its sides
        mov     r8, [cache_ids]
        xor     r15d, r15d              ; behind
        xor     ecx, ecx
.before:
        cmp     ecx, r14d
        jge     .at
        mov     eax, [r8+rcx*4]
        inc     ecx
        cmp     eax, IMG_BASE
        jb      .before
        movzx   edx, ax                 ; which vector of it
        shr     eax, 16
        and     eax, 0x3FFF
        lea     rsi, [vs_dims]
        mov     eax, [rsi+rax*4]
        movzx   esi, ax                 ; vectors to a row
        shr     eax, 16                 ; rows
        mov     ebx, esi
        imul    ebx, eax
        dec     ebx
        cmp     edx, ebx                ; its last one?
        jne     .before
        inc     ebx
        cmp     esi, eax
        cmovb   esi, eax                ; the larger side
        sub     ebx, esi
        add     r15d, ebx
        jmp     .before
.at:
        movsxd  rcx, r14d
        mov     eax, [r8+rcx*4]
        cmp     eax, IMG_BASE
        jae     .picture
        sub     r14d, r15d
        mov     [rsp], r14d             ; time, row and column are the same; the fourth is 0
        mov     [rsp+4], r14d
        mov     [rsp+8], r14d
        mov     dword [rsp+12], 0
        jmp     .rows
.picture:
        movzx   ebx, ax                 ; which vector
        shr     eax, 16
        and     eax, 0x3FFF
        lea     rsi, [vs_dims]
        movzx   ecx, word [rsi+rax*4]   ; vectors to a row
        sub     r14d, ebx               ; where the picture begins
        sub     r14d, r15d
        mov     [rsp], r14d
        mov     eax, ebx
        xor     edx, edx
        test    ecx, ecx
        jz      .flat
        div     ecx
.flat:
        add     eax, r14d
        mov     [rsp+4], eax            ; row
        add     edx, r14d
        mov     [rsp+8], edx            ; column
        mov     dword [rsp+12], 0
.rows:
        mov     rdi, r12
        mov     esi, [rsp]
        mov     rdx, r13
        call    rope_row
        lea     rbp, [qw_rows]
        mov     ebx, 1                  ; the other three
.row:
        mov     rdi, r12
        mov     esi, [rsp+rbx*4]
        mov     rdx, rbp
        call    rope_row
        ; the pairs that turn by this one
        mov     r8d, [r12+RC.n]
        shr     r8d, 1                  ; pairs
        xor     r9d, r9d                ; pair
.pair:
        mov     eax, [vs_sect]
        add     eax, [vs_sect+4]
        add     eax, [vs_sect+8]
        add     eax, [vs_sect+12]
        mov     ecx, eax
        mov     eax, r9d
        xor     edx, edx
        div     ecx
        mov     ecx, edx                ; the place of the pair in its round
        cmp     dword [vs_mrope], 2
        je      .woven
        xor     eax, eax                ; one section after the other
        mov     edx, [vs_sect]
        cmp     ecx, edx
        jb      .known
        mov     eax, 1
        add     edx, [vs_sect+4]
        cmp     ecx, edx
        jb      .known
        mov     eax, 2
        add     edx, [vs_sect+8]
        cmp     ecx, edx
        jb      .known
        mov     eax, 3
        jmp     .known
.woven:                                 ; t h w t h w ..., each as far as its section goes
        mov     eax, ecx
        xor     edx, edx
        mov     r10d, 3
        div     r10d                    ; edx = whose turn
        mov     eax, edx
        lea     r10, [vs_sect]
        imul    edx, dword [r10+rax*4], 3
        cmp     ecx, edx
        jb      .known
        mov     eax, 3
.known:
        cmp     eax, ebx
        jne     .next
        cmp     dword [r12+RC.adj], 0
        jne     .twice
        mov     eax, [rbp+r9*4]
        mov     [r13+r9*4], eax
        lea     ecx, [r8+r9]
        mov     eax, [rbp+rcx*4]
        mov     [r13+rcx*4], eax
        jmp     .next
.twice:
        mov     rax, [rbp+r9*8]
        mov     [r13+r9*8], rax
        lea     ecx, [r8+r9]
        mov     rax, [rbp+rcx*8]
        mov     [r13+rcx*8], rax
.next:
        inc     r9d
        cmp     r9d, r8d
        jb      .pair
        inc     ebx
        cmp     ebx, 4
        jb      .row
        add     rsp, 24
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
