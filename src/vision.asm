; ======================================================================
; vision.asm - a model reads pictures: --mmproj FILE and --image FILE.
;
; The file of --mmproj holds an encoder of its own (a vision transformer)
; and what turns its result into vectors of the text model (the projector).
; A picture is resized (image.asm), encoded, and its vectors take the place
; of tokens: in the list of tokens it stands as numbers that no vocabulary
; has, IMG_BASE | picture << 16 | vector.  Two different pictures never get
; the same numbers, so the cache is never taken for the wrong one.
;
; Encoders: Gemma 3 (SigLIP) here, Qwen2-VL, Qwen2.5-VL and Qwen3-VL in qwenvl.asm.
; They run on the processor, in floats; their matrices, the products of
; attention included, go through the job of mul.asm with a scratch memory
; of their own.
;
; The file comes from strangers: every name, shape and count is checked
; before anything is taken or read.
; ======================================================================

IMG_BASE        equ 0x40000000
VK_GEMMA3       equ 0                   ; kinds of encoders
VK_QWEN2        equ 1                   ; qwen2vl_merger
VK_QWEN25       equ 2                   ; qwen2.5vl_merger
VK_QWEN3        equ 3                   ; qwen3vl_merger
VI_MOST         equ 64                  ; pictures that are kept
VIS_ARGS        equ 16                  ; --image options
VIS_LAYERS      equ 64
VIS_TNS         equ VIS_LAYERS * 10 + 16
VIS_SIDE        equ 2048
VIS_CHUNK       equ 64                  ; queries whose scores are made at once
VIS_SCR         equ 1 << 17             ; bytes of scratch for each thread
VIS_ROW         equ 1 << 20             ; and to read rows of a tensor with

struc VL                                ; a layer of the encoder
  .q            resq 1                  ; matrices: TN of my own
  .k            resq 1
  .v            resq 1
  .o            resq 1
  .up           resq 1
  .down         resq 1
  .qb           resq 1                  ; vectors: floats
  .kb           resq 1
  .vb           resq 1
  .ob           resq 1
  .upb          resq 1
  .downb        resq 1
  .n1           resq 1
  .n1b          resq 1
  .n2           resq 1
  .n2b          resq 1
  .gate         resq 1                  ; of a network with a gate, else 0
  .gateb        resq 1
endstruc

struc VI                                ; a picture that was encoded
  .hash         resb 32
  .vec          resq 1                  ; its vectors, as wide as the text model's, 0 = free
  .n            resd 1
  .serial       resd 1
  .used         resq 1                  ; when it was asked for last
  .nx           resd 1                  ; vectors to a row, rows
  .ny           resd 1
endstruc

section .bss
        alignb  8
opt_mmproj      resq 1
opt_vision_dump resq 1                  ; --vision-dump: the vectors of the first picture go there (tests)
opt_image       resq VIS_ARGS
opt_image_n     resd 1
vs_on           resd 1                  ; 1 = a projector is loaded
vs_d            resd 1                  ; width of the encoder
vs_dpad         resd 1                  ;   rounded up to 16
vs_heads        resd 1
vs_dh           resd 1                  ; floats of a head
vs_dhpad        resd 1
vs_ff           resd 1
vs_ffpad        resd 1
vs_layers       resd 1
vs_size         resd 1                  ; side of the picture
vs_patch        resd 1
vs_grid         resd 1                  ; patches to a side
vs_merge        resd 1
vs_tokens       resd 1                  ; vectors of a picture
vs_out          resd 1                  ; their width, the text model's
vs_width        resd 1                  ; floats that are kept for a vector (more with features for later layers)
vs_beg_at       resq 1                  ; the marks around a picture, and their bytes
vs_beg_n        resd 1
vs_end_n        resd 1
vs_end_at       resq 1
vs_pp           resd 1                  ; floats of a patch, rounded up to 16
vs_eps          resd 1
vs_mean         resd 3
vs_std          resd 3
vs_text_scale   resd 1
vs_tn_n         resd 1
vs_patch_w      resq 1
vs_patch_b      resq 1
vs_pos          resq 1
vs_post         resq 1
vs_post_b       resq 1
vs_soft         resq 1
vs_proj         resq 1
vs_layer        resb VIS_LAYERS * VL_size
vs_tns          resb VIS_TNS * TN_size
vs_scr          resq 1                  ; to read rows with
vs_tscr         resq 1                  ; for the threads
vs_mm           resb MM_size
vs_pics         resb VI_MOST * VI_size
vs_serial       resd 1
vs_clock        resq 1
vs_name         resb 128
vq              resq VIS_ARGS           ; the pictures of the text that is being made into tokens
vq_n            resd 1
opt_image_urls  resd 1                  ; --image-urls: pictures may be fetched from addresses
vs_wait         resd 1                  ; in the chat window: pictures, the last of vq, for the next message
vs_sent         resd 1                  ;   and those that went with the last one
vs_line         resb 65536 + (VIS_ARGS + 1) * 16   ; a message with their marks, or the name of a file
vs_only         resd 1                  ; what vis_marks was asked for
vs_marked       resd 1                  ; pictures that it met without reading them
vs_dumped       resd 1
; what the jobs work on
vj_src          resq 1
vj_dst          resq 1
vj_stride       resq 1
vj_w            resq 1
vj_b            resq 1
vj_n            resd 1
vj_rms          resd 1

section .rdata
        align   8
f_split:        dd 8193.0
vs_mark:        db "<__media__>"
VIS_MARK        equ $ - vs_mark
vs_begin:       db "<start_of_image>"
vs_end:         db "<end_of_image>"
VIS_END         equ $ - vs_end
vq_beg:         db "<|vision_start|>"
VQ_BEG          equ $ - vq_beg
vq_end:         db "<|vision_end|>"
VQ_END          equ $ - vq_end
vs_data:        db "data:"
vs_base64:      db ";base64"
vs_http:        db "http://"
vs_https:       db "https://"
vs_thin:        db "the picture is too long and thin for this model", 0
vs_suffix_q:    db "attn_q", 0
vs_suffix_k:    db "attn_k", 0
vs_suffix_v:    db "attn_v", 0
vs_suffix_o:    db "attn_out", 0
vs_suffix_up:   db "ffn_up", 0
vs_suffix_down: db "ffn_down", 0
vs_suffix_n1:   db "ln1", 0
vs_suffix_n2:   db "ln2", 0

section CODE

; ---- the projector file ------------------------------------------------

%macro VIS_KEY 2                        ; key, variable: a number that the file must have
        LSTR    rdi, esi, %1
        call    vis_key
        mov     [%2], eax
%endmacro

vis_key:                                ; rdi, esi = key -> rax = its value
        call    kv_find
        test    rax, rax
        jz      vis_bad
        mov     rdi, rax
        call    kv_int
        mov     rcx, 0x10000000
        cmp     rax, rcx
        jae     vis_bad
        ret

vis_bad:
        DIE     "the file of --mmproj lacks something or is not what it says"
vis_other:
        DIE     "this kind of --mmproj file is not supported yet (Gemma 3, Qwen2-VL, Qwen2.5-VL and Qwen3-VL are)"

vis_three:                              ; rdi, esi = key, rdx = three floats
        SAVE    rbx
        mov     rbx, rdx
        call    kv_find
        test    rax, rax
        jz      vis_bad
        cmp     dword [rax+KV.type], GV_ARR
        jne     vis_bad
        mov     rax, [rax+KV.val]
        cmp     dword [rax], GV_F32
        jne     vis_bad
        cmp     qword [rax+4], 3
        jb      vis_bad
        mov     ecx, [rax+12]
        mov     [rbx], ecx
        mov     ecx, [rax+16]
        mov     [rbx+4], ecx
        mov     ecx, [rax+20]
        mov     [rbx+8], ecx
        RESTORE rbx
        ret

; rdi = suffix, esi = layer -> vs_name = "v.blk.N.suffix.weight" or with .bias (edx = 1); rdi = it, esi = bytes
vis_block_name:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, edx
        lea     rdi, [vs_name]
        mov     dword [rdi], "v.bl"
        mov     word [rdi+4], "k."
        add     rdi, 6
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
        RESTORE rbx, r12, r13
        ret

; ebx = floats that the vector must have, rdi, esi = name -> rax = them as floats, padded to 16
vis_vector:
        SAVE    r12, r13, r14
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     r12, rax
        cmp     [r12+TN.ne0], rbx
        jne     vis_bad
        cmp     qword [r12+TN.ne1], 1
        jne     vis_bad
        lea     edi, [rbx+31]
        and     edi, -16
        shl     edi, 2
        call    plat_alloc
        mov     r13, rax
        mov     rdi, r12
        xor     esi, esi
        mov     rdx, rax
        mov     r14, [vs_scr]
        call    tensor_row
        mov     rax, r13
        RESTORE r12, r13, r14
        ret

; A TN of my own: rows ecx of edx floats, at r8, of type r9d (T_F32 or T_F16) -> rax
vis_tn:
        mov     eax, [vs_tn_n]
        cmp     eax, VIS_TNS
        jae     vis_bad
        inc     dword [vs_tn_n]
        imul    eax, eax, TN_size
        lea     r10, [vs_tns]
        add     rax, r10
        mov     [rax+TN.type], r9d
        mov     [rax+TN.ne0], rdx
        mov     [rax+TN.ne1], rcx
        mov     qword [rax+TN.ne2], 1
        mov     qword [rax+TN.ne3], 1
        mov     [rax+TN.data], r8
        mov     r10d, 4
        cmp     r9d, T_F32
        je      .sized
        mov     r10d, 2
.sized:
        mov     [rax+TN.blkb], r10d
        mov     dword [rax+TN.blkn], 1
        mov     dword [rax+TN.class], CL_F
        imul    r10, rdx
        mov     [rax+TN.rowb], r10
        imul    r10, rcx
        mov     [rax+TN.bytes], r10
        ret

; rax = TN of the file, which has ecx rows of edx numbers (checked by the caller) -> rax = one that the
; multiplications can take: in place when it is F32 or F16 and its rows are a multiple of 16,
; else a copy in floats, padded
vis_fit:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rax
        mov     r12d, ecx               ; rows
        mov     r13d, edx               ; numbers in a row
        cmp     dword [rbx+TN.type], T_F32
        je      .floats
        cmp     dword [rbx+TN.type], T_F16
        jne     .copy
.floats:
        test    r13d, 15
        jnz     .copy
        mov     ecx, r12d
        mov     edx, r13d
        mov     r8, [rbx+TN.data]
        mov     r9d, [rbx+TN.type]
        call    vis_tn
        jmp     .done
.copy:
        lea     ebp, [r13+15]
        and     ebp, -16                ; padded
        mov     rdi, rbp
        imul    rdi, r12
        add     rdi, 16
        shl     rdi, 2
        call    plat_alloc
        mov     r15, rax
        xor     r14d, r14d
.row:
        mov     rdi, rbx
        mov     esi, r14d
        mov     rdx, r14
        imul    rdx, rbp
        lea     rdx, [r15+rdx*4]
        push    r14
        mov     r14, [vs_scr]
        call    tensor_row
        pop     r14
        inc     r14d
        cmp     r14d, r12d
        jb      .row
        mov     ecx, r12d
        mov     edx, ebp
        mov     r8, r15
        mov     r9d, T_F32
        call    vis_tn
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi, esi = name of a matrix with ecx rows of edx numbers -> rax = my TN of it
vis_matrix:
        SAVE    rbx, r12
        mov     ebx, ecx
        mov     r12d, edx
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        cmp     [rax+TN.ne0], r12
        jne     vis_bad
        cmp     [rax+TN.ne1], rbx
        jne     vis_bad
        cmp     qword [rax+TN.ne2], 1
        jne     vis_bad
        mov     ecx, ebx
        mov     edx, r12d
        call    vis_fit
        RESTORE rbx, r12
        ret

; --mmproj: before the model is opened, as the adapters are read
vis_begin:
        cmp     qword [opt_mmproj], 0
        je      .none
        cmp     qword [opt_workers], 0  ; a worker is sent tokens only, and knows no pictures
        jne     .no_workers
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     edi, VIS_ROW
        call    plat_alloc
        mov     [vs_scr], rax
        mov     qword [scr_desc], VIS_ROW / 2   ; (for tensor_row, until the model has its own)
        mov     rdi, [opt_mmproj]
        call    gguf_open
        LSTR    rdi, esi, "clip.projector_type"
        call    kv_find
        test    rax, rax
        jz      vis_other
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        mov     r12, rax
        mov     r13d, edx
        LSTR    rdx, ecx, "gemma3"
        call    str_eq
        je      .gemma
        mov     ebx, VK_QWEN3
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "qwen3vl_merger"
        call    str_eq
        je      .qwen
        mov     ebx, VK_QWEN25
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "qwen2.5vl_merger"
        call    str_eq
        je      .qwen
        mov     ebx, VK_QWEN2
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "qwen2vl_merger"
        call    str_eq
        jne     vis_other
.qwen:
        mov     [vs_kind], ebx
        lea     rax, [vq_beg]
        mov     [vs_beg_at], rax
        mov     dword [vs_beg_n], VQ_BEG
        lea     rax, [vq_end]
        mov     [vs_end_at], rax
        mov     dword [vs_end_n], VQ_END
        call    qw_begin
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.no_workers:
        DIE     "--mmproj does not go with --workers: the workers would not know the pictures"
.gemma:
        lea     rax, [vs_begin]
        mov     [vs_beg_at], rax
        mov     dword [vs_beg_n], vs_end - vs_begin
        lea     rax, [vs_end]
        mov     [vs_end_at], rax
        mov     dword [vs_end_n], VIS_END
        mov     dword [vs_square], 1
        LSTR    rdi, esi, "clip.use_gelu"
        call    vis_key
        test    eax, eax
        jz      vis_other
        VIS_KEY "clip.vision.embedding_length", vs_d
        VIS_KEY "clip.vision.attention.head_count", vs_heads
        VIS_KEY "clip.vision.feed_forward_length", vs_ff
        VIS_KEY "clip.vision.block_count", vs_layers
        VIS_KEY "clip.vision.image_size", vs_size
        VIS_KEY "clip.vision.patch_size", vs_patch
        mov     dword [vs_merge], 4
        LSTR    rdi, esi, "clip.vision.projector.scale_factor"
        call    kv_find
        test    rax, rax
        jz      .merge
        mov     rdi, rax
        call    kv_int
        cmp     rax, 64
        ja      vis_bad
        mov     [vs_merge], eax
.merge:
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
        ; what can be calculated with
        mov     eax, [vs_d]
        test    eax, 3
        jnz     vis_bad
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
        mov     [vs_dh], eax
        add     eax, 15
        and     eax, -16
        mov     [vs_dhpad], eax
        mov     eax, [vs_d]
        add     eax, 15
        and     eax, -16
        mov     [vs_dpad], eax
        mov     eax, [vs_ff]
        dec     eax
        cmp     eax, 32768
        jae     vis_bad
        add     eax, 16
        and     eax, -16
        mov     [vs_ffpad], eax
        mov     eax, [vs_layers]
        dec     eax
        cmp     eax, VIS_LAYERS
        jae     vis_bad
        mov     ecx, [vs_patch]
        cmp     ecx, 2
        jb      vis_bad
        cmp     ecx, 64
        ja      vis_bad
        mov     eax, [vs_size]
        cmp     eax, VIS_SIDE
        ja      vis_bad
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     vis_bad
        mov     [vs_grid], eax
        mov     ecx, [vs_merge]
        test    ecx, ecx
        jz      vis_bad
        xor     edx, edx
        div     ecx
        test    edx, edx
        jnz     vis_bad
        test    eax, eax
        jz      vis_bad
        imul    eax, eax
        cmp     eax, 4096
        ja      vis_bad
        mov     [vs_tokens], eax
        mov     eax, [vs_grid]
        imul    eax, eax
        cmp     eax, 16384
        ja      vis_bad
        mov     eax, [vs_patch]
        imul    eax, eax
        lea     eax, [rax+rax*2+15]
        and     eax, -16
        mov     [vs_pp], eax

        ; the patches: a convolution, which is a matrix over the numbers of a patch
        LSTR    rdi, esi, "v.patch_embd.weight"
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     rbx, rax
        mov     ecx, [vs_patch]
        cmp     [rbx+TN.ne0], rcx
        jne     vis_bad
        cmp     [rbx+TN.ne1], rcx
        jne     vis_bad
        cmp     qword [rbx+TN.ne2], 3
        jne     vis_bad
        mov     eax, [vs_d]
        cmp     [rbx+TN.ne3], rax
        jne     vis_bad
        sub     rsp, TN_size
        mov     rdi, rsp
        mov     rsi, rbx
        mov     ecx, TN_size
        rep     movsb
        imul    ecx, dword [vs_patch], 3
        imul    ecx, [vs_patch]
        mov     [rsp+TN.ne0], rcx
        mov     [rsp+TN.ne1], rax
        cmp     dword [rbx+TN.blkn], 1
        jne     vis_bad                 ; (quantised in blocks across its rows)
        mov     eax, [rbx+TN.blkb]
        imul    rax, rcx
        mov     [rsp+TN.rowb], rax
        mov     rax, rsp
        mov     ecx, [vs_d]
        mov     edx, [rsp+TN.ne0]
        call    vis_fit
        mov     [vs_patch_w], rax
        add     rsp, TN_size
        mov     qword [vs_patch_b], 0
        LSTR    rdi, esi, "v.patch_embd.bias"
        call    tensor_find
        test    rax, rax
        jz      .no_patch_bias
        mov     ebx, [vs_d]
        LSTR    rdi, esi, "v.patch_embd.bias"
        call    vis_vector
        mov     [vs_patch_b], rax
.no_patch_bias:
        mov     ecx, [vs_grid]
        imul    ecx, ecx
        mov     edx, [vs_d]
        LSTR    rdi, esi, "v.position_embd.weight"
        call    vis_matrix
        mov     [vs_pos], rax

        ; the layers
        xor     r12d, r12d              ; layer
        lea     r13, [vs_layer]
.layer:
%macro VIS_MATRIX 4                     ; suffix, field, rows, numbers in a row
        lea     rdi, [%1]
        mov     esi, r12d
        xor     edx, edx
        call    vis_block_name
        mov     ecx, [%3]
        mov     edx, [%4]
        call    vis_matrix
        mov     [r13+%2], rax
%endmacro
%macro VIS_VECTOR 4                     ; suffix, field, floats, 1 = bias
        lea     rdi, [%1]
        mov     esi, r12d
        mov     edx, %4
        call    vis_block_name
        mov     ebx, [%3]
        call    vis_vector
        mov     [r13+%2], rax
%endmacro
        VIS_MATRIX vs_suffix_q, VL.q, vs_d, vs_d
        VIS_MATRIX vs_suffix_k, VL.k, vs_d, vs_d
        VIS_MATRIX vs_suffix_v, VL.v, vs_d, vs_d
        VIS_MATRIX vs_suffix_o, VL.o, vs_d, vs_d
        VIS_MATRIX vs_suffix_up, VL.up, vs_ff, vs_d
        VIS_MATRIX vs_suffix_down, VL.down, vs_d, vs_ff
        VIS_VECTOR vs_suffix_q, VL.qb, vs_d, 1
        VIS_VECTOR vs_suffix_k, VL.kb, vs_d, 1
        VIS_VECTOR vs_suffix_v, VL.vb, vs_d, 1
        VIS_VECTOR vs_suffix_o, VL.ob, vs_d, 1
        VIS_VECTOR vs_suffix_up, VL.upb, vs_ff, 1
        VIS_VECTOR vs_suffix_down, VL.downb, vs_d, 1
        VIS_VECTOR vs_suffix_n1, VL.n1, vs_d, 0
        VIS_VECTOR vs_suffix_n1, VL.n1b, vs_d, 1
        VIS_VECTOR vs_suffix_n2, VL.n2, vs_d, 0
        VIS_VECTOR vs_suffix_n2, VL.n2b, vs_d, 1
        add     r13, VL_size
        inc     r12d
        cmp     r12d, [vs_layers]
        jb      .layer

        ; the end of the encoder and the projector
        mov     ebx, [vs_d]
        LSTR    rdi, esi, "v.post_ln.weight"
        call    vis_vector
        mov     [vs_post], rax
        LSTR    rdi, esi, "v.post_ln.bias"
        call    vis_vector
        mov     [vs_post_b], rax
        LSTR    rdi, esi, "mm.soft_emb_norm.weight"
        call    vis_vector
        mov     [vs_soft], rax
        call    vis_projection
        call    vis_detach
        mov     eax, [vs_out]
        mov     [vs_width], eax
        mov     dword [vs_on], 1
        RESTORE rbx, rbp, r12, r13, r14, r15
.none:
        ret

; The projection is stored with the text's width as the length of its rows: it is turned here
vis_projection:
        SAVE    rbx, rbp, r12, r13, r14, r15
        LSTR    rdi, esi, "mm.input_projection.weight"
        call    tensor_find
        test    rax, rax
        jz      vis_bad
        mov     rbx, rax
        mov     eax, [vs_d]
        cmp     [rbx+TN.ne1], rax
        jne     vis_bad
        mov     rax, [rbx+TN.ne0]
        lea     rcx, [rax-1]
        cmp     rcx, 32768
        jae     vis_bad
        test    eax, 3
        jnz     vis_bad
        mov     [vs_out], eax
        mov     ecx, [vs_d]             ; rows of the file
        mov     edx, eax
        mov     rax, rbx
        call    vis_fit
        mov     r12, rax                ; floats or F16: rows of the input
        dec     dword [vs_tn_n]         ; (only needed until it is turned)
        sub     rsp, TN_size
        mov     rdi, rsp
        mov     rsi, r12
        mov     ecx, TN_size
        rep     movsb
        mov     r12, rsp
        mov     r13d, [vs_dpad]
        mov     r14d, [vs_out]
        mov     rdi, r13
        imul    rdi, r14
        add     rdi, 16
        shl     rdi, 2
        call    plat_alloc
        mov     r15, rax
        mov     edi, [r12+TN.ne0]
        add     edi, 32
        shl     edi, 2
        call    plat_alloc
        mov     rbp, rax                ; a row of the file in floats
        xor     ebx, ebx
.row:
        mov     rdi, r12
        mov     esi, ebx
        mov     rdx, rbp
        mov     r14, [vs_scr]
        call    tensor_row
        xor     ecx, ecx
        mov     eax, ebx
        lea     rdx, [r15+rax*4]        ; its place in every row of the turned one
        mov     eax, [vs_dpad]
        shl     rax, 2
.put:
        mov     esi, [rbp+rcx*4]
        mov     [rdx], esi
        add     rdx, rax
        inc     ecx
        cmp     ecx, [vs_out]
        jb      .put
        inc     ebx
        cmp     ebx, [vs_d]
        jb      .row
        mov     rdi, rbp
        call    plat_free
        add     rsp, TN_size
        mov     ecx, [vs_out]
        mov     edx, [vs_dpad]
        mov     r8, r15
        mov     r9d, T_F32
        call    vis_tn
        mov     [vs_proj], rax
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The file stays mapped, and the reader of GGUF files forgets it
vis_detach:
        xor     eax, eax
        mov     [gg_files], rax
        mov     [gg_size], rax
        mov     [gg_ntens], rax
        mov     [gg_nkv], rax
        ret

; After a model was opened: does the projector fit it?  Also reads --image.
vis_model:
        cmp     dword [vs_on], 0
        je      .none
        SAVE    rbx, r12
        mov     dword [vs_mrope], 0
        mov     rdi, [arch_name]
        mov     esi, [arch_len]
        cmp     dword [vs_kind], VK_GEMMA3
        jne     .qwen
        LSTR    rdx, ecx, "gemma3"
        call    str_eq
        jne     .other
        jmp     .fits
.qwen:
        cmp     dword [vs_kind], VK_QWEN3
        je      .qwen3
        LSTR    rdx, ecx, "qwen2vl"
        call    str_eq
        jne     .other
        mov     edi, 1
        call    qw_model
        jmp     .fits
.qwen3:
        mov     rbx, rdi
        mov     r12d, esi
        LSTR    rdx, ecx, "qwen3vl"
        call    str_eq
        je      .qwen3_ok
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "qwen3vlmoe"
        call    str_eq
        je      .qwen3_ok
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "qwen35"
        call    str_eq
        je      .qwen3_ok
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "qwen35moe"
        call    str_eq
        jne     .other
.qwen3_ok:
        mov     edi, 2
        call    qw_model
.fits:
        mov     eax, [vs_out]
        cmp     eax, [hp_embd]
        jne     .other
        movss   xmm0, [f_one]
        movss   xmm1, [rc_embd_scale]
        divss   xmm0, xmm1
        movss   [vs_text_scale], xmm0
        imul    edi, [n_threads], VIS_SCR
        call    plat_alloc
        mov     [vs_tscr], rax
        xor     ebx, ebx
.image:
        cmp     ebx, [opt_image_n]
        jae     .done
        lea     rax, [opt_image]
        mov     rdi, [rax+rbx*8]
        call    vis_file
        lea     rcx, [vq]
        mov     [rcx+rbx*8], rax
        inc     ebx
        mov     [vq_n], ebx
        jmp     .image
.done:
        call    vis_prompt
        RESTORE rbx, r12
.none:
        ret
.other:
        DIE     "the file of --mmproj was not made for this model"

image_option:                           ; rdi = value of --image
        mov     eax, [opt_image_n]
        cmp     eax, VIS_ARGS
        jae     .ret
        inc     dword [opt_image_n]
        lea     rcx, [opt_image]
        mov     [rcx+rax*8], rdi
.ret:
        ret

; ---- the multiplications ------------------------------------------------

; rdi = TN of weights, rsi = activations, edx = bytes between their columns, rcx = results,
; r8d = bytes between theirs, r9d = columns
vis_mul:
        SAVE    rbx, rbp, r12, r13, r14, r15
        push    qword [mm_list]
        push    qword [scr_base]
        push    qword [scr_bytes]
        push    qword [scr_desc]
        lea     rax, [vs_mm]
        mov     [mm_list], rax
        mov     rax, [vs_tscr]
        mov     [scr_base], rax
        mov     qword [scr_bytes], VIS_SCR
        mov     qword [scr_desc], VIS_SCR * 3 / 4
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13d, edx
        mov     r14, rcx
        mov     r15d, r8d
        mov     ebp, r9d
.part:                                  ; a few columns at a time: they stay in the near memory
        mov     rdi, r12
        mov     esi, r13d
        mov     edx, ebp
        cmp     edx, 128
        jbe     .last
        mov     edx, 128
.last:
        call    mm_begin
        mov     rdi, rbx
        mov     rsi, r14
        mov     edx, r15d
        call    mm_add
        call    mm_run
        mov     eax, r13d
        shl     rax, 7
        add     r12, rax
        mov     eax, r15d
        shl     rax, 7
        add     r14, rax
        sub     ebp, 128
        jg      .part
        pop     qword [scr_desc]
        pop     qword [scr_bytes]
        pop     qword [scr_base]
        pop     qword [mm_list]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; A layer norm (rms = 0) or an RMS norm of every column: dst = (src - mean) / root * w + b
; rdi = dst, rsi = src, rdx = w, rcx = b (0 = none), r8d = floats (a multiple of 4), r9d = columns;
; columns are vj_stride apart
vis_norm:
        mov     [vj_dst], rdi
        mov     [vj_src], rsi
        mov     [vj_w], rdx
        mov     [vj_b], rcx
        mov     [vj_n], r8d
        lea     rdi, [job_vis_norm]
        mov     esi, r9d
        jmp     pool_run

job_vis_norm:
.next:
        CHUNK   eax, .done
        mov     ecx, eax
        imul    rcx, [vj_stride]
        mov     rsi, [vj_src]
        add     rsi, rcx
        mov     rdi, [vj_dst]
        add     rdi, rcx
        mov     r8d, [vj_n]
        xorps   xmm1, xmm1              ; the sum, then the mean
        cmp     dword [vj_rms], 0
        jne     .mean_done
        xor     ecx, ecx
.sum:
        movups  xmm0, [rsi+rcx*4]
        addps   xmm1, xmm0
        add     ecx, 4
        cmp     ecx, r8d
        jb      .sum
        movaps  xmm0, xmm1
        movhlps xmm0, xmm1
        addps   xmm1, xmm0
        movaps  xmm0, xmm1
        shufps  xmm0, xmm0, 1
        addss   xmm1, xmm0
        cvtsi2ss xmm0, r8d
        divss   xmm1, xmm0
        shufps  xmm1, xmm1, 0
.mean_done:
        xorps   xmm2, xmm2
        xor     ecx, ecx
.square:
        movups  xmm0, [rsi+rcx*4]
        subps   xmm0, xmm1
        mulps   xmm0, xmm0
        addps   xmm2, xmm0
        add     ecx, 4
        cmp     ecx, r8d
        jb      .square
        movaps  xmm0, xmm2
        movhlps xmm0, xmm2
        addps   xmm2, xmm0
        movaps  xmm0, xmm2
        shufps  xmm0, xmm0, 1
        addss   xmm2, xmm0
        cvtsi2ss xmm0, r8d
        divss   xmm2, xmm0
        addss   xmm2, [vs_eps]
        sqrtss  xmm2, xmm2
        movss   xmm3, [f_one]
        divss   xmm3, xmm2
        shufps  xmm3, xmm3, 0
        mov     rdx, [vj_w]
        mov     r9, [vj_b]
        xor     ecx, ecx
.put:
        movups  xmm0, [rsi+rcx*4]
        subps   xmm0, xmm1
        mulps   xmm0, xmm3
        movups  xmm4, [rdx+rcx*4]
        mulps   xmm0, xmm4
        test    r9, r9
        jz      .plain
        movups  xmm4, [r9+rcx*4]
        addps   xmm0, xmm4
.plain:
        movups  [rdi+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, r8d
        jb      .put
        jmp     .next
.done:
        ret

; dst[column] += src[column], + b when there is one: rdi = dst, rsi = src or 0, rdx = b or 0,
; ecx = floats (a multiple of 4), r8d = columns vj_stride apart
vis_add:
        mov     r9, [vj_stride]
.column:
        xor     eax, eax
.floats:
        movups  xmm0, [rdi+rax*4]
        test    rsi, rsi
        jz      .no_src
        movups  xmm1, [rsi+rax*4]
        addps   xmm0, xmm1
.no_src:
        test    rdx, rdx
        jz      .no_b
        movups  xmm1, [rdx+rax*4]
        addps   xmm0, xmm1
.no_b:
        movups  [rdi+rax*4], xmm0
        add     eax, 4
        cmp     eax, ecx
        jb      .floats
        add     rdi, r9
        test    rsi, rsi
        jz      .next
        add     rsi, r9
.next:
        dec     r8d
        jnz     .column
        ret

job_vis_gelu:                           ; one chunk per column: vj_dst, vj_n floats
.next:
        CHUNK   eax, .done
        mov     edi, eax
        imul    rdi, [vj_stride]
        add     rdi, [vj_dst]
        mov     ecx, [vj_n]
        call    [act_kernels + ACT_GELU*16]     ; (--rough-gelu: the one of the table)
        jmp     .next
.done:
        ret

job_vis_soft:                           ; scores of a query (vj_n of them) become probabilities
        SAVE    rbx
.next:
        CHUNK   eax, .done
        mov     edi, eax
        imul    rdi, [vj_stride]
        add     rdi, [vj_dst]
        mov     rbx, rdi
        mov     esi, [vj_n]
        call    [k_softmax]
        mov     eax, [vj_n]             ; what the padding of the row got stays 0
        lea     rdi, [rbx+rax*4]
        mov     ecx, eax
        neg     ecx
        and     ecx, 15
        xor     eax, eax
        rep     stosd
        jmp     .next
.done:
        RESTORE rbx
        ret

; ---- the encoder ---------------------------------------------------------

struc VF                                ; what one picture is encoded with
  .x            resq 1                  ; the patches, vs_dpad floats each
  .t            resq 1
  .q            resq 1
  .k            resq 1
  .v            resq 1
  .o            resq 1
  .h            resq 1                  ; vs_ffpad floats each
  .g            resq 1
  .kh           resq 1                  ; the keys of one head, rows of vs_dhpad floats
  .vh           resq 1                  ; its values turned: rows of floats, one for every patch
  .s            resq 1                  ; scores of VIS_CHUNK queries
  .n            resd 1                  ; patches
  .npad         resd 1
endstruc

; rax = floats -> rax = zeroed memory for them
vis_floats:
        lea     rdi, [rax*4+256]
        jmp     plat_alloc

; r15 = VF, rbx = VL: the attention of a layer, from t into o
vis_attention:
        SAVE    rbx, rbp, r12, r13, r14
        xor     r14d, r14d              ; head
.head:
        ; the keys of this head, scaled, and the values turned
        mov     eax, r14d
        imul    eax, [vs_dh]
        mov     rsi, [r15+VF.k]
        lea     rsi, [rsi+rax*4]
        mov     rdi, [r15+VF.kh]
        cvtsi2ss xmm1, dword [vs_dh]
        sqrtss  xmm1, xmm1
        movss   xmm0, [f_one]
        divss   xmm0, xmm1
        xor     edx, edx                ; patch
.key:
        xor     ecx, ecx
.key_float:
        movss   xmm1, [rsi+rcx*4]
        mulss   xmm1, xmm0
        movss   [rdi+rcx*4], xmm1
        inc     ecx
        cmp     ecx, [vs_dh]
        jb      .key_float
        xor     eax, eax
.key_pad:
        cmp     ecx, [vs_dhpad]
        jae     .key_padded
        mov     [rdi+rcx*4], eax
        inc     ecx
        jmp     .key_pad
.key_padded:
        mov     ecx, [vs_dpad]
        lea     rsi, [rsi+rcx*4]
        mov     ecx, [vs_dhpad]
        lea     rdi, [rdi+rcx*4]
        inc     edx
        cmp     edx, [r15+VF.n]
        jb      .key
        mov     eax, r14d
        imul    eax, [vs_dh]
        mov     rsi, [r15+VF.v]
        lea     rsi, [rsi+rax*4]        ; column j, float 0
        mov     rdi, [r15+VF.vh]
        mov     r8d, [r15+VF.npad]
        shl     r8, 2                   ; bytes of a row of vh
        mov     r9d, [vs_dpad]
        shl     r9, 2
        xor     edx, edx                ; patch
.value:
        xor     ecx, ecx
        mov     r10, rdi
.value_float:
        mov     eax, [rsi+rcx*4]
        mov     [r10+rdx*4], eax
        add     r10, r8
        inc     ecx
        cmp     ecx, [vs_dh]
        jb      .value_float
        add     rsi, r9
        inc     edx
        cmp     edx, [r15+VF.n]
        jb      .value

        sub     rsp, 2 * TN_size
        mov     ecx, [r15+VF.n]
        mov     edx, [vs_dhpad]
        mov     r8, [r15+VF.kh]
        mov     r9d, T_F32
        call    vis_tn
        mov     rsi, rax
        mov     rdi, rsp
        mov     ecx, TN_size
        rep     movsb
        dec     dword [vs_tn_n]
        mov     ecx, [vs_dh]
        mov     edx, [r15+VF.npad]
        mov     r8, [r15+VF.vh]
        mov     r9d, T_F32
        call    vis_tn
        mov     rsi, rax
        lea     rdi, [rsp+TN_size]
        mov     ecx, TN_size
        rep     movsb
        dec     dword [vs_tn_n]

        xor     r12d, r12d              ; first query of the chunk
.chunk:
        mov     r13d, [r15+VF.n]
        sub     r13d, r12d
        cmp     r13d, VIS_CHUNK
        jbe     .sized
        mov     r13d, VIS_CHUNK
.sized:
        mov     rdi, rsp
        mov     eax, r14d
        imul    eax, [vs_dh]
        mov     ecx, r12d
        imul    ecx, [vs_dpad]
        add     eax, ecx
        mov     rsi, [r15+VF.q]
        lea     rsi, [rsi+rax*4]
        mov     edx, [vs_dpad]
        shl     edx, 2
        mov     rcx, [r15+VF.s]
        mov     r8d, [r15+VF.npad]
        shl     r8d, 2
        mov     r9d, r13d
        call    vis_mul
        mov     rax, [r15+VF.s]
        mov     [vj_dst], rax
        mov     eax, [r15+VF.npad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     eax, [r15+VF.n]
        mov     [vj_n], eax
        lea     rdi, [job_vis_soft]
        mov     esi, r13d
        call    pool_run
        lea     rdi, [rsp+TN_size]
        mov     rsi, [r15+VF.s]
        mov     edx, [r15+VF.npad]
        shl     edx, 2
        mov     eax, r14d
        imul    eax, [vs_dh]
        mov     ecx, r12d
        imul    ecx, [vs_dpad]
        add     eax, ecx
        mov     rcx, [r15+VF.o]
        lea     rcx, [rcx+rax*4]
        mov     r8d, [vs_dpad]
        shl     r8d, 2
        mov     r9d, r13d
        call    vis_mul
        add     r12d, r13d
        cmp     r12d, [r15+VF.n]
        jb      .chunk
        add     rsp, 2 * TN_size
        inc     r14d
        cmp     r14d, [vs_heads]
        jb      .head
        RESTORE rbx, rbp, r12, r13, r14
        ret

; rdi = the matrix, rsi = from, rdx = to, ecx = floats between the columns of from, r8d = of to:
; all patches of r15
vis_times:
        mov     rax, rdx
        mov     edx, ecx
        shl     edx, 2
        mov     rcx, rax
        shl     r8d, 2
        mov     r9d, [r15+VF.n]
        jmp     vis_mul

%macro VIS_TIMES 5                      ; matrix, from, to, width of from, width of to
        mov     rdi, %1
        mov     rsi, [r15+%2]
        mov     rdx, [r15+%3]
        mov     ecx, [%4]
        mov     r8d, [%5]
        call    vis_times
%endmacro

; rbx = VL, r15 = VF, the stride of columns in vj_stride: one layer
vis_layer:
        SAVE    r12
        mov     rdi, [r15+VF.t]
        mov     rsi, [r15+VF.x]
        mov     rdx, [rbx+VL.n1]
        mov     rcx, [rbx+VL.n1b]
        mov     r8d, [vs_d]
        mov     r9d, [r15+VF.n]
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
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
        call    vis_attention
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
        VIS_TIMES [rbx+VL.up], VF.t, VF.h, vs_dpad, vs_ffpad
        mov     eax, [vs_ffpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     r12, [r15+VF.h]
        xor     esi, esi
        mov     rdi, r12
        mov     rdx, [rbx+VL.upb]
        mov     ecx, [vs_ff]
        mov     r8d, [r15+VF.n]
        add     ecx, 3
        and     ecx, -4                 ; (the padding stays 0)
        call    vis_add
        mov     [vj_dst], r12
        mov     eax, [vs_ffpad]
        mov     [vj_n], eax
        lea     rdi, [job_vis_gelu]
        mov     esi, [r15+VF.n]
        call    pool_run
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
        RESTORE r12
        ret

; The patches of a picture as columns: rdi = where, rsi = its floats, one colour after the other
vis_patches:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rsi
        mov     r13, rdi
        mov     r14d, [vs_size]
        xor     ebx, ebx                ; patch row
.row:
        xor     ebp, ebp                ; patch column
.column:
        mov     rdi, r13
        xor     r15d, r15d              ; colour
.colour:
        mov     eax, r15d
        imul    eax, r14d
        mov     ecx, ebx
        imul    ecx, [vs_patch]
        add     eax, ecx
        imul    eax, r14d
        mov     ecx, ebp
        imul    ecx, [vs_patch]
        add     eax, ecx
        lea     rsi, [r12+rax*4]
        xor     edx, edx                ; line of the patch
.line:
        mov     ecx, [vs_patch]
        rep     movsd
        mov     eax, r14d
        sub     eax, [vs_patch]
        lea     rsi, [rsi+rax*4]
        inc     edx
        cmp     edx, [vs_patch]
        jb      .line
        inc     r15d
        cmp     r15d, 3
        jb      .colour
        mov     eax, [vs_pp]
        lea     r13, [r13+rax*4]
        inc     ebp
        cmp     ebp, [vs_grid]
        jb      .column
        inc     ebx
        cmp     ebx, [vs_grid]
        jb      .row
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = the picture, fitted to vs_size; rsi = vs_tokens * vs_out floats for its vectors
vis_encode:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, VF_size + 8
        mov     r12, rdi
        mov     r13, rsi
        mov     r15, rsp
        mov     eax, [vs_grid]
        imul    eax, eax
        mov     [r15+VF.n], eax
        add     eax, 15
        and     eax, -16
        mov     [r15+VF.npad], eax

        ; numbers between -1 and 1, then patches, then the first state
        mov     eax, [vs_size]
        imul    eax, eax
        lea     eax, [rax+rax*2]
        call    vis_floats
        mov     rbp, rax
        mov     rdi, rax
        mov     rsi, r12
        lea     rdx, [vs_mean]
        lea     rcx, [vs_std]
        call    pic_floats
        ; llama.cpp's convolution takes its input as numbers of 16 bits: rounded to 11 binary places
        mov     ecx, [vs_size]
        imul    ecx, ecx
        lea     ecx, [rcx+rcx*2]
.round:
        movss   xmm0, [rbp+rcx*4-4]
        movaps  xmm1, xmm0
        mulss   xmm1, [f_split]         ; x (2^13 + 1) - (that - x)
        movaps  xmm2, xmm1
        subss   xmm2, xmm0
        subss   xmm1, xmm2
        movss   [rbp+rcx*4-4], xmm1
        dec     ecx
        jnz     .round
        mov     eax, [r15+VF.n]
        imul    eax, [vs_pp]
        call    vis_floats
        mov     rbx, rax
        mov     rdi, rax
        mov     rsi, rbp
        call    vis_patches
        mov     rdi, rbp
        call    plat_free

%macro VIS_ROOM 2                       ; field, floats of a patch
        mov     eax, [r15+VF.n]
        imul    eax, %2
        call    vis_floats
        mov     [r15+%1], rax
%endmacro
        VIS_ROOM VF.x, [vs_dpad]
        VIS_ROOM VF.t, [vs_dpad]
        VIS_ROOM VF.q, [vs_dpad]
        VIS_ROOM VF.k, [vs_dpad]
        VIS_ROOM VF.v, [vs_dpad]
        VIS_ROOM VF.o, [vs_dpad]
        VIS_ROOM VF.g, [vs_dpad]
        VIS_ROOM VF.h, [vs_ffpad]
        VIS_ROOM VF.kh, [vs_dhpad]
        mov     eax, [r15+VF.npad]
        imul    eax, [vs_dh]
        call    vis_floats
        mov     [r15+VF.vh], rax
        mov     eax, [r15+VF.npad]
        imul    eax, VIS_CHUNK
        call    vis_floats
        mov     [r15+VF.s], rax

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
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     rdi, [r15+VF.x]
        xor     esi, esi
        mov     rdx, [vs_patch_b]
        mov     ecx, [vs_d]
        mov     r8d, [r15+VF.n]
        call    vis_add
        ; the position of every patch: rows of the matrix
        xor     ebx, ebx
        mov     rbp, [r15+VF.x]
.place:
        mov     rdi, [vs_pos]
        mov     esi, ebx
        mov     rdx, [r15+VF.t]
        mov     r14, [vs_scr]
        push    qword [scr_desc]
        mov     qword [scr_desc], VIS_ROW / 2
        call    tensor_row
        pop     qword [scr_desc]
        mov     rdi, rbp
        mov     rsi, [r15+VF.t]
        xor     edx, edx
        mov     ecx, [vs_d]
        mov     r8d, 1
        call    vis_add
        mov     eax, [vs_dpad]
        lea     rbp, [rbp+rax*4]
        inc     ebx
        cmp     ebx, [r15+VF.n]
        jb      .place

        mov     dword [vj_rms], 0
        xor     r14d, r14d
        lea     rbx, [vs_layer]
.layer:
        call    vis_layer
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
        call    vis_pool                ; t -> q, one for every merge x merge patches
        mov     eax, [vs_dpad]
        shl     eax, 2
        mov     [vj_stride], rax
        mov     dword [vj_rms], 1
        mov     rdi, [r15+VF.t]
        mov     rsi, [r15+VF.q]
        mov     rdx, [vs_soft]
        xor     ecx, ecx
        mov     r8d, [vs_d]
        mov     r9d, [vs_tokens]
        call    vis_norm
        mov     dword [vj_rms], 0
        mov     rdi, [vs_proj]
        mov     rsi, [r15+VF.t]
        mov     edx, [vs_dpad]
        shl     edx, 2
        mov     rcx, r13
        mov     r8d, [vs_out]
        shl     r8d, 2
        mov     r9d, [vs_tokens]
        call    vis_mul

        xor     ebx, ebx
.free:
        mov     rdi, [r15+rbx*8]
        call    plat_free
        inc     ebx
        cmp     ebx, VF.n / 8
        jb      .free
        add     rsp, VF_size + 8
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The mean of every merge x merge square of patches: from t into q, row by row
vis_pool:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [r15+VF.q]
        mov     eax, [vs_grid]
        xor     edx, edx
        div     dword [vs_merge]
        mov     r13d, eax               ; squares to a side
        mov     eax, [vs_merge]
        imul    eax, eax
        cvtsi2ss xmm0, eax
        movss   xmm5, [f_one]
        divss   xmm5, xmm0
        shufps  xmm5, xmm5, 0
        xor     ebx, ebx                ; square row
.row:
        xor     ebp, ebp                ; square column
.column:
        xor     ecx, ecx                ; floats
.floats:
        xorps   xmm0, xmm0
        xor     r8d, r8d                ; line in the square
.line:
        xor     r9d, r9d
.patch:
        mov     eax, ebx
        imul    eax, [vs_merge]
        add     eax, r8d
        imul    eax, [vs_grid]
        mov     edx, ebp
        imul    edx, [vs_merge]
        add     eax, edx
        add     eax, r9d
        imul    eax, [vs_dpad]
        add     eax, ecx
        mov     r10, [r15+VF.t]
        movups  xmm1, [r10+rax*4]
        addps   xmm0, xmm1
        inc     r9d
        cmp     r9d, [vs_merge]
        jb      .patch
        inc     r8d
        cmp     r8d, [vs_merge]
        jb      .line
        mulps   xmm0, xmm5
        movups  [r12+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, [vs_d]
        jb      .floats
        mov     eax, [vs_dpad]
        lea     r12, [r12+rax*4]
        inc     ebp
        cmp     ebp, r13d
        jb      .column
        inc     ebx
        cmp     ebx, r13d
        jb      .row
        RESTORE rbx, rbp, r12, r13, r14
        ret

; ---- pictures that were read ----------------------------------------------

; rdi = the bytes of a picture file, rsi = how many -> rax = VI of it, or 0 and rdx = what is wrong
vis_picture:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, SHA_size + 64 + 2 * PIC_size + 8
        ; [rsp] the sum so far, [rsp+SHA_size] its 64 digits, then the picture and the fitted one
        mov     r12, rdi
        mov     r13, rsi
        mov     rdi, rsp
        call    sha_begin
        mov     rdi, rsp
        mov     rsi, r12
        mov     rdx, r13
        call    sha_add
        mov     rdi, rsp
        lea     rsi, [rsp+SHA_size]
        call    sha_end
        lea     rbx, [vs_pics]
        mov     ebp, VI_MOST
.look:
        cmp     qword [rbx+VI.vec], 0
        je      .other
        mov     rdi, rbx
        lea     rsi, [rsp+SHA_size]
        mov     ecx, 32
        repe    cmpsb                   ; (32 of the digits: 128 bits)
        je      .known
.other:
        add     rbx, VI_size
        dec     ebp
        jnz     .look

        mov     rdi, r12
        mov     rsi, r13
        lea     rdx, [rsp+SHA_size+64]
        call    pic_read
        test    rax, rax
        jnz     .wrong
        lea     rdi, [rsp+SHA_size+64]
        lea     rsi, [rsp+SHA_size+64+PIC_size]
        cmp     dword [vs_kind], VK_GEMMA3
        jne     .fit_qwen
        mov     eax, [vs_size]
        mov     [rsi+PIC.w], eax
        mov     [rsi+PIC.h], eax
        mov     edx, RS_BILINEAR
        mov     ecx, PAD_CEIL
        xor     r8d, r8d                ; black
        call    pic_fit
        jmp     .fitted
.fit_qwen:
        mov     edi, [rdi+PIC.w]
        mov     esi, [rsp+SHA_size+64+PIC.h]
        call    qw_size
        lea     rdi, [rsp+SHA_size+64]
        lea     rsi, [rsp+SHA_size+64+PIC_size]
        mov     [rsi+PIC.w], eax
        mov     [rsi+PIC.h], edx
        imul    eax, edx                ; (a very thin picture can ask for too many patches)
        mov     ecx, [vs_patch]
        imul    ecx, ecx
        xor     edx, edx
        div     ecx
        cmp     eax, QW_PATCHES
        ja      .thin
        mov     edx, RS_BICUBIC
        mov     ecx, PAD_NONE
        xor     r8d, r8d
        call    pic_fit
.fitted:
        lea     rdi, [rsp+SHA_size+64]
        call    pic_free
        ; the place that was not asked for the longest
        lea     rbx, [vs_pics]
        mov     rax, rbx
        mov     ecx, VI_MOST - 1
.oldest:
        add     rax, VI_size
        mov     rdx, [rax+VI.used]
        cmp     rdx, [rbx+VI.used]
        cmovb   rbx, rax
        dec     ecx
        jnz     .oldest
        mov     rdi, [rbx+VI.vec]
        test    rdi, rdi
        jz      .room
        mov     qword [rbx+VI.vec], 0
        call    plat_free
.room:
        ; its vectors: rows and columns of them
        mov     eax, [vs_tokens]
        mov     ecx, 1
        cmp     dword [vs_kind], VK_GEMMA3
        je      .counted_vectors
        mov     ecx, [vs_patch]
        add     ecx, ecx
        mov     eax, [rsp+SHA_size+64+PIC_size+PIC.w]
        xor     edx, edx
        div     ecx
        mov     esi, eax
        mov     eax, [rsp+SHA_size+64+PIC_size+PIC.h]
        xor     edx, edx
        div     ecx
        mov     ecx, eax
        mov     eax, esi
.counted_vectors:
        mov     [rbx+VI.nx], eax
        mov     [rbx+VI.ny], ecx
        imul    eax, ecx
        mov     [rbx+VI.n], eax
        imul    eax, [vs_width]
        lea     rdi, [rax*4+64]
        call    plat_alloc
        mov     r14, rax
        lea     rdi, [rsp+SHA_size+64+PIC_size]
        mov     rsi, rax
        cmp     dword [vs_kind], VK_GEMMA3
        jne     .encode_qwen
        call    vis_encode
        jmp     .encoded
.encode_qwen:
        call    qw_encode
.encoded:
        lea     rdi, [rsp+SHA_size+64+PIC_size]
        call    pic_free
        mov     r15, rbx
        call    vis_dump
        ; as the model wants them: it multiplies what it looks up, and these are not looked up
        mov     eax, [rbx+VI.n]
        imul    eax, [vs_width]
        movss   xmm1, [vs_text_scale]
        shufps  xmm1, xmm1, 0
        xor     ecx, ecx
.scale:
        movups  xmm0, [r14+rcx*4]
        mulps   xmm0, xmm1
        movups  [r14+rcx*4], xmm0
        add     ecx, 4
        cmp     ecx, eax
        jb      .scale
        mov     rdi, rbx
        lea     rsi, [rsp+SHA_size]
        mov     ecx, 32
        rep     movsb
        mov     [rbx+VI.vec], r14
        mov     eax, [vs_serial]
        inc     eax
        cmp     eax, 0x3FFF
        jbe     .numbered
        call    keep_clear              ; the numbers begin again: no old cache may be believed
        mov     dword [n_past], 0
        mov     eax, 1
.numbered:
        mov     [vs_serial], eax
        mov     [rbx+VI.serial], eax
        mov     ecx, [rbx+VI.ny]        ; where its rows end, for the positions of the text model
        shl     ecx, 16
        or      ecx, [rbx+VI.nx]
        lea     rdx, [vs_dims]
        mov     [rdx+rax*4], ecx
.known:
        inc     qword [vs_clock]
        mov     rax, [vs_clock]
        mov     [rbx+VI.used], rax
        mov     rax, rbx
        jmp     .done
.thin:
        lea     rax, [vs_thin]
.wrong:
        mov     rdx, rax
        xor     eax, eax
.done:
        add     rsp, SHA_size + 64 + 2 * PIC_size + 8
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = path of a picture: it is read and encoded, or the program ends
vis_file:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        call    plat_map_file
        test    rax, rax
        jz      .cannot
        mov     r12, rax
        mov     r13, rdx
        mov     rdi, rax
        mov     rsi, rdx
        call    vis_picture
        test    rax, rax
        jz      .wrong
        mov     rbx, rax
        mov     rdi, r12
        mov     rsi, r13
        call    plat_unmap
        mov     rax, rbx
        RESTORE rbx, r12, r13
        ret
.cannot:
        call    fail_begin
        PRINT   "cannot open the picture "
        mov     rdi, rbx
        call    out_z
        jmp     fail_end
.wrong:
        mov     r12, rdx
        call    fail_begin
        mov     rdi, rbx
        call    out_z
        PRINT   ": "
        mov     rdi, r12
        call    out_z
        jmp     fail_end

; --vision-dump: the number of vectors, their width, the floats.  r14 = them
vis_dump:
        cmp     qword [opt_vision_dump], 0
        je      .none
        cmp     dword [vs_dumped], 0
        jne     .none
        SAVE    rbx
        mov     dword [vs_dumped], 1
        mov     rdi, [opt_vision_dump]
        xor     esi, esi
        call    plat_open_write
        cmp     rax, -1
        je      .cannot
        mov     rbx, rax
        mov     rdi, rax
        lea     rsi, [r15+VI.n]
        mov     edx, 4
        call    plat_write_file
        mov     rdi, rbx
        lea     rsi, [vs_width]
        mov     edx, 4
        call    plat_write_file
        mov     rdi, rbx
        mov     rsi, r14
        mov     edx, [r15+VI.n]
        imul    edx, [vs_width]
        shl     rdx, 2
        call    plat_write_file
        mov     rdi, rbx
        call    plat_close
.cannot:
        RESTORE rbx
.none:
        ret

; ---- in the list of tokens ----------------------------------------------

; esi = a number from IMG_BASE on, rdx = where the vector goes: what c_row does for a picture
vis_row:
        mov     eax, esi
        sub     eax, IMG_BASE
        shr     eax, 16                 ; the picture
        movzx   esi, si                 ; its vector
        lea     rdi, [vs_pics]
        mov     ecx, VI_MOST
.look:
        cmp     [rdi+VI.serial], eax
        jne     .other
        cmp     qword [rdi+VI.vec], 0
        je      .other
        cmp     esi, [rdi+VI.n]
        jae     .gone
        imul    esi, [vs_width]
        mov     rax, [rdi+VI.vec]
        lea     rsi, [rax+rsi*4]
        mov     rdi, rdx
        mov     ecx, [vs_out]
        rep     movsd
        ret
.other:
        add     rdi, VI_size
        dec     ecx
        jnz     .look
.gone:                                  ; (a picture that was let go: nothing)
        mov     rdi, rdx
        mov     ecx, [hp_embd]
        xor     eax, eax
        rep     stosd
        ret

; ---- pictures in the messages of a request --------------------------------

VIS_URL_MOST    equ 32 << 20            ; a picture from an address: no more bytes than this
VIS_URL_LONG    equ 4096

; rdi = LS of a request: every part of a message that is a picture is read, and a mark takes its place
; ("image_url" and "input_image" as OpenAI writes them, "image" as Anthropic does).  vq gets the pictures
vis_request:
        xor     esi, esi
; esi = what becomes of a picture: 0 it is read and a mark takes its place; 1 only the mark
; (/apply-template); 2 nothing, it is only counted (to count tokens).  With 1 and 2 nothing is read and
; the desk is enough
vis_marks:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [vs_only], esi
        mov     dword [vs_marked], 0
        test    esi, esi
        jnz     .begin
        mov     dword [vq_n], 0
.begin:
        mov     esi, V_DICT
        mov     rdx, rdi
        FIELD   "messages"
        cmp     eax, V_LIST
        jne     .ret
        mov     rbx, [rdx+LS.at]
        mov     ebp, [rdx+LS.n]
.message:
        dec     ebp
        js      .ret
        mov     esi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        cmp     esi, V_DICT
        jne     .message
        FIELD   "content"
        cmp     eax, V_LIST
        jne     .message
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
.part:
        dec     r13d
        js      .message
        mov     esi, [r12]
        mov     r14, [r12+8]
        add     r12, 16
        cmp     esi, V_DICT
        jne     .part
        mov     rdx, r14
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "image_url"
        je      .by_url
        IS      "input_image"
        je      .by_url
        IS      "image"
        jne     .part
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "source"
        cmp     eax, V_DICT
        jne     .nothing
        mov     r15, rdx
        mov     esi, eax
        TEXT_FIELD "type"
        mov     rsi, rax
        IS      "url"
        je      .source_url
        IS      "base64"
        jne     .nothing
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "data"
        cmp     eax, V_STR
        jne     .nothing
        cmp     dword [vs_only], 0
        jne     .mark
        call    vis_wanted
        call    vis_encoded
        jmp     .got
.source_url:
        mov     esi, V_DICT
        mov     rdx, r15
        FIELD   "url"
        jmp     .address
.by_url:                                ; "image_url": "..." or {"url": "..."}
        mov     esi, V_DICT
        mov     rdx, r14
        FIELD   "image_url"
        cmp     eax, V_DICT
        jne     .address
        mov     esi, eax
        FIELD   "url"
.address:
        cmp     eax, V_STR
        jne     .nothing
        cmp     dword [vs_only], 0
        jne     .mark
        call    vis_wanted
        call    vis_address
.got:
        mov     ecx, [vq_n]
        lea     rdx, [vq]
        mov     [rdx+rcx*8], rax
        inc     dword [vq_n]
        jmp     .put
.mark:
        cmp     dword [vs_on], 0
        je      .blind
        inc     dword [vs_marked]
.put:                                   ; the part is a text from now on, and the text is the mark
        VTEXT   "text"
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r14, "type"
        mov     rcx, (VIS_MARK << 32) | V_STR
        cmp     dword [vs_only], 2
        jne     .marked
        mov     ecx, V_STR
.marked:
        lea     r8, [vs_mark]
        DICT_SET r14, "text"
        jmp     .part
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.blind:
        call    vis_wanted              ; (which says why)
.nothing:
        DIE     "a part with a picture needs 'image_url' (a data: URL) or a 'source' with its data"

vis_wanted:                             ; a picture has come: can it be looked at?  rax, rdx kept
        cmp     dword [vs_on], 0
        je      .blind
        cmp     dword [vq_n], VIS_ARGS
        jae     .many
        ret
.blind:
        DIE     "this server reads no pictures: it was started without --mmproj"
.many:
        DIE     "too many pictures in one request (16 are the most)"

; rax, rdx = an address -> rax = VI of the picture there
vis_address:
        SAVE    rbx, r12, r13
        mov     rbx, rdx                ; the text
        mov     r12, rax
        shr     r12, 32                 ; its bytes
        lea     rdi, [vs_data]
        mov     ecx, 5
        call    .begins
        je      .data
        lea     rdi, [vs_http]
        mov     ecx, 7
        call    .begins
        je      .net
        lea     rdi, [vs_https]
        mov     ecx, 8
        call    .begins
        je      .net
        DIE     "'image_url' must be a data: URL with base64, or an http(s) address (with --image-urls)"
.data:
        mov     r13d, 5
.comma:
        cmp     r13, r12
        jae     .not_base64
        cmp     byte [rbx+r13], ','
        je      .found
        inc     r13
        jmp     .comma
.found:
        cmp     r13, 5 + 7
        jb      .not_base64
        mov     rsi, [rbx+r13-7]        ; ";base64" before the comma
        shl     rsi, 8
        mov     rdi, [vs_base64]
        shl     rdi, 8
        cmp     rsi, rdi
        jne     .not_base64
        inc     r13
        lea     rdx, [rbx+r13]
        sub     r12, r13
        mov     rax, r12
        shl     rax, 32
        or      rax, V_STR
        call    vis_encoded
        jmp     .ret
.net:
        cmp     dword [opt_image_urls], 0
        je      .not_allowed
        cmp     dword [opt_offline], 0
        jne     .offline
        call    vis_fetch
.ret:
        RESTORE rbx, r12, r13
        ret
.begins:                                ; rdi = letters, ecx = how many -> ZF set: the address begins with them
        cmp     r12, rcx
        jb      .differs
        mov     rsi, rbx
        repe    cmpsb
        ret
.differs:
        or      ecx, 1
        ret
.not_base64:
        DIE     "a data: URL of a picture must be 'data:image/...;base64,...'"
.not_allowed:
        DIE     "pictures are not fetched from the network: send a data: URL, or start the server with --image-urls"
.offline:
        DIE     "the program was started with --offline"

; rax, rdx = base64 -> rax = VI of the picture that it is
vis_encoded:
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdx
        mov     r12, rax
        shr     r12, 32
        mov     rdi, r12
        shr     rdi, 2
        lea     rdi, [rdi+rdi*2+16]
        call    plat_alloc
        mov     r13, rax
        mov     rdi, rax                ; where the next byte goes
        xor     ecx, ecx                ; the next letter
        xor     edx, edx                ; bits that wait
        xor     r8d, r8d                ; how many
.letter:
        cmp     rcx, r12
        jae     .end
        movzx   eax, byte [rbx+rcx]
        inc     rcx
        lea     r9d, [rax-'A']
        cmp     r9d, 26
        jb      .value
        lea     r9d, [rax-'a'+26]
        cmp     eax, 'a'
        jb      .not_small
        cmp     eax, 'z'
        jbe     .value
.not_small:
        lea     r9d, [rax-'0'+52]
        cmp     eax, '0'
        jb      .not_digit
        cmp     eax, '9'
        jbe     .value
.not_digit:
        mov     r9d, 62
        cmp     eax, '+'
        je      .value
        cmp     eax, '-'
        je      .value
        mov     r9d, 63
        cmp     eax, '/'
        je      .value
        cmp     eax, '_'
        je      .value
        cmp     eax, '='
        je      .end
        cmp     eax, ' '
        jbe     .letter                 ; lines
        mov     rdi, r13
        call    plat_free
        DIE     "the base64 of a picture has a letter that does not belong there"
.value:
        shl     edx, 6
        or      edx, r9d
        add     r8d, 6
        cmp     r8d, 8
        jb      .letter
        sub     r8d, 8
        mov     eax, edx
        push    rcx
        mov     ecx, r8d
        shr     eax, cl
        pop     rcx
        mov     [rdi], al
        inc     rdi
        jmp     .letter
.end:
        mov     rsi, rdi
        sub     rsi, r13                ; bytes
        mov     rdi, r13
        call    vis_picture
        mov     r14, rax
        mov     r12, rdx
        mov     rdi, r13
        call    plat_free
        test    r14, r14
        jz      vis_refused
        mov     rax, r14
        RESTORE rbx, r12, r13, r14
        ret

vis_refused:                            ; r12 = what is wrong with the picture
        call    fail_begin
        PRINT   "the picture: "
        mov     rdi, r12
        call    out_z
        jmp     fail_end

; rbx = an http(s) address, r12 = its bytes -> rax = VI of the picture there
vis_fetch:
        SAVE    rbx, r12, r13, r14
        cmp     r12, VIS_URL_LONG
        jae     .strange
        xor     ecx, ecx
.look:                                  ; nothing that could say more to the downloader than an address
        cmp     ecx, r12d
        jae     .clean
        mov     al, [rbx+rcx]
        cmp     al, ' '
        jbe     .strange
        cmp     al, '"'
        je      .strange
        cmp     al, '\'
        je      .strange
        inc     ecx
        jmp     .look
.clean:
        mov     edi, VIS_URL_LONG + 16 + VIS_URL_MOST   ; the address, how many bytes, the bytes
        call    plat_alloc
        mov     r13, rax
        mov     rdi, rax
        mov     rsi, rbx
        mov     ecx, r12d
        rep     movsb
        mov     byte [rdi], 0
        mov     qword [r13+VIS_URL_LONG], 0
        mov     rdi, r13
        xor     esi, esi
        lea     rdx, [.data]
        mov     rcx, r13
        xor     r8d, r8d                ; no key goes to a stranger
        call    plat_http
        cmp     eax, 200
        jne     .none
        lea     rdi, [r13+VIS_URL_LONG+16]
        mov     rsi, [r13+VIS_URL_LONG]
        call    vis_picture
        mov     r14, rax
        mov     r12, rdx
        mov     rdi, r13
        call    plat_free
        test    r14, r14
        jz      vis_refused
        mov     rax, r14
        RESTORE rbx, r12, r13, r14
        ret
.none:
        mov     rdi, r13
        call    plat_free
        DIE     "the picture could not be fetched from its address (or it is larger than 32 MiB)"
.strange:
        DIE     "the address of a picture is too long, or has a space, a quote or a backslash"
.data:                                  ; rdi = bytes, rsi = how many, rdx = the room -> eax = 0: no more
        mov     rax, [rdx+VIS_URL_LONG]
        lea     rcx, [rax+rsi]
        cmp     rcx, VIS_URL_MOST
        ja      .stop
        mov     [rdx+VIS_URL_LONG], rcx
        lea     rax, [rdx+rax+VIS_URL_LONG+16]
        mov     rcx, rsi
        mov     rsi, rdi
        mov     rdi, rax
        rep     movsb
        mov     eax, 1
        ret
.stop:
        xor     eax, eax
        ret

; --image goes with --prompt: a mark for every picture in front of it, unless it has marks
vis_prompt:
        cmp     qword [opt_prompt], 0
        je      .none
        cmp     dword [vq_n], 0
        je      .none
        SAVE    rbx, r12, r13
        mov     r12, [opt_prompt]
        mov     rdi, r12
        call    str_len
        mov     r13d, eax
        mov     rdi, r12
        mov     esi, eax
        call    vis_find
        cmp     eax, r13d
        jb      .has
        mov     edi, [vq_n]
        imul    edi, edi, VIS_MARK
        lea     rdi, [rdi+r13+1]
        call    plat_alloc
        mov     rbx, rax
        mov     rdi, rax
        mov     edx, [vq_n]
.mark:
        lea     rsi, [vs_mark]
        mov     ecx, VIS_MARK
        rep     movsb
        dec     edx
        jnz     .mark
        mov     rsi, r12
        lea     ecx, [r13+1]
        rep     movsb
        mov     [opt_prompt], rbx
.has:
        RESTORE rbx, r12, r13
.none:
        ret

; rdi = text, esi = bytes -> eax = where the first mark begins, = esi without one
vis_find:
        xor     eax, eax
.at:
        lea     ecx, [rax+VIS_MARK]
        cmp     ecx, esi
        ja      .none
        lea     r8, [vs_mark]
        xor     edx, edx
.letter:
        mov     r9b, [r8+rdx]
        lea     ecx, [rax+rdx]
        cmp     r9b, [rdi+rcx]
        jne     .next
        inc     edx
        cmp     edx, VIS_MARK
        jb      .letter
        ret
.next:
        inc     eax
        jmp     .at
.none:
        mov     eax, esi
        ret

; -> eax = the tokens that the pictures which vis_marks counted would have been
vis_left_out:
        mov     eax, [vs_tokens]
        add     eax, 2                  ; the marks of its beginning and its end
        imul    eax, [vs_marked]
        ret

; ---- the chat window: /image FILE, and the picture goes with the next message --

vis_chat_begin:                         ; the pictures of --image wait for the first one
        mov     eax, [vq_n]
        mov     [vs_wait], eax
        cmp     dword [vs_on], 0
        je      .ret
        call    log_on
        PRINT   "/image FILE shows a picture with the next message.", 10
.ret:
        ret

vis_chat_new:                           ; another conversation
        mov     dword [vq_n], 0
        mov     dword [vs_wait], 0
        ret

vis_chat_forget:                        ; the message was not answered: its pictures wait again
        mov     eax, [vs_sent]
        add     [vs_wait], eax
        mov     dword [vs_sent], 0
        ret

; rdx = a line that was written, esi = its bytes -> ZF set: it was "/image FILE", and is done with
vis_chat_command:
        cmp     esi, 6
        jb      .no
        cmp     dword [rdx], '/ima'
        jne     .no
        cmp     word [rdx+4], 'ge'
        jne     .no
        cmp     esi, 6
        je      .empty
        cmp     byte [rdx+6], ' '
        jne     .no
        SAVE    rbx, r12, r13
        lea     r12, [rdx+7]
        lea     r13d, [rsi-7]
.space:
        test    r13d, r13d
        jz      .nameless
        cmp     byte [r12], ' '
        jne     .named
        inc     r12
        dec     r13d
        jmp     .space
.named:
        cmp     r13d, 2                 ; a name in quotes, as it is dragged into the window
        jb      .copy
        mov     al, [r12]
        cmp     al, '"'
        je      .quoted
        cmp     al, "'"
        jne     .copy
.quoted:
        cmp     [r12+r13-1], al
        jne     .copy
        inc     r12
        sub     r13d, 2
.copy:
        lea     rdi, [vs_line]
        mov     rsi, r12
        mov     ecx, r13d
        rep     movsb
        mov     byte [rdi], 0
        call    log_on
        cmp     dword [vs_on], 0
        je      .blind
        cmp     dword [vq_n], VIS_ARGS
        jae     .many
        lea     rdi, [vs_line]
        call    plat_map_file
        test    rax, rax
        jz      .cannot
        mov     r12, rax
        mov     r13, rdx
        mov     rdi, rax
        mov     rsi, rdx
        call    vis_picture
        mov     rbx, rax
        push    rdx
        push    rdx
        mov     rdi, r12
        mov     rsi, r13
        call    plat_unmap
        pop     rdi
        pop     rdi                     ; what is wrong with it
        test    rbx, rbx
        jz      .wrong
        mov     ecx, [vq_n]
        lea     rdx, [vq]
        mov     [rdx+rcx*8], rbx
        inc     dword [vq_n]
        inc     dword [vs_wait]
        call    log_on
        PRINT   "The picture goes with the next message.", 10
        jmp     .done
.wrong:
        mov     r12, rdi
        call    log_on
        PRINT   "Not read: "
        mov     rdi, r12
        call    out_z
        PRINT   10
        jmp     .done
.cannot:
        PRINT   "That file cannot be opened.", 10
        jmp     .done
.many:
        PRINT   "A conversation takes 16 pictures at the most; /new starts over.", 10
        jmp     .done
.blind:
        PRINT   "This program reads no pictures: it was started without --mmproj.", 10
        jmp     .done
.nameless:
        call    log_on
        PRINT   "Write the name of a file behind /image.", 10
.done:
        RESTORE rbx, r12, r13
        xor     eax, eax
        ret
.empty:
        call    log_on
        PRINT   "Write the name of a file behind /image.", 10
        xor     eax, eax
        ret
.no:
        or      eax, 1
        ret

; rsi, rdx = a message -> the same with a mark in front for every picture that waits
vis_chat_say:
        mov     eax, [vs_wait]
        mov     [vs_sent], eax
        mov     dword [vs_wait], 0
        test    eax, eax
        jz      .ret
        mov     r8, rsi
        shr     r8, 32                  ; bytes of the message
        mov     r9, rdx
        lea     rdi, [vs_line]
.mark:
        lea     rsi, [vs_mark]
        mov     ecx, VIS_MARK
        rep     movsb
        dec     eax
        jnz     .mark
        mov     rsi, r9
        mov     rcx, r8
        rep     movsb
        lea     rdx, [vs_line]
        sub     rdi, rdx
        mov     rsi, rdi
        shl     rsi, 32
        or      rsi, V_STR
.ret:
        ret

; turn_add with pictures: rdi = text, esi = bytes, edx = flags
vis_turn:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     r14d, edx
.part:
        mov     rdi, r12
        mov     esi, r13d
        call    vis_find
        mov     ebp, eax                ; up to the mark
        cmp     ebp, r13d
        jae     .last
        ; how many pictures are in the tokens already?
        xor     ecx, ecx
        xor     r15d, r15d
        lea     rdx, [tokens]
.count:
        cmp     ecx, [turn_count]
        jae     .counted
        mov     eax, [rdx+rcx*4]
        cmp     eax, IMG_BASE
        jb      .counted_one
        test    ax, ax
        jnz     .counted_one
        inc     r15d
.counted_one:
        inc     ecx
        jmp     .count
.counted:
        cmp     r15d, [vq_n]
        jae     .last                   ; more marks than pictures: they stay as they are
        test    ebp, ebp
        jz      .begin
        mov     rdi, r12
        mov     esi, ebp
        mov     edx, r14d
        call    turn_add_text
.begin:
        mov     rdi, [vs_beg_at]
        mov     esi, [vs_beg_n]
        mov     edx, 1 | 2
        call    turn_add_text
        lea     rax, [vq]
        mov     rbx, [rax+r15*8]        ; VI of it
        mov     eax, [turn_count]
        mov     ecx, eax
        add     ecx, [rbx+VI.n]
        cmp     ecx, TOKENS_MAX
        ja      .full
        lea     rdx, [tokens]
        lea     rdx, [rdx+rax*4]
        mov     [turn_count], ecx
        mov     eax, [rbx+VI.serial]
        shl     eax, 16
        or      eax, IMG_BASE
        mov     ecx, [rbx+VI.n]
.place:
        mov     [rdx], eax
        add     rdx, 4
        inc     eax
        dec     ecx
        jnz     .place
        mov     rdi, [vs_end_at]
        mov     esi, [vs_end_n]
        mov     edx, 1 | 2
        call    turn_add_text
        lea     eax, [rbp+VIS_MARK]
        add     r12, rax
        sub     r13d, eax
        jmp     .part
.full:
        mov     dword [turn_count], TOKENS_MAX
        jmp     .done
.last:
        test    r13d, r13d
        jz      .done
        mov     rdi, r12
        mov     esi, r13d
        mov     edx, r14d
        call    turn_add_text
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; rdi = tokens, esi = how many of them would be read at once, and more follow -> esi = fewer when
; that would cut a picture in two, eax = how many fewer
vis_cut:
        xor     eax, eax
        mov     ecx, esi
.back:
        mov     edx, [rdi+rcx*4]        ; the first that would wait
        cmp     edx, IMG_BASE
        jb      .done
        mov     r8d, [rdi+rcx*4-4]
        xor     r8d, edx
        shr     r8d, 16
        jnz     .done
        dec     ecx
        jnz     .back
        ret                             ; (more than a batch: it has to be cut)
.done:
        mov     eax, esi
        sub     eax, ecx
        mov     esi, ecx
        ret
