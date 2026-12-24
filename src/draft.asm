; ======================================================================
; draft.asm - speculative decoding: tokens are guessed, and all of them are checked in one batch
; ======================================================================
;
; Calculating nine tokens together takes much less time than nine times one.  So somebody guesses how the text could go
; on: a small model (--model-draft), or the text itself (--spec-type ngram-...: what has followed the last tokens where
; they stood before).  The model calculates the scores after all of these tokens at once; then every token is chosen from
; its scores as always.  As long as it is the one that was guessed, the scores for the next are there already.  At the
; first other one the rest is forgotten.  So the reply is the same as without guessing, only faster - or slower, when the
; guesses are bad.
;
; The small model lives in the same variables as the large one (.mbss): both are exchanged for the moment of a guess.

SPEC_MOST       equ 64                  ; tokens of a guess
SPEC_KINDS      equ 8                   ; ways of guessing at the same time
SPEC_VOCAB      equ 128                 ; so many tokens more or less can the vocabulary of the small model have

SG_MODEL        equ 1                   ; --spec-type: a small model,
SG_SIMPLE       equ 2                   ;   where did the last tokens stand before?
SG_MAP          equ 3                   ;   the same, and what followed most often:
SG_MAP4         equ 4                   ;   among the four last different ones
SG_MOD          equ 5                   ;   in the texts of others too
SG_CACHE        equ 6                   ;   as many of the last tokens as possible

section .bss
        alignb  8
opt_draft       resq 1                  ; --model-draft: a file or the name of a model here,
opt_draft_hf    resq 1                  ;   or a repository
opt_spec        resq 1                  ; --spec-type
opt_ngl_draft   resq 1                  ; layers of the small model for graphics processors,
opt_dev_draft   resq 1                  ;   and which ones; 0 = as for the large one
draft_frame     resq 1                  ; the variables of the model that is not in its places, 0 = there is no small model
draft_bytes     resq 1
draft_n         resd 1                  ; of the large model: tokens of the vocabulary,
draft_kind      resd 1
draft_bos       resd 1
draft_eos       resd 1
draft_ptr       resq 1                  ;   and their texts
draft_len       resq 1
draft_path      resb 3072               ; the file, "" = none
draft_name      resb 512
draft_must      resd 1                  ; 1 = an error when it does not fit, 0 = then there is none
draft_inside    resd 1                  ; 1 = the small model is in the places
sp_kinds        resd SPEC_KINDS + 1     ; SG_*, 0 behind the last one
sd_ids          resq 1                  ; for draft_model: the text,
sd_n            resd 1                  ;   its tokens,
sd_most         resd 1                  ;   how many are wanted
; of the reply that has the engine (seat_parts)
spec_vars:
spec_kinds      resd SPEC_KINDS + 1
spec_max        resd 1                  ; guesses of the small model: most tokens,
spec_min        resd 1                  ;   least tokens,
spec_p          resd 1                  ;   and how sure it has to be of each
spec_n          resd 1                  ; guesses of the text: the last n tokens are looked for,
spec_m          resd 1                  ;   and m are taken from behind them,
spec_hits       resd 1                  ;   if they stand there so often
spec_at         resd 1                  ; the token that is compared next,
spec_left       resd 1                  ;   and how many there are from it on
spec_end        resd 1                  ; tokens in the cache with all guesses
spec_all        resd 1                  ; tokens guessed for this reply,
spec_good       resd 1                  ;   and those that were right
spec_ids        resd SPEC_MOST + 1
spec_vars_end:

section .data
        align   4, db 0
opt_draft_max   dd 3
opt_draft_min   dd 0
opt_draft_p     dd 0.0
opt_ng_n        dd 0                    ; 0 = as the kind has it
opt_ng_m        dd 0
opt_ng_hits     dd 0
opt_mod_n       dd 24
opt_mod_max     dd 64
opt_mod_min     dd 48

section .rdata
spec_names:     NAMES   "draft-simple", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"
        align   4, db 0
draft_parts:                            ; what belongs to a model
        dd      mbss_begin, cache_room
        dd      cache_room + CTX_MAX * 4, mbss_end
        dd      mem_list, mem_count + 8
        dd      split_rule, split_rule + 8
        dd      cache_ids, cache_ids + 8
        dd      logit_cols, logit_cols + 8
        dd      0

section CODE

; ---- which ways ------------------------------------------------------------------

; "ngram-simple,draft-simple" -> sp_kinds.  rdi = text that ends in 0
spec_types:
        SAVE    rbx, rbp, r12
        mov     r12, rdi
        lea     rbx, [sp_kinds]
        xor     ebp, ebp
.word:
        mov     dword [rbx+rbp*4], 0
        xor     ecx, ecx
.length:
        mov     al, [r12+rcx]
        test    al, al
        jz      .there
        cmp     al, ','
        je      .there
        inc     ecx
        jmp     .length
.there:
        test    ecx, ecx
        jz      .next
        LSTR    rsi, edx, "none"
        call    .same
        je      .next
        lea     rsi, [spec_names]
        mov     r8d, 1
.name:
        movzx   edx, byte [rsi]
        inc     rsi
        test    edx, edx
        jz      .unknown
        call    .same
        je      .known
        add     rsi, rdx
        inc     r8d
        jmp     .name
.known:
        cmp     ebp, SPEC_KINDS
        jae     .next
        mov     [rbx+rbp*4], r8d
        inc     ebp
        mov     dword [rbx+rbp*4], 0
.next:
        add     r12, rcx
        cmp     byte [r12], 0
        je      .ret
        inc     r12
        jmp     .word
.ret:
        RESTORE rbx, rbp, r12
        ret
.unknown:
        DIE     "--spec-type knows none, draft-simple, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod and ngram-cache"
.same:                                  ; r12, ecx = rsi, edx? -> ZF; keeps all but rax
        cmp     ecx, edx
        jne     .same_ret
        SAVE    rsi, rdi, rcx
        mov     rdi, r12
        repe    cmpsb
        RESTORE rsi, rdi, rcx
.same_ret:
        ret

; Once, before the first model is opened: what the options want.  A small model is looked for, and downloaded when it is
; not here
draft_begin:
        mov     rdi, [opt_spec]
        test    rdi, rdi
        jz      .types
        call    spec_types
.types:
        mov     rax, [opt_draft]
        or      rax, [opt_draft_hf]
        jz      .no_model
        cmp     qword [opt_spec], 0     ; the model alone says it too
        jne     .model
        mov     dword [sp_kinds], SG_MODEL
        mov     dword [sp_kinds+4], 0
.model:
        push    qword [opt_model]
        push    qword [opt_hf]
        push    qword [opt_hf_file]
        mov     rax, [opt_draft]
        mov     [opt_model], rax
        mov     rcx, [opt_draft_hf]
        test    rax, rax
        jz      .repository
        xor     ecx, ecx
.repository:
        mov     [opt_hf], rcx
        mov     qword [opt_hf_file], 0
        call    model_wanted
        pop     qword [opt_hf_file]
        pop     qword [opt_hf]
        pop     qword [opt_model]
        push    rdx
        mov     rsi, rax
        lea     rdi, [draft_path]
        mov     ecx, 3071
        call    copy_z
        pop     rsi
        lea     rdi, [draft_name]
        mov     ecx, 511
        call    copy_z
        mov     dword [draft_must], 1
        ret
.no_model:
        lea     rdx, [sp_kinds]
.look:
        mov     eax, [rdx]
        add     rdx, 4
        test    eax, eax
        jz      .ret
        cmp     eax, SG_MODEL
        jne     .look
        DIE     "--spec-type draft-simple needs a small model: --model-draft FILE"
.ret:
        ret

spec_columns:                           ; -> eax = scores that a reply can want at once
        SAVE    rbx
        mov     ebx, 1
        lea     r8, [sp_kinds]
.next:
        mov     edi, [r8]
        add     r8, 4
        test    edi, edi
        jz      .most
        mov     eax, [opt_draft_max]
        cmp     edi, SG_MODEL
        je      .take
        cmp     edi, SG_CACHE
        je      .take
        mov     eax, [opt_mod_max]
        cmp     edi, SG_MOD
        je      .take
        mov     eax, [opt_ng_m]
        test    eax, eax
        jg      .take
        mov     eax, 48
.take:
        inc     eax
        cmp     eax, ebx
        cmovg   ebx, eax
        jmp     .next
.most:
        cmp     ebx, SPEC_MOST + 1
        jbe     .fits
        mov     ebx, SPEC_MOST + 1
.fits:
        cmp     ebx, [n_batch]
        jbe     .batch
        mov     ebx, [n_batch]
.batch:
        mov     eax, ebx
        RESTORE rbx
        ret

; ---- a second model --------------------------------------------------------------------

draft_swap:                             ; the model in the frame and the one in the places change; keeps rax
        SAVE    rax
        xor     dword [draft_inside], 1
        lea     r8, [draft_parts]
        lea     r9, [image_base]
        mov     rdi, [draft_frame]
.part:
        mov     esi, [r8]
        test    esi, esi
        jz      .ret
        mov     ecx, [r8+4]
        add     r8, 8
        sub     ecx, esi
        add     rsi, r9
.wide:
        sub     ecx, 64
        jl      .rest
        movups  xmm0, [rsi]
        movups  xmm1, [rsi+16]
        movups  xmm2, [rsi+32]
        movups  xmm3, [rsi+48]
        movups  xmm4, [rdi]
        movups  xmm5, [rdi+16]
        movups  xmm6, [rdi+32]
        movups  xmm7, [rdi+48]
        movups  [rsi], xmm4
        movups  [rsi+16], xmm5
        movups  [rsi+32], xmm6
        movups  [rsi+48], xmm7
        movups  [rdi], xmm0
        movups  [rdi+16], xmm1
        movups  [rdi+32], xmm2
        movups  [rdi+48], xmm3
        add     rsi, 64
        add     rdi, 64
        jmp     .wide
.rest:
        add     ecx, 64
.quad:
        sub     ecx, 8
        jl      .part
        mov     rax, [rsi]
        mov     rdx, [rdi]
        mov     [rsi], rdx
        mov     [rdi], rax
        add     rsi, 8
        add     rdi, 8
        jmp     .quad
.ret:
        RESTORE rax
        ret

draft_open:                             ; the large model is open: the small one too, if there is one.  Its errors go on when it is
        cmp     byte [draft_path], 0    ;   a must, else the replies are made without it
        je      .ret
        cmp     dword [sp_kinds], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13
        mov     eax, [vt_n]
        mov     [draft_n], eax
        mov     eax, [vt_kind]
        mov     [draft_kind], eax
        mov     eax, [tok_bos]
        mov     [draft_bos], eax
        mov     eax, [tok_eos]
        mov     [draft_eos], eax
        mov     rax, [vt_ptr]
        mov     [draft_ptr], rax
        mov     rax, [vt_len]
        mov     [draft_len], rax
        lea     rdx, [draft_parts]
        xor     edi, edi
.size:
        mov     eax, [rdx]
        test    eax, eax
        jz      .sized
        add     edi, [rdx+4]
        sub     edi, eax
        add     rdx, 8
        jmp     .size
.sized:
        call    plat_alloc
        mov     [draft_frame], rax
        mov     r12d, [opt_ctx]         ; as much context as every text has with the large one
        mov     r13d, [opt_parallel]
        mov     eax, [n_ctx]
        mov     [opt_ctx], eax
        mov     dword [opt_parallel], -1
        call    draft_swap              ; now all variables are 0
        mov     dword [model_open_now], 0
        push    qword [opt_ngl]         ; it can have other places
        push    qword [opt_dev]
        mov     rax, [opt_ngl_draft]
        test    rax, rax
        jz      .layers_said
        mov     [opt_ngl], rax
.layers_said:
        mov     rax, [opt_dev_draft]
        test    rax, rax
        jz      .device_said
        mov     [opt_dev], rax
.device_said:
        lea     rax, [.load]
        call    try
        pop     qword [opt_dev]
        pop     qword [opt_ngl]
        mov     [opt_ctx], r12d
        mov     [opt_parallel], r13d
        mov     ebx, ecx
        test    ecx, ecx
        jnz     .good
        call    draft_empty
.good:
        call    draft_swap
        mov     dword [model_open_now], 1
        test    ebx, ebx
        jnz     .told
        mov     rdi, [draft_frame]
        mov     qword [draft_frame], 0
        call    plat_free
        cmp     dword [draft_must], 0
        jne     fail_end                ; the message is there
        call    log_on
        PRINT   "no guesses from a small model: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
        call    log_off
.told:
        mov     dword [draft_must], 0   ; with another model it may not fit any more
        RESTORE rbx, rbp, r12, r13
.ret:
        ret
.load:
        lea     rdi, [draft_path]
        call    model_read
        cmp     qword [gg_ntens], 0
        jne     .model
        DIE     "the small model has only a vocabulary"
.model:
        cmp     dword [rc_both], BOTH_NONE
        je      .words
        DIE     "the small model does not write, it reads texts as a whole"
.words:                                 ; both must mean the same with the same number
        mov     eax, [vt_kind]
        cmp     eax, [draft_kind]
        jne     .other
        mov     eax, [vt_n]
        mov     ebx, [draft_n]
        mov     ecx, eax
        sub     ecx, ebx
        mov     edx, ecx
        neg     edx
        cmovs   edx, ecx
        cmp     edx, SPEC_VOCAB
        ja      .other
        cmp     eax, ebx
        cmovb   ebx, eax
        mov     eax, [tok_bos]
        cmp     eax, [draft_bos]
        je      .same_bos
        mov     ecx, [add_bos]
        test    ecx, ecx
        jnz     .other
.same_bos:
        mov     eax, [tok_eos]
        cmp     eax, [draft_eos]
        jne     .other
        mov     ebp, 5                  ; (the first ones have other names here and there)
.word:
        cmp     ebp, ebx
        jae     .fits
        mov     rax, [vt_len]
        mov     ecx, [rax+rbp*4]
        mov     rax, [draft_len]
        cmp     ecx, [rax+rbp*4]
        jne     .other
        mov     rax, [vt_ptr]
        mov     rsi, [rax+rbp*8]
        mov     rax, [draft_ptr]
        mov     rdi, [rax+rbp*8]
        cmp     eax, eax
        repe    cmpsb
        jne     .other
        inc     ebp
        jmp     .word
.fits:
        call    model_sizes
        mov     dword [logit_cols], 1
        call    engine_init
        call    regions_begin
        mov     edi, [n_ctx]            ; (cache_room is that of the large one)
        lea     rdi, [rdi*4+64]
        call    mem_alloc
        mov     [cache_ids], rax
        mov     [regions+RG.ids], rax
        call    log_on
        PRINT   "guesses by "
        call    model_describe
        jmp     log_off
.other:
        DIE     "the vocabulary of the small model is not that of the large one"

draft_empty:                            ; the small model is in the places: all of its memory goes back
        call    gpu_close
        call    mem_release
        call    gguf_close
        lea     rdi, [mbss_begin]
        lea     rcx, [cache_room]
        sub     rcx, rdi
        shr     ecx, 3
        xor     eax, eax
        rep     stosq
        lea     rdi, [cache_room + CTX_MAX * 4]
        lea     rcx, [mbss_end]
        sub     rcx, rdi
        shr     ecx, 3
        rep     stosq
        ret

draft_close:                            ; before the large model goes away
        cmp     qword [draft_frame], 0
        je      .ret
        call    draft_swap
        call    draft_empty
        call    draft_swap
        xor     edi, edi
        xchg    rdi, [draft_frame]
        jmp     plat_free
.ret:
        ret

; ---- a guess of the small model -------------------------------------------------------------

draft_model:                            ; the text is in the cache of the large one, sd_* -> eax = tokens in spec_ids + 1 ...
        SAVE    rbx, rbp, r12, r13
        cmp     qword [draft_frame], 0
        je      .no_model
        call    region_number
        mov     r13d, eax
        mov     rax, [cache_ids]
        mov     [sd_ids], rax
        call    draft_swap
.region:                                ; it remembers as many texts as the large one
        cmp     r13d, [regions_n]
        jb      .there
        lea     rax, [region_new]
        call    draft_try
        test    ecx, ecx
        jnz     .region
        xor     ebx, ebx                ; no memory: no guess
        jmp     .done
.there:
        imul    edi, r13d, RG_size
        lea     rax, [regions]
        add     rdi, rax
        call    region_enter
        mov     rdi, [cache_ids]        ; what does it know of the text?
        mov     rsi, [sd_ids]
        mov     edx, [sd_n]
        dec     edx                     ; (the last token is read in any case, for the scores after it)
        mov     ecx, [n_past]
        cmp     ecx, edx
        cmova   ecx, edx
        xor     ebx, ebx
.common:
        cmp     ebx, ecx
        jae     .known
        mov     eax, [rdi+rbx*4]
        cmp     eax, [rsi+rbx*4]
        jne     .known
        inc     ebx
        jmp     .common
.known:
        mov     edi, ebx
        call    cache_rewind
        xor     ebx, ebx                ; tokens guessed
        mov     eax, [sd_n]
        cmp     eax, [n_ctx]
        jae     .done
.read:
        mov     r12d, [sd_n]
        sub     r12d, [n_past]
        cmp     r12d, [n_batch]
        jbe     .last
        mov     r12d, [n_batch]
        xor     edx, edx
        call    .decode
        call    others_active           ; a long text: others do not wait for all of it
        jz      .read
        jmp     .done
.last:
        mov     edx, 1
        call    .decode
.guess:
        call    best_score              ; -> eax = token, xmm0 = its probability, if that matters
        cmp     eax, [draft_n]
        jae     .done
        movss   xmm1, [spec_p]
        xorps   xmm2, xmm2
        ucomiss xmm1, xmm2
        jbe     .sure
        ucomiss xmm0, xmm1
        jb      .done
.sure:
        inc     ebx
        lea     rcx, [spec_ids]
        mov     [rcx+rbx*4], eax
        cmp     ebx, [sd_most]
        jae     .done
        mov     ecx, [n_past]
        inc     ecx
        cmp     ecx, [n_ctx]
        jae     .done
        mov     edi, eax
        push    rax
        push    rax
        call    is_eog
        pop     rax
        pop     rax
        je      .done                   ; nothing comes behind the end
        lea     rdi, [spec_ids]
        lea     rdi, [rdi+rbx*4]
        mov     esi, 1
        mov     edx, 1
        call    decode_alone
        call    .scores
        jmp     .guess
.done:
        call    draft_swap
        mov     eax, ebx
        RESTORE rbx, rbp, r12, r13
        ret
.no_model:
        xor     eax, eax
        RESTORE rbx, rbp, r12, r13
        ret
.decode:                                ; the next r12d tokens of the text
        mov     eax, [n_past]
        mov     rdi, [sd_ids]
        lea     rdi, [rdi+rax*4]
        mov     esi, r12d
        call    decode_alone
.scores:
        mov     rax, [bufs + B_L*BF_size + BF.ptr]
        mov     [logits], rax
        ret

draft_try:                              ; rax = a function that can fail -> ecx = 0: it has.  Without the desk
        push    rax
        mov     rdi, [rp_arena]
        cmp     dword [serving], 0
        je      .no_desk
        call    desk_take
        pop     rax
        call    try
        push    rcx
        push    rcx
        call    desk_leave
        pop     rcx
        pop     rcx
        ret
.no_desk:
        pop     rax
        jmp     try

others_active:                          ; -> ZF set: there is no other reply
        call    seats_active
        cmp     eax, 1
        jbe     .alone
        ret
.alone:
        cmp     eax, eax
        ret

best_score:                             ; -> eax = the most likely token, xmm0 = its probability when [spec_p] > 0
        mov     rsi, [logits]
        mov     ecx, [hp_vocab]
        xorps   xmm3, xmm3
        ucomiss xmm3, [spec_p]
        jae     .find
        SAVE    rsi, rcx
        mov     rdi, rsi
        mov     esi, ecx
        call    [k_softmax]
        RESTORE rsi, rcx
.find:
        movss   xmm0, [rsi]
        shufps  xmm0, xmm0, 0
        mov     edx, ecx
        mov     r8, rsi
.four:
        sub     edx, 4
        jl      .rest
        movups  xmm1, [r8]
        maxps   xmm0, xmm1
        add     r8, 16
        jmp     .four
.rest:
        add     edx, 4
        jz      .found
.one:
        maxss   xmm0, [r8]
        add     r8, 4
        dec     edx
        jnz     .one
.found:
        movaps  xmm1, xmm0
        shufps  xmm1, xmm1, 0x4E
        maxps   xmm0, xmm1
        movaps  xmm1, xmm0
        shufps  xmm1, xmm1, 0xB1
        maxss   xmm0, xmm1
        xor     eax, eax
.where:
        ucomiss xmm0, [rsi+rax*4]
        je      .ret
        inc     eax
        cmp     eax, ecx
        jb      .where
        xor     eax, eax
.ret:
        ret

; ---- a guess of the text itself ------------------------------------------------------------------

; The last ecx tokens of the text rsi, edx (its end): where do they stand before r8d in the text rdi?  r8d = tokens of that
; text that can be looked at -> eax = the place behind them, 0: nowhere.  Keeps all but rax, r9-r11
tokens_find:
        mov     r9d, edx
        sub     r9d, ecx
        js      .none
        lea     r9, [rsi+r9*4]          ; the first of them
        mov     r10d, r8d
        sub     r10d, ecx
        js      .none
        push    rbx
        mov     ebx, [r9]
.next:
        cmp     [rdi+r10*4], ebx
        je      .first
.step:
        dec     r10d
        jns     .next
        pop     rbx
.none:
        xor     eax, eax
        ret
.first:
        lea     r11, [rdi+r10*4]
        mov     eax, 1
.same:
        cmp     eax, ecx
        jae     .found
        push    rax
        push    rcx
        mov     ecx, [r9+rax*4]
        cmp     ecx, [r11+rax*4]
        pop     rcx
        pop     rax
        jne     .step
        inc     eax
        jmp     .same
.found:
        pop     rbx
        lea     eax, [r10+rcx]
        ret

draft_text:                             ; edi = SG_*, sd_* -> eax = tokens in spec_ids + 1 ...
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15d, edi
        mov     r12, [cache_ids]
        mov     r13d, [sd_n]
        cmp     r15d, SG_CACHE
        je      .cache
        cmp     r15d, SG_MOD
        je      .mod
        ; n tokens, m behind them, seen so often
        mov     r14d, [spec_n]
        mov     ebp, [spec_m]
        mov     ecx, r14d
        mov     r8d, r13d
        dec     r8d
        xor     ebx, ebx                ; times
        xor     r9d, r9d
        mov     [.last], r9d
        lea     rdi, [.seen]
        mov     ecx, 12
        xor     eax, eax
        rep     stosd
.again:
        mov     rdi, r12
        mov     rsi, r12
        mov     edx, r13d
        mov     ecx, r14d
        call    tokens_find
        test    eax, eax
        jz      .looked
        inc     ebx
        cmp     dword [.last], 0
        jne     .noted
        mov     [.last], eax
.noted:
        cmp     r15d, SG_MAP4
        je      .count
        cmp     ebx, [spec_hits]
        jae     .looked
        jmp     .earlier
.count:                                 ; which token follows?  the four different ones that are the last
        mov     ecx, [r12+rax*4]
        lea     rdx, [.seen]
        xor     r9d, r9d
.which:
        cmp     dword [rdx+r9*4+16], 0  ; the place is free
        je      .new
        cmp     [rdx+r9*4], ecx
        je      .old
        inc     r9d
        cmp     r9d, 4
        jb      .which
        jmp     .earlier
.new:
        mov     [rdx+r9*4], ecx
        mov     [rdx+r9*4+32], eax
.old:
        inc     dword [rdx+r9*4+16]
.earlier:
        lea     r8d, [rax-1]            ; its end has to be before that
        cmp     ebx, 1000
        jb      .again
.looked:
        cmp     ebx, [spec_hits]
        jb      .none
        mov     ebx, [.last]
        test    ebx, ebx
        jz      .none
        cmp     r15d, SG_MAP4
        jne     .take
        lea     rdx, [.seen]
        xor     r9d, r9d
        xor     ecx, ecx
.most:
        cmp     [rdx+r9*4+16], ecx
        jbe     .most_next
        mov     ecx, [rdx+r9*4+16]
        mov     ebx, [rdx+r9*4+32]
.most_next:
        inc     r9d
        cmp     r9d, 4
        jb      .most
.take:                                  ; ebx = place in the text r12, r13d; at most ebp tokens
        mov     rsi, r12
        mov     ecx, r13d
.take_from:
        sub     ecx, ebx
        jle     .none
        cmp     ecx, ebp
        cmova   ecx, ebp
        cmp     ecx, [sd_most]
        cmova   ecx, [sd_most]
        lea     rsi, [rsi+rbx*4]
        lea     rdi, [spec_ids+4]
        mov     eax, ecx
        rep     movsd
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.cache:                                 ; six tokens, or five ... two
        mov     r14d, 6
        mov     ebp, [spec_max]
.fewer:
        mov     rdi, r12
        mov     rsi, r12
        mov     edx, r13d
        mov     ecx, r14d
        lea     r8d, [r13-1]
        call    tokens_find
        mov     ebx, eax
        test    eax, eax
        jnz     .take
        dec     r14d
        cmp     r14d, 2
        jae     .fewer
        jmp     .none

.mod:                                   ; in this text, then in all others that are remembered
        mov     ebp, [opt_mod_max]
        mov     rdi, r12
        mov     rsi, r12
        mov     edx, r13d
        mov     ecx, [opt_mod_n]
        lea     r8d, [r13-1]
        call    tokens_find
        mov     ebx, eax
        test    eax, eax
        jz      .others
        mov     eax, r13d
        sub     eax, ebx
        cmp     eax, [opt_mod_min]
        jge     .take
.others:
        lea     r14, [regions]
        xor     r15d, r15d
.other:
        cmp     r15d, [regions_n]
        jae     .none
        cmp     r14, [region_now]
        je      .other_next
        mov     rdi, [r14+RG.ids]
        mov     rsi, r12
        mov     edx, r13d
        mov     ecx, [opt_mod_n]
        mov     r8d, [r14+RG.past]
        call    tokens_find
        mov     ebx, eax
        test    eax, eax
        jz      .other_next
        mov     ecx, [r14+RG.past]
        mov     rsi, rdi
        mov     eax, ecx
        sub     eax, ebx
        cmp     eax, [opt_mod_min]
        jge     .take_from
.other_next:
        add     r14, RG_size
        inc     r15d
        jmp     .other
section .bss
        alignb  8
draft_text.last resd 1
draft_text.seen resd 12                 ; four tokens, how often, and where
                resd 1
section CODE

; ---- in a reply ------------------------------------------------------------------------------------

spec_begin:                             ; the settings of the command line for the next reply; keeps r12
        lea     rsi, [sp_kinds]
        lea     rdi, [spec_kinds]
        mov     ecx, SPEC_KINDS + 1
        rep     movsd
        mov     eax, [opt_draft_max]
        mov     [spec_max], eax
        mov     eax, [opt_draft_min]
        mov     [spec_min], eax
        mov     eax, [opt_draft_p]
        mov     [spec_p], eax
        mov     eax, [opt_ng_n]
        mov     ecx, 12
        test    eax, eax
        cmovle  eax, ecx
        mov     [spec_n], eax
        mov     eax, [opt_ng_m]
        mov     ecx, 48
        test    eax, eax
        cmovle  eax, ecx
        mov     [spec_m], eax
        mov     eax, [opt_ng_hits]
        mov     ecx, 1
        test    eax, eax
        cmovle  eax, ecx
        mov     [spec_hits], eax
        xor     eax, eax
        mov     [spec_left], eax
        mov     [spec_all], eax
        mov     [spec_good], eax
        ret

; "speculative.n_max" and so on in a request.  r12 = LS of it, with the desk
spec_fields:
        call    spec_begin
        cmp     dword [sp_kinds], 0     ; (there is room for more scores only when the server was started like that)
        je      .ret
%macro SPEC_INT 3                       ; name, variable, least
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   %1
        cmp     eax, V_INT
        jne     %%no
        mov     eax, %3
        cmp     rdx, rax
        cmovl   rdx, rax
        mov     eax, SPEC_MOST
        cmp     rdx, rax
        cmovg   rdx, rax
        mov     [%2], edx
%%no:
%endmacro
        SPEC_INT "speculative.n_max", spec_max, 0
        SPEC_INT "speculative.n_min", spec_min, 0
        SPEC_INT "speculative.ngram_size_n", spec_n, 1
        SPEC_INT "speculative.ngram_size_m", spec_m, 0
        SPEC_INT "speculative.ngram_min_hits", spec_hits, 1
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "speculative.p_min"
        call    as_float
        jz      .type
        cvtsd2ss xmm0, xmm0
        movss   [spec_p], xmm0
.type:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "speculative.type"
        cmp     eax, V_STR
        jne     .ret
        shr     rax, 32
        mov     rdi, rdx
        mov     esi, eax
        call    text_z
        push    qword [sp_kinds]        ; spec_types writes there
        push    qword [sp_kinds+8]
        push    qword [sp_kinds+16]
        push    qword [sp_kinds+24]
        push    qword [sp_kinds+32]
        mov     rdi, rax
        lea     rax, [spec_types]
        call    try
        mov     r8d, ecx
        lea     rsi, [sp_kinds]
        lea     rdi, [spec_kinds]
        mov     ecx, SPEC_KINDS + 1
        rep     movsd
        pop     qword [sp_kinds+32]
        pop     qword [sp_kinds+24]
        pop     qword [sp_kinds+16]
        pop     qword [sp_kinds+8]
        pop     qword [sp_kinds]
        test    r8d, r8d
        jz      fail_end
.ret:
        ret

; The token edi has been chosen: the scores for the next one shall be there.  As decode with one token and edx = 1
spec_decode:
        SAVE    rbx, r12, r13
        mov     ebx, edi
        cmp     dword [spec_left], 0
        je      .new
        mov     eax, [spec_at]
        lea     rcx, [spec_ids]
        cmp     [rcx+rax*4], ebx
        jne     .wrong
        inc     dword [spec_at]         ; guessed: they are there already
        dec     dword [spec_left]
        inc     dword [spec_good]
        inc     qword [mt_accepted]
        inc     dword [n_past]
        mov     eax, [bufs + B_L*BF_size + BF.stride]
        add     [logits], rax
        jmp     .ret
.wrong:
        call    spec_stop
.new:
        mov     edi, ebx
        call    spec_guess              ; -> eax = tokens in spec_ids + 1 ...
        mov     r12d, eax
        test    eax, eax
        jz      .one
        mov     [spec_ids], ebx
        inc     qword [mt_drafts]
        add     [mt_drafted], rax
        add     [spec_all], eax
        lea     rdi, [spec_ids]
        lea     esi, [r12+1]
        mov     edx, esi
        call    decode_scores
        sub     [n_past], r12d
        mov     eax, [n_past]
        add     eax, r12d
        mov     [spec_end], eax
        mov     [spec_left], r12d
        mov     dword [spec_at], 1
        jmp     .ret
.one:
        mov     [one_token], ebx
        lea     rdi, [one_token]
        mov     esi, 1
        mov     edx, 1
        call    decode
        cmp     qword [seat_now], 0
        jne     .ret
        mov     rax, [bufs + B_L*BF_size + BF.ptr]
        mov     [logits], rax           ; (the last guess may have moved it to another row)
.ret:
        RESTORE rbx, r12, r13
        ret

spec_stop:                              ; the rest of a guess is wrong: the cache forgets it
        cmp     dword [spec_left], 0
        je      .ret
        SAVE    rbx, r12
        mov     dword [spec_left], 0
        mov     r12d, [n_past]
        mov     eax, [spec_end]
        mov     [n_past], eax
        mov     edi, r12d
        call    cache_rewind
.read:                                  ; it could not go back so far: then these are read again
        mov     ebx, r12d
        sub     ebx, [n_past]
        jle     .done
        cmp     ebx, [n_batch]
        jbe     .fits
        mov     ebx, [n_batch]
.fits:
        mov     eax, [n_past]
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+rax*4]
        mov     esi, ebx
        xor     edx, edx
        call    decode
        jmp     .read
.done:
        RESTORE rbx, r12
.ret:
        ret

spec_guess:                             ; edi = the last token, which is not in the cache yet -> eax = tokens in spec_ids + 1 ...
        cmp     dword [spec_kinds], 0
        je      .none
        cmp     qword [state_total], 0  ; what recurrent layers have read cannot be taken back
        jne     .none
        cmp     dword [rc_both], BOTH_NONE
        jne     .none
        SAVE    rbx, r12
        mov     eax, [n_past]
        mov     rcx, [cache_ids]
        mov     [rcx+rax*4], edi        ; (it will stand there in a moment)
        inc     eax
        mov     [sd_n], eax
        mov     ecx, [n_ctx]            ; as many as there is room for,
        sub     ecx, eax
        mov     eax, [draft_scores]     ;   scores for,
        dec     eax
        cmp     ecx, eax
        cmovg   ecx, eax
        mov     eax, [n_batch]
        dec     eax
        cmp     ecx, eax
        cmovg   ecx, eax
        mov     eax, [choice+SMP.max]   ;   and use for
        test    eax, eax
        js      .no_end
        sub     eax, [count_reply]
        dec     eax
        cmp     ecx, eax
        cmovg   ecx, eax
.no_end:
        test    ecx, ecx
        jle     .nothing
        mov     r12d, ecx
        lea     rbx, [spec_kinds]
.next:
        mov     edi, [rbx]
        add     rbx, 4
        test    edi, edi
        jz      .nothing
        mov     ecx, r12d
        cmp     edi, SG_MODEL
        je      .model
        cmp     edi, SG_CACHE
        jne     .most
.model:
        cmp     ecx, [spec_max]
        cmovg   ecx, [spec_max]
.most:
        mov     [sd_most], ecx
        test    ecx, ecx
        jle     .next
        cmp     edi, SG_MODEL
        je      .small
        call    draft_text
        jmp     .guessed
.small:
        call    draft_model
        cmp     eax, [spec_min]
        jl      .next
.guessed:
        test    eax, eax
        jz      .next
        jmp     .ret
.nothing:
        xor     eax, eax
.ret:
        RESTORE rbx, r12
        ret
.none:
        xor     eax, eax
        ret

decode_scores:                          ; as decode, and the scores of the last edx tokens are wanted: they are at [logits], one
        cmp     qword [seat_now], 0     ;   row of [B_L.stride] bytes for each
        jne     decode
        lea     rcx, [ds_run]
        mov     rax, [region_now]
        mov     [rcx+RUN.region], rax
        mov     [rcx+RUN.tokens], rdi
        mov     [rcx+RUN.n], esi
        mov     [rcx+RUN.want], edx
        mov     rdi, rcx
        mov     esi, 1
        call    batch_run
        mov     rax, [ds_run+RUN.scores]
        mov     [logits], rax
        ret
section .bss
        alignb  8
ds_run          resb RUN_size
section CODE

put_draft_timings:                      ; ,"draft_n":...: in "timings", when there were guesses
        cmp     dword [spec_all], 0
        je      .ret
        PUT     ',"draft_n":'
        mov     edi, [spec_all]
        call    put_int
        PUT     ',"draft_n_accepted":'
        mov     edi, [spec_good]
        jmp     put_int
.ret:
        ret
