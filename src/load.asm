; ======================================================================
; load.asm - opens a model file and closes it again
;
; Everything that belongs to the model is in the section .mbss or in memory
; from mem_alloc, so that another model can take its place at any time.
; ======================================================================

CTX_AUTO        equ 32768               ; the most that is chosen without --ctx-size
CTX_LEAST       equ 2048
CTX_WHOLE       equ 8192                ;   and for models that have to read a text at once

section .bss
        alignb  8
model_open_now  resd 1                  ; 1 = a model is open
pool_running    resd 1

section CODE

; Opens a model file up to its vocabulary.  rdi = path.  Errors end the program, or go back to try
model_read:
        push    rdi
        call    model_close
        pop     rdi
        mov     dword [model_open_now], 1
        call    gguf_open
        cmp     dword [draft_inside], 0
        jne     .as_it_is
        call    kv_override
.as_it_is:
        call    net_note
        cmp     qword [gg_ntens], 0
        je      .vocab                  ; nothing but a vocabulary
        call    arch_load
        cmp     qword [opt_ids], 0      ; tokens as numbers need no vocabulary
        jne     .ret
.vocab:
        call    vocab_load
        mov     eax, [vt_n]
        cmp     qword [gg_ntens], 0
        jne     .compare
        mov     [hp_vocab], eax
.compare:
        cmp     eax, [hp_vocab]
        jbe     .ret
        DIE     "the vocabulary does not fit the model"
.ret:
        ret

; ... and all the rest, so that it can answer
model_open:
        call    model_read
        cmp     qword [gg_ntens], 0
        jne     .model
        DIE     "this file holds only a vocabulary"
.model:
        call    model_sizes
        call    seats_before
        call    engine_init
        call    regions_begin
        call    seats_after
        call    sample_alloc
        call    sp_defaults
        call    sp_begin
        cmp     dword [peers_n], 0      ; only the layers that are here are read from the disk
        jne     .fetched
        SAVE    rbx, rbp
        lea     rbx, [gg_parts]
        mov     ebp, [gg_files]
.read:
        mov     rdi, [rbx+GP.data]
        mov     rsi, [rbx+GP.base]
        add     rsi, [rbx+GP.size]
        sub     rsi, rdi
        call    plat_prefetch
        add     rbx, GP_size
        dec     ebp
        jnz     .read
        RESTORE rbx, rbp
.fetched:
        cmp     dword [pool_running], 0
        jne     .small
        inc     dword [pool_running]
        call    pool_start
.small:
        call    vis_model
        mov     dword [lora_must], 0    ; adapters may not fit another model
        jmp     draft_open
.ret:
        ret

model_close:
        cmp     dword [model_open_now], 0
        je      .ret
        call    draft_close
        call    net_close
        mov     dword [model_open_now], 0
        call    gpu_close
        call    keep_clear
        lea     rdi, [tpl_arena]
        call    ar_free
        call    mem_release
        call    gguf_close
        lea     rdi, [mbss_begin]
        mov     ecx, (mbss_end - mbss_begin) / 8
        xor     eax, eax
        rep     stosq
.ret:
        ret

; How many tokens it can keep in mind, how many are read together, and by how many threads
model_sizes:
        mov     dword [ctx_auto], 0
        mov     eax, [opt_ctx]
        test    eax, eax
        jle     .auto
        mov     edi, eax
        call    seats_context
        jmp     .least
.auto:
        mov     dword [ctx_auto], 1
        mov     eax, CTX_WHOLE
        cmp     dword [rc_whole], 0
        jne     .least
        mov     eax, CTX_AUTO
.least:
        cmp     eax, 16
        jae     .train
        mov     eax, 16
.train:
        cmp     eax, [hp_ctx_train]     ; beyond that it has never learned anything
        jbe     .most
        mov     eax, [hp_ctx_train]
.most:
        cmp     eax, TOKENS_MAX
        jbe     .ctx
        mov     eax, TOKENS_MAX
.ctx:
        mov     [n_ctx], eax
        mov     ecx, eax
        cmp     dword [rc_whole], 0
        jne     .batch_high
        mov     ecx, [opt_batch]
        test    ecx, ecx
        jns     .batch_said
        mov     ecx, 64
.batch_said:
        cmp     ecx, 1
        jge     .batch_low
        mov     ecx, 1
.batch_low:
        cmp     ecx, 1024
        jbe     .batch_high
        mov     ecx, 1024
.batch_high:
        cmp     ecx, eax
        cmova   ecx, eax
        cmp     dword [vs_on], 0
        je      .batch_set
        cmp     ecx, [vs_tokens]        ; a picture is read in one batch
        jae     .batch_set
        mov     ecx, [vs_tokens]
        cmp     ecx, eax
        cmova   ecx, eax
.batch_set:
        mov     [n_batch], ecx
        cmp     dword [n_threads], 0
        jne     .ret                    ; they are running already
        mov     eax, [opt_threads]
        test    eax, eax
        jg      .threads
        call    plat_cores
.threads:
        cmp     eax, 256
        jbe     .threads_ok
        mov     eax, 256
.threads_ok:
        mov     [n_threads], eax
.ret:
        ret
