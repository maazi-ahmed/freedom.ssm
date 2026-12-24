; ======================================================================
; diffuse.asm - models that do not write a text from left to right: all of it
;               stands there from the beginning as blanks, and step by step
;               the blanks are filled in for which the model is surest
;               (Dream, LLaDA, RND1)
; ======================================================================
;
; Every token sees all the others, so each step reads the whole text again.
; How many blanks a step fills in, and which ones, is decided as llama.cpp does
; it (examples/diffusion): the same seed gives the same text.

section .mbss
        alignb  8
df_memory       resq 1                  ; for every blank: its place, the token chosen for it, how sure that is
df_row          resq 1                  ; the scores of the first token
df_mask         resd 1                  ; the token that stands for a blank
df_shift        resd 1                  ; 1 = the scores for a place stand at the token before it
df_n            resd 1                  ; tokens of the text,
df_given        resd 1                  ;   so many of them are the question
df_blocks       resd 1                  ; parts that are filled in one after the other, 1 = all at once
df_steps        resd 1                  ; steps for each part
df_from         resd 1                  ; the part that is filled in now
df_to           resd 1
df_blanks       resd 1                  ; blanks it had at first,
df_open         resd 1                  ;   and has now
df_fill         resd 1                  ; blanks that this step fills in
df_greedy       resd 1                  ; 1 = always the likeliest token
df_done         resd 1                  ; steps that were done
df_read         resd 1                  ; 1 = the scores belong to the text as it is

section .data
        align   4, db 0
opt_df_steps    dd 128                  ; --diffusion-steps
opt_df_algo     dd 4                    ; --diffusion-algorithm: DF_*
opt_df_eps      dd 0                    ; --diffusion-eps: all blanks at once, few in the first steps,
opt_df_block    dd 0                    ; --diffusion-block-length: or so many at a time
opt_df_show     dd 0                    ; --diffusion-visual

DF_ORIGIN       equ 0                   ; which blanks are filled in: any,
DF_ENTROPY      equ 1                   ;   those with the least doubt between all tokens,
DF_MARGIN       equ 2                   ;   between the first and the second one,
DF_RANDOM       equ 3                   ;   just as many as wanted, but any,
DF_SURE         equ 4                   ;   those whose token is the likeliest

DF_LENGTH       equ 512                 ; tokens of a text when nobody says it
DF_PART         equ 32

section .rdata
        align   4, db 0
f_1e_3:         dd 1.0e-3
f_1e_10:        dd 1.0e-10
f_2p32:         dd 4294967296.0
f_not_one:      dd 0.99999994           ; the last number before 1

section CODE

; ---- settings ------------------------------------------------------------------------

su_llada:
        mov     dword [rc_rope_plain], 1
su_llada_moe:
        mov     dword [rc_diffuse], DF_PART
        jmp     su_diffuse
su_dream:
        mov     dword [rc_diffuse], 1
su_diffuse:
        call    su_both
        cmp     dword [serving], 0
        jne     .ret
        mov     eax, [opt_embed]
        or      rax, [opt_ids]
        jnz     .ids
        mov     dword [all_logits], 1   ; every blank needs scores
        mov     eax, [opt_batch]        ; how long the text shall be
        test    eax, eax
        jg      .length
        mov     eax, [opt_ctx]
        test    eax, eax
        jg      .length
        mov     eax, DF_LENGTH
.length:
        mov     [opt_ctx], eax
.ret:
        ret
.ids:
        cmp     dword [opt_embed], 0
        jne     .ret
        mov     dword [all_logits], 1
        ret

; ---- the command line ----------------------------------------------------------------

; freedom run MODEL -p TEXT: a whole text with the answer.  With --ids and without --dump the numbers of
; the tokens go in and come out
diffuse:
        mov     rdi, [opt_ids]
        test    rdi, rdi
        jnz     .numbers
        call    chat_load
        cmp     qword [opt_prompt], 0
        jne     .prompt
        DIE     "this model fills in a whole text at once: give it a question with --prompt"
.prompt:
        cmp     dword [opt_raw], 0
        jne     .raw
        call    talk_new
        mov     rdi, [opt_prompt]
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        LSTR    rdi, ecx, "user"
        call    talk_add
        lea     rdi, [run_arena]
        call    use_arena
        call    dict_new
        mov     rbx, rdx
        mov     ecx, V_LIST
        mov     r8, [talk_list]
        DICT_SET rbx, "messages"
        mov     ecx, V_BOOL
        mov     r8d, 1
        DICT_SET rbx, "add_generation_prompt"
        mov     rdi, rbx
        call    think_setting
        mov     rdi, rbx
        call    prompt_tokens
        cmp     eax, V_BAD
        jne     .asked
        call    fail_begin
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        jmp     fail_end
.raw:
        mov     rdi, [opt_prompt]
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        call    text_tokens
        jmp     .asked
.numbers:
        call    plat_map_file
        test    rax, rax
        jz      .no_file
        mov     r12, rax
        lea     r13, [rax+rdx]
        xor     ebx, ebx
.number:
        cmp     ebx, [n_ctx]
        jae     .counted
        mov     rdi, r12
        mov     rsi, r13
        call    next_number
        mov     r12, rdi
        test    eax, eax
        js      .counted
        cmp     eax, [hp_vocab]
        jae     .number
        lea     rdx, [tokens]
        mov     [rdx+rbx*4], eax
        inc     ebx
        jmp     .number
.counted:
        mov     [turn_count], ebx
.asked:
        call    diffuse_begin
        call    plat_time_us
        mov     r12, rax
        call    diffuse_run
        call    plat_time_us
        sub     r12, rax
        neg     r12
        cmp     qword [opt_ids], 0
        jne     .numbers_out
        cmp     dword [opt_df_show], 0
        je      .progress
        call    diffuse_clear
        jmp     .text
.progress:
        call    log_on
        PRINT   13, "                              ", 13
        call    log_off
.text:
        call    diffuse_text
        PRINT   10
        call    log_on
        PRINT   "["
        mov     edi, [df_given]
        call    out_dec
        PRINT   " tokens read, "
        mov     edi, [df_n]
        sub     edi, [df_given]
        call    out_dec
        PRINT   " filled in; "
        mov     edi, [df_done]
        call    out_dec
        PRINT   " steps, "
        mov     eax, [df_done]
        cvtsi2sd xmm1, rax
        cvtsi2sd xmm0, r12
        divsd   xmm0, [d_1e6]
        maxsd   xmm1, [m_one]
        divsd   xmm0, xmm1
        mov     edi, 2
        call    out_fix
        PRINT   " seconds each]", 10
        call    log_off
.end:
        xor     edi, edi
        jmp     plat_exit
.numbers_out:
        mov     ebx, [df_given]
.number_out:
        lea     rax, [tokens]
        mov     edi, [rax+rbx*4]
        call    out_dec
        PRINT   10
        inc     ebx
        cmp     ebx, [df_n]
        jb      .number_out
        jmp     .end
.no_file:
        DIE     "cannot read the file with the token numbers"

diffuse_text:                           ; what stands behind the question
        SAVE    rbx, r12
        mov     ebx, [df_given]
.token:
        lea     rax, [tokens]
        mov     edi, [rax+rbx*4]
        cmp     edi, [df_mask]
        jne     .known
        PRINT   " "
        jmp     .next
.known:
        call    tok_piece
        mov     rdi, rax
        mov     esi, edx
        call    out_str
.next:
        inc     ebx
        cmp     ebx, [df_n]
        jb      .token
        RESTORE rbx, r12
        ret

diffuse_clear:                          ; an empty window
        PRINT   27, "[2J", 27, "[H"
        ret

; ---- the text --------------------------------------------------------------------------

diffuse_begin:                          ; tokens[], [turn_count] = the question: blanks behind it, and how they are filled in
        LSTR    rdi, esi, "tokenizer.ggml.mask_token_id"
        call    kv_find
        test    rax, rax
        jz      .no_mask
        mov     rdi, rax
        call    kv_int
        cmp     eax, [hp_vocab]
        jae     .no_mask
        mov     [df_mask], eax
        mov     dword [df_shift], 1
        LSTR    rdi, esi, "diffusion.shift_logits"
        call    kv_find
        test    rax, rax
        jz      .shift_known
        mov     rdi, rax
        call    kv_int
        mov     [df_shift], eax
.shift_known:
        call    sp_begin
        ; how long it is
        mov     eax, [turn_count]
        test    eax, eax
        jz      .empty
        cmp     eax, [n_ctx]
        jae     .long
        mov     [df_given], eax
        mov     ecx, [n_ctx]
        mov     edx, [choice+SMP.max]
        test    edx, edx
        jle     .whole
        add     rdx, rax
        cmp     rdx, rcx
        cmovb   ecx, edx
.whole:
        mov     [df_n], ecx
        lea     rdi, [tokens]
        lea     rdi, [rdi+rax*4]
        sub     ecx, eax
        mov     eax, [df_mask]
        rep     stosd
        mov     edi, [df_n]
        imul    rdi, rdi, 12
        add     rdi, 64
        call    mem_alloc
        mov     [df_memory], rax
        mov     rax, [logits]
        mov     [df_row], rax
        ; one plan or the other
        cmp     dword [opt_df_steps], 1
        jl      .bad_steps
        cmp     dword [opt_df_algo], DF_SURE
        ja      .bad_algo
        cmp     dword [opt_df_block], 0
        jl      .bad_block
        xorps   xmm0, xmm0
        ucomiss xmm0, [opt_df_eps]
        ja      .bad_eps
        jb      .eps
        cmp     dword [opt_df_block], 0
        jne     .block
        mov     eax, [rc_diffuse]
        cmp     eax, 1
        je      .usual_eps
        mov     [opt_df_block], eax
.block:                                 ; so many blanks at a time, each of these parts with as many steps
        mov     eax, [df_n]
        mov     ecx, [opt_df_block]
        dec     eax
        xor     edx, edx
        div     ecx
        inc     eax
        mov     [df_blocks], eax
        mov     ecx, eax
        mov     eax, [opt_df_steps]
        xor     edx, edx
        div     ecx
        cmp     eax, 1
        adc     eax, 0                  ; at least one
        mov     [df_steps], eax
        jmp     .choice
.usual_eps:
        SETF    opt_df_eps, f_1e_3
.eps:
        cmp     dword [opt_df_block], 0
        jne     .both
        movss   xmm0, [opt_df_eps]
        ucomiss xmm0, [f_one]
        jae     .bad_eps
        mov     dword [df_blocks], 1
        mov     eax, [opt_df_steps]
        mov     [df_steps], eax
.choice:                                ; top-k, top-p and the temperature, nothing else
        xor     eax, eax
        mov     [choice+SMP.min_p], eax
        mov     [choice+SMP.xtc_p], eax
        mov     [choice+SMP.dyn_range], eax
        mov     [choice+SMP.present], eax
        mov     [choice+SMP.often], eax
        mov     [choice+SMP.dry], eax
        mov     [choice+SMP.miro], eax
        mov     [choice+SMP.min_keep], eax
        SETF    choice+SMP.typ_p, f_one
        SETF    choice+SMP.repeat, f_one
        SETF    choice+SMP.sigma, f_minus_1
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.temp]
        jb      .random
        mov     dword [df_greedy], 1
        SETF    choice+SMP.temp, f_one
.random:
        jmp     sample_begin
.no_mask:
        DIE     "the model file does not say which token stands for a blank (tokenizer.ggml.mask_token_id)"
.empty:
        DIE     "the question is empty"
.long:
        DIE     "the question is longer than the text shall be: --ctx-size N makes it longer"
.bad_steps:
        DIE     "--diffusion-steps needs a number from 1 on"
.bad_algo:
        DIE     "--diffusion-algorithm is a number from 0 to 4"
.bad_block:
        DIE     "--diffusion-block-length cannot be less than 0"
.bad_eps:
        DIE     "--diffusion-eps is a number between 0 and 1"
.both:
        DIE     "either --diffusion-eps or --diffusion-block-length, not both"

diffuse_run:
        SAVE    rbx, rbp, r12, r13
        xor     r12d, r12d              ; part
.part:
        xor     eax, eax
        mov     ecx, [df_n]
        cmp     dword [opt_df_block], 0
        je      .bounds
        mov     eax, r12d
        mov     edx, [opt_df_block]
        imul    rax, rdx
        mov     edx, [df_given]
        add     rax, rdx
        cmp     rax, rcx
        jae     .end                    ; there is nothing behind it
        mov     edx, [opt_df_block]
        add     rdx, rax
        cmp     rdx, rcx
        cmovb   ecx, edx
.bounds:
        mov     [df_from], eax
        mov     [df_to], ecx
        call    diffuse_blanks
        mov     [df_blanks], eax
        xor     r13d, r13d              ; step
.step:
        call    diffuse_blanks
        test    eax, eax
        jz      .next
        cmp     dword [stop_flag], 0
        jne     .end
        call    diffuse_say
        cmp     dword [df_read], 0
        jne     .scores
        xor     edi, edi
        call    cache_rewind
        lea     rdi, [tokens]
        mov     esi, [df_n]
        mov     edx, 1
        call    decode
        mov     dword [df_read], 1
.scores:
        mov     edi, r13d
        call    diffuse_count
        call    diffuse_fill
        inc     dword [df_done]
        inc     r13d
        cmp     r13d, [df_steps]
        jb      .step
.next:
        inc     r12d
        cmp     r12d, [df_blocks]
        jb      .part
.end:
        mov     rax, [df_row]
        mov     [logits], rax
        RESTORE rbx, rbp, r12, r13
        ret

diffuse_say:                            ; how far it is
        cmp     qword [opt_ids], 0
        jne     .ret
        cmp     dword [opt_df_show], 0
        je      .line
        call    diffuse_clear
        call    diffuse_text
        jmp     out_flush
.line:
        call    log_on
        PRINT   13, "step "
        mov     edi, [df_done]
        inc     edi
        call    out_dec
        PRINT   " of "
        mov     edi, [df_steps]
        imul    edi, [df_blocks]
        call    out_dec
        call    out_flush
        jmp     log_off
.ret:
        ret

diffuse_blanks:                         ; -> eax = [df_open] = blanks in this part, their places at [df_memory]
        lea     rsi, [tokens]
        mov     rdi, [df_memory]
        mov     ecx, [df_from]
        mov     edx, [df_mask]
        xor     eax, eax
.next:
        cmp     ecx, [df_to]
        jae     .done
        cmp     [rsi+rcx*4], edx
        jne     .no
        mov     [rdi+rax*4], ecx
        inc     eax
.no:
        inc     ecx
        jmp     .next
.done:
        mov     [df_open], eax
        ret

; edi = step -> [df_fill] = how many blanks it fills in.  The numbers are floats as in llama.cpp, so that they are
; rounded in the same way
diffuse_count:
        cmp     dword [opt_df_block], 0
        jne     .even
        mov     eax, [df_open]
        lea     ecx, [rdi+1]
        cmp     ecx, [df_steps]
        jae     .set                    ; the last one: all that are left
        movss   xmm5, [f_one]
        subss   xmm5, [opt_df_eps]
        cvtsi2ss xmm4, dword [df_steps]
        cvtsi2ss xmm0, edi
        divss   xmm0, xmm4
        mulss   xmm0, xmm5
        movss   xmm2, [f_one]
        subss   xmm2, xmm0              ; the time before the step,
        cvtsi2ss xmm1, ecx
        divss   xmm1, xmm4
        mulss   xmm1, xmm5
        movss   xmm3, [f_one]
        subss   xmm3, xmm1              ;   and after it
        divss   xmm3, xmm2
        movss   xmm0, [f_one]
        subss   xmm0, xmm3
        cvtsi2ss xmm1, eax
        mulss   xmm0, xmm1
        cvttss2si eax, xmm0
        jmp     .set
.even:                                  ; the same number in every step, the first ones get what is left over
        mov     eax, [df_blanks]
        xor     edx, edx
        div     dword [df_steps]
        cmp     edi, edx
        adc     eax, 0
.set:
        mov     [df_fill], eax
        ret

diffuse_random:                         ; -> xmm0 = random float, 0 <= x < 1
        lea     rdi, [rng_xtc]
        call    mt_next
        cvtsi2ss xmm0, rax
        divss   xmm0, [f_2p32]
        minss   xmm0, [f_not_one]
        ret

; ebx = number of a blank -> eax = a token for it.  The candidates are at [cd_left_id] and [cd_p], [cd_left] of
; them; ecx = which one it is
diffuse_choose:
        mov     rax, [df_memory]
        mov     eax, [rax+rbx*4]
        test    eax, eax
        jz      .row
        sub     eax, [df_shift]
.row:
        mov     ecx, [bufs + B_L*BF_size + BF.stride]
        imul    rax, rcx
        add     rax, [df_row]
        mov     [logits], rax
        call    sample
        xor     ecx, ecx
        mov     rdx, [cd_left_id]
        cmp     dword [df_greedy], 0
        je      .find
        mov     eax, [rdx]
        ret
.find:
        cmp     [rdx+rcx*4], eax
        je      .ret
        inc     ecx
        jmp     .find
.ret:
        ret

diffuse_fill:                           ; one step
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [df_memory]
        mov     eax, [df_n]
        lea     r13, [r12+rax*4]        ; tokens
        lea     r14, [r13+rax*4]        ; how sure they are
        xor     ebx, ebx
        cmp     dword [opt_df_algo], DF_ORIGIN
        jne     .blank
.any:                                   ; chance decides for every blank
        call    diffuse_random
        cvtsi2ss xmm1, dword [df_fill]
        cvtsi2ss xmm2, dword [df_open]
        divss   xmm1, xmm2
        ucomiss xmm0, xmm1
        jae     .any_next
        call    diffuse_choose
        call    .put
.any_next:
        inc     ebx
        cmp     ebx, [df_open]
        jb      .any
        jmp     .ret

.blank:                                 ; a token for every blank first
        call    diffuse_choose
        mov     [r13+rbx*4], eax
        mov     rdx, [cd_p]
        movss   xmm0, [rdx+rcx*4]
        mov     eax, [opt_df_algo]
        cmp     eax, DF_SURE
        je      .sure
        cmp     eax, DF_RANDOM
        je      .random
        cmp     eax, DF_ENTROPY
        je      .entropy
        movss   xmm0, [rdx]
        cmp     dword [cd_left], 1
        jbe     .sure
        subss   xmm0, [rdx+4]
        jmp     .sure
.random:
        call    diffuse_random
        jmp     .sure
.entropy:
        xorps   xmm0, xmm0
        xor     ebp, ebp
.term:
        sub     rsp, 16
        movss   [rsp], xmm0
        mov     rdx, [cd_p]
        movss   xmm0, [rdx+rbp*4]
        addss   xmm0, [f_1e_10]
        cvtss2sd xmm0, xmm0
        call    ln_d
        cvtsd2ss xmm0, xmm0
        mov     rdx, [cd_p]
        mulss   xmm0, [rdx+rbp*4]
        addss   xmm0, [rsp]
        add     rsp, 16
        inc     ebp
        cmp     ebp, [cd_left]
        jb      .term
.sure:
        movss   [r14+rbx*4], xmm0
        inc     ebx
        cmp     ebx, [df_open]
        jb      .blank

        mov     ebp, [df_fill]          ; then the surest of them
        cmp     ebp, [df_open]
        cmova   ebp, [df_open]
.best:
        dec     ebp
        js      .ret
        mov     ebx, -1
        xor     ecx, ecx
.look:
        movss   xmm1, [r14+rcx*4]
        ucomiss xmm1, xmm1
        jp      .look_next              ; taken already
        cmp     ebx, -1
        je      .better
        ucomiss xmm1, xmm0
        jbe     .look_next
.better:
        movaps  xmm0, xmm1
        mov     ebx, ecx
.look_next:
        inc     ecx
        cmp     ecx, [df_open]
        jb      .look
        cmp     ebx, -1
        je      .ret
        mov     dword [r14+rbx*4], 0x7FC00000
        mov     eax, [r13+rbx*4]
        call    .put
        jmp     .best
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.put:                                   ; eax = the token for blank ebx
        mov     ecx, [r12+rbx*4]
        lea     rdx, [tokens]
        mov     [rdx+rcx*4], eax
        mov     dword [df_read], 0
        ret
