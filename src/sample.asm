; ======================================================================
; sample.asm - chooses the next token from the scores
;
; The steps, their order and the numbers behind them are those of llama.cpp:
; penalties for repetition, DRY, top-n-sigma, top-k, typical, top-p, min-p,
; XTC, temperature, and a random choice - or Mirostat instead of most of them.
; Its random numbers are used too (the generator MT19937), so that the same
; seed and the same scores give the same reply.
; ======================================================================

struc SMP                               ; the settings
  .temp         resd 1
  .top_k        resd 1
  .top_p        resd 1
  .min_p        resd 1
  .typ_p        resd 1
  .sigma        resd 1
  .xtc_p        resd 1
  .xtc_t        resd 1
  .dyn_range    resd 1
  .dyn_exp      resd 1
  .last_n       resd 1
  .repeat       resd 1
  .present      resd 1
  .often        resd 1
  .dry          resd 1
  .dry_base     resd 1
  .dry_len      resd 1
  .dry_last     resd 1
  .miro         resd 1
  .miro_tau     resd 1
  .miro_eta     resd 1
  .min_keep     resd 1
  .max          resd 1                  ; tokens of a reply
  .no_eos       resd 1                  ; 1 = it never ends by itself
  .reuse        resd 1                  ; --cache-reuse: tokens that have moved in the prompt, at least so many
  .seed         resq 1                  ; -1 = different every time
  .seq          resq 1                  ; the steps of the choice (SQ_*), 0 = the usual ones
endstruc
SMP_COUNT        equ 25                  ; dwords in front of the seed

UNSET           equ 0x80000000          ; not on the command line

struc MT                                ; a random generator
  .s            resd 624
  .n            resd 1
endstruc

HEAP_MAX        equ 1024
BIAS_MAX        equ 1024

section .bss
        alignb  64
def_sp          resb SMP_size            ; what is used when a request says nothing
choice          resb SMP_size            ; what is used now
rng             resb MT_size            ; for the choice,
rng_xtc         resb MT_size            ;   and for XTC
miro_mu         resq 1
rx_count        resd 3 * 2048
sq_rest         resq 1                  ; the steps that are still to come
bias_n          resd 1                  ; tokens that get something added to their score
                resd 1
bias_id         resd BIAS_MAX
bias_add        resd BIAS_MAX
bias_vars_end:
section .mbss
        alignb  8
cd_score        resq 1                  ; the candidates, the best one first: scores,
cd_id           resq 1                  ;   numbers,
cd_p            resq 1                  ;   probabilities.  Each has room for the whole vocabulary
cd_tmp          resq 1                  ; for sorting
cd_tmp_id       resq 1
cd_work         resq 1                  ; a copy of the scores that may be changed
cd_seen         resq 1                  ; a number for every token, 0 between two uses
cd_left_id      resq 1                  ; the candidates that were left at the end: their numbers, the best one first
cd_left         resd 1                  ;   how many, their probabilities are in cd_p; 0 = only the chosen one
                resd 1
mute_ids        resq 1                  ; tokens that must never be written, says the model file
mute_n          resd 1
dry_ready       resd 1                  ; 1 = dry_stop is filled in
dry_stop        resq 1                  ; a byte for every token: 1 = repetitions end there

section .data
        align   8, db 0
opt_sp:         times SMP_COUNT dd UNSET
                dq      1 << 63
                dq      0

section .rdata
; the settings by name.  In a request, and in the model file behind "general.sampling."
SK_INT          equ 1
SK_FLOAT        equ 2
SK_BOOL         equ 3
%macro SETTING 5                        ; field, kind, value without anything else, name in requests, in model files
        dd      %3
        db      SMP.%1 / 4, %2
        %%a:    db %%b - %%a - 1, %4
        %%b:    db %%c - %%b - 1, %5
        %%c:
%endmacro
sp_table:
        SETTING temp,      SK_FLOAT, 0.8,   "temperature",       "temp"
        SETTING top_k,     SK_INT,   40,    "top_k",             "top_k"
        SETTING top_p,     SK_FLOAT, 0.95,  "top_p",             "top_p"
        SETTING min_p,     SK_FLOAT, 0.05,  "min_p",             "min_p"
        SETTING typ_p,     SK_FLOAT, 1.0,   "typical_p",         ""
        SETTING sigma,     SK_FLOAT, -1.0,  "top_n_sigma",       ""
        SETTING xtc_p,     SK_FLOAT, 0.0,   "xtc_probability",   "xtc_probability"
        SETTING xtc_t,     SK_FLOAT, 0.1,   "xtc_threshold",     "xtc_threshold"
        SETTING dyn_range, SK_FLOAT, 0.0,   "dynatemp_range",    ""
        SETTING dyn_exp,   SK_FLOAT, 1.0,   "dynatemp_exponent", ""
        SETTING last_n,    SK_INT,   64,    "repeat_last_n",     "penalty_last_n"
        SETTING repeat,    SK_FLOAT, 1.0,   "repeat_penalty",    "penalty_repeat"
        SETTING present,   SK_FLOAT, 0.0,   "presence_penalty",  ""
        SETTING often,     SK_FLOAT, 0.0,   "frequency_penalty", ""
        SETTING dry,       SK_FLOAT, 0.0,   "dry_multiplier",    ""
        SETTING dry_base,  SK_FLOAT, 1.75,  "dry_base",          ""
        SETTING dry_len,   SK_INT,   2,     "dry_allowed_length", ""
        SETTING dry_last,  SK_INT,   64,    "dry_penalty_last_n", ""
        SETTING miro,      SK_INT,   0,     "mirostat",          "mirostat"
        SETTING miro_tau,  SK_FLOAT, 5.0,   "mirostat_tau",      "mirostat_tau"
        SETTING miro_eta,  SK_FLOAT, 0.1,   "mirostat_eta",      "mirostat_eta"
        SETTING min_keep,  SK_INT,   0,     "min_keep",          ""
        SETTING max,       SK_INT,   -1,    "n_predict",         ""
        SETTING no_eos,    SK_BOOL,  0,     "ignore_eos",        ""
        SETTING reuse,     SK_INT,   0,     "n_cache_reuse",     ""
sp_table_end:

        align   8, db 0
c_2m32:         dq 2.3283064365386962890625e-10         ; 2^-32
c_2m64:         dq 5.42101086242752217003726400434970855712890625e-20
c_2p32:         dq 4294967296.0
c_max_log:      dq 88.7228391
c_one_d:        dq 1.0

section CODE

; ---- settings --------------------------------------------------------

; The next row of sp_table at rbx -> rbx = the one after it, eax = its value, ecx = number of the field,
; r8d = kind, r9 = name in requests with its length in front, r10 = the same in model files; ZF set: no more
sp_row:
        lea     rdx, [sp_table_end]
        cmp     rbx, rdx
        je      .ret
        mov     eax, [rbx]
        movzx   ecx, byte [rbx+4]
        movzx   r8d, byte [rbx+5]
        lea     r9, [rbx+6]
        movzx   edx, byte [r9]
        lea     r10, [r9+rdx+1]
        movzx   edx, byte [r10]
        lea     rbx, [r10+rdx+1]
.ret:
        ret

sp_defaults:                            ; when a model has been opened: the command line, the model file, the table
        SAVE    rbx, r12, r13
        lea     rbx, [sp_table]
.next:
        call    sp_row
        je      .done
        lea     r12, [def_sp]
        lea     r12, [r12+rcx*4]
        mov     [r12], eax
        lea     rdx, [opt_sp]
        mov     eax, [rdx+rcx*4]
        cmp     eax, UNSET
        jne     .set
        movzx   ecx, byte [r10]
        test    ecx, ecx
        jz      .next
        mov     r13d, r8d
        lea     rdi, [name_buf]
        LSTR    rsi, edx, "general.sampling."
        xchg    ecx, edx
        rep     movsb
        lea     rsi, [r10+1]
        mov     ecx, edx
        rep     movsb
        mov     rsi, rdi
        lea     rdi, [name_buf]
        sub     rsi, rdi
        call    kv_find
        test    rax, rax
        jz      .next
        cmp     dword [rax+KV.type], GV_STR
        jae     .next
        mov     rdi, rax
        cmp     r13d, SK_FLOAT
        je      .float
        call    kv_int
        jmp     .set
.float:
        call    kv_flt
        movd    eax, xmm0
.set:
        mov     [r12], eax
        jmp     .next
.done:
        mov     rax, [opt_sp+SMP.seed]
        mov     rdx, 1 << 63
        cmp     rax, rdx
        jne     .seed
        mov     rax, -1
.seed:
        mov     [def_sp+SMP.seed], rax
        mov     rax, [opt_sp+SMP.seq]
        mov     [def_sp+SMP.seq], rax
        RESTORE rbx, r12, r13
        ret

sp_begin:                               ; the settings of the next reply: nothing special yet
        lea     rsi, [def_sp]
        lea     rdi, [choice]
        mov     ecx, SMP_size / 4
        rep     movsd
        jmp     bias_defaults

; Memory for the candidates, and the tokens that must not be written
sample_alloc:
        SAVE    rbx, r12
        mov     ebx, [hp_vocab]
        lea     rbx, [rbx*4+127]
        and     rbx, -64
        lea     rdi, [rbx*8]
        call    mem_alloc
        lea     rdx, [cd_score]
        mov     ecx, 7                  ; cd_score ... cd_seen
.next:
        mov     [rdx], rax
        add     rax, rbx
        add     rdx, 8
        dec     ecx
        jnz     .next
        mov     [dry_stop], rax
        LSTR    rdi, esi, "tokenizer.ggml.suppress_tokens"
        call    kv_find
        test    rax, rax
        jz      .ret
        cmp     dword [rax+KV.type], GV_ARR
        jne     .ret
        mov     rdx, [rax+KV.val]
        cmp     dword [rdx], GV_U32
        je      .list
        cmp     dword [rdx], GV_I32
        jne     .ret
.list:
        mov     eax, [rdx+4]
        mov     [mute_n], eax
        add     rdx, 12
        mov     [mute_ids], rdx
.ret:
        RESTORE rbx, r12
        ret

; ---- random numbers --------------------------------------------------

mt_seed:                                ; rdi = generator, eax = seed
        mov     [rdi], eax
        mov     ecx, 1
.next:
        mov     edx, eax
        shr     edx, 30
        xor     eax, edx
        imul    eax, eax, 1812433253
        add     eax, ecx
        mov     [rdi+rcx*4], eax
        inc     ecx
        cmp     ecx, 624
        jb      .next
        mov     [rdi+MT.n], ecx
        ret

mt_next:                                ; rdi = generator -> eax; changes rcx, rdx, r8-r10
        mov     ecx, [rdi+MT.n]
        cmp     ecx, 624
        jb      .take
        xor     ecx, ecx                ; 624 new ones
.twist:
        lea     r8d, [rcx+1]
        xor     r9d, r9d
        cmp     r8d, 624
        cmove   r8d, r9d
        lea     r9d, [rcx+397]
        lea     r10d, [rcx+397-624]
        cmp     r9d, 624
        cmovae  r9d, r10d
        mov     eax, [rdi+rcx*4]
        and     eax, 0x80000000
        mov     edx, [rdi+r8*4]
        and     edx, 0x7FFFFFFF
        or      eax, edx
        mov     edx, eax
        shr     eax, 1
        and     edx, 1
        neg     edx
        and     edx, 0x9908B0DF
        xor     eax, edx
        xor     eax, [rdi+r9*4]
        mov     [rdi+rcx*4], eax
        inc     ecx
        cmp     ecx, 624
        jb      .twist
        xor     ecx, ecx
.take:
        mov     eax, [rdi+rcx*4]
        inc     ecx
        mov     [rdi+MT.n], ecx
        mov     edx, eax
        shr     edx, 11
        xor     eax, edx
        mov     edx, eax
        shl     edx, 7
        and     edx, 0x9D2C5680
        xor     eax, edx
        mov     edx, eax
        shl     edx, 15
        and     edx, 0xEFC60000
        xor     eax, edx
        mov     edx, eax
        shr     edx, 18
        xor     eax, edx
        ret

random_unit:                            ; -> xmm0 = random double, 0 <= x < 1
        lea     rdi, [rng]
        call    mt_next
        mov     r11d, eax
        call    mt_next
        cvtsi2sd xmm0, rax
        mulsd   xmm0, [c_2p32]
        cvtsi2sd xmm1, r11
        addsd   xmm0, xmm1
        mulsd   xmm0, [c_2m64]
        ret

sample_begin:                           ; in front of every reply
        mov     rax, [choice+SMP.seed]
        mov     ecx, eax
        inc     ecx                     ; -1, also as 32 bits: a new one every time
        jnz     .set
        call    plat_time_us
        mov     rcx, rax
        rdtsc
        shl     rdx, 32
        or      rax, rdx
        mov     rdx, 0x9E3779B97F4A7C15
        xor     rax, rcx
        imul    rax, rdx
        shr     rax, 32
.set:
        push    rax
        lea     rdi, [rng]
        call    mt_seed
        pop     rax
        lea     rdi, [rng_xtc]
        call    mt_seed
        cvtss2sd xmm0, [choice+SMP.miro_tau]
        addsd   xmm0, xmm0
        movsd   [miro_mu], xmm0
        ret

; ---- the best ones ---------------------------------------------------

best_token:                             ; r12 = scores, r13d = how many -> eax = the highest one, xmm0 = its score
        movss   xmm0, [r12]
        xor     eax, eax
        xor     edx, edx
.next:
        movss   xmm1, [r12+rdx*4]
        ucomiss xmm1, xmm0
        jbe     .no
        movaps  xmm0, xmm1
        mov     eax, edx
.no:
        inc     edx
        cmp     edx, r13d
        jb      .next
        ret

; r12 = scores, r13d = how many, ebp = how many of the best are wanted (up to HEAP_MAX)
; -> cd_score, cd_id.  A heap with the lowest of them on top
heap_best:
        SAVE    rbx
        mov     r8, [cd_score]
        mov     r9, [cd_id]
        xor     ecx, ecx
.fill:
        mov     eax, [r12+rcx*4]
        mov     [r8+rcx*4], eax
        mov     [r9+rcx*4], ecx
        inc     ecx
        cmp     ecx, ebp
        jb      .fill
        mov     ebx, ebp
        shr     ebx, 1
.build:
        test    ebx, ebx
        jz      .scan
        dec     ebx
        mov     eax, ebx
        mov     r10d, ebp
        call    .sink
        jmp     .build
.scan:
        mov     ebx, ebp
.scan_next:
        cmp     ebx, r13d
        jae     .sort
        movss   xmm0, [r12+rbx*4]
        ucomiss xmm0, [r8]
        jbe     .scan_skip
        movss   [r8], xmm0
        mov     [r9], ebx
        xor     eax, eax
        mov     r10d, ebp
        call    .sink
.scan_skip:
        inc     ebx
        jmp     .scan_next
.sort:                                  ; highest first
        mov     r10d, ebp
.sort_next:
        dec     r10d
        jz      .sorted
        mov     eax, [r8]
        xchg    eax, [r8+r10*4]
        mov     [r8], eax
        mov     eax, [r9]
        xchg    eax, [r9+r10*4]
        mov     [r9], eax
        xor     eax, eax
        call    .sink
        jmp     .sort_next
.sorted:
        RESTORE rbx
        ret
; Entry eax sinks to its place among the first r10d entries (lowest on top).
; r8 = scores, r9 = numbers.  Changes rax rcx rdx r11 xmm0-2.
.sink:
        movss   xmm0, [r8+rax*4]
        mov     r11d, [r9+rax*4]
.sink_next:
        lea     ecx, [rax*2+1]
        cmp     ecx, r10d
        jae     .sink_done
        movss   xmm1, [r8+rcx*4]
        lea     edx, [rcx+1]
        cmp     edx, r10d
        jae     .sink_one
        movss   xmm2, [r8+rdx*4]
        ucomiss xmm2, xmm1
        jae     .sink_one
        mov     ecx, edx
        movaps  xmm1, xmm2
.sink_one:
        ucomiss xmm0, xmm1
        jbe     .sink_done
        movss   [r8+rax*4], xmm1
        mov     edx, [r9+rcx*4]
        mov     [r9+rax*4], edx
        mov     eax, ecx
        jmp     .sink_next
.sink_done:
        movss   [r8+rax*4], xmm0
        mov     [r9+rax*4], r11d
        ret

; r12 = scores, r13d = how many -> cd_score, cd_id: all of them, highest first
sort_all:
        SAVE    rbx, rbp, r14, r15
        lea     rdi, [rx_count]
        mov     ecx, 3 * 1024
        xor     eax, eax
        rep     stosq
        mov     r8, [cd_score]          ; keys: as whole numbers without sign in the order we want
        mov     r9, [cd_id]
        lea     r10, [rx_count]
        xor     ecx, ecx
.key:
        mov     eax, [r12+rcx*4]
        mov     edx, eax
        sar     edx, 31
        or      edx, 0x80000000
        xor     eax, edx
        not     eax
        mov     [r8+rcx*4], eax
        mov     [r9+rcx*4], ecx
        mov     edx, eax
        and     edx, 2047
        inc     dword [r10+rdx*4]
        mov     edx, eax
        shr     edx, 11
        and     edx, 2047
        inc     dword [r10+rdx*4+2048*4]
        shr     eax, 22
        inc     dword [r10+rax*4+4096*4]
        inc     ecx
        cmp     ecx, r13d
        jb      .key
        mov     r14, [cd_tmp]
        mov     r15, [cd_tmp_id]
        xor     ebp, ebp                ; bits below the ones that count now
.pass:
        xor     eax, eax                ; where each value begins
        xor     edx, edx
.sum:
        mov     ebx, [r10+rdx*4]
        mov     [r10+rdx*4], eax
        add     eax, ebx
        inc     edx
        cmp     edx, 2048
        jb      .sum
        xor     edx, edx
.move:
        mov     eax, [r8+rdx*4]
        mov     r11d, eax
        mov     ecx, ebp
        shr     eax, cl
        and     eax, 2047
        mov     ebx, [r10+rax*4]
        inc     dword [r10+rax*4]
        mov     [r14+rbx*4], r11d
        mov     eax, [r9+rdx*4]
        mov     [r15+rbx*4], eax
        inc     edx
        cmp     edx, r13d
        jb      .move
        xchg    r8, r14
        xchg    r9, r15
        add     r10, 2048*4
        add     ebp, 11
        cmp     ebp, 33
        jb      .pass
        mov     [cd_score], r8
        mov     [cd_id], r9
        mov     [cd_tmp], r14
        mov     [cd_tmp_id], r15
        xor     ecx, ecx                ; and back to scores
.back:
        mov     eax, [r8+rcx*4]
        not     eax
        mov     edx, eax
        sar     edx, 31                 ; ones for those that were not negative
        not     edx
        or      edx, 0x80000000
        xor     eax, edx
        mov     [r8+rcx*4], eax
        inc     ecx
        cmp     ecx, r13d
        jb      .back
        RESTORE rbx, rbp, r14, r15
        ret

; ---- repetition ------------------------------------------------------

; The last eax tokens of the conversation -> rsi = the first of them, ecx = how many there are.  -1 = all
last_tokens:
        mov     ecx, [n_past]
        cmp     eax, ecx
        cmovb   ecx, eax
        mov     eax, [n_past]
        sub     eax, ecx
        mov     rsi, [cache_ids]
        lea     rsi, [rsi+rax*4]
        ret

penalties:                              ; changes the scores r12
        mov     eax, [choice+SMP.last_n]
        test    eax, eax
        jz      .ret
        mov     eax, [choice+SMP.repeat]
        cmp     eax, 0x3F800000
        jne     .active
        mov     eax, [choice+SMP.present]
        or      eax, [choice+SMP.often]
        add     eax, eax                ; -0.0 is 0 too
        jnz     .active
.ret:
        ret
.active:
        mov     eax, [choice+SMP.last_n]
        call    last_tokens
        mov     r8, [cd_seen]
        mov     r9, rsi
        mov     r10d, ecx
        jecxz   .ret
.count:
        mov     eax, [rsi]
        add     rsi, 4
        cmp     eax, r13d
        jae     .count_next
        inc     dword [r8+rax*4]
.count_next:
        dec     ecx
        jnz     .count
.token:                                 ; every one of them once
        mov     eax, [r9]
        add     r9, 4
        cmp     eax, r13d
        jae     .token_next
        mov     edx, [r8+rax*4]
        test    edx, edx
        jz      .token_next
        mov     dword [r8+rax*4], 0
        movss   xmm0, [r12+rax*4]
        xorps   xmm1, xmm1
        ucomiss xmm0, xmm1
        ja      .divide
        mulss   xmm0, [choice+SMP.repeat]
        jmp     .minus
.divide:
        divss   xmm0, [choice+SMP.repeat]
.minus:
        cvtsi2ss xmm1, edx
        mulss   xmm1, [choice+SMP.often]
        addss   xmm1, [choice+SMP.present]
        subss   xmm0, xmm1
        movss   [r12+rax*4], xmm0
.token_next:
        dec     r10d
        jnz     .token
        ret

; Tokens with one of these characters end a repetition for DRY
dry_marks:
        cmp     dword [dry_ready], 0
        jne     .ret
        mov     dword [dry_ready], 1
        SAVE    rbx, r12
        xor     ebx, ebx
        mov     r12, [dry_stop]
.token:
        cmp     ebx, [vt_n]
        jae     .done
        mov     edi, ebx
        call    tok_piece
        test    edx, edx
        jz      .next
.byte:
        mov     cl, [rax+rdx-1]
        cmp     cl, 10
        je      .stop
        cmp     cl, ':'
        je      .stop
        cmp     cl, '"'
        je      .stop
        cmp     cl, '*'
        je      .stop
        dec     edx
        jnz     .byte
        jmp     .next
.stop:
        mov     byte [r12+rbx], 1
.next:
        inc     ebx
        jmp     .token
.done:
        RESTORE rbx, r12
.ret:
        ret

; DRY: a token that would continue something that was written before loses
; dry * base^(length - allowed length).  The lengths come from the Z algorithm, backwards
dry_penalty:
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.dry]
        je      .off
        movss   xmm0, [choice+SMP.dry_base]
        ucomiss xmm0, [f_one]
        jb      .off
        cmp     dword [choice+SMP.dry_last], 0
        jne     .active
.off:
        ret
.active:
        SAVE    rbx, rbp, r14, r15
        call    dry_marks
        mov     eax, [choice+SMP.dry_last]
        call    last_tokens
        cmp     ecx, [choice+SMP.dry_len]
        jle     .ret
        mov     ebp, ecx                ; n tokens
        lea     r14, [rsi+rcx*4-4]      ; the last one: number i from the end is [r14 - 4i]
        ; how far back until a repetition must end
        mov     r8, [dry_stop]
        xor     ebx, ebx
        mov     rdx, r14
.limit:
        mov     eax, [rdx]
        sub     rdx, 4
        cmp     eax, r13d
        jae     .limit_next
        cmp     byte [r8+rax], 0
        jne     .limited
.limit_next:
        inc     ebx
        cmp     ebx, ebp
        jb      .limit
.limited:                               ; ebx = rep_limit
        cmp     ebx, [choice+SMP.dry_len]
        jl      .ret
        ; z[k]: how many tokens before and with number k are the same as those at the end
        mov     r15, [cd_p]             ; room for numbers
        xor     r8d, r8d                ; right and left end of the box
        xor     r9d, r9d
        mov     ecx, 1                  ; k
.k:
        cmp     ecx, ebp
        jae     .z_done
        cmp     ecx, r8d
        ja      .naive
        mov     eax, ecx
        sub     eax, r9d                ; p
        mov     eax, [r15+rax*4]
        mov     edx, r8d
        sub     edx, ecx
        inc     edx                     ; right part
        cmp     eax, edx
        jl      .z_set
        lea     eax, [r8+1]             ; i
        jmp     .extend
.naive:
        mov     eax, ecx
.extend:                                ; as long as number i is the same as number i - k
        cmp     eax, ebp
        jae     .extended
        mov     rdx, rax
        neg     rdx
        mov     r10d, [r14+rdx*4]
        add     rdx, rcx
        cmp     r10d, [r14+rdx*4]
        jne     .extended
        inc     eax
        jmp     .extend
.extended:
        cmp     eax, ecx
        je      .z_zero
        mov     r9d, ecx
        lea     r8d, [rax-1]
.z_zero:
        sub     eax, ecx
.z_set:
        cmp     eax, ebx
        cmova   eax, ebx
        mov     [r15+rcx*4], eax
        inc     ecx
        jmp     .k
.z_done:
        ; the token after each of these places would make it one longer
        mov     r8, [cd_seen]
        mov     ecx, 1
.best:
        cmp     ecx, ebp
        jae     .best_done
        mov     eax, [r15+rcx*4]
        cmp     eax, [choice+SMP.dry_len]
        jl      .best_next
        lea     rdx, [rcx-1]
        neg     rdx
        mov     edx, [r14+rdx*4]
        cmp     edx, r13d
        jae     .best_next
        inc     eax                     ; so that 0 means: none
        cmp     [r8+rdx*4], eax
        jae     .best_next
        mov     [r8+rdx*4], eax
.best_next:
        inc     ecx
        jmp     .best
.best_done:
        mov     r15d, ebp
        ; no power beyond what a float can hold
        mov     ebp, 0x7FFFFFFF
        cvtss2sd xmm0, [choice+SMP.dry_base]
        ucomisd xmm0, [m_one]
        jbe     .apply
        call    ln_d
        movsd   xmm1, [c_max_log]
        divsd   xmm1, xmm0
        cvttsd2si rax, xmm1
        test    eax, eax
        jle     .apply
        mov     ebp, eax
.apply:
        dec     r15d                    ; places 1 ... n - 1: tokens 0 ... n - 2
        jz      .ret
        mov     rax, r15
        neg     rax
        mov     ebx, [r14+rax*4+4]
        cmp     ebx, r13d
        jae     .apply
        mov     r8, [cd_seen]
        mov     ecx, [r8+rbx*4]
        test    ecx, ecx
        jz      .apply
        mov     dword [r8+rbx*4], 0
        mov     rax, [dry_stop]
        cmp     byte [rax+rbx], 0
        jne     .apply
        dec     ecx
        sub     ecx, [choice+SMP.dry_len]
        cmp     ecx, ebp
        cmovg   ecx, ebp
        cvtsi2sd xmm1, ecx
        cvtss2sd xmm0, [choice+SMP.dry_base]
        call    pow_d
        cvtss2sd xmm1, [choice+SMP.dry]
        mulsd   xmm0, xmm1
        cvtsd2ss xmm0, xmm0
        movss   xmm1, [r12+rbx*4]
        subss   xmm1, xmm0
        movss   [r12+rbx*4], xmm1
        jmp     .apply
.ret:
        RESTORE rbx, rbp, r14, r15
        ret

; ---- the chain -------------------------------------------------------

top_sigma:                              ; scores far below the best one, measured in standard deviations, become -inf
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.sigma]
        jae     .ret
        movss   xmm5, [f_minus_inf]
        movaps  xmm4, xmm5              ; the highest
        xorpd   xmm0, xmm0              ; sum
        xorpd   xmm1, xmm1              ;   of the squares
        xor     ecx, ecx
        xor     edx, edx                ; how many count
.next:
        movss   xmm2, [r12+rcx*4]
        ucomiss xmm2, xmm5
        je      .skip
        maxss   xmm4, xmm2
        cvtss2sd xmm2, xmm2
        addsd   xmm0, xmm2
        mulsd   xmm2, xmm2
        addsd   xmm1, xmm2
        inc     edx
.skip:
        inc     ecx
        cmp     ecx, r13d
        jb      .next
        test    edx, edx
        jz      .ret
        cvtsi2sd xmm2, edx
        divsd   xmm0, xmm2
        divsd   xmm1, xmm2
        mulsd   xmm0, xmm0
        subsd   xmm1, xmm0
        xorpd   xmm0, xmm0
        maxsd   xmm1, xmm0
        sqrtsd  xmm1, xmm1
        cvtsd2ss xmm1, xmm1
        mulss   xmm1, [choice+SMP.sigma]
        subss   xmm4, xmm1
        xor     ecx, ecx
.cut:
        movss   xmm2, [r12+rcx*4]
        ucomiss xmm2, xmm4
        jae     .keep
        movss   [r12+rcx*4], xmm5
.keep:
        inc     ecx
        cmp     ecx, r13d
        jb      .cut
.ret:
        ret

soft:                                   ; cd_p = probabilities of the candidates r14 (scores), ebp of them
        mov     rdi, [cd_p]
        mov     rsi, r14
        mov     ecx, ebp
        rep     movsd
        mov     rdi, [cd_p]
        mov     esi, ebp
        call    [k_softmax]
        mov     rdi, [cd_p]
        ret

entropy:                                ; after soft -> xmm0 = the entropy, xmm1 = ln of the first probability
        cvtss2sd xmm0, [rdi]
        call    ln_d
        movapd  xmm1, xmm0
        xorpd   xmm0, xmm0
        cvtss2sd xmm3, [r14]
        subsd   xmm3, xmm1              ; ln p = score - this
        xor     ecx, ecx
.next:
        cvtss2sd xmm2, [rdi+rcx*4]
        xorpd   xmm4, xmm4
        ucomisd xmm2, xmm4
        je      .skip
        cmp     dword [r14+rcx*4], 0xFF800000   ; minus infinity: the vector softmax leaves a trace of it, not 0
        je      .skip
        cvtss2sd xmm4, [r14+rcx*4]
        subsd   xmm4, xmm3
        mulsd   xmm2, xmm4
        subsd   xmm0, xmm2
.skip:
        inc     ecx
        cmp     ecx, ebp
        jb      .next
        ret

sq_has:                                 ; ecx = SQ_* -> ZF set: the sequence does not have it
        mov     rax, [sq_rest]
.next:
        mov     edx, eax
        and     edx, 15
        cmp     edx, SQ_END
        je      .no
        cmp     edx, ecx
        je      .yes
        shr     rax, 4
        jmp     .next
.yes:
        test    ecx, ecx
        ret
.no:
        cmp     eax, eax
        ret

; -> eax = the next token
sample:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     dword [cd_left], 0
        mov     r12, [logits]
        mov     r13d, [hp_vocab]
        ; what changes scores works on a copy of them
        mov     rsi, r12
        mov     rdi, [cd_work]
        mov     ecx, r13d
        rep     movsd
        mov     r12, [cd_work]
        cmp     dword [gr_masked], 0
        je      .all_fit
        mov     rsi, [gr_fit]           ; only tokens that the grammar allows
        xor     ecx, ecx
.fit:
        cmp     byte [rsi+rcx], 0
        jne     .fits
        mov     dword [r12+rcx*4], 0xFF800000
.fits:
        inc     ecx
        cmp     ecx, r13d
        jb      .fit
.all_fit:
        mov     ecx, [bias_n]
        lea     rsi, [bias_id]
        lea     rdi, [bias_add]
.bias:
        dec     ecx
        js      .mute
        mov     eax, [rsi+rcx*4]
        cmp     eax, r13d
        jae     .bias
        movss   xmm0, [r12+rax*4]
        addss   xmm0, [rdi+rcx*4]
        movss   [r12+rax*4], xmm0
        jmp     .bias
.mute:
        mov     ecx, [mute_n]
        mov     rsi, [mute_ids]
.mute_next:
        dec     ecx
        js      .no_end
        mov     eax, [rsi+rcx*4]
        cmp     eax, r13d
        jae     .mute_next
        mov     dword [r12+rax*4], 0xFF800000
        jmp     .mute_next
.no_end:
        cmp     dword [choice+SMP.no_eos], 0
        je      .changed
        cmp     dword [gr_on], GR_ON    ; a text that is complete must end
        je      .changed
        xor     ecx, ecx
        lea     rsi, [eog_ids]
.no_end_next:
        cmp     ecx, [eog_count]
        jae     .changed
        mov     eax, [rsi+rcx*4]
        inc     ecx
        cmp     eax, r13d
        jae     .no_end_next
        mov     dword [r12+rax*4], 0xFF800000
        jmp     .no_end_next
.changed:
        cmp     dword [choice+SMP.miro], 0
        jg      .mirostat
        mov     rax, [choice+SMP.seq]   ; the steps, in the order of --samplers
        test    rax, rax
        jnz     .said
        mov     rax, SQ_USUAL
.said:
        mov     [sq_rest], rax
        mov     ecx, SQ_PENALTIES       ; those that change single scores come first, if they are wanted
        call    sq_has
        jz      .no_penalties
        call    penalties
.no_penalties:
        mov     ecx, SQ_DRY
        call    sq_has
        jz      .no_dry
        call    dry_penalty
.no_dry:
        mov     ecx, SQ_SIGMA
        call    sq_has
        jz      .no_sigma
        call    top_sigma
.no_sigma:

        ; temperature 0: always the best one
        mov     ecx, SQ_TEMP
        call    sq_has
        jz      .choose
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.temp]
        jb      .choose
        ucomiss xmm0, [choice+SMP.dyn_range]
        jb      .choose
        ucomiss xmm0, [choice+SMP.xtc_p]
        jb      .choose
        call    best_token
        jmp     .ret

.choose:                                ; when the first cut is top-k, only so many have to be sorted
        mov     ebp, [choice+SMP.top_k]
        mov     rax, [sq_rest]
.first:
        mov     ecx, eax
        and     ecx, 15
        shr     rax, 4
        cmp     ecx, SQ_SIGMA
        jbe     .first
        cmp     ecx, SQ_TOP_K
        jne     .all
        test    ebp, ebp
        jle     .all
        cmp     ebp, r13d
        jae     .all
        cmp     ebp, HEAP_MAX
        ja      .all
        call    heap_best
        jmp     .sorted
.all:
        mov     ebp, r13d
.sort:
        call    sort_all
.sorted:
        mov     r14, [cd_score]         ; from here on the candidates are ebp scores at r14
        mov     r15, [cd_id]            ;   and numbers at r15

.step:                                  ; the next one
        mov     rax, [sq_rest]
        mov     ecx, eax
        and     ecx, 15
        shr     rax, 4
        mov     [sq_rest], rax
        cmp     ecx, SQ_TOP_K
        jb      .step                   ; (done already)
        je      .top_k
        cmp     ecx, SQ_TOP_P
        jb      .typical
        je      .top_p
        cmp     ecx, SQ_XTC
        jb      .min_p
        je      .xtc
        cmp     ecx, SQ_TEMP
        je      .temperature
        movsd   xmm5, [c_one_d]         ; all done; the temperature has had its turn
        jmp     .warm
.top_k:
        mov     eax, [choice+SMP.top_k]
        test    eax, eax
        jle     .step
        cmp     eax, ebp
        cmovb   ebp, eax
        jmp     .step
.typical:

        ; typical: those whose surprise is nearest to the entropy.  In this order they stand together
        movss   xmm0, [choice+SMP.typ_p]
        ucomiss xmm0, [f_one]
        jae     .typ_done
        call    soft
        call    entropy
        ; -ln p - H = s0' - score - H, growing from candidate to candidate
        cvtss2sd xmm3, [r14]
        subsd   xmm3, xmm1
        subsd   xmm3, xmm0              ; distance = xmm3 - score
        xor     ebx, ebx                ; the first one that is not below the entropy
.typ_find:
        cmp     ebx, ebp
        jae     .typ_found
        cvtss2sd xmm0, [r14+rbx*4]
        ucomisd xmm3, xmm0
        jae     .typ_found
        inc     ebx
        jmp     .typ_find
.typ_found:                             ; from there to both sides, the nearer one first
        mov     ecx, ebx                ; [ebx, ecx) are taken
        xorps   xmm4, xmm4
        cvtss2sd xmm5, [choice+SMP.typ_p]
        cvtsd2ss xmm5, xmm5
.typ_next:
        mov     eax, ecx
        sub     eax, ebx
        cmp     eax, ebp
        jae     .typ_end                ; all of them
        test    ebx, ebx
        jz      .typ_right
        cmp     ecx, ebp
        jae     .typ_left
        cvtss2sd xmm0, [r14+rbx*4-4]    ; to the left: score - xmm3
        subsd   xmm0, xmm3
        cvtss2sd xmm1, [r14+rcx*4]      ; to the right: xmm3 - score
        movapd  xmm2, xmm3
        subsd   xmm2, xmm1
        ucomisd xmm0, xmm2
        jae     .typ_right
.typ_left:
        dec     ebx
        addss   xmm4, [rdi+rbx*4]
        jmp     .typ_sum
.typ_right:
        addss   xmm4, [rdi+rcx*4]
        inc     ecx
.typ_sum:
        ucomiss xmm4, xmm5
        jbe     .typ_next
        mov     eax, ecx
        sub     eax, ebx
        cmp     eax, [choice+SMP.min_keep]
        jb      .typ_next
.typ_end:
        mov     ebp, ecx
        sub     ebp, ebx
        lea     r14, [r14+rbx*4]
        lea     r15, [r15+rbx*4]
.typ_done:
        jmp     .step
.top_p:

        ; top-p: the best ones that together are this likely
        movss   xmm0, [choice+SMP.top_p]
        ucomiss xmm0, [f_one]
        jae     .top_done
        call    soft
        movss   xmm5, [choice+SMP.top_p]
        xorps   xmm1, xmm1
        xor     ecx, ecx
.top_next:
        addss   xmm1, [rdi+rcx*4]
        inc     ecx
        ucomiss xmm1, xmm5
        jb      .top_more
        cmp     ecx, [choice+SMP.min_keep]
        jae     .top_cut
.top_more:
        cmp     ecx, ebp
        jb      .top_next
.top_cut:
        mov     ebp, ecx
.top_done:
        jmp     .step
.min_p:

        ; min-p: those that are at least so many times as likely as the best one
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.min_p]
        jae     .min_done
        cvtss2sd xmm0, [choice+SMP.min_p]
        call    ln_d
        cvtsd2ss xmm0, xmm0
        addss   xmm0, [r14]
        mov     ecx, 1
.min_next:
        cmp     ecx, ebp
        jae     .min_done
        movss   xmm1, [r14+rcx*4]
        ucomiss xmm1, xmm0
        jae     .min_keep
        cmp     ecx, [choice+SMP.min_keep]
        jae     .min_cut
.min_keep:
        inc     ecx
        jmp     .min_next
.min_cut:
        mov     ebp, ecx
.min_done:
        jmp     .step
.xtc:

        ; XTC: sometimes the most likely ones are left out, all but the last that is likely
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.xtc_p]
        jae     .xtc_done
        movss   xmm0, [f_half]
        ucomiss xmm0, [choice+SMP.xtc_t]
        jb      .xtc_done
        cmp     ebp, 2
        jb      .xtc_done
        lea     rdi, [rng_xtc]
        call    mt_next
        cvtsi2ss xmm0, rax
        cvtss2sd xmm0, xmm0
        mulsd   xmm0, [c_2m32]
        cvtss2sd xmm1, [choice+SMP.xtc_p]
        ucomisd xmm0, xmm1
        ja      .xtc_done
        call    soft
        movss   xmm5, [choice+SMP.xtc_t]
        xor     ecx, ecx
.xtc_next:
        movss   xmm0, [rdi+rcx*4]
        ucomiss xmm0, xmm5
        jb      .xtc_end
        inc     ecx
        cmp     ecx, ebp
        jb      .xtc_next
.xtc_end:
        sub     ecx, 1
        jle     .xtc_done
        mov     eax, ebp
        sub     eax, ecx
        cmp     eax, [choice+SMP.min_keep]
        jb      .xtc_done
        mov     ebp, eax
        lea     r14, [r14+rcx*4]
        lea     r15, [r15+rcx*4]
.xtc_done:
        jmp     .step
.temperature:

        ; temperature, or one that depends on how sure the model is
        cvtss2sd xmm5, [choice+SMP.temp]
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.dyn_range]
        jae     .temp
        cmp     ebp, 1
        je      .temp
        call    soft
        call    entropy
        sub     rsp, 8
        movsd   [rsp], xmm0
        cvtsi2sd xmm0, ebp
        call    ln_d
        movsd   xmm1, [rsp]
        add     rsp, 8
        divsd   xmm1, xmm0
        movapd  xmm0, xmm1
        xorpd   xmm2, xmm2
        ucomisd xmm0, xmm2
        jbe     .dyn_low
        cvtss2sd xmm1, [choice+SMP.dyn_exp]
        call    pow_d
.dyn_low:
        movss   xmm5, [choice+SMP.temp]
        movaps  xmm4, xmm5
        subss   xmm5, [choice+SMP.dyn_range]
        xorps   xmm1, xmm1
        maxss   xmm5, xmm1              ; the lowest
        addss   xmm4, [choice+SMP.dyn_range]
        subss   xmm4, xmm5
        cvtss2sd xmm4, xmm4
        cvtss2sd xmm5, xmm5
        mulsd   xmm0, xmm4
        addsd   xmm5, xmm0
.temp:
        mov     rax, [sq_rest]
        and     eax, 15
        cmp     eax, SQ_END
        je      .last
        ; more steps follow: they see the scores divided by the temperature
        xorpd   xmm0, xmm0
        ucomisd xmm0, xmm5
        jae     .cold
        cvtsd2ss xmm5, xmm5
        xor     ecx, ecx
.divide:
        movss   xmm0, [r14+rcx*4]
        divss   xmm0, xmm5
        movss   [r14+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .divide
        jmp     .step
.cold:
        mov     eax, [r15]
        jmp     .ret
.last:
        xorpd   xmm0, xmm0
        ucomisd xmm0, xmm5
        jb      .warm
        xorps   xmm0, xmm0
        ucomiss xmm0, [choice+SMP.dyn_range]
        jae     .best
        call    random_unit             ; a dynamic temperature that fell to 0: llama.cpp still draws here
.best:
        mov     eax, [r15]              ; 0: the best of those that are left
        jmp     .ret
.warm:
        cvtsd2ss xmm5, xmm5
        call    warm
        call    pick
        mov     [cd_left], ebp
        mov     [cd_left_id], r15
        mov     eax, [r15+rcx*4]
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.mirostat:                              ; the surprise of the tokens is held near tau
        mov     ebp, r13d
        call    sort_all
        mov     r14, [cd_score]
        mov     r15, [cd_id]
        movss   xmm5, [choice+SMP.temp]
        xorps   xmm0, xmm0
        ucomiss xmm5, xmm0
        ja      .miro_warm
        mov     ebp, 1
        jmp     .miro_pick
.miro_warm:
        call    warm
        cmp     dword [choice+SMP.miro], 1
        je      .miro_1
        ; 2: tokens with more surprise than mu are left out
        mov     ecx, 1
.miro_cut:
        cmp     ecx, ebp
        jae     .miro_pick
        push    rcx
        cvtss2sd xmm0, [rdi+rcx*4]
        call    surprise
        pop     rcx
        ucomisd xmm0, [miro_mu]
        ja      .miro_cut_here
        inc     ecx
        jmp     .miro_cut
.miro_cut_here:
        mov     ebp, ecx
        jmp     .miro_pick
.miro_1:                                ; 1: k from the slope of the first 100 probabilities
        xorpd   xmm6, xmm6
        xorpd   xmm7, xmm7
        xor     ebx, ebx
.miro_slope:
        cmp     ebx, 99
        jae     .miro_k
        lea     eax, [rbx+1]
        cmp     eax, ebp
        jae     .miro_k
        lea     ecx, [rbx+2]
        cvtsi2sd xmm0, ecx
        cvtsi2sd xmm1, eax
        divsd   xmm0, xmm1
        call    ln_d                    ; t
        cvtss2sd xmm1, [r14+rbx*4]      ; b: the difference of the logarithms, that is, of the scores
        cvtss2sd xmm2, [r14+rbx*4+4]
        subsd   xmm1, xmm2
        mulsd   xmm1, xmm0
        addsd   xmm6, xmm1
        mulsd   xmm0, xmm0
        addsd   xmm7, xmm0
        inc     ebx
        jmp     .miro_slope
.miro_k:
        divsd   xmm6, xmm7              ; s
        movapd  xmm7, xmm6
        subsd   xmm7, [m_one]           ; epsilon
        movsd   xmm0, [miro_mu]
        mulsd   xmm0, [m_ln2]
        call    exp_d                   ; 2^mu
        movapd  xmm8, xmm0
        cvtsi2sd xmm0, r13d
        xorpd   xmm1, xmm1
        subsd   xmm1, xmm7
        call    pow_d                   ; n^-epsilon
        movsd   xmm1, [m_one]
        subsd   xmm1, xmm0
        mulsd   xmm8, xmm7
        divsd   xmm8, xmm1
        movapd  xmm0, xmm8
        movsd   xmm1, [m_one]
        divsd   xmm1, xmm6
        xorpd   xmm2, xmm2
        mov     eax, 1
        ucomisd xmm0, xmm2
        jbe     .miro_k_set
        call    pow_d
        cvttsd2si rax, xmm0
        cmp     rax, 1
        jge     .miro_k_low
        mov     eax, 1
.miro_k_low:
        cmp     rax, rbp
        cmovg   rax, rbp
.miro_k_set:
        mov     ebp, eax
.miro_pick:
        call    soft_ready
        xor     ecx, ecx                ; one candidate is taken without a draw, as llama.cpp's mirostat does
        cmp     ebp, 1
        je      .miro_picked
        call    pick
.miro_picked:
        mov     [cd_left], ebp
        mov     [cd_left_id], r15
        mov     ebx, ecx
        mov     rdi, [cd_p]
        cvtss2sd xmm0, [rdi+rbx*4]
        call    surprise
        cvtss2sd xmm1, [choice+SMP.miro_tau]
        subsd   xmm0, xmm1
        cvtss2sd xmm1, [choice+SMP.miro_eta]
        mulsd   xmm0, xmm1
        movsd   xmm1, [miro_mu]
        subsd   xmm1, xmm0
        movsd   [miro_mu], xmm1
        mov     eax, [r15+rbx*4]
        jmp     .ret

surprise:                               ; xmm0 = probability -> -log2 of it
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .never
        call    ln_d
        xorpd   xmm1, xmm1
        subsd   xmm1, xmm0
        movapd  xmm0, xmm1
        divsd   xmm0, [m_ln2]
        ret
.never:
        movsd   xmm0, [c_2p32]
        ret

warm:                                   ; the scores r14 are divided by xmm5 -> cd_p = their probabilities
        xor     ecx, ecx
.next:
        movss   xmm0, [r14+rcx*4]
        divss   xmm0, xmm5
        movss   [r14+rcx*4], xmm0
        inc     ecx
        cmp     ecx, ebp
        jb      .next
soft_ready:
        cmp     ebp, 1
        ja      soft
        mov     rdi, [cd_p]
        mov     dword [rdi], 0x3F800000
        ret

pick:                                   ; cd_p, ebp of them -> ecx = one of them, by chance
        call    random_unit
        mov     rdi, [cd_p]
        xorpd   xmm1, xmm1
        xor     ecx, ecx
.sum:
        cvtss2sd xmm2, [rdi+rcx*4]
        addsd   xmm1, xmm2
        inc     ecx
        cmp     ecx, ebp
        jb      .sum
        mulsd   xmm0, xmm1
        xorpd   xmm1, xmm1
        xor     ecx, ecx
.next:
        cvtss2sd xmm2, [rdi+rcx*4]
        addsd   xmm1, xmm2
        ucomisd xmm1, xmm0
        jae     .ret
        inc     ecx
        cmp     ecx, ebp
        jb      .next
        dec     ecx
.ret:
        ret
