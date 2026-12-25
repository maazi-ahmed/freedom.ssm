; ======================================================================
; flags.asm - options of llama.cpp that need a little more than a variable
; ======================================================================
;
; --logit-bias, --samplers and --sampling-seq (the order in which the choice of the next token is narrowed down),
; --api-key-file, --log-file, --override-kv, the options for turned positions (RoPE, YaRN), values that are accepted
; and change nothing here, and the name that was probably meant when an option is not known.

FL_BIAS         equ 256                 ; --logit-bias at the same time
FL_KV           equ 64                  ; --override-kv at the same time

section .bss
        alignb  8
opt_bias_n      resd 1
opt_bias_id     resd FL_BIAS
opt_bias_add    resd FL_BIAS
                alignb 8
opt_key_file    resq 1
opt_log_file    resq 1
log_file        resq 1                  ; the file that the log goes to as well, 0 = none
log_quiet       resd 1                  ; --log-disable: nothing is said but errors that end the program
opt_log_off     resd 1
opt_verbose     resd 1
opt_kv_n        resd 1
opt_kv_text     resq FL_KV              ; KEY=TYPE:VALUE
kv_store        resq FL_KV * 2          ; the numbers of those
; RoPE, as in llama.cpp; a float that is all ones: not said
rp_said         resd 1                  ; which of them were given, RP_*
rp_type         resd 1                  ; 0 none, 1 linear, 2 yarn
rp_base         resd 1
rp_scale        resd 1                  ; what positions are multiplied with
rp_orig         resd 1
rp_ext          resd 1
rp_attn         resd 1
rp_slow         resd 1
rp_fast         resd 1

RP_TYPE         equ 1
RP_BASE         equ 2
RP_SCALE        equ 4
RP_ORIG         equ 8
RP_EXT          equ 16
RP_ATTN         equ 32
RP_SLOW         equ 64
RP_FAST         equ 128

section .rdata
        align   4, db 0
fl_one:         dd 1.0

; names of the steps, without - and _
%macro STEP 2
        db      %1, %%b - %%a
%%a:    db      %2
%%b:
%endmacro
step_names:
        STEP    SQ_PENALTIES, "penalties"
        STEP    SQ_DRY, "dry"
        STEP    SQ_SIGMA, "topnsigma"
        STEP    SQ_TOP_K, "topk"
        STEP    SQ_TYPICAL, "typp"
        STEP    SQ_TYPICAL, "typicalp"
        STEP    SQ_TYPICAL, "typ"
        STEP    SQ_TOP_P, "topp"
        STEP    SQ_TOP_P, "nucleus"
        STEP    SQ_MIN_P, "minp"
        STEP    SQ_XTC, "xtc"
        STEP    SQ_TEMP, "temperature"
        STEP    SQ_TEMP, "temp"
        db      0
; the letters of --sampling-seq, by step: e d s k y p m x t
step_letters:   db "edskypmxt"

section CODE

; ---- the order of the choice ---------------------------------------------

; rdi, esi = a name of a step -> eax = the step, 0 = none with this name
step_of:
        SAVE    rbx, r12
        sub     rsp, 32
        xor     ecx, ecx                ; small letters, without - and _
        xor     edx, edx
.copy:
        cmp     edx, esi
        jae     .copied
        mov     al, [rdi+rdx]
        inc     edx
        cmp     al, '-'
        je      .copy
        cmp     al, '_'
        je      .copy
        cmp     al, ' '
        je      .copy
        or      al, 32
        cmp     ecx, 31
        jae     .none
        mov     [rsp+rcx], al
        inc     ecx
        jmp     .copy
.copied:
        mov     r12d, ecx
        lea     rbx, [step_names]
.next:
        cmp     byte [rbx], 0
        je      .none
        mov     rdi, rsp
        mov     esi, r12d
        lea     rdx, [rbx+2]
        movzx   ecx, byte [rbx+1]
        call    str_eq
        je      .found
        movzx   eax, byte [rbx+1]
        lea     rbx, [rbx+rax+2]
        jmp     .next
.found:
        movzx   eax, byte [rbx]
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        add     rsp, 32
        RESTORE rbx, r12
        ret

; A sequence that is being made: rdi = it, rsi = steps so far; eax = the step -> rdi, esi kept up
step_add:
        test    eax, eax
        jz      .ret
        cmp     esi, 15
        jae     .ret
        lea     ecx, [rsi*4]
        shl     rax, cl
        or      rdi, rax
        inc     esi
.ret:
        ret
step_end:                               ; rdi, esi -> rax = the sequence, never 0
        lea     ecx, [rsi*4]
        mov     eax, SQ_END
        shl     rax, cl
        or      rax, rdi
        ret

samplers_option:                        ; rdi = "top_k;top_p;temperature"
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        xor     r12, r12                ; the sequence
        xor     r13d, r13d              ; its steps
.name:
        xor     ecx, ecx
.length:
        mov     al, [rbx+rcx]
        test    al, al
        jz      .there
        cmp     al, ';'
        je      .there
        inc     ecx
        jmp     .length
.there:
        test    ecx, ecx
        jz      .next
        push    rcx
        push    rcx
        mov     rdi, rbx
        mov     esi, ecx
        call    step_of
        pop     rcx
        pop     rcx
        test    eax, eax
        jnz     .known
        push    rcx
        push    rcx
        call    log_on
        PRINT   "--samplers: there is no sampler "
        mov     rdi, rbx
        mov     rsi, [rsp]
        call    out_str
        PRINT   " here, it is left out", 10
        call    log_off
        pop     rcx
        pop     rcx
        jmp     .next
.known:
        mov     rdi, r12
        mov     esi, r13d
        call    step_add
        mov     r12, rdi
        mov     r13d, esi
.next:
        add     rbx, rcx
        cmp     byte [rbx], 0
        je      .done
        inc     rbx
        jmp     .name
.done:
        mov     rdi, r12
        mov     esi, r13d
        call    step_end
        mov     [opt_sp+SMP.seq], rax
        RESTORE rbx, r12, r13
        ret

sequence_option:                        ; --sampling-seq, rdi = "edskypmxt"
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        xor     r12, r12
        xor     r13d, r13d
.letter:
        mov     al, [rbx]
        test    al, al
        jz      .done
        inc     rbx
        lea     rdx, [step_letters]
        xor     ecx, ecx
.find:
        cmp     al, [rdx+rcx]
        je      .found
        inc     ecx
        cmp     ecx, 9
        jb      .find
        jmp     .letter                 ; (a letter that means nothing here)
.found:
        lea     eax, [rcx+1]
        mov     rdi, r12
        mov     esi, r13d
        call    step_add
        mov     r12, rdi
        mov     r13d, esi
        jmp     .letter
.done:
        mov     rdi, r12
        mov     esi, r13d
        call    step_end
        mov     [opt_sp+SMP.seq], rax
        RESTORE rbx, r12, r13
        ret

; ---- --logit-bias ----------------------------------------------------------

bias_option:                            ; rdi = "15043+1" or "15043-inf"
        SAVE    rbx, r12
        call    parse_dec
        test    edx, edx
        jz      .bad
        mov     r12d, eax
        mov     bl, [rdi]
        inc     rdi
        cmp     bl, '+'
        je      .value
        cmp     bl, '-'
        jne     .bad
.value:
        mov     eax, [rdi]
        and     eax, 0x00DFDFDF
        cmp     eax, 'INF'
        jne     .number
        mov     eax, 0x7F800000
        movd    xmm0, eax
        jmp     .signed
.number:
        call    parse_f32
        test    edx, edx
        jz      .bad
        cmp     byte [rdi], 0
        jne     .bad
.signed:
        movd    eax, xmm0
        cmp     bl, '-'
        jne     .store
        xor     eax, 0x80000000
.store:
        mov     ecx, [opt_bias_n]
        cmp     ecx, FL_BIAS
        jae     .ret
        inc     dword [opt_bias_n]
        lea     rdx, [opt_bias_id]
        mov     [rdx+rcx*4], r12d
        lea     rdx, [opt_bias_add]
        mov     [rdx+rcx*4], eax
.ret:
        RESTORE rbx, r12
        ret
.bad:
        DIE     "--logit-bias needs TOKEN+NUMBER or TOKEN-NUMBER, like 15043+1"

bias_defaults:                          ; the settings of a reply begin with those of the command line
        mov     ecx, [opt_bias_n]
        mov     [bias_n], ecx
.next:
        dec     ecx
        js      .ret
        lea     rdx, [opt_bias_id]
        mov     eax, [rdx+rcx*4]
        lea     rdx, [bias_id]
        mov     [rdx+rcx*4], eax
        lea     rdx, [opt_bias_add]
        mov     eax, [rdx+rcx*4]
        lea     rdx, [bias_add]
        mov     [rdx+rcx*4], eax
        jmp     .next
.ret:
        ret

; ---- log and keys ----------------------------------------------------------

flags_end:                              ; when the command line has been read
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rdi, [opt_log_file]
        test    rdi, rdi
        jz      .no_file
        xor     esi, esi
        call    plat_open_write
        cmp     rax, -1
        jne     .opened
        DIE     "the file of --log-file cannot be written"
.opened:
        mov     [log_file], rax
.no_file:
        mov     eax, [opt_log_off]
        mov     [log_quiet], eax
        cmp     qword [opt_key_file], 0
        je      .ret
        ; keys, one per line, # begins a comment; they become one text with commas, with those of --api-key
        mov     rdi, [opt_key_file]
        call    plat_map_file
        test    rax, rax
        jnz     .there
        DIE     "the file of --api-key-file cannot be read"
.there:
        mov     r12, rax                ; the file
        mov     r13, rdx                ; its bytes
        xor     r14d, r14d              ; bytes of --api-key
        mov     rdi, [opt_api_key]
        test    rdi, rdi
        jz      .room
        call    str_len
        mov     r14d, eax
.room:
        lea     rdi, [r13+r14+16]
        call    plat_alloc
        mov     r15, rax
        mov     rdi, rax
        mov     rsi, [opt_api_key]
        mov     rcx, r14
        rep     movsb
        xor     ebx, ebx                ; at this byte of the file
.line:
        cmp     rbx, r13
        jae     .done
        xor     ecx, ecx                ; bytes of the line
.length:
        lea     rax, [rbx+rcx]
        cmp     rax, r13
        jae     .have
        cmp     byte [r12+rax], 10
        je      .have
        inc     rcx
        jmp     .length
.have:
        mov     rdx, rcx                ; without the CR and spaces at its end
.trim:
        test    rdx, rdx
        jz      .next
        lea     rax, [rbx+rdx]
        cmp     byte [r12+rax-1], ' '
        ja      .use
        dec     rdx
        jmp     .trim
.use:
        cmp     byte [r12+rbx], '#'
        je      .next
        cmp     rdi, r15
        je      .first
        mov     byte [rdi], ','
        inc     rdi
.first:
        push    rcx
        lea     rsi, [r12+rbx]
        mov     rcx, rdx
        rep     movsb
        pop     rcx
.next:
        lea     rbx, [rbx+rcx+1]
        jmp     .line
.done:
        mov     byte [rdi], 0
        cmp     rdi, r15
        jne     .keys
        DIE     "there is no key in the file of --api-key-file"
.keys:
        mov     [opt_api_key], r15
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

verbosity_option:                       ; rdi = number; 4 and more say more
        call    parse_dec
        cmp     eax, 4
        jb      .ret
        mov     dword [opt_verbose], 1
.ret:
        ret

; ---- --override-kv ----------------------------------------------------------

kv_option:                              ; rdi = KEY=TYPE:VALUE[,KEY=TYPE:VALUE...]
        SAVE    rbx, r12
        mov     rbx, rdi
.one:
        mov     ecx, [opt_kv_n]
        cmp     ecx, FL_KV
        jae     .ret
        inc     dword [opt_kv_n]
        lea     rdx, [opt_kv_text]
        mov     [rdx+rcx*8], rbx
.find:
        mov     al, [rbx]
        test    al, al
        jz      .ret
        inc     rbx
        cmp     al, ','
        jne     .find
        mov     byte [rbx-1], 0
        jmp     .one
.ret:
        RESTORE rbx, r12
        ret

kv_override:                            ; after gguf_open of a model: its metadata as the command line says
        cmp     dword [opt_kv_n], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     ebx, ebx
.next:
        lea     rax, [opt_kv_text]
        mov     r12, [rax+rbx*8]        ; KEY=...
        xor     r13d, r13d              ; bytes of the key
.key:
        mov     al, [r12+r13]
        test    al, al
        jz      .bad
        cmp     al, '='
        je      .type
        inc     r13d
        jmp     .key
.type:
        lea     r14, [r12+r13+1]        ; TYPE:VALUE
        lea     rax, [kv_store]
        mov     ecx, ebx
        shl     ecx, 4
        lea     r15, [rax+rcx]          ; where the value is kept
        mov     rax, r14
        cmp     dword [rax], 'int:'
        je      .int
        cmp     dword [rax], 'str:'
        je      .str
        cmp     dword [rax], 'bool'
        je      .bool
        cmp     dword [rax], 'floa'
        jne     .bad
        cmp     word [rax+4], 't:'
        jne     .bad
        lea     rdi, [r14+6]
        call    parse_f32
        test    edx, edx
        jz      .bad
        movss   [r15], xmm0
        mov     ebp, GV_F32
        jmp     .set
.int:
        lea     rdi, [r14+4]
        xor     ebp, ebp
        cmp     byte [rdi], '-'
        jne     .digits
        inc     rdi
        inc     ebp
.digits:
        call    parse_dec
        test    edx, edx
        jz      .bad
        test    ebp, ebp
        jz      .whole
        neg     rax
.whole:
        mov     [r15], rax
        mov     ebp, GV_I64
        jmp     .set
.bool:
        cmp     byte [r14+4], ':'
        jne     .bad
        xor     eax, eax
        cmp     byte [r14+5], 't'
        sete    al
        je      .truth
        cmp     byte [r14+5], 'f'
        jne     .bad
.truth:
        mov     [r15], rax
        mov     ebp, GV_BOOL
        jmp     .set
.str:                                   ; a text is its length and its bytes, as in the file
        lea     rdi, [r14+4]
        call    str_len
        mov     ebp, eax
        lea     rdi, [rax+16]
        call    plat_alloc
        mov     r15, rax
        mov     [rax], rbp
        lea     rdi, [rax+8]
        lea     rsi, [r14+4]
        mov     ecx, ebp
        rep     movsb
        mov     ebp, GV_STR
.set:
        mov     rdi, r12
        mov     esi, r13d
        call    kv_find
        test    rax, rax
        jnz     .there
        mov     rax, [gg_nkv]           ; a key that the file does not have
        cmp     rax, KV_MAX
        jae     .full
        inc     qword [gg_nkv]
        imul    rax, rax, KV_size
        lea     rcx, [kv_tab]
        add     rax, rcx
        mov     [rax+KV.key], r12
        mov     [rax+KV.klen], r13d
.there:
        mov     [rax+KV.type], ebp
        mov     [rax+KV.val], r15
.full:
        inc     ebx
        cmp     ebx, [opt_kv_n]
        jb      .next
        RESTORE rbx, rbp, r12, r13, r14, r15
.ret:
        ret
.bad:
        DIE     "--override-kv needs KEY=int:N, KEY=float:X, KEY=bool:true|false or KEY=str:TEXT"

; ---- RoPE ---------------------------------------------------------------------

rp_float:                               ; rdi = value, rsi = where, edx = RP_*
        SAVE    rbx, r12
        mov     rbx, rsi
        mov     r12d, edx
        call    parse_f32
        test    edx, edx
        jz      .bad
        cmp     byte [rdi], 0
        jne     .bad
        movss   [rbx], xmm0
        or      [rp_said], r12d
        RESTORE rbx, r12
        ret
.bad:
        DIE     "a number was expected behind an option for RoPE"

%macro RP_OPTION 3                      ; name, variable, bit
%1:
        lea     rsi, [%2]
        mov     edx, %3
        jmp     rp_float
%endmacro
        RP_OPTION rope_base_option, rp_base, RP_BASE
        RP_OPTION rope_freq_option, rp_scale, RP_SCALE
        RP_OPTION yarn_ext_option, rp_ext, RP_EXT
        RP_OPTION yarn_attn_option, rp_attn, RP_ATTN
        RP_OPTION yarn_slow_option, rp_slow, RP_SLOW
        RP_OPTION yarn_fast_option, rp_fast, RP_FAST

rope_scale_option:                      ; --rope-scale N: positions count 1/N
        lea     rsi, [rp_scale]
        mov     edx, RP_SCALE
        call    rp_float
        movss   xmm0, [fl_one]
        divss   xmm0, [rp_scale]
        movss   [rp_scale], xmm0
        ret
yarn_orig_option:
        call    parse_dec
        mov     [rp_orig], eax
        or      dword [rp_said], RP_ORIG
        ret
rope_type_option:                       ; --rope-scaling none|linear|yarn
        xor     ecx, ecx
        cmp     dword [rdi], 'none'
        je      .set
        inc     ecx
        cmp     dword [rdi], 'line'
        je      .set
        inc     ecx
        cmp     dword [rdi], 'yarn'
        je      .set
        DIE     "--rope-scaling is none, linear or yarn"
.set:
        mov     [rp_type], ecx
        or      dword [rp_said], RP_TYPE
        ret

; In rope_settings, when the keys of the file have been read.  xmm1 = 1.0 when the file says "yarn", else 0; it and
; the variables of arch.asm are changed by what the command line says
rope_override:
        mov     eax, [rp_said]
        test    eax, eax
        jz      .ret
        test    eax, RP_BASE
        jz      .no_base
        mov     ecx, [rp_base]
        mov     [rope_base], ecx
.no_base:
        test    eax, RP_TYPE
        jz      .no_type
        xorps   xmm1, xmm1
        cmp     dword [rp_type], 1
        jb      .none
        je      .linear
        movss   xmm1, [fl_one]
        jmp     .no_type
.none:
        mov     ecx, [fl_one]
        mov     [rope_scale], ecx
.linear:
        mov     dword [rope_yarn], 0
.no_type:
%macro RP_TAKE 3                        ; bit, from, to
        test    eax, %1
        jz      %%no
        mov     ecx, [%2]
        mov     [%3], ecx
%%no:
%endmacro
        RP_TAKE RP_SCALE, rp_scale, rope_scale
        RP_TAKE RP_ORIG, rp_orig, rope_orig
        RP_TAKE RP_EXT, rp_ext, rope_yarn
        RP_TAKE RP_ATTN, rp_attn, rope_mul
        RP_TAKE RP_SLOW, rp_slow, rope_slow
        RP_TAKE RP_FAST, rp_fast, rope_fast
.ret:
        ret

; ---- values that change nothing here ----------------------------------------

%macro NOTE 2+                          ; name, what is said
%1:
        SAVE    rbx, r12
        mov     rbx, rdi
        call    log_on
        PRINT   %2
        call    log_off
        RESTORE rbx, r12
        ret
%endmacro

        NOTE    split_note, "only --split-mode layer and none are here: the layers are spread over the devices", 10
        NOTE    gan_note, "group attention (--grp-attn-n, --grp-attn-w) is not there", 10

split_option:
        cmp     dword [rdi], 'laye'
        je      .ret
        cmp     dword [rdi], 'none'
        je      .ret
        jmp     split_note
.ret:
        ret

cache_type_option:                      ; -ctk, -ctv: f32 is the same as --kv f32; the usual cache holds BF16
        cmp     dword [rdi], 'f32'
        je      .exact
        cmp     dword [rdi], 'f16'
        je      .ret
        cmp     dword [rdi], 'bf16'
        je      .ret
        SAVE    rbx, r12
        mov     rbx, rdi
        call    log_on
        PRINT   "the cache has no type "
        mov     rdi, rbx
        call    out_z
        PRINT   " here, it holds BF16 (or f32)", 10
        call    log_off
        RESTORE rbx, r12
.ret:
        ret
.exact:
        lea     rax, [.f32]
        mov     [opt_kv], rax
        ret
section .rdata
.f32:   db "f32", 0
section CODE

; ---- an option that is not known ---------------------------------------------

; How many letters have to be changed, added or left out: rdi = one text, rsi = the other, both ending in 0 and at most
; 63 bytes -> eax.  rbx, r12-r15 are kept
distance:
        sub     rsp, 280                ; a row of numbers for the second text
        xor     ecx, ecx
.first:
        mov     [rsp+rcx*4], ecx
        cmp     byte [rsi+rcx], 0
        je      .rows
        inc     ecx
        cmp     ecx, 63
        jb      .first
        mov     [rsp+rcx*4], ecx
.rows:
        mov     r8d, ecx                ; bytes of the second
        xor     r9d, r9d                ; byte of the first
.row:
        mov     r10b, [rdi+r9]
        test    r10b, r10b
        jz      .done
        mov     eax, [rsp]              ; what was left above
        inc     dword [rsp]
        xor     ecx, ecx
.cell:
        cmp     ecx, r8d
        jae     .row_end
        xor     edx, edx
        cmp     r10b, [rsi+rcx]
        setne   dl
        add     edx, eax                ; changed
        mov     eax, [rsp+rcx*4+4]      ; (above, for the next cell)
        mov     r11d, eax
        inc     r11d                    ; left out
        cmp     edx, r11d
        cmova   edx, r11d
        mov     r11d, [rsp+rcx*4]
        inc     r11d                    ; added
        cmp     edx, r11d
        cmova   edx, r11d
        mov     [rsp+rcx*4+4], edx
        inc     ecx
        jmp     .cell
.row_end:
        inc     r9d
        cmp     r9d, 63
        jb      .row
.done:
        mov     eax, [rsp+r8*4]
        add     rsp, 280
        ret

option_guess:                           ; r12 = the unknown option: says which one was probably meant
        SAVE    rbx, rbp, r13, r14, r15
        lea     rbx, [option_table]
        mov     ebp, 1000               ; the smallest distance
        xor     r13, r13                ; and its name
.row:
        cmp     dword [rbx], 0
        je      .done
        lea     r14, [rbx+8]
.name:
        cmp     byte [r14], 0
        je      .next_row
        mov     rdi, r12
        mov     rsi, r14
        call    distance
        cmp     eax, ebp
        jae     .next_name
        mov     ebp, eax
        mov     r13, r14
.next_name:
        mov     rdi, r14
        call    str_len
        lea     r14, [r14+rax+1]
        jmp     .name
.next_row:
        lea     rbx, [r14+1]
        jmp     .row
.done:
        mov     rdi, r12
        call    str_len
        shr     eax, 1                  ; more than half of it different: no guess
        cmp     ebp, eax
        ja      .ret
        cmp     ebp, 4
        ja      .ret
        PRINT   10, "Did you mean "
        mov     rdi, r13
        call    out_z
        PRINT   "?"
.ret:
        RESTORE rbx, rbp, r13, r14, r15
        ret

; ---- --context-shift ----------------------------------------------------------

; When the context is full, the older half of what came after the first tokens (--keep, and the one that begins a
; text) is left out, and what follows it is read again at its new place.  rdi = the tokens, esi = how many -> eax =
; how many are left, 0 = nothing can be left out; edx = how many at the start are unchanged
shift_cut:
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        cmp     dword [opt_shift], 0
        je      .full
        cmp     dword [vs_on], 0        ; pictures cannot be cut in two
        jne     .full
        mov     ebx, [opt_keep]
        test    ebx, ebx
        js      .full                   ; -1: all are kept
        mov     eax, [tok_bos]
        cmp     [r12], eax
        jne     .no_begin
        inc     ebx
.no_begin:
        mov     eax, r13d
        sub     eax, ebx
        cmp     eax, 4
        jl      .full
        shr     eax, 1                  ; so many go
        lea     rdi, [r12+rbx*4]
        lea     rsi, [rdi+rax*4]
        mov     ecx, r13d
        sub     ecx, ebx
        sub     ecx, eax
        sub     r13d, eax
        rep     movsd
        mov     eax, r13d
        mov     edx, ebx
        jmp     .ret
.full:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

context_shift:                          ; while a reply is written: -> eax = 1: there is room again
        cmp     dword [rc_whole], 0
        jne     .no
        call    spec_stop               ; (guesses that are in the cache)
        SAVE    rbx, r12
        mov     rdi, [cache_ids]
        mov     esi, [n_past]
        call    shift_cut
        test    eax, eax
        jz      .full
        mov     ebx, eax                ; tokens now
        mov     edi, edx
        call    cache_rewind            ; -> eax = kept, perhaps fewer than were asked for
        mov     r12d, ebx
        sub     r12d, eax
        mov     rdi, [cache_ids]
        lea     rdi, [rdi+rax*4]
        mov     esi, r12d
        xor     edx, edx
        call    eval_tokens
        mov     eax, 1
        jmp     .ret
.full:
        xor     eax, eax
.ret:
        RESTORE rbx, r12
        ret
.no:
        xor     eax, eax
        ret
