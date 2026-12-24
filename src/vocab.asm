; ======================================================================
; vocab.asm - text to tokens and tokens to text
; ======================================================================
;
; Two kinds of vocabulary:
;   "llama"   SentencePiece.  Every token has a score.  Neighbours are joined
;             as long as together they are a token, the best score first.
;   "gpt2"    Byte pairs.  A list says which pairs may be joined, the most
;             important ones first, and only inside a word (split.asm).  The
;             bytes of a text are written as printable characters.  A few
;             models ("gemma4") use plain UTF-8 instead.

TT_NORMAL       equ 1                   ; token types in the file
TT_UNKNOWN      equ 2
TT_CONTROL      equ 3
TT_USER         equ 4
TT_BYTE         equ 6

VK_SCORES       equ 0                   ; kinds of vocabulary
VK_BYTES        equ 1
VK_PLAIN        equ 2
VK_WPM          equ 3
VK_UGM          equ 4
VK_RWKV         equ 5
VK_PLAMO2       equ 6
VK_PLAMO3       equ 7

struc SY                                ; a piece of text while pieces are joined
  .prev         resd 1
  .next         resd 1
  .off          resd 1
  .n            resd 1                  ; bytes, 0 once joined to its left neighbour
endstruc

EOG_MAX         equ 64
CODES_MAX       equ 324                 ; bytes are written as the characters below this one

section .mbss
        alignb  8
vt_ptr          resq 1                  ; text of each token
vt_len          resq 1
vt_type         resq 1
vt_score        resq 1                  ; 0 = the file has none
vt_tab          resq 1                  ; hash table: dword id+1, dword tag
mg_tab          resq 1                  ; pairs that may be joined: qword hash, dword rank
vt_n            resd 1
vt_mask         resd 1
vt_max_len      resd 1
mg_mask         resd 1
vt_kind         resd 1
tok_bos         resd 1                  ; -1 = none
tok_eos         resd 1
tok_unk         resd 1                  ; the token for what the vocabulary cannot write, -1 = none
tok_sep         resd 1                  ; the one that separates two texts, -1 = none
add_bos         resd 1
add_eos         resd 1                  ; the end token stands behind a text,
add_sep         resd 1                  ;   and the other one between two texts
add_space       resd 1                  ; the tokenizer puts a space before a text
space_first     resd 1                  ;   1: only before the whole text, and if there is none already
space_always    resd 1                  ;   1: metaspace prepend_scheme = "always" (mmbert)
extra_ws        resd 1                  ; remove_extra_whitespaces (UGM)
ws_suffix       resd 1                  ; treat_whitespace_as_suffix (UGM)
esc_ws          resd 1                  ; escape_whitespaces
norm_lower      resd 1                  ; normalizer.lowercase (WPM)
norm_strip      resd 1                  ; normalizer.strip_accents (WPM)
norm_nfc        resd 1                  ; normalizer.nfc (UGM)
sp_strip        resd 1                  ; special tokens swallow the white space behind them
sp_lstrip_id    resd 1                  ; token that swallows white space before it, -1 = none
eog_count       resd 1
eog_ids         resd EOG_MAX            ; tokens that end a reply
sp_lens         resd 257                ; lengths of the special tokens, longest first, then 0
byte_tok        resd 256                ; the token of a single byte, -1 = none
byte_text       resd 256                ; how a byte is written: up to 2 bytes, their number << 16
code_byte       resw CODES_MAX          ; and back
sp_first        resb 256                ; 1 = some special token begins with this byte
sp_seen         resb 256
        alignb  8
tk_text         resq 1
tk_out          resq 1
tk_mem          resq 1
tk_clean        resq 1
tk_sp           resq 1                  ; per byte: -1 plain, -2 inside, else the special token there
tk_esc          resq 1
tk_sym          resq 1
tk_heap         resq 1
tk_len          resd 1
tk_max          resd 1
tk_cnt          resd 1
tk_flags        resd 1
tk_prev_sp      resd 1
tk_nheap        resd 1
piece_buf       resb 2048
st_buf          resb 4096
st_len          resd 1

section .rdata
; names of tokens that end a reply, each with its length in front
eog_names:      NAMES   "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", \
                        "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", \
                        "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", \
                        "<turn|>", "<|tool_response>", "[e~[", "<|ifm|im_end|>", "<|fim_pad|>", \
                        "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]", "<|fim_repo|>", "<|repo_name|>", \
                        "<fim-repo>", "<REPO>", "<reponame>", "<|file_sep|>", "<|plamo:file_separator|>", \
                        `<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>`
; names of tokens that say where a gap in a text is; never to be seen either
gap_names:      NAMES   "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<PRE>", "<|code_prefix|>", "<|prefix|>", \
                        "<|plamo:fim_prefix|>", "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<SUF>", \
                        "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>", "<|fim_middle|>", \
                        "<fim-middle>", "<fim_middle>", "<MID>", "<|code_middle|>", "<|middle|>", \
                        "<|plamo:fim_middle|>", `\xE2\x96\x81<PRE>`, `\xE2\x96\x81<SUF>`, `\xE2\x96\x81<MID>`, \
                        `<\xEF\xBD\x9Cfim\xE2\x96\x81begin\xEF\xBD\x9C>`, \
                        `<\xEF\xBD\x9Cfim\xE2\x96\x81hole\xEF\xBD\x9C>`, \
                        `<\xEF\xBD\x9Cfim\xE2\x96\x81end\xEF\xBD\x9C>`
; marks inside a reply of gpt-oss that must be seen
seen_names:     NAMES   "<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"
; llama_vocab_type number in upstream for each VK_* value
meta_vtypes:    db 1, 2, 2, 3, 4, 5, 6, 8

section CODE

kv_array:                               ; rdi = entry, esi = element type -> rax = first, rdx = count
        test    rdi, rdi
        jz      .bad
        cmp     dword [rdi+KV.type], GV_ARR
        jne     .bad
        mov     rax, [rdi+KV.val]
        cmp     [rax], esi
        jne     .bad
        mov     rdx, [rax+4]
        add     rax, 12
        ret
.bad:
        DIE     "the vocabulary of the model file is missing or damaged"

hash_str:                               ; rdi = text, esi = bytes -> rax; rdi and esi kept
        mov     rax, 0xCBF29CE484222325
        call    hash_more
hash_end:
        mov     rdx, rax
        shr     rdx, 29
        xor     rax, rdx
        ret

hash_more:                              ; rax = hash so far, rdi = text, esi = bytes
        mov     r8, 0x100000001B3
        xor     ecx, ecx
.next:
        cmp     ecx, esi
        jae     .done
        movzx   edx, byte [rdi+rcx]
        xor     rax, rdx
        imul    rax, r8
        inc     ecx
        jmp     .next
.done:
        ret

vocab_find:                             ; rdi = text, esi = bytes -> eax = token, -1 = none
        SAVE    rbx, rbp, r12, r13
        call    hash_str
        mov     r12, rax
        shr     r12, 32                 ; tag
        mov     ebx, eax
        mov     rbp, [vt_tab]
.probe:
        and     ebx, [vt_mask]
        mov     eax, [rbp+rbx*8]
        test    eax, eax
        jz      .none
        cmp     [rbp+rbx*8+4], r12d
        jne     .next
        dec     eax
        mov     rdx, [vt_len]
        cmp     [rdx+rax*4], esi
        jne     .next
        mov     rdx, [vt_ptr]
        mov     rdx, [rdx+rax*8]
        xor     ecx, ecx
.byte:
        cmp     ecx, esi
        jae     .ret
        mov     r13b, [rdi+rcx]
        cmp     r13b, [rdx+rcx]
        jne     .next
        inc     ecx
        jmp     .byte
.next:
        inc     ebx
        jmp     .probe
.none:
        mov     eax, -1
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

; ---- loading ---------------------------------------------------------

vocab_load:
        SAVE    rbx, rbp, r12, r13, r14, r15
        lea     rdi, [sp_first]         ; nothing of an earlier model may stay
        mov     ecx, 512
        xor     eax, eax
        rep     stosb
        mov     [eog_count], eax
        mov     [sp_strip], eax
        mov     dword [sp_lstrip_id], -1
        mov     [space_first], eax
        mov     [space_always], eax
        mov     [extra_ws], eax
        mov     [ws_suffix], eax
        mov     [esc_ws], eax
        mov     [norm_lower], eax
        mov     [norm_strip], eax
        mov     [norm_nfc], eax
        mov     [vt_max_len], eax
        mov     [vt_score], rax
        mov     [mg_tab], rax
        mov     [st_len], eax
        call    split_init
        call    byte_names
        call    vocab_kind

        LSTR    rdi, esi, "tokenizer.ggml.tokens"
        call    kv_find
        mov     rdi, rax
        mov     esi, GV_STR
        call    kv_array
        mov     r12, rax                ; first token text
        mov     r13, rdx
        test    r13, r13
        jz      kv_array.bad
        cmp     r13, 1 << 24
        ja      kv_array.bad
        mov     [vt_n], r13d

        LSTR    rdi, esi, "tokenizer.ggml.scores"
        call    kv_find
        test    rax, rax
        jz      .no_scores
        cmp     dword [rax+KV.type], GV_ARR
        jne     kv_array.bad
        mov     rcx, [rax+KV.val]
        mov     edx, [rcx]
        cmp     edx, GV_F32
        je      .scores_f32
        cmp     edx, GV_I32
        jne     kv_array.bad
        mov     rdx, [rcx+4]
        cmp     rdx, r13
        jb      kv_array.bad
        lea     rbp, [rcx+12]
        mov     rdi, r13
        shl     rdi, 2
        call    mem_alloc
        mov     [vt_score], rax
        xor     ecx, ecx
.conv_sc:
        cmp     ecx, r13d
        jae     .no_scores
        cvtsi2ss xmm0, dword [rbp+rcx*4]
        movss   [rax+rcx*4], xmm0
        inc     ecx
        jmp     .conv_sc
.scores_f32:
        mov     rdx, [rcx+4]
        cmp     rdx, r13
        jb      kv_array.bad
        lea     rax, [rcx+12]
        mov     [vt_score], rax
.no_scores:
        cmp     dword [vt_kind], VK_SCORES
        jne     .scores_ok
        cmp     qword [vt_score], 0
        je      kv_array.bad
.scores_ok:
        mov     rdi, r13
        shl     rdi, 4
        call    mem_alloc
        mov     [vt_ptr], rax
        lea     rax, [rax+r13*8]
        mov     [vt_len], rax
        lea     rax, [rax+r13*4]
        mov     [vt_type], rax
        mov     rdi, rax
        mov     ecx, r13d
        mov     eax, TT_NORMAL
        rep     stosd
        LSTR    rdi, esi, "tokenizer.ggml.token_type"
        call    kv_find
        test    rax, rax
        jz      .types_ok
        mov     rdi, rax
        mov     esi, GV_I32
        call    kv_array
        cmp     rdx, r13
        jb      kv_array.bad
        mov     rsi, rax
        mov     rdi, [vt_type]
        mov     ecx, r13d
        rep     movsd
.types_ok:
        mov     eax, 1024               ; table of at least twice the tokens
.grow:
        add     eax, eax
        lea     ecx, [r13*2]
        cmp     eax, ecx
        jb      .grow
        lea     ecx, [rax-1]
        mov     [vt_mask], ecx
        lea     rdi, [rax*8]
        call    mem_alloc
        mov     [vt_tab], rax

        xor     ebx, ebx                ; token number
.token:
        mov     esi, [r12]
        lea     rdi, [r12+8]
        lea     r12, [rdi+rsi]
        mov     rax, [vt_ptr]
        mov     [rax+rbx*8], rdi
        mov     rax, [vt_len]
        mov     [rax+rbx*4], esi
        cmp     esi, [vt_max_len]
        jbe     .len_ok
        mov     [vt_max_len], esi
.len_ok:
        ; into the hash table; of two equal texts the later one counts
        push    rsi
        push    rdi
        call    vocab_find
        pop     rdi
        pop     rsi
        test    eax, eax
        js      .new
        call    .slot_of                ; replace the earlier one
        lea     eax, [rbx+1]
        mov     [r14], eax
        jmp     .placed
.new:
        call    hash_str
        mov     r15, rax
        shr     r15, 32
        mov     r14, [vt_tab]
        mov     ecx, eax
.free:
        and     ecx, [vt_mask]
        cmp     dword [r14+rcx*8], 0
        je      .put
        inc     ecx
        jmp     .free
.put:
        mov     [r14+rcx*8+4], r15d
        lea     eax, [rbx+1]
        mov     [r14+rcx*8], eax
.placed:
        inc     ebx
        cmp     ebx, r13d
        jb      .token

        ; clamp default special token ids that do not exist in this vocabulary
        lea     rbx, [tok_bos]
        call    .clamp_tok
        lea     rbx, [tok_eos]
        call    .clamp_tok
        lea     rbx, [tok_unk]
        call    .clamp_tok
        lea     rbx, [tok_sep]
        call    .clamp_tok
        ; begin and end tokens
        LSTR    rdi, esi, "tokenizer.ggml.bos_token_id"
        lea     rbx, [tok_bos]
        call    .token_key
        LSTR    rdi, esi, "tokenizer.ggml.eos_token_id"
        lea     rbx, [tok_eos]
        call    .token_key
        LSTR    rdi, esi, "tokenizer.ggml.unknown_token_id"
        lea     rbx, [tok_unk]
        call    .token_key
        LSTR    rdi, esi, "tokenizer.ggml.seperator_token_id"
        lea     rbx, [tok_sep]          ; (this is how the files write it)
        call    .token_key
        LSTR    rdi, esi, "tokenizer.ggml.add_bos_token"
        lea     rbx, [add_bos]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.add_eos_token"
        lea     rbx, [add_eos]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.add_sep_token"
        lea     rbx, [add_sep]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.add_space_prefix"
        lea     rbx, [add_space]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.remove_extra_whitespaces"
        lea     rbx, [extra_ws]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.normalizer.nfc"
        lea     rbx, [norm_nfc]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.normalizer.lowercase"
        lea     rbx, [norm_lower]
        call    .number
        mov     eax, [norm_lower]
        mov     [norm_strip], eax       ; defaults to lowercase
        LSTR    rdi, esi, "tokenizer.ggml.normalizer.strip_accents"
        lea     rbx, [norm_strip]
        call    .number
        LSTR    rdi, esi, "tokenizer.ggml.metaspace.prepend_scheme"
        call    kv_find
        test    rax, rax
        jz      .scheme_known
        mov     rdi, rax
        call    kv_text
        mov     r12, rax
        mov     r13d, edx
        mov     dword [space_first], 0
        mov     dword [space_always], 0
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "first"
        call    str_eq
        jne     .chk_always
        mov     dword [space_first], 1
        jmp     .scheme_known
.chk_always:
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "always"
        call    str_eq
        jne     .scheme_known
        mov     dword [space_always], 1
.scheme_known:
        cmp     dword [vt_kind], VK_SCORES
        je      .bos_known
        lea     rax, [rule_gemma4]
        cmp     [split_rule], rax
        jne     .bos_known
        mov     dword [add_bos], 1      ; some of these files deny it, and are wrong
.bos_known:
        cmp     dword [tok_bos], 0
        jge     .bos_ok
        mov     dword [add_bos], 0
.bos_ok:
        call    merges_load
        call    pieces_load
        call    byte_tokens
        call    end_tokens
        call    special_tokens
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.clamp_tok:                             ; dword [rbx] -> -1 if >= vt_n
        mov     eax, [rbx]
        cmp     eax, [vt_n]
        jb      .number_ret
        mov     dword [rbx], -1
        ret

.number:                                ; key in rdi, esi -> dword [rbx] when it exists
        call    kv_find
        test    rax, rax
        jz      .number_ret
        mov     rdi, rax
        call    kv_int
        mov     [rbx], eax
.number_ret:
        ret

.token_key:                             ; keep previous value when out of range
        call    kv_find
        test    rax, rax
        jz      .number_ret
        mov     rdi, rax
        call    kv_int
        cmp     eax, [vt_n]
        jae     .number_ret
        mov     [rbx], eax
        ret

.slot_of:                               ; eax = token already in the table -> r14 = its slot
        inc     eax
        mov     r15d, eax
        call    hash_str
        mov     ecx, eax
        mov     rdx, [vt_tab]
.slot_next:
        and     ecx, [vt_mask]
        lea     r14, [rdx+rcx*8]
        cmp     [r14], r15d
        je      .number_ret
        inc     ecx
        jmp     .slot_next

; The kind of vocabulary, its rule for words, and what this kind does by default
vocab_kind:
        SAVE    rbx, r12, r13
        mov     dword [vt_kind], VK_SCORES
        mov     dword [tok_bos], 1
        mov     dword [tok_eos], 2
        mov     dword [tok_unk], 0
        mov     dword [tok_sep], -1
        mov     dword [add_bos], 1
        mov     dword [add_eos], 0
        mov     dword [add_sep], 0
        mov     dword [add_space], 1
        mov     dword [esc_ws], 1
        LSTR    rdi, esi, "tokenizer.ggml.model"
        call    kv_find
        test    rax, rax
        jz      kv_array.bad
        mov     rdi, rax
        call    kv_text
        mov     r12, rax
        mov     r13d, edx
        mov     rdi, rax
        mov     esi, edx
        LSTR    rdx, ecx, "llama"
        call    str_eq
        je      .ret
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "bert"
        call    str_eq
        je      .wpm
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "t5"
        call    str_eq
        je      .ugm
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "rwkv"
        call    str_eq
        je      .rwkv
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "plamo2"
        call    str_eq
        je      .plamo2
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "plamo3"
        call    str_eq
        je      .plamo3
        mov     dword [tok_bos], -1
        mov     dword [tok_eos], -1
        mov     dword [tok_unk], -1
        mov     dword [add_space], 0
        mov     dword [esc_ws], 0
        lea     rax, [rule_gemma4]
        mov     [split_rule], rax
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "gemma4"
        call    str_eq
        je      .rule
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "gpt2"
        call    str_eq
        je      .pairs
        mov     rdi, r12
        mov     esi, r13d
        LSTR    rdx, ecx, "whitespace"
        call    str_eq
        je      .pairs_ws
        call    fail_begin
        PRINT   "this model has a vocabulary of the kind '"
        mov     rdi, r12
        mov     esi, r13d
        call    out_str
        PRINT   "', which is not supported (only llama, gpt2, gemma4, bert, t5, rwkv, plamo2 and plamo3 are)"
        jmp     fail_end
.rwkv:
        mov     dword [vt_kind], VK_RWKV
        mov     dword [tok_bos], -1
        mov     dword [tok_eos], -1
        mov     dword [tok_unk], -1
        mov     dword [tok_sep], -1
        mov     dword [add_bos], 0
        mov     dword [add_eos], 0
        mov     dword [add_sep], 0
        mov     dword [add_space], 0
        mov     dword [esc_ws], 0
        jmp     .ret
.plamo3:
        mov     dword [vt_kind], VK_PLAMO3
        jmp     .plamo_def
.plamo2:
        mov     dword [vt_kind], VK_PLAMO2
.plamo_def:
        mov     dword [tok_bos], 1
        mov     dword [tok_eos], 2
        mov     dword [tok_unk], 0
        mov     dword [tok_sep], -1
        mov     dword [add_bos], 0
        mov     dword [add_eos], 0
        mov     dword [add_sep], 0
        mov     dword [add_space], 0
        mov     dword [esc_ws], 0
        jmp     .ret
.ugm:
        mov     dword [vt_kind], VK_UGM
        mov     dword [tok_bos], -1
        mov     dword [tok_eos], 1
        mov     dword [tok_unk], 2
        mov     dword [tok_sep], -1
        mov     dword [add_bos], 0
        mov     dword [add_eos], 1
        mov     dword [add_sep], 0
        mov     dword [add_space], 0
        mov     dword [esc_ws], 1
        mov     dword [norm_nfc], 0
        jmp     .ret
.wpm:
        mov     dword [vt_kind], VK_WPM
        mov     dword [tok_bos], 101
        mov     dword [tok_eos], -1
        mov     dword [tok_unk], 100
        mov     dword [tok_sep], 102
        mov     dword [add_bos], 1
        mov     dword [add_eos], 0
        mov     dword [add_sep], 1
        mov     dword [add_space], 0
        mov     dword [esc_ws], 1
        mov     dword [norm_lower], 1
        mov     dword [norm_strip], 1
        jmp     .ret
.pairs_ws:
        LSTR    rdi, esi, "whitespace"
        jmp     .choose
.pairs:
        LSTR    rdi, esi, "tokenizer.ggml.pre"
        call    kv_find
        LSTR    rdi, esi, "default"
        test    rax, rax
        jz      .choose
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
.choose:
        mov     r12, rdi
        mov     r13d, esi
        call    split_choose
        test    eax, eax
        jnz     .rule
        call    log_on
        PRINT   "warning: the word rule '"
        mov     rdi, r12
        mov     esi, r13d
        call    out_str
        PRINT   "' of this vocabulary is unknown; answers may be worse than they should be", 10
        call    log_off
.rule:
        mov     rax, [split_rule]
        mov     ebx, [rax+RU.flags]
        mov     dword [vt_kind], VK_BYTES
        test    ebx, RF_RAW
        jz      .kind
        mov     dword [vt_kind], VK_PLAIN
.kind:
        test    ebx, RF_RAW
        jz      .raw_ok
        mov     dword [esc_ws], 1
        test    ebx, RF_SOPRANO|RF_WS
        jz      .raw_ok
        mov     dword [esc_ws], 0
.raw_ok:
        test    ebx, RF_MMBERT
        jz      .mm_ok
        mov     dword [space_always], 1
.mm_ok:
        test    ebx, RF_WS
        jz      .ws_ok
        mov     dword [norm_lower], 0
.ws_ok:
        mov     eax, ebx
        shr     eax, 1                  ; RF_BOS
        and     eax, 1
        mov     [add_bos], eax
        test    ebx, RF_SEP
        jz      .ret
        mov     dword [add_sep], 1
.ret:
        RESTORE rbx, r12, r13
        ret

; How a byte is written: printable characters of Latin-1 as they are, the
; others as the characters from U+0100 on
byte_names:
        SAVE    rbx, r12
        lea     rdi, [code_byte]
        mov     ecx, CODES_MAX
        mov     eax, -1
        rep     stosw
        xor     ebx, ebx
        mov     r12d, 256
.next:
        mov     eax, ebx
        lea     ecx, [rbx-33]
        cmp     ecx, 126-33+1
        jb      .itself
        lea     ecx, [rbx-161]
        cmp     ecx, 172-161+1
        jb      .itself
        cmp     ebx, 174
        jae     .itself
        mov     eax, r12d
        inc     r12d
.itself:
        lea     rdx, [code_byte]
        mov     [rdx+rax*2], bx
        push    rax
        mov     rdi, rsp
        mov     dword [rdi], 0
        call    utf8_put
        mov     rax, rdi
        sub     rax, rsp
        shl     eax, 16
        or      eax, [rsp]
        pop     rcx
        lea     rdx, [byte_text]
        mov     [rdx+rbx*4], eax
        inc     ebx
        cmp     ebx, 256
        jb      .next
        RESTORE rbx, r12
        ret

; Tokens for single bytes: <0x00> to <0xFF>, or a text of one byte
byte_tokens:
        SAVE    rbx
        xor     ebx, ebx
.next:
        mov     eax, -1
        cmp     dword [vt_kind], VK_BYTES
        je      .itself
        lea     rdi, [num_buf]
        mov     dword [rdi], '<0x0'
        mov     eax, ebx
        shr     eax, 4
        call    .hex
        mov     [rdi+3], al
        mov     eax, ebx
        and     eax, 15
        call    .hex
        mov     [rdi+4], al
        mov     byte [rdi+5], '>'
        mov     esi, 6
        call    vocab_find
        test    eax, eax
        jns     .known
        cmp     dword [vt_kind], VK_PLAIN
        je      .known
.itself:
        lea     rdi, [num_buf]
        mov     [rdi], bl
        mov     esi, 1
        call    vocab_find
        test    eax, eax
        jns     .known
        cmp     dword [vt_kind], VK_SCORES
        jne     .known
        xor     eax, eax                ; the unknown token
.known:
        lea     rdx, [byte_tok]
        mov     [rdx+rbx*4], eax
        inc     ebx
        cmp     ebx, 256
        jb      .next
        RESTORE rbx
        ret
.hex:                                   ; al = 0..15 -> its digit
        cmp     al, 10
        jb      .digit
        add     al, 'A'-'0'-10
.digit:
        add     al, '0'
        ret

; The pairs that may be joined, by the hash of "left right".  Of two equal ones
; the first counts.
merges_load:
        SAVE    rbx, rbp, r12, r13, r14
        mov     eax, [vt_kind]
        cmp     eax, VK_BYTES
        je      .need_merges
        cmp     eax, VK_PLAIN
        jne     .ret
.need_merges:
        LSTR    rdi, esi, "tokenizer.ggml.merges"
        call    kv_find
        xor     ebp, ebp
        test    rax, rax
        jnz     .there
        lea     rdx, [p_kimi]           ; these files may leave them out
        lea     rcx, [image_base]
        sub     rdx, rcx
        mov     rax, [split_rule]
        cmp     [rax+RU.patterns], edx
        jne     kv_array.bad
        jmp     .table
.there:
        mov     rdi, rax
        mov     esi, GV_STR
        call    kv_array
        mov     r12, rax
        mov     rbp, rdx
        cmp     rbp, 1 << 24
        ja      kv_array.bad
.table:
        mov     r13d, 1024
.grow:
        add     r13d, r13d
        lea     ecx, [rbp*2]
        cmp     r13d, ecx
        jb      .grow
        mov     rdi, r13
        shl     rdi, 4
        call    mem_alloc
        mov     [mg_tab], rax
        mov     r14, rax
        dec     r13d
        mov     [mg_mask], r13d
        xor     ebx, ebx
.pair:
        cmp     ebx, ebp
        jae     .ret
        mov     esi, [r12]
        lea     rdi, [r12+8]
        lea     r12, [rdi+rsi]
        call    hash_str
        cmp     rax, 1
        adc     rax, 0                  ; 0 marks a free place
        mov     ecx, eax
.probe:
        and     ecx, r13d
        mov     edx, ecx
        shl     rdx, 4
        cmp     qword [r14+rdx], 0
        je      .free
        cmp     [r14+rdx], rax
        je      .next
        inc     ecx
        jmp     .probe
.free:
        mov     [r14+rdx], rax
        mov     [r14+rdx+8], ebx
.next:
        inc     ebx
        jmp     .pair
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

; The tokens that end a reply: what the file says, and tokens with well-known names
end_tokens:
        SAVE    rbx, r12, r13, r14
        lea     r12, [seen_names]
.seen:
        call    .name_token
        js      .seen_done
        mov     ecx, TT_USER
        call    .set_type
        jmp     .seen
.seen_done:
        lea     r12, [gap_names]
.gap:
        call    .name_token
        js      .gaps_done
        mov     ecx, TT_CONTROL
        call    .set_type
        jmp     .gap
.gaps_done:
        lea     r12, [eog_names]
.name:
        call    .name_token
        js      .names_done
        mov     ecx, TT_CONTROL
        call    .set_type
        call    .add
        jmp     .name
.names_done:
        mov     eax, [tok_eos]
        call    .add
        LSTR    rdi, esi, "tokenizer.ggml.eot_token_id"
        call    .add_key
        LSTR    rdi, esi, "tokenizer.ggml.eom_token_id"
        call    .add_key

        ; <|end|> ends only a part of the reply when there are other marks for the end
        LSTR    rdi, esi, "<|end|>"
        call    vocab_find
        mov     r13d, eax
        test    eax, eax
        js      .end_ok
        LSTR    rdi, esi, "<|call|>"
        call    vocab_find
        mov     r14d, eax
        LSTR    rdi, esi, "<|calls|>"
        call    vocab_find
        and     r14d, eax               ; negative: neither of them exists
        js      .end_ok
        LSTR    rdi, esi, "<|return|>"
        call    vocab_find
        mov     ebx, eax
        LSTR    rdi, esi, "<|flush|>"
        call    vocab_find
        and     ebx, eax
        js      .end_ok
        mov     eax, r13d
        mov     ecx, TT_USER
        call    .set_type
        call    .remove
.end_ok:
        ; </s> is an ordinary word in vocabularies with one of these
        LSTR    rdi, esi, "<|tool_response>"
        call    vocab_find
        mov     r14d, eax
        LSTR    rdi, esi, "<|plamo:eos|>"
        call    vocab_find
        and     r14d, eax
        js      .ret
        LSTR    rdi, esi, "</s>"
        call    vocab_find
        test    eax, eax
        js      .ret
        mov     ecx, TT_NORMAL
        call    .set_type
        call    .remove
.ret:
        RESTORE rbx, r12, r13, r14
        ret

.name_token:                            ; r12 = list of names -> eax = the next one that exists
        movzx   esi, byte [r12]
        mov     eax, -1
        test    esi, esi
        jz      .no_name
        lea     rdi, [r12+1]
        lea     r12, [rdi+rsi]
        call    vocab_find
        test    eax, eax
        js      .name_token
        ret
.no_name:
        test    eax, eax
        ret
.set_type:                              ; eax = token, ecx = type; eax kept
        mov     rdx, [vt_type]
        mov     [rdx+rax*4], ecx
        ret
.add_key:
        call    kv_find
        test    rax, rax
        jz      .add_ret
        mov     rdi, rax
        call    kv_int
.add:                                   ; eax = token
        cmp     eax, [vt_n]
        jae     .add_ret
        mov     edi, eax
        call    is_eog
        je      .add_ret
        mov     ecx, [eog_count]
        cmp     ecx, EOG_MAX
        jae     .add_ret
        lea     rdx, [eog_ids]
        mov     [rdx+rcx*4], edi
        inc     dword [eog_count]
.add_ret:
        ret
.remove:                                ; eax = token
        mov     ecx, [eog_count]
        lea     rdx, [eog_ids]
.remove_next:
        dec     ecx
        js      .add_ret
        cmp     [rdx+rcx*4], eax
        jne     .remove_next
        dec     dword [eog_count]
        mov     edi, [eog_count]
        mov     edi, [rdx+rdi*4]
        mov     [rdx+rcx*4], edi
        ret

; What a search for special tokens in a text wants to know: with which bytes
; they begin, and which lengths there are
special_tokens:
        SAVE    rbx, r12
        xor     ebx, ebx
.token:
        mov     rax, [vt_type]
        mov     eax, [rax+rbx*4]
        cmp     eax, TT_UNKNOWN
        jb      .plain
        cmp     eax, TT_USER
        ja      .plain
        mov     rax, [vt_len]
        mov     esi, [rax+rbx*4]
        test    esi, esi
        jz      .plain
        cmp     esi, 255
        ja      .plain
        mov     rax, [vt_ptr]
        mov     rdi, [rax+rbx*8]
        movzx   eax, byte [rdi]
        lea     rdx, [sp_first]
        mov     byte [rdx+rax], 1
        lea     rdx, [sp_seen]
        mov     byte [rdx+rsi], 1
.plain:
        inc     ebx
        cmp     ebx, [vt_n]
        jb      .token
        lea     rdi, [sp_lens]
        lea     rdx, [sp_seen]
        mov     ecx, 255
.lens:
        cmp     byte [rdx+rcx], 0
        je      .no_len
        mov     [rdi], ecx
        add     rdi, 4
.no_len:
        dec     ecx
        jnz     .lens
        mov     dword [rdi], 0
        ; LSTRIP on <mask> or [MASK] for specific models/architectures (upstream llama-vocab.cpp)
        LSTR    rdi, esi, "general.architecture"
        call    kv_find
        test    rax, rax
        jz      .chk_pre_ls
        mov     rdi, rax
        call    kv_text
        mov     rbx, rax
        mov     r12d, edx
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "nomic-bert-moe"
        call    text_find
        test    eax, eax
        jns     .ls_mask
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "jina-bert-v3"
        call    text_find
        test    eax, eax
        jns     .ls_mask
.chk_pre_ls:
        LSTR    rdi, esi, "tokenizer.ggml.pre"
        call    kv_find
        test    rax, rax
        jz      .chk_name_ls
        mov     rdi, rax
        call    kv_text
        mov     rbx, rax
        mov     r12d, edx
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "jina-v2-de"
        call    text_find
        test    eax, eax
        jns     .ls_mask
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "jina-v2-es"
        call    text_find
        test    eax, eax
        jns     .ls_mask
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "jina-v2-code"
        call    text_find
        test    eax, eax
        jns     .ls_mask
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "mmbert"
        call    text_find
        test    eax, eax
        js      .chk_name_ls
.ls_mask:
        LSTR    rdi, esi, "<mask>"
        call    vocab_find
        mov     [sp_lstrip_id], eax
        jmp     .ret
.chk_name_ls:
        ; the special tokens of Phi-3 swallow the white space behind them
        LSTR    rdi, esi, "general.name"
        call    kv_find
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_text
        mov     rbx, rax
        mov     r12d, edx
        mov     rdi, rbx
        mov     esi, r12d
        LSTR    rdx, ecx, "phi-3"
        call    text_find
        mov     rdi, rbx
        mov     esi, r12d
        mov     ebx, eax
        LSTR    rdx, ecx, "phi3"
        call    text_find
        and     eax, ebx                ; negative: neither of them
        js      .chk_modern
        mov     dword [sp_strip], 1
        jmp     .ret
.chk_modern:
        LSTR    rdi, esi, "general.name"
        call    kv_find
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        LSTR    rdx, ecx, "modern-bert"
        call    text_find
        test    eax, eax
        js      .ret
        LSTR    rdi, esi, "[MASK]"
        call    vocab_find
        mov     [sp_lstrip_id], eax
.ret:
        RESTORE rbx, r12
        ret

text_find:                              ; rdi, esi = text, rdx, ecx = part of it in small letters
        SAVE    rbx, r12                ; -> eax = where, -1 = nowhere; capitals count as small
        xor     eax, eax
.place:
        lea     r8d, [rax+rcx]
        cmp     r8d, esi
        ja      .none
        xor     r8d, r8d
.char:
        cmp     r8d, ecx
        jae     .ret
        lea     r9d, [rax+r8]
        movzx   r9d, byte [rdi+r9]
        lea     r10d, [r9-'A']
        cmp     r10d, 26
        jae     .small
        or      r9d, 0x20
.small:
        cmp     r9b, [rdx+r8]
        jne     .next
        inc     r8d
        jmp     .char
.next:
        inc     eax
        jmp     .place
.none:
        mov     eax, -1
.ret:
        RESTORE rbx, r12
        ret

is_eog:                                 ; edi = token -> ZF set when it ends a reply
        lea     rdx, [eog_ids]
        mov     ecx, [eog_count]
.next:
        test    ecx, ecx
        jz      .no
        cmp     [rdx], edi
        je      .ret
        add     rdx, 4
        dec     ecx
        jmp     .next
.no:
        or      ecx, 1                  ; clears ZF
.ret:
        ret

; The token that the vocabulary wants before a text, and the one behind it -> eax, negative: none
token_before:
        mov     eax, [tok_bos]
        cmp     dword [vt_kind], VK_WPM ; (there both stand in any case, as in llama.cpp)
        je      .ret
        cmp     dword [add_bos], 0
        jne     .ret
        mov     eax, -1
.ret:
        ret
token_behind:
        mov     eax, [tok_sep]
        cmp     dword [vt_kind], VK_WPM
        je      .ret
        mov     eax, [tok_eos]
        cmp     dword [add_eos], 0
        jne     .ret
        mov     eax, -1
.ret:
        ret

; ---- text to tokens --------------------------------------------------
; rdi = text, esi = bytes, rdx = where the numbers go, ecx = room for how many,
; r8d bit 0: control tokens such as <start_of_turn> written in the text count as
;          tokens (only for our own text, never for what a user typed)
;     bit 1: bytes FF have been put into the text so that some of them do not
;          count (guard_text); they are taken out again
; -> eax = how many, -1 when they do not fit

tok_nfc:                                ; joins letters and accents in tk_text, between the guards (FF)
        SAVE    rbx, rbp, r12, r13
        mov     rsi, [tk_text]
        mov     ecx, [tk_len]
        lea     rdx, [rsi+rcx]
.plain:
        cmp     rsi, rdx
        jae     .ret                    ; nothing but ASCII and guards
        lodsb
        add     al, 1                   ; FF -> 0
        jns     .plain
        lea     rdi, [rcx*4+64]
        call    plat_alloc
        mov     rbp, rax                ; the new text,
        mov     rbx, rax                ;   and its end
        mov     r12, [tk_text]
        mov     r13d, [tk_len]
        add     r13, r12
.part:
        mov     rdi, r12
        mov     rcx, r13
        sub     rcx, r12
        jz      .done
        mov     al, 0xFF
        repne   scasb
        jne     .last
        dec     rdi
.last:
        mov     rsi, rdi
        sub     rsi, r12
        jz      .guard
        mov     rdi, r12
        add     r12, rsi
        call    uni_nfc_utf8
        push    rax
        mov     rsi, rax
        mov     rdi, rbx
        mov     ecx, edx
        rep     movsb
        mov     rbx, rdi
        pop     rdi
        call    plat_free
        jmp     .part
.guard:
        mov     byte [rbx], 0xFF
        inc     rbx
        inc     r12
        jmp     .part
.done:
        mov     rdi, [tk_clean]
        mov     [tk_clean], rbp
        mov     [tk_text], rbp
        sub     rbx, rbp
        mov     [tk_len], ebx
        call    plat_free
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

tok_encode:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [tk_text], rdi
        mov     [tk_len], esi
        mov     [tk_out], rdx
        mov     [tk_max], ecx
        mov     [tk_flags], r8d
        mov     dword [tk_cnt], 0
        mov     dword [tk_prev_sp], 1
        mov     qword [tk_clean], 0
        test    esi, esi
        jz      .empty
        test    r8d, 2
        jnz     .copy
        mov     eax, [vt_kind]
        cmp     eax, VK_BYTES
        je      .copy
        cmp     eax, VK_PLAIN
        je      .copy
        jmp     .memory
.copy:  ; bytes that are no characters become U+FFFD
        mov     ebx, esi
        lea     rdi, [rbx+rbx*2+16]
        call    plat_alloc
        mov     [tk_clean], rax
        mov     rdi, rax
        mov     rsi, [tk_text]
        lea     r12, [rsi+rbx]
.clean:
        cmp     rsi, r12
        jae     .cleaned
        cmp     byte [rsi], 0xFF
        jne     .not_guard
        test    dword [tk_flags], 2
        jnz     .as_it_is
.not_guard:
        cmp     dword [vt_kind], VK_BYTES
        je      .character
        cmp     dword [vt_kind], VK_PLAIN
        je      .character
.as_it_is:
        movsb
        jmp     .clean
.character:
        mov     rdx, r12
        call    utf8_next
        call    utf8_put
        jmp     .clean
.cleaned:
        mov     rax, [tk_clean]
        mov     [tk_text], rax
        sub     rdi, rax
        mov     [tk_len], edi
        cmp     dword [vt_kind], VK_BYTES
        jne     .memory
        mov     rax, [split_rule]
        test    rax, rax
        jz      .memory
        test    dword [rax+RU.flags], RF_NFC
        jz      .memory
        call    tok_nfc
.memory:
        ; Only BPE/SPM need the big heap/sym/split buffers; the others need tk_sp only
        mov     r12d, [tk_len]
        inc     r12
        cmp     dword [vt_kind], VK_WPM
        jb      .big_mem
        lea     rdi, [r12*4+64]
        call    plat_alloc
        mov     [tk_mem], rax
        mov     [tk_sp], rax
        jmp     .sp_init
.big_mem:
        ; Per byte (and one more for the space in front): 48 heap, 16 symbol,
        ; 4 special marks, 4 characters, 3 escaped text, 1 cut.  A text of n
        ; characters puts at most n-1 pairs on the heap at first and two more
        ; for each of n-1 joins.
        imul    rdi, r12, 48 + 16 + 4 + 4 + 3 + 1
        add     rdi, 4096
        call    plat_alloc
        mov     [tk_mem], rax
        mov     [tk_heap], rax
        imul    rcx, r12, 48
        lea     rax, [rax+rcx+64]
        mov     [tk_sym], rax
        imul    rcx, r12, 16
        lea     rax, [rax+rcx+64]
        mov     [tk_sp], rax
        lea     rax, [rax+r12*4+64]
        mov     [split_text], rax
        lea     rax, [rax+r12*4+64]
        mov     [split_cut], rax
        lea     rax, [rax+r12+64]
        mov     [tk_esc], rax
.sp_init:
        mov     rdi, [tk_sp]
        mov     ecx, r12d
        mov     eax, -1
        rep     stosd

        ; mark the special tokens, the longest ones first
        lea     r15, [sp_lens]
.len:
        mov     ebp, [r15]
        add     r15, 4
        test    ebp, ebp
        jz      .marked
        xor     ebx, ebx                ; position
.pos:
        lea     eax, [rbx+rbp]
        cmp     eax, [tk_len]
        ja      .len
        mov     rdi, [tk_text]
        add     rdi, rbx
        movzx   eax, byte [rdi]
        lea     rdx, [sp_first]
        cmp     byte [rdx+rax], 0
        je      .pos_next
        mov     r12, [tk_sp]
        lea     r12, [r12+rbx*4]
        xor     ecx, ecx
.is_free:
        cmp     dword [r12+rcx*4], -1
        jne     .pos_next
        inc     ecx
        cmp     ecx, ebp
        jb      .is_free
        mov     esi, ebp
        call    vocab_find
        test    eax, eax
        js      .pos_next
        mov     rdx, [vt_type]
        mov     ecx, [rdx+rax*4]
        cmp     ecx, TT_USER
        je      .take
        cmp     ecx, TT_UNKNOWN
        je      .if_allowed
        cmp     ecx, TT_CONTROL
        jne     .pos_next
.if_allowed:
        test    dword [tk_flags], 1
        jz      .pos_next
.take:
        mov     [r12], eax
        cmp     eax, [sp_lstrip_id]
        jne     .no_lstrip
        ; swallow preceding whitespace bytes (isspace: ' ', 9..13)
        mov     r10, rbx
        mov     r11, [tk_sp]
        mov     r9, [tk_text]
.lstrip:
        test    r10, r10
        jz      .no_lstrip
        dec     r10
        cmp     dword [r11+r10*4], -1
        jne     .no_lstrip
        movzx   ecx, byte [r9+r10]
        cmp     ecx, ' '
        je      .ls_eat
        sub     ecx, 9
        cmp     ecx, 5
        jae     .no_lstrip
.ls_eat:
        mov     dword [r11+r10*4], -2
        jmp     .lstrip
.no_lstrip:
        mov     ecx, 1
.cover:
        cmp     ecx, ebp
        jae     .covered
        mov     dword [r12+rcx*4], -2
        inc     ecx
        jmp     .cover
.covered:
        add     ebx, ebp
        jmp     .pos
.pos_next:
        inc     ebx
        jmp     .pos

.marked:                                ; now from left to right
        xor     ebx, ebx
.run:
        cmp     ebx, [tk_len]
        jae     .all
        mov     rdx, [tk_sp]
        mov     eax, [rdx+rbx*4]
        cmp     eax, -2
        je      .skip_ls
        test    eax, eax
        js      .plain
        jmp     .is_sp
.skip_ls:
        inc     ebx
        jmp     .run
.is_sp:
        mov     rcx, [vt_len]
        add     ebx, [rcx+rax*4]
        mov     r12d, eax
        mov     edi, eax
        call    tok_emit
        mov     eax, [space_first]
        xor     eax, 1
        mov     [tk_prev_sp], eax
        cmp     dword [sp_strip], 0
        je      .run
        mov     edi, r12d
        call    .strips
        je      .run
.strip:
        cmp     ebx, [tk_len]
        jae     .run
        mov     rdx, [tk_sp]
        cmp     dword [rdx+rbx*4], -1
        jne     .run
        mov     rdx, [tk_text]
        movzx   eax, byte [rdx+rbx]
        cmp     eax, ' '
        je      .swallow
        sub     eax, 9
        cmp     eax, 5
        jae     .run
.swallow:
        inc     ebx
        jmp     .strip
.plain:
        mov     r12d, ebx
.plain_len:
        inc     ebx
        cmp     ebx, [tk_len]
        jae     .plain_end
        cmp     dword [rdx+rbx*4], -1
        je      .plain_len
.plain_end:
        mov     rdi, [tk_text]
        add     rdi, r12
        mov     esi, ebx
        sub     esi, r12d
        test    dword [tk_flags], 2
        jz      .no_guards
        mov     rdx, rdi                ; without the bytes FF
        mov     rcx, rdi
.guard:
        mov     al, [rdx]
        inc     rdx
        cmp     al, 0xFF
        je      .guard_next
        mov     [rcx], al
        inc     rcx
.guard_next:
        dec     esi
        jnz     .guard
        mov     rsi, rcx
        sub     rsi, rdi
.no_guards:
        mov     ecx, [vt_kind]
        lea     rax, [scores_encode]
        cmp     ecx, VK_SCORES
        je      .call_enc
        lea     rax, [pairs_encode]
        cmp     ecx, VK_WPM
        jb      .call_enc
        lea     rax, [wpm_encode]
        cmp     ecx, VK_WPM
        je      .call_enc
        lea     rax, [ugm_encode]
        cmp     ecx, VK_UGM
        je      .call_enc
        lea     rax, [rwkv_encode]
        cmp     ecx, VK_RWKV
        je      .call_enc
        lea     rax, [plamo_encode]
.call_enc:
        call    rax
        mov     dword [tk_prev_sp], 0
        jmp     .run
.all:
        mov     rdi, [tk_mem]
        call    plat_free
        mov     rdi, [tk_clean]
        test    rdi, rdi
        jz      .empty
        call    plat_free
.empty:
        mov     eax, [tk_cnt]
        cmp     eax, [tk_max]
        jbe     .ret
        mov     eax, -1
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.strips:                                ; edi = special token of Phi-3 -> ZF clear when it swallows space
        SAVE    r12, r13
        mov     r12d, edi
        LSTR    rdi, esi, "<unk>"
        call    vocab_find
        cmp     eax, r12d
        je      .strips_ret
        LSTR    rdi, esi, "<s>"
        call    vocab_find
        cmp     eax, r12d
        je      .strips_ret
        LSTR    rdi, esi, "<|endoftext|>"
        call    vocab_find
        cmp     eax, r12d
.strips_ret:
        RESTORE r12, r13
        ret

tok_emit:                               ; edi = token
        mov     ecx, [tk_cnt]
        inc     dword [tk_cnt]
        cmp     ecx, [tk_max]
        jae     .ret
        mov     rdx, [tk_out]
        mov     [rdx+rcx*4], edi
.ret:
        ret

; Byte pairs: every word by itself.  rdi = text (valid UTF-8), esi = bytes
pairs_encode:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rax, [split_rule]
        mov     eax, [rax+RU.flags]
        test    eax, RF_WS
        jnz     .pre_ws
        test    eax, RF_SOPRANO
        jnz     .pre_soprano
        jmp     .go
.pre_ws:
        ; Drop whitespace and optionally lowercase; encode each non-ws segment
        test    esi, esi
        jz      .done
        mov     r12, rdi
        mov     r13d, esi
        lea     rdi, [r13*3+64]
        call    plat_alloc
        mov     rbp, rax                ; segment buffer
        mov     r14, rax                ; write cursor
        lea     r15, [r12+r13]          ; end of input
        mov     rsi, r12
.ws_loop:
        cmp     rsi, r15
        jae     .ws_eof
        mov     rdx, r15
        call    utf8_next
        mov     ebx, eax
        mov     edi, ebx
        call    char_class
        test    eax, UC_Z << 24
        jz      .ws_char
        call    .ws_flush
        jmp     .ws_loop
.ws_char:
        mov     eax, ebx
        cmp     dword [norm_lower], 0
        je      .ws_put
        push    rsi
        mov     edi, ebx
        call    uni_tolower
        pop     rsi
.ws_put:
        mov     rdi, r14
        call    utf8_put
        mov     r14, rdi
        jmp     .ws_loop
.ws_eof:
        call    .ws_flush
        mov     rdi, rbp
        call    plat_free
        jmp     .done
.ws_flush:
        cmp     r14, rbp
        je      .ws_f_ret
        SAVE    rsi, r15
        mov     rdi, rbp
        mov     rsi, r14
        sub     rsi, rbp
        call    .core_one
        RESTORE rsi, r15
        mov     r14, rbp
.ws_f_ret:
        ret
.pre_soprano:
        ; Collapse whitespace to single ' ' and lowercase (U+0130 -> i + U+0307)
        test    esi, esi
        jz      .done
        mov     r12, rdi
        mov     r13d, esi
        lea     rdi, [r13*3+64]
        call    plat_alloc
        mov     rbp, rax
        mov     r14, rax
        lea     r15, [r12+r13]
        mov     rsi, r12
        xor     ebx, ebx                ; prev was whitespace
.sop_loop:
        cmp     rsi, r15
        jae     .sop_eof
        mov     rdx, r15
        call    utf8_next
        mov     r12d, eax
        mov     edi, r12d
        call    char_class
        test    eax, UC_Z << 24
        jz      .sop_char
        test    ebx, ebx
        jnz     .sop_loop
        mov     byte [r14], ' '
        inc     r14
        mov     ebx, 1
        jmp     .sop_loop
.sop_char:
        xor     ebx, ebx
        cmp     r12d, 0x0130
        jne     .sop_lo
        mov     word [r14], 0xCC69      ; "i\xCC\x87"
        mov     byte [r14+2], 0x87
        add     r14, 3
        jmp     .sop_loop
.sop_lo:
        push    rsi
        mov     edi, r12d
        call    uni_tolower
        pop     rsi
        mov     rdi, r14
        call    utf8_put
        mov     r14, rdi
        jmp     .sop_loop
.sop_eof:
        mov     rdi, rbp
        mov     rsi, r14
        sub     rsi, rbp
        push    rbp
        call    .split_words_go
        pop     rdi
        call    plat_free
        jmp     .done
.core_one:
        ; Encode one pre-split word directly without re-splitting
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi                ; src
        mov     r13d, esi               ; len
        mov     rdi, [tk_esc]
        mov     r14, [tk_sym]
        xor     ebx, ebx
        lea     r15, [r12+r13]
        mov     rsi, r12
.co_char:
        cmp     rsi, r15
        jae     .co_join
        mov     rdx, r15
        call    utf8_next
        mov     r13, rdi
        call    utf8_put
        call    .symbol
        jmp     .co_char
.co_join:
        mov     edi, ebx
        call    join_symbols
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.go:
        call    .split_words_go
        jmp     .done
.split_words_go:
        SAVE    rbx, rbp, r12, r13, r14, r15
        call    split_words
        mov     r15d, eax               ; characters
        xor     r12d, r12d
.word:
        cmp     r12d, r15d
        jae     .sw_done
        mov     rdi, [tk_esc]           ; the word as the vocabulary writes it
        mov     r14, [tk_sym]           ; and its first symbols
        xor     ebx, ebx
        mov     rax, [split_text]
        mov     ebp, [rax+r12*4]
        and     ebp, 0xFFFFFF           ; its first character
        cmp     dword [space_always], 0
        je      .char
        cmp     ebp, 10                 ; newline chunks stay untouched
        je      .char
        ; metaspace prepend_scheme=always: prepend U+2581 if first char is not space
        cmp     ebp, ' '
        je      .char
        cmp     ebp, 0x2581
        je      .char
        mov     r13, rdi
        mov     word [rdi], 0x96E2
        mov     byte [rdi+2], 0x81
        add     rdi, 3
        call    .symbol
.char:
        mov     rax, [split_text]
        mov     eax, [rax+r12*4]
        and     eax, 0xFFFFFF
        cmp     dword [vt_kind], VK_PLAIN
        je      .plain_chk
        inc     r12d
        cmp     eax, 128
        jb      .byte
        push    rdi                     ; every byte of a character is a symbol
        sub     rsp, 8
        mov     rdi, rsp
        call    utf8_put
        mov     r13, rdi
        sub     r13, rsp
        mov     r11, [rsp]
        add     rsp, 8
        pop     rdi
.wide:
        movzx   eax, r11b
        shr     r11, 8
        call    .put_byte
        dec     r13d
        jnz     .wide
        jmp     .char_done
.byte:
        call    .put_byte
        jmp     .char_done
.plain_chk:
        cmp     dword [space_always], 0
        je      .plain_inc
        cmp     ebp, 10
        je      .plain_inc
        test    ebx, ebx
        jz      .plain_inc
        cmp     eax, ' '
        je      .mm_split
        cmp     eax, 0x2581
        jne     .plain_inc
.mm_split:
        ; finish the sub-word before this escaped space and start a new one
        push    rax
        mov     edi, ebx
        call    join_symbols
        pop     rax
        mov     rdi, [tk_esc]
        xor     ebx, ebx
.plain_inc:
        inc     r12d
.plain:
        cmp     dword [esc_ws], 0
        je      .plain_raw
        mov     ecx, 0x2581
        cmp     eax, ' '
        cmove   eax, ecx
.plain_raw:
        mov     r13, rdi
        call    utf8_put
        call    .symbol
.char_done:
        mov     rdx, [split_cut]
        cmp     byte [rdx+r12], 0
        je      .char

        ; words that are not looked at any further
        mov     rax, [split_rule]
        mov     eax, [rax+RU.flags]
        test    eax, RF_WHOLE
        jnz     .whole
        test    eax, RF_LINES
        jz      .join
        cmp     ebp, 10
        jne     .join
.whole:
        mov     rsi, rdi
        mov     rdi, [tk_esc]
        sub     rsi, rdi
        call    vocab_find
        test    eax, eax
        js      .join
        mov     edi, eax
        call    tok_emit
        jmp     .word
.join:
        mov     edi, ebx
        call    join_symbols
        jmp     .word
.sw_done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.put_byte:                              ; eax = byte; writes it at rdi and makes it a symbol
        lea     rdx, [byte_text]
        mov     eax, [rdx+rax*4]
        mov     r13b, r13b
        push    r13
        mov     r13, rdi
        mov     [rdi], ax
        shr     eax, 16
        add     rdi, rax
        call    .symbol
        pop     r13
        ret
.symbol:                                ; from r13 to rdi
        mov     eax, ebx
        shl     rax, 4
        mov     rcx, r13
        sub     rcx, [tk_esc]
        mov     [r14+rax+SY.off], ecx
        mov     rcx, rdi
        sub     rcx, r13
        mov     [r14+rax+SY.n], ecx
        inc     ebx
        ret

; SentencePiece: the whole text at once.  rdi = text, esi = bytes
scores_encode:
        SAVE    rbx, rbp, r12, r13, r14, r15
        ; spaces are written as U+2581
        mov     r8, [tk_esc]
        xor     ecx, ecx
        cmp     dword [add_space], 0
        je      .escape
        cmp     dword [tk_prev_sp], 0
        je      .escape
        cmp     dword [space_first], 0
        je      .prefix
        test    esi, esi
        jz      .prefix
        cmp     byte [rdi], ' '
        je      .escape
        cmp     esi, 3
        jb      .prefix
        cmp     word [rdi], 0x96E2
        jne     .prefix
        cmp     byte [rdi+2], 0x81
        je      .escape
.prefix:
        mov     dword [r8], 0x8196E2
        add     ecx, 3
.escape:
        test    esi, esi
        jz      .escaped
        mov     al, [rdi]
        inc     rdi
        dec     esi
        cmp     al, ' '
        je      .space
        mov     [r8+rcx], al
        inc     ecx
        jmp     .escape
.space:
        mov     word [r8+rcx], 0x96E2
        mov     byte [r8+rcx+2], 0x81
        add     ecx, 3
        jmp     .escape
.escaped:
        mov     r13d, ecx               ; bytes of escaped text

        ; one symbol per UTF-8 character
        mov     r14, [tk_sym]
        xor     ebx, ebx                ; symbols
        xor     ebp, ebp                ; offset
.split:
        movzx   eax, byte [r8+rbp]
        mov     ecx, 1
        cmp     al, 0xC0
        jb      .have_len
        inc     ecx
        cmp     al, 0xE0
        jb      .have_len
        inc     ecx
        cmp     al, 0xF0
        jb      .have_len
        inc     ecx
.have_len:
        mov     eax, r13d
        sub     eax, ebp
        cmp     ecx, eax
        cmova   ecx, eax
        mov     eax, ebx
        shl     rax, 4
        mov     [r14+rax+SY.off], ebp
        mov     [r14+rax+SY.n], ecx
        add     ebp, ecx
        inc     ebx
        cmp     ebp, r13d
        jb      .split
        mov     edi, ebx
        call    join_symbols
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Joins neighbouring symbols, always the pair that comes first, until there is
; no pair left that may be joined, and writes the tokens.  edi = symbols
join_symbols:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r14, [tk_sym]
        mov     ebx, edi
        mov     rdx, r14                ; every symbol knows its neighbours
        xor     eax, eax
.link:
        lea     ecx, [rax-1]
        mov     [rdx+SY.prev], ecx
        inc     eax
        mov     [rdx+SY.next], eax
        add     rdx, SY_size
        cmp     eax, ebx
        jb      .link
        mov     dword [rdx-SY_size+SY.next], -1

        mov     dword [tk_nheap], 0
        mov     r12d, 1
.seed:
        cmp     r12d, ebx
        jae     .join
        lea     edi, [r12-1]
        mov     esi, r12d
        call    pair_push
        inc     r12d
        jmp     .seed

.join:
        cmp     dword [tk_nheap], 0
        je      .joined
        call    heap_pop                ; -> rax = key, edx = right, ecx = size
        not     eax                     ; left
        mov     ebx, eax
        shl     rax, 4
        lea     r12, [r14+rax]          ; left symbol
        mov     eax, edx
        shl     rax, 4
        lea     r15, [r14+rax]          ; right symbol
        mov     eax, [r12+SY.n]
        test    eax, eax
        jz      .join
        mov     edx, [r15+SY.n]
        test    edx, edx
        jz      .join
        add     eax, edx
        cmp     eax, ecx                ; one of them has grown since
        jne     .join
        mov     [r12+SY.n], eax
        mov     dword [r15+SY.n], 0
        mov     eax, [r15+SY.next]
        mov     [r12+SY.next], eax
        test    eax, eax
        js      .last
        shl     rax, 4
        mov     [r14+rax+SY.prev], ebx
.last:
        mov     edi, [r12+SY.prev]
        mov     esi, ebx
        call    pair_push
        mov     edi, ebx
        mov     esi, [r12+SY.next]
        call    pair_push
        jmp     .join

.joined:
        xor     ebx, ebx
.out:
        mov     eax, ebx
        shl     rax, 4
        lea     r12, [r14+rax]
        mov     edi, [r12+SY.off]
        add     rdi, [tk_esc]
        mov     esi, [r12+SY.n]
        call    vocab_find
        test    eax, eax
        js      .as_bytes
        mov     edi, eax
        call    tok_emit
        jmp     .out_next
.as_bytes:
        cmp     dword [vt_kind], VK_PLAIN
        jne     .as_bytes_fb
        mov     rax, [split_rule]
        test    dword [rax+RU.flags], RF_SOPRANO
        jz      .as_bytes_fb
        mov     edi, [tok_unk]
        test    edi, edi
        js      .out_next
        call    tok_emit
        jmp     .out_next
.as_bytes_fb:
        mov     r15d, [r12+SY.n]
        mov     ebp, [r12+SY.off]
        add     rbp, [tk_esc]
.one_byte:
        movzx   eax, byte [rbp]
        lea     rdx, [byte_tok]
        mov     edi, [rdx+rax*4]
        test    edi, edi
        js      .no_token
        call    tok_emit
.no_token:
        inc     rbp
        dec     r15d
        jnz     .one_byte
.out_next:
        mov     ebx, [r12+SY.next]
        test    ebx, ebx
        jns     .out
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; If the symbols edi and esi may be joined, the pair goes on the heap.
; Heap entry: qword key = score (made comparable as an integer) or not rank,
;             below it: not left,  dword right, dword bytes of both.
; Biggest key first, so the best pair wins and of equal ones the leftmost.
pair_push:
        test    edi, edi
        js      .ret
        test    esi, esi
        js      .ret
        SAVE    rbx, r12, r13
        mov     ebx, edi
        mov     r12d, esi
        mov     rdx, [tk_sym]
        mov     eax, edi
        shl     rax, 4
        mov     edi, [rdx+rax+SY.off]
        mov     r13d, [rdx+rax+SY.n]
        mov     eax, esi
        shl     rax, 4
        mov     esi, r13d
        add     r13d, [rdx+rax+SY.n]
        add     rdi, [tk_esc]
        cmp     dword [vt_kind], VK_SCORES
        je      .score

        mov     rax, 0xCBF29CE484222325 ; the rank of "left right"
        call    hash_more
        xor     rax, ' '
        imul    rax, r8
        add     rdi, rsi
        neg     esi
        add     esi, r13d
        call    hash_more
        call    hash_end
        cmp     rax, 1
        adc     rax, 0
        mov     r8, [mg_tab]
        mov     ecx, eax
.probe:
        and     ecx, [mg_mask]
        mov     edx, ecx
        shl     rdx, 4
        cmp     [r8+rdx], rax
        je      .rank
        cmp     qword [r8+rdx], 0
        je      .no
        inc     ecx
        jmp     .probe
.rank:
        mov     eax, [r8+rdx+8]
        not     eax
        jmp     .key

.score:
        mov     esi, r13d
        call    vocab_find
        test    eax, eax
        js      .no
        mov     rdx, [vt_score]
        mov     eax, [rdx+rax*4]
        test    eax, eax
        js      .negative
        or      eax, 0x80000000
        jmp     .key
.negative:
        not     eax
.key:
        shl     rax, 32
        not     ebx
        or      rax, rbx                ; writing ebx cleared the upper half
        ; push
        mov     r8, [tk_heap]
        mov     ecx, [tk_nheap]
        inc     dword [tk_nheap]
.up:
        test    ecx, ecx
        jz      .place
        lea     edx, [rcx-1]
        shr     edx, 1                  ; parent
        mov     r9d, edx
        shl     r9, 4
        cmp     [r8+r9], rax
        jae     .place
        movups  xmm0, [r8+r9]
        mov     r10d, ecx
        shl     r10, 4
        movups  [r8+r10], xmm0
        mov     ecx, edx
        jmp     .up
.place:
        shl     rcx, 4
        mov     [r8+rcx], rax
        mov     [r8+rcx+8], r12d
        mov     [r8+rcx+12], r13d
.no:
        RESTORE rbx, r12, r13
.ret:
        ret

heap_pop:                               ; -> rax = key, edx = right, ecx = bytes
        mov     r8, [tk_heap]
        mov     r9d, [tk_nheap]
        dec     r9d
        mov     [tk_nheap], r9d
        mov     r10d, r9d
        shl     r10, 4
        movups  xmm1, [r8]              ; the best
        movups  xmm0, [r8+r10]          ; the last one takes its place and sinks
        movq    rax, xmm0
        xor     ecx, ecx
.down:
        lea     edx, [rcx*2+1]
        cmp     edx, r9d
        jae     .place
        mov     r10d, edx
        shl     r10, 4
        mov     r11, [r8+r10]
        lea     esi, [rdx+1]
        cmp     esi, r9d
        jae     .smaller
        cmp     r11, [r8+r10+16]
        jae     .smaller
        mov     edx, esi
        add     r10, 16
        mov     r11, [r8+r10]
.smaller:
        cmp     rax, r11
        jae     .place
        movups  xmm2, [r8+r10]
        shl     rcx, 4
        movups  [r8+rcx], xmm2
        mov     ecx, edx
        jmp     .down
.place:
        shl     rcx, 4
        movups  [r8+rcx], xmm0
        movq    rax, xmm1
        psrldq  xmm1, 8
        movq    rdx, xmm1
        mov     rcx, rdx
        shr     rcx, 32
        mov     edx, edx
        ret

; ---- tokens to text --------------------------------------------------

tok_piece:                              ; edi = token -> rax = its text, edx = bytes (0 for control tokens)
        lea     rax, [piece_buf]
piece_at:                               ; the same with other room for the text: rax = 2048 bytes
        xor     edx, edx
        cmp     edi, [vt_n]
        jae     .ret
        mov     r8, [vt_type]
        mov     ecx, [r8+rdi*4]
        mov     r8, [vt_ptr]
        mov     rsi, [r8+rdi*8]
        mov     r8, [vt_len]
        mov     r9d, [r8+rdi*4]
        cmp     r9d, 2000
        ja      .ret
        cmp     dword [vt_kind], VK_RWKV
        je      .rwkv
        cmp     ecx, TT_BYTE
        je      .byte
        cmp     ecx, TT_NORMAL
        je      .normal
        cmp     ecx, TT_USER
        jne     .ret
        mov     rax, rsi
        mov     edx, r9d
.ret:
        ret
.rwkv:
        cmp     ecx, TT_UNKNOWN
        je      .ret
        cmp     ecx, TT_CONTROL
        je      .ret
        push    rax
        mov     rdi, rsi
        mov     esi, r9d
        mov     rdx, rax
        mov     ecx, 2000
        call    rwkv_unescape
        mov     edx, eax
        pop     rax
        ret
.byte:                                  ; <0xAB>
        cmp     r9d, 6
        jne     .ret
        movzx   ecx, byte [rsi+3]
        call    .value
        mov     r8d, ecx
        shl     r8d, 4
        movzx   ecx, byte [rsi+4]
        call    .value
        or      ecx, r8d
        mov     [rax], cl
        mov     edx, 1
        ret
.value:
        sub     ecx, '0'
        cmp     ecx, 9
        jbe     .ret
        cmp     ecx, 'a' - '0'
        jb      .val_up
        sub     ecx, 'a' - '0' - 10
        ret
.val_up:
        sub     ecx, 'A' - '0' - 10
        ret
.normal:
        test    r9d, r9d
        jz      .ret
        mov     ecx, [vt_kind]
        cmp     ecx, VK_BYTES
        je      .bytes
        cmp     ecx, VK_PLAMO2
        je      .verbatim
        cmp     ecx, VK_PLAMO3
        je      .verbatim
        cmp     ecx, VK_PLAIN
        jne     .char
        mov     rcx, [split_rule]
        test    dword [rcx+RU.flags], RF_SOPRANO
        jnz     .verbatim
        jmp     .char
.verbatim:
        mov     rax, rsi
        mov     edx, r9d
        ret
.char:                                  ; U+2581 back to a space
        cmp     r9d, 3
        jb      .copy
        cmp     word [rsi], 0x96E2
        jne     .copy
        cmp     byte [rsi+2], 0x81
        jne     .copy
        mov     byte [rax+rdx], ' '
        inc     edx
        add     rsi, 3
        sub     r9d, 3
        jnz     .char
        ret
.copy:
        mov     cl, [rsi]
        mov     [rax+rdx], cl
        inc     edx
        inc     rsi
        dec     r9d
        jnz     .char
        ret
.bytes:                                 ; every character stands for a byte
        SAVE    rbx, rbp, r12
        lea     r12, [rsi+r9]
        mov     rbp, rax
        mov     rbx, rax
.next_byte:
        mov     rdx, r12
        mov     rdi, rsi
        call    utf8_next
        cmp     eax, CODES_MAX
        jae     .as_it_is
        lea     rdx, [code_byte]
        movsx   eax, word [rdx+rax*2]
        test    eax, eax
        js      .as_it_is
        mov     [rbx], al
        inc     rbx
        jmp     .byte_done
.as_it_is:                              ; no byte is written like this
        mov     al, [rdi]
        mov     [rbx], al
        inc     rbx
        inc     rdi
        cmp     rdi, rsi
        jb      .as_it_is
.byte_done:
        cmp     rsi, r12
        jb      .next_byte
        mov     rax, rbp
        mov     rdx, rbx
        sub     rdx, rbp
        RESTORE rbx, rbp, r12
        ret

; A character can be spread over several tokens.  This passes on only whole
; UTF-8 characters and keeps the beginning of an unfinished one.
; rdi = new bytes, esi = how many -> rax = text ready to show, edx = bytes
; The text is valid until the next call.
stream_text:
        SAVE    rbx, r12
        lea     r8, [st_buf]
        ; what was held back last time sits at the start of the buffer
        mov     ecx, [st_len]
        cmp     esi, 2000
        jbe     .fits
        mov     esi, 2000
.fits:
        mov     r9d, esi
        mov     rsi, rdi
        lea     rdi, [r8+rcx]
        lea     ebx, [rcx+r9]           ; total
        mov     ecx, r9d
        rep     movsb
        ; look for an unfinished character in the last 3 bytes
        mov     edx, ebx                ; bytes to show
        xor     ecx, ecx
.back:
        inc     ecx
        cmp     ecx, 3
        ja      .whole
        cmp     ecx, ebx
        ja      .whole
        mov     eax, ebx
        sub     eax, ecx
        movzx   eax, byte [r8+rax]
        cmp     al, 0x80
        jb      .whole                  ; plain ASCII
        cmp     al, 0xC0
        jb      .back                   ; a continuation byte
        mov     r10d, 2
        cmp     al, 0xE0
        jb      .needs
        inc     r10d
        cmp     al, 0xF0
        jb      .needs
        inc     r10d
.needs:
        cmp     ecx, r10d
        jae     .whole
        sub     edx, ecx                ; hold these back
.whole:
        ; copy the text to show aside, then move the rest to the front
        lea     rdi, [piece_buf]
        mov     rsi, r8
        mov     ecx, edx
        rep     movsb
        mov     ecx, ebx
        sub     ecx, edx
        mov     [st_len], ecx
        mov     rdi, r8
        rep     movsb
        lea     rax, [piece_buf]
        RESTORE rbx, r12
        ret
