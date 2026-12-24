; ======================================================================
; freedom.ssm - runs language models from GGUF files.
; Everything is x86-64 assembly for NASM; no compiler, linker or library.
;
;   nasm -f bin -O2 -I src/ src/main.asm -o bin/freedom.exe         for Windows
;   nasm -f bin -O2 -I src/ -DLINUX src/main.asm -o bin/freedom      for Linux
;   nasm -f bin -O2 -I src/ -DMACOS src/main.asm -o bin/freedom      for macOS
; ======================================================================

        bits    64
        default rel

%define NAME     "freedom.ssm"
%define VERSION  "0.7"
%define HOME_URL "https://github.com/maazi-ahmed/freedom.ssm"

%include "defs.inc"
%include "slots.inc"
%include "parts.inc"
%include "gpu.inc"
%ifdef LINUX
%include "elf64.inc"
        SOURCE  "linux.asm"
        SOURCE  "unix.asm"
%elifdef MACOS
%include "macho64.inc"
        SOURCE  "macos.asm"
        SOURCE  "unix.asm"
%else
%include "pe64.inc"
        SOURCE  "win64.asm"
%endif
        SOURCE  "print.asm"
        SOURCE  "float.asm"
        SOURCE  "math.asm"
        SOURCE  "sample.asm"
        SOURCE  "options.asm"
        SOURCE  "flags.asm"
        SOURCE  "gguf.asm"
        SOURCE  "split.asm"
        SOURCE  "pieces.asm"
        SOURCE  "vocab.asm"
        SOURCE  "json.asm"
        SOURCE  "jinja.asm"
        SOURCE  "jfuncs.asm"
        SOURCE  "request.asm"
        SOURCE  "chat.asm"
        SOURCE  "calls.asm"
        SOURCE  "grammar.asm"
        SOURCE  "schema.asm"
        SOURCE  "shapes.asm"
        SOURCE  "forms.asm"
        SOURCE  "probs.asm"
        SOURCE  "prefill.asm"
        SOURCE  "kernels.asm"
        SOURCE  "grids.asm"
        SOURCE  "threads.asm"
        SOURCE  "model.asm"
        SOURCE  "build.asm"
        SOURCE  "arch.asm"
        SOURCE  "plan.asm"
        SOURCE  "turn.asm"
        SOURCE  "mul.asm"
        SOURCE  "attn.asm"
        SOURCE  "moe.asm"
        SOURCE  "recur.asm"
        SOURCE  "sparse.asm"
        SOURCE  "variants.asm"
        SOURCE  "qwen4.asm"
        SOURCE  "inkling.asm"
        SOURCE  "kimi3.asm"
        SOURCE  "minimax.asm"
        SOURCE  "gemma.asm"
        SOURCE  "encoder.asm"
        SOURCE  "mla.asm"
        SOURCE  "deepseek.asm"
        SOURCE  "large4.asm"
        SOURCE  "hunyuan4.asm"
        SOURCE  "kimi.asm"
        SOURCE  "nemochonk.asm"
        SOURCE  "hyper.asm"
        SOURCE  "deepseek4.asm"
        SOURCE  "engram.asm"
        SOURCE  "deepseek41.asm"
        SOURCE  "steer.asm"
        SOURCE  "gemma3n.asm"
        SOURCE  "mamba.asm"
        SOURCE  "plamo2.asm"
        SOURCE  "rwkv.asm"
        SOURCE  "chameleon.asm"
        SOURCE  "hrm.asm"
        SOURCE  "graniteswitch.asm"
        SOURCE  "metis.asm"
        SOURCE  "diffuse.asm"
        SOURCE  "t5.asm"
        SOURCE  "zaya1.asm"
        SOURCE  "engine.asm"
        SOURCE  "load.asm"
        SOURCE  "http.asm"
        SOURCE  "sha256.asm"
        SOURCE  "hub.asm"
        SOURCE  "server.asm"
        SOURCE  "apis.asm"
        SOURCE  "embed.asm"
        SOURCE  "vulkan.asm"
        SOURCE  "spirv.asm"
        SOURCE  "shaders.asm"
        SOURCE  "offload.asm"
        SOURCE  "devices.asm"
        SOURCE  "meters.asm"
        SOURCE  "infill.asm"
        SOURCE  "lora.asm"
        SOURCE  "keep.asm"
        SOURCE  "batch.asm"
        SOURCE  "seats.asm"
        SOURCE  "net.asm"
        SOURCE  "worker.asm"
        SOURCE  "many.asm"
        SOURCE  "tape.asm"
        SOURCE  "draft.asm"
        SOURCE  "command.asm"

TOKENS_MAX      equ CTX_MAX
TIMES_MAX       equ 4096

section .bss
        alignb  8
time_prompt     resq 1                  ; microseconds
time_reply      resq 1
reply_since     resq 1                  ; when the reply began
eval_tell       resq 1                  ; called after every batch with: tokens read, of how many
token_tell      resq 1                  ; called after every token of a reply
count_prompt    resd 1
count_reply     resd 1
count_thoughts  resd 1                  ; how many of them were thoughts
one_token       resd 1
bench_read      resd 1                  ; tokens read until then
bench_since     resq 1                  ; when the last batch was done
bench_n         resd 1
bench_times     resd TIMES_MAX          ; microseconds per token, sorted
line_buf        resb 65536
tokens          resd TOKENS_MAX

section CODE

start:
        and     rsp, -16
        cld
        call    plat_init
        call    plat_args
        call    read_options
        lea     rax, [cache_room]
        mov     [cache_ids], rax
        cmp     dword [opt_help], 0
        jne     .help
        cmp     dword [opt_version], 0
        jne     .version
        call    split_init
        cmp     qword [opt_render], 0
        jne     render_file
        cmp     qword [opt_replies], 0
        jne     replies_file
        call    gpu_prepare
        call    cpu_detect
        call    grids_make
        cmp     qword [opt_choose], 0
        jne     sample_test
        call    hub_init
        jmp     command
.help:
        lea     rdi, [help_text]
        mov     esi, help_end - help_text
        call    out_str
        jmp     .end
.version:
        PRINT   NAME, " ", VERSION, 10, "MIT License.  The tables of the weight types IQ1 to IQ3 are those of ggml, (c) 2023-2026 The ggml authors, MIT License.", 10
        jmp     .end
.end:
        xor     edi, edi
        jmp     plat_exit

show_model:                             ; a line about it, not mixed with the replies
        call    log_on
        call    model_describe
        call    gpu_say
        jmp     log_off

; ---- running the model -----------------------------------------------

; rdi = tokens, esi = how many, edx = 1 when the scores after them are wanted.
; -> eax = 0 when they do not fit into the context any more
eval_tokens:
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     ebx, esi
        mov     r14d, esi
        mov     r13d, edx
        mov     eax, [n_past]
        add     eax, ebx
        xor     ecx, ecx
        cmp     eax, [n_ctx]
        ja      .ret
.next:
        test    ebx, ebx
        jz      .good
        mov     esi, [n_batch]
        cmp     esi, ebx
        cmova   esi, ebx
        sub     ebx, esi
        mov     rdi, r12
        lea     r12, [r12+rsi*4]
        xor     edx, edx
        test    ebx, ebx
        jnz     .more
        mov     edx, r13d               ; only the last batch has to give scores
.more:
        call    decode
        mov     rax, [eval_tell]
        test    rax, rax
        jz      .told
        mov     edi, r14d
        sub     edi, ebx
        mov     esi, r14d
        call    rax
.told:
        cmp     dword [stop_flag], 0
        je      .next
.good:
        mov     ecx, 1
.ret:
        mov     eax, ecx
        RESTORE rbx, r12, r13, r14
        ret

GEN_END         equ 0                   ; why a reply is over: the model ended it
GEN_LIMIT       equ 1                   ; --max-tokens
GEN_FULL        equ 2                   ; no room left in the context
GEN_STOP        equ 3                   ; the user does not want more

; Writes the reply to the text in the cache; reply_feed gets it piece by piece.
; -> eax = GEN_*
generate:
        SAVE    rbx, r12, r13
        xor     r13d, r13d
        mov     dword [st_len], 0
        mov     dword [count_reply], 0
        mov     dword [count_thoughts], 0
        call    sample_begin
        call    plat_time_us
        mov     r12, rax
        mov     [reply_since], rax
        cmp     dword [choice+SMP.max], 0
        jne     .next
        mov     r13d, GEN_LIMIT
        jmp     .end
.next:
        cmp     dword [stop_flag], 0
        jne     .stop
        call    thoughts_limit
        test    eax, eax
        jns     .chosen
        call    next_token
        test    eax, eax
        js      .full                   ; nothing would fit its grammar
.chosen:
        mov     ebx, eax
        mov     edi, eax
        call    probs_note
        mov     edi, ebx
        call    grammar_accept
        mov     edi, ebx
        call    is_eog
        je      .end
        inc     dword [count_reply]
        cmp     dword [rp_state], RP_THINK
        jne     .no_thought
        inc     dword [count_thoughts]
.no_thought:
        mov     edi, ebx
        call    tok_piece
        test    edx, edx
        jnz     .piece
        cmp     dword [rp_state], RP_PLAIN
        je      .piece
        mov     edi, ebx                ; a control token: does it begin or end the thoughts?
        call    mark_of
.piece:
        mov     rdi, rax
        mov     esi, edx
        call    stream_text
        mov     rdi, rax
        mov     esi, edx
        call    reply_feed
        mov     eax, [n_past]
        cmp     eax, [n_ctx]
        jb      .room
        call    context_shift           ; --context-shift: the oldest tokens are left out
        test    eax, eax
        jz      .full
.room:
        mov     edi, ebx
        call    spec_decode
        mov     rax, [token_tell]
        test    rax, rax
        jz      .told
        call    rax
.told:
        mov     eax, [choice+SMP.max]
        test    eax, eax
        js      .next
        cmp     [count_reply], eax
        jb      .next
        mov     r13d, GEN_LIMIT
        jmp     .end
.stop:
        mov     r13d, GEN_STOP
        jmp     .end
.full:
        mov     r13d, GEN_FULL
.end:
        call    spec_stop
        call    plat_time_us
        sub     rax, r12
        mov     [time_reply], rax
        mov     eax, r13d
        RESTORE rbx, r12, r13
        ret

show_speed:                             ; "[24 tokens read, 31.2 per second; 120 written, 8.9 per second]"
        call    log_on
        PRINT   "["
        mov     edi, [count_prompt]
        call    out_dec
        PRINT   " tokens read, "
        mov     edi, [count_prompt]
        mov     rsi, [time_prompt]
        call    .rate
        PRINT   " per second; "
        mov     edi, [count_reply]
        call    out_dec
        PRINT   " written, "
        mov     edi, [count_reply]
        mov     rsi, [time_reply]
        call    .rate
        PRINT   " per second"
        mov     edi, [spec_all]
        test    edi, edi
        jz      .no_guesses
        PRINT   "; "
        mov     edi, [spec_good]
        call    out_dec
        PRINT   " of "
        mov     edi, [spec_all]
        call    out_dec
        PRINT   " guesses were right"
.no_guesses:
        PRINT   "]", 10
        jmp     log_off
.rate:
        cvtsi2sd xmm0, rdi
        mulsd   xmm0, [d_1e6]
        test    rsi, rsi
        jnz     .divide
        inc     rsi
.divide:
        cvtsi2sd xmm1, rsi
        divsd   xmm0, xmm1
        mov     edi, 1
        jmp     out_fix

section .rdata
        align   8, db 0
d_1e6:          dq 1.0e6
section CODE

; ---- tests and measurements ------------------------------------------

; --tokenize FILE: the numbers of its tokens in a line; texts with a zero byte
; between them get a line each.  --detokenize FILE is the way back
show_tokens:
        mov     rdi, [opt_tokenize]
        test    rdi, rdi
        jz      show_text
        call    plat_map_file
        test    rax, rax
        jnz     .open
        DIE     "cannot read the text file"
.open:
        mov     r12, rax
        lea     r13, [rax+rdx]
        lea     rdi, [rdx+rdx*2+4]      ; a byte that is no text becomes a character of three
        shl     rdi, 2
        call    plat_alloc
        mov     r14, rax
.text:
        mov     r15, r12                ; one text: up to a zero byte or the end
.length:
        cmp     r12, r13
        jae     .ends
        cmp     byte [r12], 0
        je      .ends
        inc     r12
        jmp     .length
.ends:
        mov     rdi, r15
        mov     rsi, r12
        sub     rsi, r15
        mov     rdx, r14
        lea     rcx, [rsi+rsi*2+1]
        mov     r8d, [opt_special]
        call    tok_encode
        mov     ebp, eax
        xor     ebx, ebx
.next:
        cmp     ebx, ebp
        jge     .line
        test    ebx, ebx
        jz      .number
        PRINT   " "
.number:
        mov     edi, [r14+rbx*4]
        call    out_dec
        inc     ebx
        jmp     .next
.line:
        PRINT   10
        inc     r12                     ; past the zero byte
        cmp     r12, r13
        jb      .text
        xor     edi, edi
        jmp     plat_exit

show_text:
        mov     rdi, [opt_detokenize]
        call    plat_map_file
        test    rax, rax
        jnz     .open
        DIE     "cannot read the file with the token numbers"
.open:
        mov     r12, rax
        lea     r13, [rax+rdx]
.next:
        mov     rdi, r12
        mov     rsi, r13
        call    next_number
        mov     r12, rdi
        test    eax, eax
        js      .end
        mov     edi, eax
        call    tok_piece
        mov     rdi, rax
        mov     esi, edx
        call    out_str
        jmp     .next
.end:
        xor     edi, edi
        jmp     plat_exit

next_number:                            ; rdi = text, rsi = its end -> eax = number, -1 = none; rdi moves on
        cmp     rdi, rsi
        jae     .none
        movzx   eax, byte [rdi]
        inc     rdi
        sub     eax, '0'
        cmp     eax, 9
        ja      next_number
.digit:
        cmp     rdi, rsi
        jae     .ret
        movzx   ecx, byte [rdi]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .ret
        imul    eax, eax, 10
        add     eax, ecx
        inc     rdi
        jmp     .digit
.none:
        mov     eax, -1
.ret:
        ret

show_vocab:                             ; a file with nothing but a vocabulary
        PRINT   "this file holds only a vocabulary", 10
show_ends:                              ; the tokens that end a reply
        mov     edi, [vt_n]
        call    out_dec
        PRINT   " tokens; a reply ends at"
        xor     ebx, ebx
.next:
        cmp     ebx, [eog_count]
        jae     .end
        PRINT   " "
        lea     rax, [eog_ids]
        mov     r12d, [rax+rbx*4]
        mov     edi, r12d
        call    out_dec
        PRINT   " "
        mov     rax, [vt_ptr]
        mov     rdi, [rax+r12*8]
        mov     rax, [vt_len]
        mov     esi, [rax+r12*4]
        call    out_str
        inc     ebx
        jmp     .next
.end:
        PRINT   10
        xor     edi, edi
        jmp     plat_exit

; rdi = path, rsi = data, rdx = bytes, ecx = 0: a new file, else add to its end
; -> eax = 1 when written
save_file:
        SAVE    rbx, r12, r13
        mov     r12, rsi
        mov     r13, rdx
        mov     esi, ecx
        call    plat_open_write
        cmp     rax, -1
        je      .fail
        mov     rbx, rax
        mov     rdi, rax
        mov     rsi, r12
        mov     rdx, r13
        call    plat_write_file
        mov     r12d, eax
        mov     rdi, rbx
        call    plat_close
        mov     eax, r12d
        jmp     .ret
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

; --ids FILE --dump FILE: the file holds token numbers as text; the scores
; after every one of them are written as floats, a row of the vocabulary each.
test_logits:
        mov     rdi, [opt_ids]
        call    plat_map_file
        test    rax, rax
        jnz     .open
        DIE     "cannot read the file with the token numbers"
.open:
        mov     r12, rax
        lea     r13, [rax+rdx]
        xor     ebx, ebx
.number:
        cmp     ebx, [n_ctx]
        jae     .read
        mov     rdi, r12
        mov     rsi, r13
        call    next_number
        mov     r12, rdi
        test    eax, eax
        js      .read
        cmp     eax, [hp_vocab]
        jae     .number
        lea     rdx, [tokens]
        mov     [rdx+rbx*4], eax
        inc     ebx
        jmp     .number
.read:
        cmp     dword [opt_embed], 0
        jne     embed_test
        cmp     dword [opt_seats_test], 0
        jne     batch_test
        call    seq_ids
        xor     r12d, r12d              ; tokens done
        xor     r13d, r13d              ; append after the first batch
.batch:
        mov     esi, ebx
        sub     esi, r12d
        jz      .end
        cmp     dword [opt_keep_test], 0
        je      .go_on
        push    rsi
        push    rsi
        call    keep_test
        pop     rsi
        pop     rsi
.go_on:
        cmp     esi, [n_batch]
        cmova   esi, [n_batch]
        lea     rdi, [tokens]
        lea     rdi, [rdi+r12*4]
        add     r12d, esi
        mov     edx, 1
        call    decode
        mov     rdi, [opt_dump]
        test    rdi, rdi
        jz      .batch
        xor     r14d, r14d              ; column
.column:
        mov     rdi, [opt_dump]
        mov     esi, [bufs + B_L*BF_size + BF.stride]
        imul    rsi, r14
        add     rsi, [logits]
        mov     edx, [hp_vocab]
        shl     rdx, 2
        mov     ecx, r13d
        call    save_file
        inc     r13d
        test    eax, eax
        jz      .cannot
        inc     r14d
        cmp     r14d, [d_n]
        jb      .column
        jmp     .batch
.cannot:
        DIE     "cannot write the file for the scores"
.end:
        xor     edi, edi
        jmp     plat_exit

; --bench: reads --read tokens (128), then writes -n (32)
bench:
        call    log_on
        mov     edi, [n_threads]
        call    out_dec
        PRINT   " threads, "
        cmp     dword [cpu_level], 2
        jne     .old
        PRINT   "AVX2 code", 10
        jmp     .named
.old:
        PRINT   "SSSE3 code", 10
.named:
        call    log_off
        mov     ecx, [opt_read]
        cmp     ecx, [n_ctx]
        jbe     .read_ok
        mov     ecx, [n_ctx]
        mov     [opt_read], ecx
.read_ok:
        cmp     dword [choice+SMP.max], 0
        jge     .write_ok
        mov     dword [choice+SMP.max], 32
.write_ok:
        cmp     dword [choice+SMP.max], TIMES_MAX
        jbe     .times_ok
        mov     dword [choice+SMP.max], TIMES_MAX
.times_ok:
        lea     rdi, [tokens]
        mov     eax, 1000
        mov     ecx, TOKENS_MAX
.fill:
        mov     [rdi], eax
        add     rdi, 4
        add     eax, 37
        cmp     eax, [hp_vocab]
        jb      .fill_next
        mov     eax, 37
        cmp     eax, [hp_vocab]
        jb      .fill_next
        xor     eax, eax
.fill_next:
        dec     ecx
        jnz     .fill
        mov     ebx, [opt_read]
        call    seq_ids
        ; once to bring the model into memory
        lea     rdi, [tokens]
        mov     esi, 1
        mov     edx, 1
        call    eval_tokens
        mov     dword [n_past], 0
        lea     rax, [bench_batch]
        mov     [eval_tell], rax
        call    plat_time_us
        mov     [bench_since], rax
        mov     rbx, rax
        lea     rdi, [tokens]
        mov     esi, [opt_read]
        mov     [count_prompt], esi
        mov     edx, 1
        call    eval_tokens
        call    plat_time_us
        sub     rax, rbx
        mov     [time_prompt], rax
        mov     qword [eval_tell], 0
  %ifdef PROFILE
        call    prof_show
  %endif
        call    log_on
        PRINT   "[per token read:    "
        call    bench_show
        call    times_show
        xor     r12d, r12d
        xor     r13d, r13d              ; all together
.write:
        cmp     r12d, [choice+SMP.max]
        jae     .written
        call    plat_time_us
        mov     rbx, rax
        lea     rdi, [tokens]
        mov     esi, 1
        mov     edx, 1
        call    eval_tokens
        call    plat_time_us
        sub     rax, rbx
        add     r13, rax
        call    bench_add
        inc     r12d
        jmp     .write
.written:
        mov     [count_reply], r12d
        mov     [time_reply], r13
        call    log_on
        PRINT   "[per token written: "
        call    bench_show
        call    times_show
        call    show_speed
        xor     edi, edi
        jmp     plat_exit

bench_batch:                            ; after every batch: edi = tokens read
        SAVE    rbx
        mov     ebx, edi
        call    plat_time_us
        mov     rcx, rax
        xchg    rcx, [bench_since]
        sub     rax, rcx
        mov     ecx, ebx
        xchg    ecx, [bench_read]
        sub     ebx, ecx
        xor     edx, edx
        div     rbx
        call    bench_add
        RESTORE rbx
        ret

bench_add:                              ; eax = microseconds, goes to its place among the earlier ones
        lea     rdx, [bench_times]
        mov     ecx, [bench_n]
        cmp     ecx, TIMES_MAX
        jae     .ret
        inc     dword [bench_n]
.sort:
        test    ecx, ecx
        jz      .place
        mov     esi, [rdx+rcx*4-4]
        cmp     esi, eax
        jbe     .place
        mov     [rdx+rcx*4], esi
        dec     ecx
        jmp     .sort
.place:
        mov     [rdx+rcx*4], eax
.ret:
        ret

bench_show:                             ; "median 28.1 ms, best 26.9 ms]"; forgets the times
        PRINT   "median "
        mov     eax, [bench_n]
        shr     eax, 1
        lea     rdx, [bench_times]
        mov     edi, [rdx+rax*4]
        call    .ms
        PRINT   " ms, best "
        mov     edi, [bench_times]
        call    .ms
        PRINT   " ms]", 10
        xor     eax, eax
        mov     [bench_n], eax
        mov     [bench_times], eax
        jmp     log_off
.ms:
        cvtsi2sd xmm0, rdi
        divsd   xmm0, [d_1e3]
        mov     edi, 1
        jmp     out_fix

section .rdata
        align   8, db 0
d_1e3:          dq 1.0e3
section CODE

; ---- ends of the sections, for the headers -----------------------------
        CODE_ENDS
text_end:
section .rdata
rdata_end:
section .data
        align   FILE_ALIGN, db 0
data_end:
section .bss
        alignb  64
bss_end:
section .mbss
        alignb  64
mbss_end:
