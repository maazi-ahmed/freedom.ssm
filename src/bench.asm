; ======================================================================
; bench.asm - "freedom bench": how fast a model reads and writes, as
; llama-bench measures it.  -p, -n, -ngl, -t and -b take several values
; with commas between them, -r says how often each test runs, --output
; md, csv, json or jsonl how the table looks.
; ======================================================================

BL_MOST         equ 16                  ; values of one list
BL_TEXT         equ 8                   ; bytes of a value of -ngl ("auto")
BR_MOST         equ 100                 ; repetitions

BO_MD           equ 0
BO_CSV          equ 1
BO_JSON         equ 2
BO_JSONL        equ 3

section .bss
        alignb  8
bl_predict      resq 1                  ; -n as it was written, 0 = not at all
bl_threads      resq 1                  ; -t
bl_batch        resq 1                  ; -b
bl_prompt       resq 1                  ; -p (filled from opt_prompt)
bn_path         resq 1
bn_id           resq 1
bn_ngl          resq 1                  ; the list of -ngl, 0 = not said
bn_p            resd BL_MOST
bn_n            resd BL_MOST
bn_t            resd BL_MOST
bn_b            resd BL_MOST
bn_np           resd 1                  ; how many of each
bn_nn           resd 1
bn_nt           resd 1
bn_nb           resd 1
bn_ngl_text     resb BL_TEXT
bn_reps         resd 1
bn_form         resd 1
bn_rows         resd 1                  ; rows that are written
bn_times        resq BR_MOST            ; microseconds of each repetition
bn_tokens       resd 1                  ; of the test that runs
bn_np_now       resd 1                  ; n_prompt and n_gen of its row
bn_ng_now       resd 1
bn_mean         resq 1                  ; tokens a second
bn_sd           resq 1
bn_ns           resq 1                  ; nanoseconds of the whole test
bn_ns_sd        resq 1
bn_cell         resd 1                  ; where the cell of a table began
section CODE

; -n, -t, -b: a number, or for bench several of them; rdi = the text
predict_option:
        lea     rsi, [bl_predict]
        lea     rdx, [opt_sp+SMP.max]
        jmp     list_option
threads_option:
        lea     rsi, [bl_threads]
        lea     rdx, [opt_threads]
        jmp     list_option
batch_option:
        lea     rsi, [bl_batch]
        lea     rdx, [opt_batch]
list_option:
        mov     [rsi], rdi
        SAVE    rbx, r12
        mov     rbx, rdx
        xor     r12d, r12d
        cmp     byte [rdi], '-'
        jne     .number
        inc     rdi
        inc     r12d
.number:
        call    parse_dec
        test    edx, edx
        jz      .bad
        cmp     byte [rdi], 0
        je      .end
        cmp     byte [rdi], ','         ; (only bench reads the rest)
        jne     .bad
        cmp     dword [opt_bench], 0
        je      .bad
.end:
        test    r12d, r12d
        jz      .store
        neg     rax
.store:
        mov     [rbx], eax
        RESTORE rbx, r12
        ret
.bad:
        DIE     "a number was expected behind -n, -t or -b (several with commas only for freedom bench)"

; rsi = a list of numbers or 0, rdi = where they go, edx = the one if there is no list -> eax = how many
numbers:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        xor     r13d, r13d
        test    rsi, rsi
        jz      .one
.next:
        cmp     r13d, BL_MOST
        jae     .done
        mov     rdi, r12
        call    parse_dec
        test    edx, edx
        jz      .bad
        mov     [rbx+r13*4], eax
        inc     r13d
        mov     r12, rdi
        cmp     byte [r12], 0
        je      .done
        cmp     byte [r12], ','
        jne     .bad
        inc     r12
        jmp     .next
.one:
        mov     [rbx], edx
        mov     r13d, 1
.done:
        mov     eax, r13d
        RESTORE rbx, r12, r13
        ret
.bad:
        DIE     "a number or numbers with commas were expected, like -p 128,512"

largest:                                ; rsi = numbers, ecx = how many -> eax
        xor     eax, eax
.next:
        cmp     eax, [rsi+rcx*4-4]
        cmovl   eax, [rsi+rcx*4-4]
        dec     ecx
        jnz     .next
        ret

; rdi = path of the model, rsi = its name
bench_run:
        mov     [bn_path], rdi
        mov     [bn_id], rsi
        ; what is wanted
        mov     rsi, [opt_prompt]
        lea     rdi, [bn_p]
        mov     edx, [opt_read]
        call    numbers
        mov     [bn_np], eax
        mov     rsi, [bl_predict]
        lea     rdi, [bn_n]
        mov     edx, 128
        call    numbers
        mov     [bn_nn], eax
        mov     edx, [opt_threads]
        test    edx, edx
        jg      .threads_said
        call    plat_cores
        mov     edx, eax
.threads_said:
        mov     rsi, [bl_threads]
        lea     rdi, [bn_t]
        call    numbers
        mov     [bn_nt], eax
        mov     rsi, [bl_batch]
        lea     rdi, [bn_b]
        mov     edx, -1
        call    numbers
        mov     [bn_nb], eax
        mov     rax, [opt_ngl]
        mov     [bn_ngl], rax
        ; -r: how often
        mov     dword [bn_reps], 5
        mov     rdi, [opt_stop]
        test    rdi, rdi
        jz      .reps_said
        call    parse_dec
        test    edx, edx
        jz      .bad_reps
        cmp     eax, 1
        jb      .bad_reps
        cmp     eax, BR_MOST
        ja      .bad_reps
        mov     [bn_reps], eax
.reps_said:
        call    bench_form
        jmp     .form_said
.bad_reps:
        DIE     "-r says for bench how often each test runs, 1 to 100"
.form_said:                             ; a context that holds the longest test
        cmp     dword [opt_ctx], 0
        jg      .context_said
        lea     rsi, [bn_p]
        mov     ecx, [bn_np]
        call    largest
        mov     ebx, eax
        lea     rsi, [bn_n]
        mov     ecx, [bn_nn]
        call    largest
        add     ebx, eax                ; (one test at a time, but with room to spare)
        lea     rsi, [bn_b]
        mov     ecx, [bn_nb]
        call    largest                 ; a batch cannot be larger than the context
        cmp     eax, ebx
        cmovb   eax, ebx
        add     eax, 8
        mov     [opt_ctx], eax
.context_said:
        ; the threads: as many are started as the largest test takes, the others wait
        lea     rsi, [bn_t]
        mov     ecx, [bn_nt]
        call    largest
        cmp     eax, 256
        jbe     .most_ok
        mov     eax, 256
.most_ok:
        cmp     eax, 1
        jge     .least_ok
        mov     eax, 1
.least_ok:
        mov     [n_threads], eax
        inc     dword [pool_running]
        call    pool_start

        xor     r12d, r12d              ; r12 = where the list of -ngl is
.ngl:
        mov     rsi, [bn_ngl]
        test    rsi, rsi
        jz      .ngl_set
        add     rsi, r12
        lea     rdi, [bn_ngl_text]
        xor     ecx, ecx
.ngl_copy:
        mov     al, [rsi+rcx]
        test    al, al
        jz      .ngl_copied
        cmp     al, ','
        je      .ngl_copied
        cmp     ecx, BL_TEXT - 1
        jae     .ngl_skip
        mov     [rdi+rcx], al
.ngl_skip:
        inc     ecx
        jmp     .ngl_copy
.ngl_copied:
        lea     eax, [rcx]
        cmp     eax, BL_TEXT - 1
        jbe     .ngl_end
        mov     eax, BL_TEXT - 1
.ngl_end:
        mov     byte [rdi+rax], 0
        add     r12d, ecx
        mov     [opt_ngl], rdi
.ngl_set:
        xor     r13d, r13d              ; -t
.t:
        xor     r14d, r14d              ; -b
.b:
        lea     rax, [bn_t]
        mov     eax, [rax+r13*4]
        cmp     eax, 256
        jbe     .t_most
        mov     eax, 256
.t_most:
        cmp     eax, 1
        jge     .t_least
        mov     eax, 1
.t_least:
        mov     [n_threads], eax
        lea     rax, [bn_b]
        mov     eax, [rax+r14*4]
        mov     [opt_batch], eax
        mov     rdi, [bn_path]
        mov     rsi, [bn_id]
        call    model_open
        call    must_write
        cmp     dword [bn_rows], 0
        jne     .said
        call    show_model
.said:
        call    bench_fill
        lea     rdi, [tokens]           ; once to bring the model into memory
        mov     esi, 1
        mov     edx, 1
        call    eval_tokens

        xor     r15d, r15d              ; -p
.p:
        lea     rax, [bn_p]
        mov     edi, [rax+r15*4]
        mov     esi, 0
        call    bench_test
        inc     r15d
        cmp     r15d, [bn_np]
        jb      .p
        xor     r15d, r15d              ; -n
.n:
        lea     rax, [bn_n]
        mov     esi, [rax+r15*4]
        xor     edi, edi
        call    bench_test
        inc     r15d
        cmp     r15d, [bn_nn]
        jb      .n

        inc     r14d
        cmp     r14d, [bn_nb]
        jb      .b
        inc     r13d
        cmp     r13d, [bn_nt]
        jb      .t
        mov     rax, [bn_ngl]           ; the next value of -ngl
        test    rax, rax
        jz      .end
        cmp     byte [rax+r12], ','
        jne     .end
        inc     r12d
        jmp     .ngl
.end:
        call    bench_foot
        xor     edi, edi
        jmp     plat_exit

bench_form:                             ; --output
        mov     rdi, [opt_output]
        test    rdi, rdi
        jz      .said
        mov     eax, [rdi]
        cmp     ax, 'md'
        je      .said
        mov     dword [bn_form], BO_CSV
        cmp     eax, 'csv'
        je      .said
        mov     dword [bn_form], BO_JSON
        cmp     eax, 'json'
        jne     .bad
        cmp     byte [rdi+4], 0
        je      .said
        mov     dword [bn_form], BO_JSONL
        cmp     byte [rdi+4], 'l'
        je      .said
.bad:
        DIE     "--output is md, csv, json or jsonl"
.said:
        ret

bench_fill:                             ; tokens[] = some of the vocabulary
        lea     rdi, [tokens]
        mov     eax, 1000
        mov     ecx, TOKENS_MAX
        xor     edx, edx
        div     dword [hp_vocab]
        mov     eax, edx
.fill:
        mov     [rdi], eax
        add     rdi, 4
        add     eax, 37
        xor     edx, edx
        div     dword [hp_vocab]
        mov     eax, edx
        dec     ecx
        jnz     .fill
        ret

; edi = tokens read at once (0: none), esi = tokens written one by one (0: none)
bench_test:
        SAVE    rbx, r12, r13, r14, r15
        mov     r12d, edi
        mov     r13d, esi
        mov     [bn_np_now], edi
        mov     [bn_ng_now], esi
        mov     eax, edi
        or      eax, esi
        jz      .ret
        add     edi, esi
        cmp     edi, [n_ctx]
        ja      .too_long
        xor     ebx, ebx                ; repetition
.rep:
        xor     edi, edi
        call    cache_rewind
        call    plat_time_us
        mov     r14, rax
        test    r12d, r12d
        jz      .write
        lea     rdi, [tokens]
        mov     esi, r12d
        mov     edx, 1
        call    eval_tokens
        jmp     .timed
.write:
        xor     r15d, r15d
.token:
        lea     rdi, [tokens]
        mov     esi, 1
        mov     edx, 1
        call    eval_tokens
        inc     r15d
        cmp     r15d, r13d
        jb      .token
.timed:
        call    plat_time_us
        sub     rax, r14
        cmp     rax, 1
        jge     .some
        mov     eax, 1
.some:
        lea     rdx, [bn_times]
        mov     [rdx+rbx*8], rax
        inc     ebx
        cmp     ebx, [bn_reps]
        jb      .rep
        mov     eax, r12d
        add     eax, r13d
        mov     [bn_tokens], eax
        call    bench_stats
        call    bench_row
        jmp     .ret
.too_long:
        call    log_on
        PRINT   "a test of "
        mov     edi, [bn_tokens]
        mov     edi, r12d
        add     edi, r13d
        call    out_dec
        PRINT   " tokens does not fit into the context of "
        mov     edi, [n_ctx]
        call    out_dec
        PRINT   ", it is left out", 10
        call    log_off
.ret:
        RESTORE rbx, r12, r13, r14, r15
        ret

; mean and deviation of bn_times, as tokens a second and as nanoseconds
bench_stats:
        xorpd   xmm4, xmm4              ; sum of the speeds
        xorpd   xmm5, xmm5              ; and of the times
        lea     rsi, [bn_times]
        xor     ecx, ecx
.sum:
        cvtsi2sd xmm1, qword [rsi+rcx*8]
        addsd   xmm5, xmm1
        cvtsi2sd xmm0, dword [bn_tokens]
        mulsd   xmm0, [m_million]
        divsd   xmm0, xmm1
        addsd   xmm4, xmm0
        inc     ecx
        cmp     ecx, [bn_reps]
        jb      .sum
        cvtsi2sd xmm0, dword [bn_reps]
        divsd   xmm4, xmm0
        divsd   xmm5, xmm0
        movsd   [bn_mean], xmm4
        movapd  xmm0, xmm5
        mulsd   xmm0, [m_thousand]
        movsd   [bn_ns], xmm0
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
        xor     ecx, ecx
.spread:
        cvtsi2sd xmm1, qword [rsi+rcx*8]
        movapd  xmm0, xmm1
        subsd   xmm0, xmm5
        mulsd   xmm0, xmm0
        addsd   xmm3, xmm0
        cvtsi2sd xmm0, dword [bn_tokens]
        mulsd   xmm0, [m_million]
        divsd   xmm0, xmm1
        subsd   xmm0, xmm4
        mulsd   xmm0, xmm0
        addsd   xmm2, xmm0
        inc     ecx
        cmp     ecx, [bn_reps]
        jb      .spread
        mov     eax, [bn_reps]
        dec     eax
        jz      .alone
        cvtsi2sd xmm0, eax
        divsd   xmm2, xmm0
        divsd   xmm3, xmm0
.alone:
        sqrtsd  xmm2, xmm2
        sqrtsd  xmm3, xmm3
        mulsd   xmm3, [m_thousand]
        movsd   [bn_sd], xmm2
        movsd   [bn_ns_sd], xmm3
        ret

; ---- the table -----------------------------------------------------------

; A cell of the markdown table: begin, write, end with the width (less than 0: to the right)
cell_begin:
        mov     eax, [out_len]
        mov     [bn_cell], eax
        ret
cell_end:                               ; edi = width, esi = bytes that take no place
        mov     eax, [out_len]
        sub     eax, [bn_cell]
        sub     eax, esi
        mov     ecx, edi
        test    edi, edi
        jns     .width
        neg     ecx
.width:
        sub     ecx, eax
        jle     .bar
        lea     r8, [out_buf]
        mov     r9d, [bn_cell]
        mov     r10d, [out_len]
        add     [out_len], ecx
        test    edi, edi
        jns     .after
        ; to the right: the text moves over
        lea     rsi, [r8+r10-1]
        lea     rdi, [rsi+rcx]
        mov     edx, ecx
        mov     ecx, r10d
        sub     ecx, r9d
        std
        rep     movsb
        cld
        lea     rdi, [r8+r9]
        mov     ecx, edx
        mov     al, ' '
        rep     stosb
        jmp     .bar
.after:
        lea     rdi, [r8+r10]
        mov     al, ' '
        rep     stosb
.bar:
        PRINT   " | "
        ret

; one cell of the table, its text written by what follows: CELL width [, bytes that take no place]
%macro CELL 1
        mov     edi, %1
        xor     esi, esi
        call    cell_end
        call    cell_begin
%endmacro

backend_say:                            ; where it runs
  %ifdef VULKAN
        cmp     dword [gpu_layers], 0
        je      .cpu
        SAVE    rbx, rbp, r12, r13
        PRINT   "Vulkan: "
        xor     ebp, ebp
.device:
        mov     eax, ebp
        GPU_OF  r12, r13
        test    ebp, ebp
        jz      .first
        PRINT   " + "
.first:
        lea     rdi, [r12+GD.name]
        call    out_z
        inc     ebp
        cmp     ebp, [gpu_used]
        jb      .device
        RESTORE rbx, rbp, r12, r13
        ret
.cpu:
  %endif
        cmp     dword [cpu_level], 2
        jne     .old
        PRINT   "CPU (AVX2)"
        ret
.old:
        PRINT   "CPU"
        ret

gpu_layers_now:                         ; -> rdi
        xor     edi, edi
  %ifdef VULKAN
        mov     edi, [gpu_layers]
  %endif
        ret

model_name_say:                         ; the name in the file, or the file itself
        LSTR    rdi, esi, "general.name"
        call    kv_find
        test    rax, rax
        jz      .path
        cmp     dword [rax+KV.type], GV_STR
        jne     .path
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        jmp     out_quoted
.path:
        mov     rdi, [bn_path]
        call    str_len
        mov     esi, eax
        mov     rdi, [bn_path]
out_quoted:                             ; rdi, esi = a text; what would end it in CSV or JSON is left out
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, esi
.next:
        dec     r12d
        js      .done
        movzx   edi, byte [rbx]
        inc     rbx
        cmp     dil, ' '
        jb      .next
        cmp     dil, '"'
        je      .next
        cmp     dil, '\'
        je      .slash
        cmp     dil, '|'
        je      .next
.put:
        call    out_char
        jmp     .next
.slash:
        mov     edi, '/'
        jmp     .put
.done:
        RESTORE rbx, r12
        ret

bench_row:
        call    out_flush
        cmp     dword [bn_form], BO_CSV
        je      .csv
        cmp     dword [bn_form], BO_JSON
        je      .json
        cmp     dword [bn_form], BO_JSONL
        je      .jsonl
        cmp     dword [bn_rows], 0
        jne     .md_row
        PRINT   "| model                          |       size |   params | backend                  | ngl | threads | n_batch |    test |                t/s |", 10
        PRINT   "|--------------------------------|-----------:|---------:|--------------------------|----:|--------:|--------:|--------:|-------------------:|", 10
.md_row:
        PRINT   "| "
        call    cell_begin
        call    model_name_say
        CELL    30
        cvtsi2sd xmm0, qword [gg_size]
        divsd   xmm0, [d_gib]
        mov     edi, 2
        call    out_fix
        PRINT   " GiB"
        CELL    -10
        call    count_weights
        cvtsi2sd xmm0, rax
        divsd   xmm0, [d_1e9]
        ucomisd xmm0, [m_one]
        jae     .billions
        mulsd   xmm0, [m_thousand]
        mov     edi, 2
        call    out_fix
        PRINT   " M"
        jmp     .params
.billions:
        mov     edi, 2
        call    out_fix
        PRINT   " B"
.params:
        CELL    -8
        call    backend_say
        CELL    24
        call    gpu_layers_now
        call    out_dec
        CELL    -3
        mov     edi, [n_threads]
        call    out_dec
        CELL    -7
        mov     edi, [n_batch]
        call    out_dec
        CELL    -7
        cmp     dword [bn_np_now], 0
        je      .tg
        PRINT   "pp"
        mov     edi, [bn_np_now]
        jmp     .test
.tg:
        PRINT   "tg"
        mov     edi, [bn_ng_now]
.test:
        call    out_dec
        CELL    -7
        movsd   xmm0, [bn_mean]
        mov     edi, 2
        call    out_fix
        PRINT   " ± "
        movsd   xmm0, [bn_sd]
        mov     edi, 2
        call    out_fix
        mov     edi, -18
        mov     esi, 1                  ; (the sign is two bytes and one place)
        call    cell_end
        dec     dword [out_len]
        PRINT   10
        jmp     .done
.csv:
        cmp     dword [bn_rows], 0
        jne     .csv_row
        PRINT   "build,model_type,model_size,model_n_params,backends,n_gpu_layers,n_threads,n_batch,n_prompt,n_gen,avg_ns,stddev_ns,avg_ts,stddev_ts", 10
.csv_row:
        PRINT   '"', NAME, " ", VERSION, '","'
        call    model_name_say
        PRINT   '",'
        mov     rdi, [gg_size]
        call    out_dec
        PRINT   ","
        call    count_weights
        mov     rdi, rax
        call    out_dec
        PRINT   ',"'
        call    backend_say
        PRINT   '",'
        call    gpu_layers_now
        call    out_dec
        PRINT   ","
        mov     edi, [n_threads]
        call    out_dec
        PRINT   ","
        mov     edi, [n_batch]
        call    out_dec
        PRINT   ","
        mov     edi, [bn_np_now]
        call    out_dec
        PRINT   ","
        mov     edi, [bn_ng_now]
        call    out_dec
        PRINT   ","
        movsd   xmm0, [bn_ns]
        xor     edi, edi
        call    out_fix
        PRINT   ","
        movsd   xmm0, [bn_ns_sd]
        xor     edi, edi
        call    out_fix
        PRINT   ","
        movsd   xmm0, [bn_mean]
        mov     edi, 6
        call    out_fix
        PRINT   ","
        movsd   xmm0, [bn_sd]
        mov     edi, 6
        call    out_fix
        PRINT   10
        jmp     .done
.json:
        cmp     dword [bn_rows], 0
        jne     .comma
        PRINT   "[", 10
        jmp     .object
.comma:
        PRINT   ",", 10
        jmp     .object
.jsonl:
.object:
        PRINT   '{"build":"', NAME, " ", VERSION, '","model_type":"'
        call    model_name_say
        PRINT   '","model_size":'
        mov     rdi, [gg_size]
        call    out_dec
        PRINT   ',"model_n_params":'
        call    count_weights
        mov     rdi, rax
        call    out_dec
        PRINT   ',"backends":"'
        call    backend_say
        PRINT   '","n_gpu_layers":'
        call    gpu_layers_now
        call    out_dec
        PRINT   ',"n_threads":'
        mov     edi, [n_threads]
        call    out_dec
        PRINT   ',"n_batch":'
        mov     edi, [n_batch]
        call    out_dec
        PRINT   ',"n_prompt":'
        mov     edi, [bn_np_now]
        call    out_dec
        PRINT   ',"n_gen":'
        mov     edi, [bn_ng_now]
        call    out_dec
        PRINT   ',"avg_ns":'
        movsd   xmm0, [bn_ns]
        xor     edi, edi
        call    out_fix
        PRINT   ',"stddev_ns":'
        movsd   xmm0, [bn_ns_sd]
        xor     edi, edi
        call    out_fix
        PRINT   ',"avg_ts":'
        movsd   xmm0, [bn_mean]
        mov     edi, 6
        call    out_fix
        PRINT   ',"stddev_ts":'
        movsd   xmm0, [bn_sd]
        mov     edi, 6
        call    out_fix
        PRINT   "}"
        cmp     dword [bn_form], BO_JSONL
        jne     .done
        PRINT   10
.done:
        inc     dword [bn_rows]
        jmp     out_flush

bench_foot:
        cmp     dword [bn_form], BO_JSON
        je      .json
        cmp     dword [bn_form], BO_MD
        jne     out_flush
        PRINT   10, "build: ", NAME, " ", VERSION, 10
        jmp     out_flush
.json:
        cmp     dword [bn_rows], 0
        jne     .rows
        PRINT   "["
.rows:
        PRINT   10, "]", 10
        jmp     out_flush

section .rdata
        align   8, db 0
d_gib:          dq 1073741824.0
m_million:      dq 1.0e6
section CODE
