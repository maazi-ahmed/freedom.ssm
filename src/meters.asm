; ======================================================================
; meters.asm - GET /metrics: what the server has done, for Prometheus
; ======================================================================
;
; The names are those of llama-server, and beside them those of vLLM for how long somebody waits
; for the first token and between two tokens: ready-made dashboards know both.

MK_COUNT        equ 0                   ; a number that only grows,
MK_TIME         equ 1                   ;   the same in microseconds, shown as seconds,
MK_NOW          equ 2                   ;   and what a function finds out: xmm0
MK_SPANS        equ 3                   ; SPAN: how many times took how long

SPANS           equ 24
struc SPAN
  .sum          resq 1                  ; microseconds
  .n            resq 1
  .in           resq SPANS              ; how many were not longer than the limit of this place (and longer than that before)
endstruc

section .bss
        alignb  8
mt_prompt_n     resq 1                  ; tokens of prompts that were read,
mt_prompt_us    resq 1                  ;   and how long that took
mt_kept_n       resq 1                  ; those that the cache had
mt_reply_n      resq 1                  ; tokens that were written
mt_reply_us     resq 1
mt_batches      resq 1                  ; batches that were calculated,
mt_busy         resq 1                  ;   and the replies in all of them together
mt_longest      resq 1                  ; the longest text
mt_drafted      resq 1                  ; tokens that were guessed,
mt_accepted     resq 1                  ;   those that were right,
mt_drafts       resq 1                  ;   and how often it was tried
mt_ended        resq 1                  ; replies that the model ended,
mt_cut          resq 1                  ;   that became too long,
mt_left         resq 1                  ;   that nobody waited for any more
mt_seen_prompt_n  resq 1                ; the numbers at the last look, for the speed since then
mt_seen_prompt_us resq 1
mt_seen_reply_n   resq 1
mt_seen_reply_us  resq 1
mt_first        resb SPAN_size          ; from the request to the first token
mt_between      resb SPAN_size          ; from token to token
mt_whole        resb SPAN_size          ; from the request to the end

section .rdata
%macro METER 4                          ; where the number is, MK_*, "name", "what it is"
        dd      %1, %2
        db      %%b - %%a
%%a:    db      %3
%%b:    db      %%d - %%c
%%c:    db      %4
%%d:
%endmacro
meter_table:
        METER   mt_prompt_n,   MK_COUNT, "llamacpp:prompt_tokens_total", "Number of prompt tokens processed, excluding cached tokens"
        METER   mt_kept_n,     MK_COUNT, "llamacpp:prompt_tokens_cached_total", "Number of prompt tokens reused from the cache"
        METER   mt_prompt_us,  MK_TIME,  "llamacpp:prompt_seconds_total", "Total time spent processing prompts"
        METER   mt_reply_n,    MK_COUNT, "llamacpp:tokens_predicted_total", "Number of generation tokens processed"
        METER   mt_reply_us,   MK_TIME,  "llamacpp:tokens_predicted_seconds_total", "Total time spent generating tokens"
        METER   mt_batches,    MK_COUNT, "llamacpp:n_decode_total", "Total number of batches calculated"
        METER   mt_longest,    MK_COUNT, "llamacpp:n_tokens_max", "Largest observed sequence length (prompt + generation)"
        METER   mt_drafted,    MK_COUNT, "llamacpp:spec_decode_num_draft_tokens_total", "Speculative: Total draft tokens generated"
        METER   mt_accepted,   MK_COUNT, "llamacpp:spec_decode_num_accepted_tokens_total", "Speculative: Total draft tokens accepted by the target model"
        METER   mt_drafts,     MK_COUNT, "llamacpp:spec_decode_num_drafts_total", "Speculative: Total speculative decoding verification steps"
        METER   mn_prompt,     MK_NOW,   "llamacpp:prompt_tokens_seconds", "Average prompt throughput in tokens/s"
        METER   mn_reply,      MK_NOW,   "llamacpp:predicted_tokens_seconds", "Average generation throughput in tokens/s"
        METER   mn_running,    MK_NOW,   "llamacpp:requests_processing", "Number of requests processing"
        METER   mn_waiting,    MK_NOW,   "llamacpp:requests_deferred", "Number of requests deferred"
        METER   mn_together,   MK_NOW,   "llamacpp:n_busy_slots_per_decode", "Average number of busy slots per batch"
        METER   mn_running,    MK_NOW,   "vllm:num_requests_running", "Number of requests in model execution batches"
        METER   mn_waiting,    MK_NOW,   "vllm:num_requests_waiting", "Number of requests waiting to be processed"
        METER   mn_filled,     MK_NOW,   "vllm:kv_cache_usage_perc", "KV-cache usage, 1 means 100 percent usage"
        METER   mt_prompt_n,   MK_COUNT, "vllm:prompt_tokens_total", "Number of prefill tokens processed"
        METER   mt_reply_n,    MK_COUNT, "vllm:generation_tokens_total", "Number of generation tokens processed"
        METER   mt_first,      MK_SPANS, "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds"
        METER   mt_between,    MK_SPANS, "vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds"
        METER   mt_whole,      MK_SPANS, "vllm:e2e_request_latency_seconds", "Histogram of end to end request latency in seconds"
        dd      0

span_limits:                            ; microseconds; the last place is for everything longer
        dd      1000, 2500, 5000, 10000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 250000, 500000, 750000
        dd      1000000, 2500000, 5000000, 10000000, 20000000, 40000000, 80000000, 160000000, 640000000
%if ($ - span_limits) / 4 != SPANS - 1
    %error span_limits
%endif
section CODE

span_add:                               ; rdi = SPAN, rax = microseconds
        add     [rdi+SPAN.sum], rax
        inc     qword [rdi+SPAN.n]
        lea     rdx, [span_limits]
        xor     ecx, ecx
.next:
        mov     esi, [rdx+rcx*4]
        cmp     rax, rsi
        jbe     .here
        inc     ecx
        cmp     ecx, SPANS - 1
        jb      .next
.here:
        inc     qword [rdi+SPAN.in+rcx*8]
        ret

meter_token:                            ; after every token of a reply, rax = the time; rax kept
        mov     rcx, rax
        xchg    rcx, [rq_token_at]
        test    rcx, rcx
        jz      .ret
        push    rax
        sub     rax, rcx
        lea     rdi, [mt_between]
        call    span_add
        pop     rax
.ret:
        ret

meter_reply:                            ; a reply is over; with the engine
        mov     eax, [count_prompt]
        add     [mt_prompt_n], rax
        mov     eax, [turn_kept]
        add     [mt_kept_n], rax
        mov     rax, [time_prompt]
        add     [mt_prompt_us], rax
        mov     eax, [count_reply]
        add     [mt_reply_n], rax
        mov     rax, [time_reply]
        add     [mt_reply_us], rax
        mov     eax, [n_past]
        cmp     rax, [mt_longest]
        jbe     .not_longest
        mov     [mt_longest], rax
.not_longest:
        call    nobody_wants
        test    eax, eax
        jnz     .left
        cmp     dword [rq_end], GEN_END
        lea     rcx, [mt_ended]
        lea     rdx, [mt_cut]
        cmovne  rcx, rdx
        inc     qword [rcx]
        mov     rax, [turn_since]
        add     rax, [time_prompt]
        sub     rax, [rbx+CN.came]
        lea     rdi, [mt_first]
        call    span_add
        call    plat_time_us
        sub     rax, [rbx+CN.came]
        lea     rdi, [mt_whole]
        jmp     span_add
.left:
        inc     qword [mt_left]
        ret

; What there is at this moment -> xmm0
mn_prompt:                              ; tokens per second since somebody has looked last
        lea     rcx, [mt_prompt_n]
        lea     rdx, [mt_seen_prompt_n]
        jmp     mn_reply.speed
mn_reply:
        lea     rcx, [mt_reply_n]
        lea     rdx, [mt_seen_reply_n]
.speed:                                 ; rcx = tokens and time, rdx = both at the last look
        xorps   xmm0, xmm0
        mov     rax, [rcx]
        mov     rsi, rax
        xchg    rsi, [rdx]
        sub     rax, rsi
        mov     rdi, [rcx+8]
        mov     rsi, rdi
        xchg    rsi, [rdx+8]
        sub     rdi, rsi
        jz      .ret
        cvtsi2sd xmm0, rax
        mulsd   xmm0, [d_1e6]
        cvtsi2sd xmm1, rdi
        divsd   xmm0, xmm1
.ret:
        ret
mn_together:
        xorps   xmm0, xmm0
        mov     rax, [mt_batches]
        test    rax, rax
        jz      .ret
        cvtsi2sd xmm0, qword [mt_busy]
        cvtsi2sd xmm1, rax
        divsd   xmm0, xmm1
.ret:
        ret
mn_filled:                              ; how much of the room for tokens is taken
        call    regions_filled
        cvtsi2sd xmm0, eax
        mov     eax, [n_ctx]
        mul     dword [seats_n]
        inc     eax
        cvtsi2sd xmm1, eax
        divsd   xmm0, xmm1
        ret
mn_running:
        call    replies_now
        cvtsi2sd xmm0, eax
        ret
mn_waiting:
        call    replies_now
        cvtsi2sd xmm0, edx
        ret

put_meter_head:                         ; r12 = row: its first two lines; kept
        PUT     "# HELP "
        call    .name
        PUT     " "
        movzx   eax, byte [r12+8]
        lea     rdi, [r12+rax+10]
        movzx   esi, byte [rdi-1]
        call    put
        PUT     10, "# TYPE "
        call    .name
        mov     eax, [r12+4]
        cmp     eax, MK_SPANS
        je      .spans
        cmp     eax, MK_NOW
        je      .now
        PUT     " counter", 10
        ret
.now:
        PUT     " gauge", 10
        ret
.spans:
        PUT     " histogram", 10
        ret
.name:
        movzx   esi, byte [r12+8]
        lea     rdi, [r12+9]
        jmp     put

put_seconds:                            ; rdi = microseconds
        cvtsi2sd xmm0, rdi
        divsd   xmm0, [d_1e6]
        ; and on
put_amount:                             ; xmm0 = number, whole ones without a point
        cvttsd2si rdi, xmm0
        cvtsi2sd xmm1, rdi
        ucomisd xmm1, xmm0
        je      put_int
        movq    rdi, xmm0
        jmp     put_float

h_metrics:                              ; GET /metrics
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        lea     rax, [.do]
        call    try
        call    desk_leave
        mov     rsi, rax
        mov     edi, 200
        LSTR    rcx, r8d, "text/plain; version=0.0.4; charset=utf-8"
        jmp     answer
.do:
        SAVE    r12, r13, r14, r15
        SB_BEGIN
        lea     r12, [meter_table]
.next:
        mov     r13d, [r12]
        test    r13d, r13d
        jz      .reasons
        lea     rax, [image_base]
        add     r13, rax
        call    put_meter_head
        cmp     dword [r12+4], MK_SPANS
        je      .spans
        call    put_meter_head.name
        cmp     word [r12+9], 'vl'
        jne     .value
        PUT     '{model_name='
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     '}'
.value:
        PUT     " "
        mov     eax, [r12+4]
        cmp     eax, MK_NOW
        je      .now
        mov     rdi, [r13]
        cmp     eax, MK_TIME
        je      .time
        call    put_int
        jmp     .line
.time:
        call    put_seconds
        jmp     .line
.now:
        call    r13
        call    put_amount
.line:
        PUT     10
.step:
        movzx   eax, byte [r12+8]
        lea     r12, [r12+rax+9]
        movzx   eax, byte [r12]
        lea     r12, [r12+rax+1]
        jmp     .next

.spans:
        xor     r14d, r14d
        xor     r15d, r15d              ; how many up to here
.span:
        call    put_meter_head.name
        PUT     '_bucket{model_name='
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     ',le="'
        cmp     r14d, SPANS - 1
        je      .endless
        lea     rax, [span_limits]
        mov     edi, [rax+r14*4]
        cvtsi2sd xmm0, rdi
        divsd   xmm0, [d_1e6]
        movq    rdi, xmm0
        call    put_float
        jmp     .limit
.endless:
        PUT     '+Inf'
.limit:
        PUT     '"} '
        add     r15, [r13+SPAN.in+r14*8]
        mov     rdi, r15
        call    put_int
        PUT     10
        inc     r14d
        cmp     r14d, SPANS
        jb      .span
        call    put_meter_head.name
        PUT     '_sum{model_name='
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     '} '
        mov     rdi, [r13+SPAN.sum]
        call    put_seconds
        PUT     10
        call    put_meter_head.name
        PUT     '_count{model_name='
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     '} '
        mov     rdi, r15
        call    put_int
        PUT     10
        jmp     .step

.reasons:                               ; why replies were over
        PUT     "# HELP vllm:request_success_total Count of successfully processed requests", 10, \
                "# TYPE vllm:request_success_total counter", 10
        LSTR    rdi, esi, "stop"
        mov     r13, [mt_ended]
        call    .reason
        LSTR    rdi, esi, "length"
        mov     r13, [mt_cut]
        call    .reason
        LSTR    rdi, esi, "abort"
        mov     r13, [mt_left]
        call    .reason
        SB_END
        RESTORE r12, r13, r14, r15
        ret
.reason:
        SAVE    rdi, rsi
        PUT     'vllm:request_success_total{model_name='
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     ',finished_reason="'
        RESTORE rdi, rsi
        call    put
        PUT     '"} '
        mov     rdi, r13
        call    put_int
        PUT     10
        ret
