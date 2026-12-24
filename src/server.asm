; ======================================================================
; server.asm - the chat page, and the interface for programs
; ======================================================================
;
; The addresses and the form of the answers are those of llama-server, and with
; that those of OpenAI: programs that know them work with this one too.
;
;   GET  /                           the page (chat.html is inside the program)
;   POST /v1/chat/completions        a conversation goes on
;   POST /v1/completions             a text goes on
;   POST /v1/messages, /v1/responses other ways to ask, see apis.asm
;   GET  /v1/models                  the models on this computer
;   POST /models/load, /models/unload, /models (download), DELETE /models
;   ...                              see route_table
;
; In this file rbx is always the connection (CN, see http.asm).

section .rdata
page:           incbin "chat.html"
page_end:

route_table:
        ROUTE   'GET ', "/", h_page, R_OPEN
        ROUTE   'GET ', "/index.html", h_page, R_OPEN
        ROUTE   'GET ', "/health", h_health, R_OPEN
        ROUTE   'GET ', "/v1/health", h_health, R_OPEN
        ROUTE   'GET ', "/v1/models", h_models, R_OPEN | R_DESK
        ROUTE   'GET ', "/models", h_models, R_OPEN | R_DESK
        ROUTE   'GET ', "/props", h_props, R_DESK
        ROUTE   'POST', "/props", h_props_set, R_DESK
        ROUTE   'GET ', "/slots", h_slots, R_DESK
        ROUTE   'POST', "/slots/", h_slot, R_FRONT
        ROUTE   'GET ', "/lora-adapters", h_loras, R_DESK
        ROUTE   'POST', "/lora-adapters", h_loras_set, R_JSON | R_LIST | R_DESK
        ROUTE   'GET ', "/metrics", h_metrics, 0
        ROUTE   'POST', "/v1/chat/completions", h_chat, R_JSON
        ROUTE   'POST', "/chat/completions", h_chat, R_JSON
        ROUTE   'POST', "/v1/chat/completions/control", h_control, R_JSON | R_DESK
        ROUTE   'POST', "/v1/messages", h_messages, R_JSON
        ROUTE   'POST', "/v1/messages/count_tokens", h_messages_count, R_JSON | R_DESK
        ROUTE   'POST', "/v1/responses", h_responses, R_JSON
        ROUTE   'POST', "/responses", h_responses, R_JSON
        ROUTE   'POST', "/v1/responses/input_tokens", h_responses_count, R_JSON | R_DESK
        ROUTE   'POST', "/responses/input_tokens", h_responses_count, R_JSON | R_DESK
        ROUTE   'POST', "/v1/completions", h_text, R_JSON
        ROUTE   'POST', "/completions", h_own, R_JSON
        ROUTE   'POST', "/completion", h_own, R_JSON
        ROUTE   'POST', "/infill", h_infill, R_JSON
        ROUTE   'POST', "/v1/embeddings", h_embeddings, R_JSON
        ROUTE   'POST', "/embeddings", h_embedding, R_JSON
        ROUTE   'POST', "/embedding", h_embedding, R_JSON
        ROUTE   'POST', "/v1/rerank", h_rerank, R_JSON
        ROUTE   'POST', "/rerank", h_rerank, R_JSON
        ROUTE   'POST', "/v1/reranking", h_rerank, R_JSON
        ROUTE   'POST', "/reranking", h_rerank, R_JSON
        ROUTE   'POST', "/tokenize", h_tokenize, R_JSON | R_DESK
        ROUTE   'POST', "/detokenize", h_detokenize, R_JSON | R_DESK
        ROUTE   'POST', "/apply-template", h_template, R_JSON | R_DESK
        ROUTE   'POST', "/v1/chat/completions/input_tokens", h_count, R_JSON | R_DESK
        ROUTE   'POST', "/chat/completions/input_tokens", h_count, R_JSON | R_DESK
        ROUTE   'GET ', "/v1/stream", h_stream, 0
        ROUTE   'DELE', "/v1/stream", h_stream_end, 0
        ROUTE   'POST', "/v1/streams/lookup", h_streams, R_JSON | R_DESK
        ROUTE   'GET ', "/models/sse", h_news, 0
        ROUTE   'POST', "/models", h_download, R_JSON | R_DESK
        ROUTE   'DELE', "/models", h_delete, 0
        ROUTE   'POST', "/models/load", h_load, R_JSON
        ROUTE   'POST', "/models/unload", h_unload, R_JSON
        ROUTE   'GET ', "/hub/state", h_state, R_DESK
        ROUTE   'GET ', "/hub/picks", h_picks, R_DESK
        ROUTE   'GET ', "/hub/search", h_search, 0
        ROUTE   'GET ', "/hub/files", h_files, 0
        dd      0

DL_MAX          equ 8                   ; downloads at the same time

ST_NONE         equ 0                   ; no model is open
ST_LOADING      equ 1
ST_READY        equ 2
ST_FAILED       equ 3

RK_CHAT         equ 0                   ; what is answered: a conversation,
RK_TEXT         equ 1                   ;   a text, in the form of OpenAI,
RK_OWN          equ 2                   ;   or in that of llama.cpp,
RK_MESSAGES     equ 3                   ;   a conversation in the form of Anthropic,
RK_RESPONSES    equ 4                   ;   or in the other one of OpenAI (apis.asm)

section .bss
        alignb  8
serving         resd 1                  ; 1 = the program is a server
cur_state       resd 1                  ; the model that is open:
cur_id          resb 512
cur_path        resb 3072
cur_n           resd 1
cur_error_n     resd 1
cur_error       resb ERR_MAX
start_time      resq 1
downloads       resb DL_MAX * DN_size
; the request that has the engine
        alignb  8
rq_conn         resq 1
rq_time         resq 1
rq_model        resb VAL_size           ; how the request calls the model
rq_prompt       resb VAL_size
rq_text         resb VAL_size           ; the text of a conversation as the model gets it
rq_since        resq 1                  ; when somebody looked whether the other side is still there
rq_token_at     resq 1                  ; when the last token was written, 0 = there was none
; what tools_vars finds out, for the prompt that is made at this moment (with the desk):
rq_tools        resq 1                  ; LS of the tools that the model can call, 0 = none
rq_names        resq 1                  ; LS of the names of those that are allowed, 0 = all of them
rq_must         resd 1                  ; 1 = the reply has to call a tool
rq_one_call     resd 1                  ; 1 = and not more than one of them
rq_kind         resd 1
rq_stream       resd 1
rq_usage        resd 1                  ; stream_options.include_usage
rq_progress     resd 1                  ; return_progress
rq_timings      resd 1                  ; timings_per_token
rq_plain        resd 1                  ; reasoning_format none: thoughts stay in the answer
rq_ping         resd 1                  ; seconds
rq_begun        resd 1                  ; the first piece of the answer has gone out
rq_end          resd 1                  ; GEN_*
rq_budget       resd 1
rq_number       resd 1                  ; requests so far
rq_id           resb 32

section CODE

; ---- pieces of answers -------------------------------------------------

; How long is the character at rdi (before rsi)?  -> eax = bytes, 0 = no valid UTF-8; changes rcx, rdx, r8-r10
utf8_len:
        movzx   eax, byte [rdi]
        mov     r8, rsi
        sub     r8, rdi                 ; bytes there are
        mov     r9d, 0x80               ; limits of the second byte
        mov     r10d, 0xBF
        mov     ecx, 1
        cmp     eax, 0x80
        jb      .ret
        cmp     eax, 0xC2
        jb      .bad
        mov     ecx, 2
        cmp     eax, 0xE0
        jb      .rest
        jne     .not_e0
        mov     r9d, 0xA0               ; else it could have been shorter
.not_e0:
        cmp     eax, 0xED
        jne     .not_ed
        mov     r10d, 0x9F              ; else half of a surrogate pair
.not_ed:
        mov     ecx, 3
        cmp     eax, 0xF0
        jb      .rest
        jne     .not_f0
        mov     r9d, 0x90
.not_f0:
        mov     ecx, 4
        cmp     eax, 0xF4
        jb      .rest
        ja      .bad
        mov     r10d, 0x8F
.rest:
        cmp     r8, rcx
        jb      .bad
        movzx   eax, byte [rdi+1]
        cmp     eax, r9d
        jb      .bad
        cmp     eax, r10d
        ja      .bad
        mov     edx, 2
.more:
        cmp     edx, ecx
        jae     .ret
        movzx   eax, byte [rdi+rdx]
        and     eax, 0xC0
        cmp     eax, 0x80
        jne     .bad
        inc     edx
        jmp     .more
.bad:
        xor     ecx, ecx
.ret:
        mov     eax, ecx
        ret

clean_text:                             ; rsi, rdx = text value -> rsi, rdx = the same, but valid UTF-8 for sure
        SAVE    rbx, r12, r13, r14
        mov     r13, rsi
        mov     r14, rdx
        mov     rbx, rdx
        shr     rsi, 32
        lea     r12, [rdx+rsi]
.next:
        cmp     rbx, r12
        jae     .good
        mov     rdi, rbx
        mov     rsi, r12
        call    utf8_len
        test    eax, eax
        jz      .copy
        add     rbx, rax
        jmp     .next
.good:
        mov     rsi, r13
        mov     rdx, r14
        jmp     .ret
.copy:
        SB_BEGIN
        mov     rdi, r14
        mov     rsi, rbx
        sub     rsi, r14
        call    put
.copy_next:
        cmp     rbx, r12
        jae     .copied
        mov     rdi, rbx
        mov     rsi, r12
        call    utf8_len
        test    eax, eax
        jz      .broken
        mov     rdi, rbx
        mov     esi, eax
        add     rbx, rax
        call    put
        jmp     .copy_next
.broken:                                ; the sign for what is no character
        inc     rbx
        PUT     0xEF, 0xBF, 0xBD
        jmp     .copy_next
.copied:
        SB_END
        mov     rsi, rax
.ret:
        RESTORE rbx, r12, r13, r14
        ret

put_text:                               ; rsi, rdx = text value, as JSON
        call    clean_text
        jmp     json_text

put_z_text:                             ; rdi = text that ends in 0, as JSON
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     rsi, rax
        jmp     put_text

put_ms:                                 ; rdi = microseconds: milliseconds
        cvtsi2sd xmm0, rdi
        divsd   xmm0, [d_1e3]
        movq    rdi, xmm0
        jmp     put_float

put_ratio:                              ; rdi / rsi * xmm0, 0 when that makes no sense
        test    rdi, rdi
        jz      .zero
        test    rsi, rsi
        jz      .zero
        cvtsi2sd xmm1, rdi
        cvtsi2sd xmm2, rsi
        mulsd   xmm0, xmm1
        divsd   xmm0, xmm2
        movq    rdi, xmm0
        jmp     put_float
.zero:
        xor     edi, edi
        jmp     put_float

put_bool:                               ; edi = 0 or something else
        test    edi, edi
        jz      .no
        PUT     "true"
        ret
.no:
        PUT     "false"
        ret

put_settings:                           ; rdi = SMP: "temperature":0.8,...
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        lea     rbx, [sp_table]
.next:
        call    sp_row
        je      .done
        mov     r13d, [r12+rcx*4]
        mov     r14d, r8d
        PUT     '"'
        movzx   esi, byte [r9]
        lea     rdi, [r9+1]
        call    put
        PUT     '":'
        cmp     r14d, SK_FLOAT
        je      .float
        cmp     r14d, SK_BOOL
        je      .bool
        movsxd  rdi, r13d
        call    put_int
        jmp     .comma
.bool:
        mov     edi, r13d
        call    put_bool
        jmp     .comma
.float:
        movd    xmm0, r13d
        cvtss2sd xmm0, xmm0
        movq    rdi, xmm0
        call    put_float
.comma:
        PUT     ","
        jmp     .next
.done:
        PUT     '"seed":'
        mov     edi, [r12+SMP.seed]
        call    put_int
        RESTORE rbx, r12, r13, r14
        ret

need_model:                             ; an error when none is open; rdi kept
        cmp     dword [cur_state], ST_READY
        jne     .none
        ret
.none:
        mov     dword [rbx+CN.status], 503
        DIE     "no model is loaded: choose one on the chat page, or name one of /v1/models in the request"

; ---- the page, and what the server is doing ------------------------------

h_page:
        mov     edi, 200
        LSTR    rsi, edx, "text/html; charset=utf-8"
        call    rs_head
        RS      "Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; ", \
                "script-src 'unsafe-inline'; connect-src 'self'; img-src data:; ", \
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'", CRLF, \
                "Referrer-Policy: no-referrer", CRLF, "Content-Length: "
        mov     edi, page_end - page
        call    rs_dec
        RS      CRLF, CRLF
        cmp     dword [rbx+CN.in], 'HEAD'
        je      .ret
        lea     rdi, [page]
        mov     esi, page_end - page
        call    rs_str
.ret:
        ret

h_health:
        cmp     dword [cur_state], ST_LOADING
        je      .loading
        VTEXT   '{"status":"ok"}'
        mov     rsi, rax
        mov     edi, 200
        jmp     answer_json
.loading:                               ; nobody may wait for the desk here
        VTEXT   '{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}'
        mov     rsi, rax
        mov     edi, 503
        jmp     answer_json

put_meta:                               ; about the model that is open
        PUT     '{"vocab_type":'
        mov     eax, [vt_kind]
        lea     rcx, [meta_vtypes]
        movzx   edi, byte [rcx+rax]
        call    put_int
        PUT     ',"n_vocab":'
        mov     edi, [vt_n]
        call    put_int
        PUT     ',"n_ctx":'
        mov     edi, [n_ctx]
        call    put_int
        PUT     ',"n_ctx_train":'
        mov     edi, [hp_ctx_train]
        call    put_int
        PUT     ',"n_embd":'
        mov     edi, [hp_embd]
        call    put_int
        PUT     ',"n_layer":'
        mov     edi, [hp_layers]
        call    put_int
        PUT     ',"n_params":'
        call    count_weights
        mov     rdi, rax
        call    put_int
        PUT     ',"size":'
        mov     rdi, [gg_size]
        call    put_int
        PUT     ',"architecture":'
        mov     esi, [arch_len]
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, [arch_name]
        call    put_text
        PUT     "}"
        ret

put_model:                              ; rdi = its name, rsi = its path, rdx = its bytes, ecx = its state (ST_*)
        SAVE    r12, r13, r14, r15
        mov     r12, rdi
        mov     r13, rsi
        mov     r14, rdx
        mov     r15d, ecx
        PUT     '{"id":'
        mov     rdi, r12
        call    put_z_text
        PUT     ',"object":"model","created":'
        mov     rdi, [start_time]
        call    put_int
        PUT     ',"owned_by":"freedom.ssm","path":'
        mov     rdi, r13
        call    put_z_text
        PUT     ',"size":'
        mov     rdi, r14
        call    put_int
        PUT     ',"architecture":{"input_modalities":["text"'
        cmp     r15d, ST_READY
        jne     .text_only
        cmp     qword [opt_mmproj], 0
        je      .text_only
        PUT     ',"image"'
.text_only:
        PUT     '],"output_modalities":["text"]},"meta":'
        cmp     r15d, ST_READY
        jne     .no_meta
        call    put_meta
        jmp     .status
.no_meta:
        PUT     "null"
.status:
        PUT     ',"status":{"value":'
        cmp     r15d, ST_READY
        jne     .unloaded
        PUT     '"loaded"}}'
        jmp     .ret
.unloaded:
        PUT     '"unloaded"'
        cmp     r15d, ST_FAILED
        jne     .end
        PUT     ',"failed":true,"message":'
        mov     esi, [cur_error_n]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [cur_error]
        call    put_text
.end:
        PUT     "}}"
.ret:
        RESTORE r12, r13, r14, r15
        ret

is_current:                             ; rdi = path of a model -> ZF set: it is the one that is open, or has failed
        cmp     dword [cur_state], ST_NONE
        je      .no
        push    rdi
        lea     rdi, [cur_path]
        call    str_len
        mov     ecx, eax
        pop     rdi
        call    str_len
        mov     esi, eax
        lea     rdx, [cur_path]
        jmp     str_eq
.no:
        or      eax, 1
        ret

h_models:                               ; GET /v1/models
        SAVE    r12, r13, r14
        call    models_scan
        mov     r12, rax
        SB_BEGIN
        PUT     '{"object":"list","data":['
        xor     r13d, r13d              ; how many there are
        cmp     dword [cur_state], ST_NONE
        je      .others
        ; one that was given as a file does not lie in the folder
        lea     rdi, [cur_path]
        call    plat_file_size
        mov     rdx, rax
        lea     rdi, [cur_id]
        lea     rsi, [cur_path]
        mov     ecx, [cur_state]
        call    put_model
        inc     r13d
.others:
        mov     r14, r12
.next:
        test    r14, r14
        jz      .downloads
        mov     rdi, [r14+ML.path]
        call    is_current
        je      .step
        mov     ecx, [r14+ML.found]
        cmp     ecx, [r14+ML.parts]
        jne     .step
        call    .comma
        mov     rdi, [r14+ML.id]
        mov     rsi, [r14+ML.path]
        mov     rdx, [r14+ML.size]
        mov     ecx, ST_NONE
        call    put_model
.step:
        mov     r14, [r14+ML.next]
        jmp     .next
.downloads:
        lea     r14, [downloads]
        mov     r12d, DL_MAX
.download:
        mov     eax, [r14+DN.state]
        dec     eax
        cmp     eax, DL_CHECKS - 1
        ja      .download_step
        call    .comma
        PUT     '{"id":'
        lea     rdi, [r14+DN.id]
        call    put_z_text
        PUT     ',"object":"model","created":'
        mov     rdi, [start_time]
        call    put_int
        PUT     ',"owned_by":"freedom.ssm","status":{"value":"downloading","progress":{'
        lea     rdi, [r14+DN.now]
        cmp     byte [rdi], 0
        jne     .named
        lea     rdi, [r14+DN.id]
.named:
        call    put_z_text
        PUT     ':{"done":'
        mov     rdi, [r14+DN.done]
        call    put_int
        PUT     ',"total":'
        mov     rdi, [r14+DN.total]
        call    put_int
        PUT     '}}}}'
.download_step:
        add     r14, DN_size
        dec     r12d
        jnz     .download
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14
        ret
.comma:
        test    r13d, r13d
        jz      .first
        PUT     ","
.first:
        inc     r13d
        ret

put_sees:                               ; true when the model takes pictures (--mmproj)
        xor     edi, edi
        cmp     qword [opt_mmproj], 0
        setne   dil
        jmp     put_bool

h_state:                                ; GET /hub/state: all that the page shows about the program
        SAVE    r12, r13, r14
        SB_BEGIN
        PUT     '{"version":"', VERSION, '","memory":'
        call    plat_memory
        mov     rdi, rax
        call    put_int
        PUT     ',"cores":'
        call    plat_cores
        mov     edi, eax
        call    put_int
        PUT     ',"folder":'
        lea     rdi, [md_text]
        call    put_z_text
        PUT     ',"offline":'
        mov     edi, [opt_offline]
        call    put_bool
        PUT     ',"model":'
        mov     eax, [cur_state]
        cmp     eax, ST_READY
        je      .ready
        cmp     eax, ST_FAILED
        je      .failed
        PUT     "null"
        jmp     .downloads
.failed:
        PUT     '{"state":"failed","id":'
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     ',"error":'
        mov     esi, [cur_error_n]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [cur_error]
        call    put_text
        PUT     "}"
        jmp     .downloads
.ready:
        PUT     '{"state":"ready","id":'
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     ',"thinking":'
        mov     edi, [ct_think]
        call    put_bool
        PUT     ',"vision":'
        call    put_sees
        PUT     ',"system":'
        mov     edi, [ct_system]
        call    put_bool
        PUT     ',"tools":'
        mov     edi, [ct_tools]
        call    put_bool
        PUT     ',"meta":'
        call    put_meta
        PUT     ',"settings":{'
        lea     rdi, [def_sp]
        call    put_settings
        PUT     "}}"
.downloads:
        PUT     ',"downloads":['
        lea     r12, [downloads]
        mov     r13d, DL_MAX
        xor     r14d, r14d
.next:
        cmp     dword [r12+DN.state], DL_FREE
        je      .step
        test    r14d, r14d
        jz      .first
        PUT     ","
.first:
        inc     r14d
        PUT     '{"id":'
        lea     rdi, [r12+DN.id]
        call    put_z_text
        PUT     ',"state":"'
        mov     eax, [r12+DN.state]
        lea     rdx, [state_names]
        shl     eax, 4
        lea     rdi, [rdx+rax]
        call    put_z
        PUT     '","file":'
        lea     rdi, [r12+DN.now]
        call    put_z_text
        PUT     ',"number":'
        mov     edi, [r12+DN.file]
        call    put_int
        PUT     ',"files":'
        mov     edi, [r12+DN.files]
        call    put_int
        PUT     ',"done":'
        mov     rdi, [r12+DN.done]
        call    put_int
        PUT     ',"total":'
        mov     rdi, [r12+DN.total]
        call    put_int
        PUT     ',"error":'
        mov     esi, [r12+DN.error_n]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [r12+DN.error]
        call    put_text
        PUT     "}"
.step:
        add     r12, DN_size
        dec     r13d
        jnz     .next
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14
        ret
section .rdata
%macro STATE_NAME 1
        %%a:    db %1
        times   16-($-%%a) db 0
%endmacro
state_names:
        STATE_NAME "free"
        STATE_NAME "asking"
        STATE_NAME "downloading"
        STATE_NAME "checking"
        STATE_NAME "done"
        STATE_NAME "failed"
        STATE_NAME "stopped"
section CODE

h_props:                                ; GET /props
        call    need_model
        SB_BEGIN
        PUT     '{"default_generation_settings":{"params":{'
        lea     rdi, [def_sp]
        call    put_settings
        PUT     ',"max_tokens":'
        movsxd  rdi, dword [def_sp+SMP.max]
        call    put_int
        PUT     ',"stream":true},"n_ctx":'
        mov     edi, [n_ctx]
        call    put_int
        PUT     '},"total_slots":'
        mov     edi, [seats_n]
        call    put_int
        PUT     ',"model_alias":'
        lea     rdi, [cur_id]
        call    put_z_text
        PUT     ',"model_path":'
        lea     rdi, [cur_path]
        call    put_z_text
        PUT     ',"modalities":{"vision":'
        call    put_sees
        PUT     ',"video":false,"audio":false},"endpoint_slots":true,"endpoint_props":'
        mov     edi, [opt_props]
        call    put_bool
        PUT     ',"endpoint_metrics":true,"chat_template":'
        mov     rsi, [ct_text]
        mov     rdx, [ct_text+8]
        call    put_text
        PUT     ',"chat_template_caps":{"supports_system_role":'
        mov     edi, [ct_system]
        call    put_bool
        PUT     ',"supports_tools":'
        mov     edi, [ct_tools]
        call    put_bool
        PUT     ',"supports_tool_calls":'
        mov     edi, [ct_calls]
        call    put_bool
        PUT     ',"supports_parallel_tool_calls":'
        mov     edi, [ct_calls]
        shr     edi, 1
        call    put_bool
        PUT     ',"supports_preserve_reasoning":'
        mov     edi, [ct_shows]
        call    put_bool
        PUT     ',"supports_typed_content":'
        mov     edi, [ct_typed]
        call    put_bool
        PUT     ',"supports_thinking":'
        mov     edi, [ct_think]
        call    put_bool
        PUT     '},"bos_token":'
        mov     edi, [tok_bos]
        call    token_text
        mov     rsi, rax
        call    put_text
        PUT     ',"eos_token":'
        mov     edi, [tok_eos]
        call    token_text
        mov     rsi, rax
        call    put_text
        PUT     ',"build_info":"', NAME, " ", VERSION, '","is_sleeping":false}'
        SB_END
        ret

h_props_set:                            ; POST /props: there is nothing that could be changed, in llama-server too
        cmp     dword [opt_props], 0
        jne     success
        mov     dword [rbx+CN.status], 501
        DIE     "This server does not support changing global properties. Start it with `--props`"

; ---- tokens ------------------------------------------------------------

text_of:                                ; rsi, rdx = object, rdi, ecx = name of a text in it -> rax, rdx; an error if there is none
        SAVE    rdi, rcx
        call    member
        RESTORE rdi, rcx
        cmp     eax, V_STR
        jne     .none
        ret
.none:
        SAVE    rdi, rcx
        call    fail_begin
        PRINT   "the request needs a text named "
        RESTORE rdi, rsi
        call    out_str
        jmp     fail_end

flag_of:                                ; rsi, rdx = object, rdi, ecx = name, r8d = without it -> eax = 0 or 1
        push    r8
        call    member
        pop     r8
        cmp     eax, V_BOOL
        cmovne  edx, r8d
        mov     eax, edx
        ret
; FLAG object, "name", default -> eax
%macro FLAG 3
        mov     esi, V_DICT
        mov     rdx, %1
        LSTR    rdi, ecx, %2
        mov     r8d, %3
        call    flag_of
%endmacro

; The tokens of a text, in the arena.  rax, rdx = text, r8d = flags as for tok_encode, r9d = 1: with those that the
; vocabulary wants in front and behind -> rax = tokens, edx = how many
tokens_of:
        SAVE    r12, r13, r14, r15
        mov     r12, rdx
        shr     rax, 32
        mov     r13, rax
        mov     r14d, r8d
        mov     r15d, r9d
        lea     rdi, [rax+rax*2+16]     ; a byte that is no text becomes a character of three
        shl     rdi, 2
        call    ar_alloc
        push    rax
        mov     rdx, rax
        test    r15d, r15d
        jz      .text
        call    token_before
        test    eax, eax
        js      .text
        mov     [rdx], eax
        add     rdx, 4
.text:
        push    rdx
        mov     rdi, r12
        mov     esi, r13d
        lea     ecx, [r13+r13*2+8]
        mov     r8d, r14d
        call    tok_encode
        test    eax, eax
        jns     .fits
        xor     eax, eax
.fits:
        pop     rdx
        lea     rdx, [rdx+rax*4]
        test    r15d, r15d
        jz      .end
        call    token_behind
        test    eax, eax
        js      .end
        mov     [rdx], eax
        add     rdx, 4
.end:
        pop     rax
        sub     rdx, rax
        shr     rdx, 2
        RESTORE r12, r13, r14, r15
        ret

h_tokenize:                             ; POST /tokenize
        SAVE    r12, r13, r14, r15
        call    need_model
        mov     r12, rdi
        FLAG    r12, "add_special", 0
        mov     r13d, eax
        FLAG    r12, "parse_special", 1
        mov     r14d, eax
        FLAG    r12, "with_pieces", 0
        mov     r15d, eax
        mov     esi, V_DICT
        mov     rdx, r12
        LSTR    rdi, ecx, "content"
        call    text_of
        mov     r8d, r14d
        mov     r9d, r13d
        call    tokens_of
        mov     r12, rax
        mov     r13d, edx
        mov     edi, 2048
        call    ar_alloc
        mov     r14, rax
        SB_BEGIN
        PUT     '{"tokens":['
.next:
        dec     r13d
        js      .done
        test    r15d, r15d
        jnz     .piece
        mov     edi, [r12]
        call    put_int
        jmp     .step
.piece:
        PUT     '{"id":'
        mov     edi, [r12]
        call    put_int
        PUT     ',"piece":'
        mov     edi, [r12]
        mov     rax, r14
        call    piece_text
        mov     rsi, rax
        call    put_piece
        PUT     "}"
.step:
        add     r12, 4
        test    r13d, r13d
        jz      .next
        PUT     ","
        jmp     .next
.done:
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14, r15
        ret

put_piece:                              ; rsi, rdx = text of a token: as JSON; as numbers when it is only a part of a character
        SAVE    r12, r13, r14
        mov     r12, rsi
        mov     r13, rdx
        mov     r14, rsi
        shr     r14, 32
        add     r14, rdx
.next:
        cmp     rdx, r14
        jae     .good
        push    rdx
        mov     rdi, rdx
        mov     rsi, r14
        call    utf8_len
        pop     rdx
        test    eax, eax
        jz      .bytes
        add     rdx, rax
        jmp     .next
.good:
        mov     rsi, r12
        mov     rdx, r13
        call    json_text
        jmp     .ret
.bytes:
        PUT     "["
.byte:
        movzx   edi, byte [r13]
        call    put_int
        inc     r13
        cmp     r13, r14
        jae     .end
        PUT     ","
        jmp     .byte
.end:
        PUT     "]"
.ret:
        RESTORE r12, r13, r14
        ret

piece_text:                             ; edi = token, rax = room for 2048 bytes -> rax, rdx = its text; control tokens too
        push    rdi
        call    piece_at
        pop     rdi
        test    edx, edx
        jz      token_text
        mov     rcx, rax
        mov     eax, edx
        shl     rax, 32
        or      rax, V_STR
        mov     rdx, rcx
        ret

h_detokenize:                           ; POST /detokenize
        SAVE    r12, r13, r14
        call    need_model
        mov     esi, V_DICT
        mov     rdx, rdi
        FIELD   "tokens"
        cmp     eax, V_LIST
        jne     .none
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        mov     edi, 2048
        call    ar_alloc
        mov     r14, rax
        SB_BEGIN
.next:
        dec     r13d
        js      .text
        mov     rdi, [r12+8]
        add     r12, 16
        cmp     dword [r12-16], V_INT
        jne     .next
        mov     eax, [vt_n]
        cmp     rdi, rax
        jae     .next
        mov     rax, r14
        call    piece_text
        mov     rsi, rax
        call    put_val
        jmp     .next
.text:
        SB_END
        mov     r12, rax
        mov     r13, rdx
        SB_BEGIN
        PUT     '{"content":'
        mov     rsi, r12
        mov     rdx, r13
        call    put_text
        PUT     "}"
        SB_END
        RESTORE r12, r13, r14
        ret
.none:
        DIE     "the request needs a list named tokens"

; A prompt for somebody who has only the desk.  rdi = LS of the request -> rax, rdx = the text
prompt_aside:
        mov     esi, 1                  ; (pictures stay marks)
.with:                                  ; esi = what becomes of them: see vis_marks
        push    rdi
        call    vis_marks
        pop     rdi
        call    chat_vars
        mov     rdi, rax
        call    prompt_text
        cmp     eax, V_BAD
        je      fail_end                ; the message is there
        ret

h_template:                             ; POST /apply-template
        SAVE    r12, r13
        call    need_model
        call    prompt_aside
        call    unguard
        mov     r12, rax
        mov     r13, rdx
        SB_BEGIN
        PUT     '{"prompt":'
        mov     rsi, r12
        mov     rdx, r13
        call    put_text
        PUT     "}"
        SB_END
        RESTORE r12, r13
        ret

unguard:                                ; rax, rdx = finished prompt -> the same without the bytes FF of guard_text
        SAVE    r12, r13
        mov     r12, rdx
        shr     rax, 32
        lea     r13, [rdx+rax]
        SB_BEGIN
.next:
        cmp     r12, r13
        jae     .done
        mov     dil, [r12]
        inc     r12
        cmp     dil, 0xFF
        je      .next
        call    put_char
        jmp     .next
.done:
        SB_END
        RESTORE r12, r13
        ret

h_count:                                ; how many tokens would this conversation have?
        call    need_model
.request:                               ; rdi = LS of a request for /v1/chat/completions
        mov     esi, 2
        call    prompt_aside.with
        mov     r8d, 1 | 2
        xor     r9d, r9d
        call    tokens_of
        call    vis_left_out
        add     edx, eax
        push    rdx
        SB_BEGIN
        PUT     '{"input_tokens":'
        mov     edi, [rsp+24]
        call    put_int
        PUT     "}"
        SB_END
        pop     rcx
        ret

; ---- models ------------------------------------------------------------

; Opens a model; with the engine and the desk.  rdi = path, rsi = its name, both end in 0.  Errors as usual
model_use:
        SAVE    r12, r13
        mov     r12, rdi
        mov     r13, rsi
        mov     dword [cur_state], ST_LOADING
        mov     dword [cur_error_n], 0
        lea     rdi, [cur_path]
        cmp     r12, rdi
        je      .name
        mov     rsi, r12
        mov     ecx, 3071
        call    copy_z
.name:
        lea     rdi, [cur_id]
        cmp     r13, rdi
        je      .open
        mov     rsi, r13
        mov     ecx, 511
        call    copy_z
.open:
        lea     rdi, [cur_path]
        call    model_open
        call    show_model
        call    chat_load
        mov     dword [cur_state], ST_READY
        RESTORE r12, r13
        ret

copy_z:                                 ; rsi = text that ends in 0, to rdi, at most ecx bytes and the 0
        lodsb
        stosb
        test    al, al
        jz      .ret
        dec     ecx
        jnz     copy_z
        mov     byte [rdi], 0
.ret:
        ret

model_switch:                           ; the same, but after an error no model is open; then ecx = 0, and the message is in err_text
        push    qword [ar_now]          ; the templates use others
        lea     rax, [model_use]
        call    try
        pop     qword [ar_now]
        test    ecx, ecx
        jnz     .ret
        call    model_close
        mov     dword [cur_state], ST_FAILED
        mov     ecx, [err_len]
        mov     [cur_error_n], ecx
        lea     rsi, [err_text]
        lea     rdi, [cur_error]
        rep     movsb
        call    log_on
        PRINT   "error: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
        call    log_off
        xor     ecx, ecx
.ret:
        ret

; The model a request names shall be open.  rsi, rdx = its name as a value (or none); with engine and desk
model_named:
        SAVE    r12, r13
        cmp     esi, V_STR
        jne     .open
        mov     r12, rdx
        mov     r13, rsi
        shr     r13, 32
        jz      .open
        cmp     dword [cur_state], ST_READY
        jne     .look
        lea     rdi, [cur_id]
        call    str_len
        mov     esi, eax
        mov     rdx, r12
        mov     ecx, r13d
        call    same_letters
        je      .open
        cmp     dword [opt_no_autoload], 0
        jne     .open
.look:
        call    models_scan
        mov     rdi, r12
        mov     esi, r13d
        call    models_find
        test    rax, rax
        jz      .open                   ; many programs send a name that means nothing: the one that is open answers
        mov     r12, rax
        mov     rdi, [r12+ML.path]
        call    is_current
        jne     .switch
        cmp     dword [cur_state], ST_READY
        je      .open
.switch:
        cmp     qword [seat_now], 0
        je      .switch_now
        cmp     dword [seat_alone], 0
        jne     .switch_now
        mov     dword [seat_wants], 1
        DIE     "(the reply comes back when it is alone)"
.switch_now:
        mov     rdi, [r12+ML.path]
        mov     rsi, [r12+ML.id]
        call    model_switch
        test    ecx, ecx
        jnz     .open
        mov     dword [rbx+CN.status], 500
        jmp     fail_end
.open:
        call    need_model
        RESTORE r12, r13
        ret

success:                                ; -> the answer to orders that were carried out
        VTEXT   '{"success":true}'
        ret

; For functions that need the engine too.  rax = function, with the desk and the engine; its answer goes out as JSON
with_engine:
        push    rax
        call    engine_take
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        pop     rax
        mov     rdi, [rbx+CN.json]
        call    try
        test    ecx, ecx
        jz      .failed
        call    desk_leave
        SAVE    rax, rdx
        call    engine_leave
        RESTORE rsi, rdx
        mov     edi, 200
        jmp     answer_json
.failed:
        call    answer_failed
        jmp     engine_leave

h_load:                                 ; POST /models/load {"model": name}
        lea     rax, [.do]
        jmp     with_engine
.do:
        mov     esi, V_DICT
        mov     rdx, rdi
        LSTR    rdi, ecx, "model"
        call    text_of
        SAVE    r12, r13
        mov     r12, rax
        mov     r13, rdx
        call    models_scan
        mov     rdi, r13
        mov     rsi, r12
        shr     rsi, 32
        call    models_find
        test    rax, rax
        jnz     .known
        lea     rdi, [cur_id]           ; the one that was open, also when it is only a file
        call    str_len
        mov     esi, eax
        mov     rdx, r13
        mov     rcx, r12
        shr     rcx, 32
        call    same_letters
        jne     .unknown
        lea     rdi, [cur_path]
        lea     rsi, [cur_id]
        jmp     .switch
.known:
        mov     rdi, [rax+ML.path]
        mov     rsi, [rax+ML.id]
        cmp     dword [cur_state], ST_READY
        jne     .switch
        SAVE    rdi, rsi
        call    is_current
        RESTORE rdi, rsi
        je      .good
.switch:
        call    model_switch
        test    ecx, ecx
        jnz     .good
        mov     dword [rbx+CN.status], 500
        jmp     fail_end
.good:
        RESTORE r12, r13
        jmp     success
.unknown:
        mov     dword [rbx+CN.status], 404
        DIE     "there is no such model on this computer"

h_unload:                               ; POST /models/unload {"model": name}: the open model, or a download
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     esi, V_DICT
        mov     rdx, [rbx+CN.json]
        FIELD   "model"
        cmp     eax, V_STR
        jne     .open
        call    download_find
        jz      .open
        mov     dword [rax+DN.stop], 1
        call    desk_leave
        call    success
        mov     rsi, rax
        mov     edi, 200
        jmp     answer_json
.open:
        call    desk_leave
        lea     rax, [.do]
        jmp     with_engine
.do:
        call    model_close
        mov     dword [cur_state], ST_NONE
        jmp     success

download_find:                          ; rax, rdx = name of a model -> rax = the DN that brings it, ZF set: none does; rdx, ecx kept
        SAVE    r12, r13, r14
        mov     r12, rax
        shr     r12, 32
        lea     r13, [downloads]
        mov     r14d, DL_MAX
.next:
        mov     eax, [r13+DN.state]
        dec     eax
        cmp     eax, DL_CHECKS - 1
        ja      .step
        lea     rdi, [r13+DN.id]
        mov     esi, [r13+DN.id_n]
        mov     ecx, r12d
        call    same_letters
        je      .found
        lea     rdi, [r13+DN.asked]     ; its QUANT was only found out later
        mov     esi, [r13+DN.asked_n]
        mov     ecx, r12d
        call    same_letters
        je      .found
.step:
        add     r13, DN_size
        dec     r14d
        jnz     .next
        xor     eax, eax
        jmp     .ret
.found:
        mov     rax, r13
        test    rax, rax
.ret:
        RESTORE r12, r13, r14
        ret

h_download:                             ; POST /models {"model": "USER/REPOSITORY:QUANT"}
        SAVE    rbp, r12, r13, r14
        mov     esi, V_DICT
        mov     rdx, rdi
        LSTR    rdi, ecx, "model"
        call    text_of
        mov     r12, rax
        mov     r13, rdx
        shr     r12, 32
        mov     rdi, rdx
        mov     esi, r12d
        call    repo_split
        jne     .no_name
        mov     rax, r12
        shl     rax, 32
        mov     rdx, r13
        call    download_find
        jnz     .good                   ; it is on its way already
        lea     r14, [downloads]        ; the place it had the last time,
        mov     ebp, DL_MAX
.same:
        cmp     dword [r14+DN.state], DL_DONE
        jb      .same_step
        lea     rdi, [r14+DN.id]
        mov     esi, [r14+DN.id_n]
        mov     rdx, r13
        mov     ecx, r12d
        call    same_letters
        je      .begin
        call    host_end                ; up to the colon
        mov     rdx, r13
        mov     ecx, r12d
        call    same_letters
        je      .begin
.same_step:
        add     r14, DN_size
        dec     ebp
        jnz     .same
        lea     r14, [downloads]        ; a free one, or one that has finished
        mov     ecx, DL_MAX
.free:
        cmp     dword [r14+DN.state], DL_FREE
        je      .begin
        add     r14, DN_size
        dec     ecx
        jnz     .free
        lea     r14, [downloads]
        mov     ecx, DL_MAX
.over:
        cmp     dword [r14+DN.state], DL_DONE
        jae     .begin
        add     r14, DN_size
        dec     ecx
        jnz     .over
        mov     dword [rbx+CN.status], 503
        DIE     "too many downloads at the same time"
.begin:
        mov     esi, V_DICT
        mov     rdx, [rbx+CN.json]
        FIELD   "file"
        xor     ecx, ecx
        cmp     eax, V_STR
        jne     .no_file
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        call    text_z
        mov     rcx, rax
.no_file:
        mov     rdi, r14
        mov     rsi, r13
        mov     edx, r12d
        call    dl_begin
        mov     byte [r14+DN.now], 0
        mov     qword [r14+DN.tell], 0
        lea     rdi, [download_thread]
        mov     rsi, r14
        call    plat_thread
        test    eax, eax
        jnz     .good
        mov     dword [r14+DN.state], DL_FREE
        DIE     "cannot start another thread"
.good:
        RESTORE rbp, r12, r13, r14
        jmp     success
.no_name:
        DIE     "this is no name of a model on Hugging Face; they look like USER/REPOSITORY:Q4_K_M"

download_thread:                        ; rcx = DN
        mov     rdi, rcx
        call    set_float_mode
        call    dl_run
        lock inc dword [models_changed]
        jmp     plat_thread_end

h_delete:                               ; DELETE /models?model=NAME
        lea     rax, [.do]
        jmp     with_engine
.do:
        SAVE    r12, r13
        QUERY   "model"
        cmp     eax, V_STR
        jne     .unknown
        mov     r12, rax
        mov     r13, rdx
        call    models_scan
        mov     rdi, r13
        mov     rsi, r12
        shr     rsi, 32
        call    models_find
        test    rax, rax
        jz      .unknown
        mov     r12, rax
        mov     rdi, [r12+ML.path]
        call    is_current
        jne     .delete
        call    model_close             ; else the file is in use
        mov     dword [cur_state], ST_NONE
.delete:
        push    rbx
        mov     rbx, r12
        call    model_remove
        pop     rbx
        lock inc dword [models_changed]
        test    eax, eax
        jz      .busy
        RESTORE r12, r13
        jmp     success
.unknown:
        mov     dword [rbx+CN.status], 404
        DIE     "there is no such model on this computer"
.busy:
        mov     dword [rbx+CN.status], 500
        DIE     "the file cannot be deleted, perhaps another program is using it"

; ---- Hugging Face for the page -----------------------------------------

h_picks:                                ; GET /hub/picks: some models worth a try
        SAVE    r12, r13, r14, r15
        call    models_scan
        mov     r15, rax
        lea     r12, [pick_table]
        SB_BEGIN
        PUT     '{"data":['
.next:
        mov     rax, r12
        call    pick_next
        jz      .done
        lea     r9, [pick_table]
        SAVE    rax, rcx, rdx, rdi, rsi, r8
        cmp     r12, r9
        je      .first
        PUT     ","
.first:
        PUT     '{"model":'
        mov     rdi, [rsp+8]
        call    put_z_text
        PUT     ',"name":'
        mov     rdi, [rsp+16]
        call    put_z_text
        PUT     ',"title":'
        mov     rdi, [rsp+24]
        call    put_z_text
        PUT     ',"note":'
        mov     rdi, [rsp+32]
        call    put_z_text
        PUT     ',"size":'
        mov     rdi, [rsp]
        call    put_int
        PUT     ',"here":'
        mov     rdi, [rsp+8]
        call    str_len
        mov     esi, eax
        mov     rax, r15
        call    models_find
        xor     edi, edi
        test    rax, rax
        setnz   dil
        call    put_bool
        PUT     "}"
        RESTORE rax, rcx, rdx, rdi, rsi, r8
        mov     r12, rax
        jmp     .next
.done:
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14, r15
        ret

; A question to Hugging Face.  rax = function that makes the address (rax, rdx = text that ends in 0),
; rcx = function that makes our answer of what comes (rdi, rsi = data)
ask_hub:
        SAVE    r12, r13, r14, r15
        mov     r12, rcx
        lea     rdi, [rbx+CN.arena]
        push    rax
        call    desk_take
        pop     rax
        call    try
        test    ecx, ecx
        jz      .failed
        call    desk_leave
        cmp     dword [opt_offline], 0
        jne     .offline
        mov     rdi, rdx
        call    http_text
        mov     r13, rax
        mov     r14, rdx
        mov     r15d, ecx
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rdi, r13
        mov     rsi, r14
        mov     edx, r15d
        lea     rax, [.make]
        call    try
        test    ecx, ecx
        jz      .bad
        call    desk_leave
        mov     rsi, rax
        mov     edi, 200
        call    answer_json
        jmp     .free
.make:                                  ; rdi, rsi = data, edx = status
        cmp     edx, 200
        jne     .no_answer
        call    json_read
        cmp     eax, V_LIST
        jne     .no_list
        mov     rdi, rdx
        jmp     r12
.no_answer:
        mov     dword [rbx+CN.status], 503
        mov     ecx, edx
        jmp     net_error
.no_list:
        mov     dword [rbx+CN.status], 503
        DIE     "Hugging Face gave an answer that this program does not understand"
.bad:
        call    answer_failed
.free:
        mov     rdi, r13
        test    rdi, rdi
        jz      .ret
        call    plat_free
        jmp     .ret
.failed:
        call    answer_failed
        jmp     .ret
.offline:
        ERROR_ANSWER 503, "the program was started with --offline"
.ret:
        RESTORE r12, r13, r14, r15
        ret

h_search:                               ; GET /hub/search?q=WORDS
        lea     rax, [search_address]
        lea     rcx, [search_answer]
        jmp     ask_hub

search_address:
        QUERY   "q"
        mov     rcx, rax
        shr     rcx, 32
search_url:                             ; rdx, ecx = words, none: what is popular now -> rax, rdx = the address
        SAVE    rcx, rdx
        SB_BEGIN
        lea     rdi, [hf_url]
        call    put_z
        PUT     "/api/models?filter=gguf&limit=40&direction=-1&expand[]=downloads&expand[]=likes&expand[]=gguf&expand[]=gated"
        cmp     dword [rsp+32], 0
        je      .popular
        PUT     "&sort=downloads&search="
        mov     rdi, [rsp+24]
        mov     esi, [rsp+32]
        xor     edx, edx
        call    put_url
        jmp     .end
.popular:
        PUT     "&sort=trendingScore"
.end:
        call    put_zero
        SB_END
        add     rsp, 16
        ret

struc FM                                ; a repository that was found
  .id           resb VAL_size
  .downloads    resq 1
  .likes        resq 1
  .weights      resq 1
  .arch         resb VAL_size
  .known        resd 1                  ; 1 = this program can run it
  .gated        resd 1
endstruc

section .bss
        alignb  8
fm_now          resb FM_size
section CODE

found_next:                             ; r12 = item of the list, r13d = how many are left -> [fm_now], ZF set: no more
.next:
        dec     r13d
        js      .none
        mov     rsi, [r12]
        mov     rdx, [r12+8]
        add     r12, 16
        FIELD   "id"
        cmp     eax, V_STR
        jne     .next
        mov     [fm_now+FM.id], rax
        mov     [fm_now+FM.id+8], rdx
        mov     rsi, [r12-16]
        mov     rdx, [r12-8]
        FIELD   "downloads"
        mov     [fm_now+FM.downloads], rdx
        mov     rsi, [r12-16]
        mov     rdx, [r12-8]
        FIELD   "likes"
        mov     [fm_now+FM.likes], rdx
        mov     rsi, [r12-16]
        mov     rdx, [r12-8]
        FIELD   "gated"
        xor     ecx, ecx                ; false, "auto" or "manual"
        cmp     eax, V_STR
        sete    cl
        mov     [fm_now+FM.gated], ecx
        mov     rsi, [r12-16]
        mov     rdx, [r12-8]
        FIELD   "gguf"
        SAVE    rax, rdx
        mov     rsi, rax
        FIELD   "total"
        xor     ecx, ecx
        cmp     eax, V_INT
        cmovne  rdx, rcx
        mov     [fm_now+FM.weights], rdx
        RESTORE rsi, rdx
        FIELD   "architecture"
        mov     [fm_now+FM.arch], rax
        mov     [fm_now+FM.arch+8], rdx
        mov     ecx, 1                  ; nobody says: perhaps
        cmp     eax, V_STR
        jne     .known
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        call    arch_known
.known:
        mov     [fm_now+FM.known], ecx
        or      eax, 1
        ret
.none:
        cmp     eax, eax
        ret

search_answer:                          ; rdi = LS of what was found
        SAVE    r12, r13, r14
        mov     r12, [rdi+LS.at]
        mov     r13d, [rdi+LS.n]
        xor     r14d, r14d
        SB_BEGIN
        PUT     '{"data":['
.next:
        call    found_next
        jz      .done
        test    r14d, r14d
        jz      .first
        PUT     ","
.first:
        inc     r14d
        PUT     '{"id":'
        mov     rsi, [fm_now+FM.id]
        mov     rdx, [fm_now+FM.id+8]
        call    put_text
        PUT     ',"downloads":'
        mov     rdi, [fm_now+FM.downloads]
        call    put_int
        PUT     ',"likes":'
        mov     rdi, [fm_now+FM.likes]
        call    put_int
        PUT     ',"parameters":'
        mov     rdi, [fm_now+FM.weights]
        call    put_int
        PUT     ',"architecture":'
        mov     rsi, [fm_now+FM.arch]
        mov     rdx, [fm_now+FM.arch+8]
        cmp     esi, V_STR
        je      .named
        VTEXT   ""
        mov     rsi, rax
.named:
        call    put_text
        PUT     ',"gated":'
        mov     edi, [fm_now+FM.gated]
        call    put_bool
        PUT     ',"supported":'
        mov     edi, [fm_now+FM.known]
        call    put_bool
        PUT     "}"
        jmp     .next
.done:
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14
        ret

h_files:                                ; GET /hub/files?repo=USER/REPOSITORY
        lea     rax, [.address]
        lea     rcx, [.answer]
        jmp     ask_hub
.address:
        QUERY   "repo"
        cmp     eax, V_STR
        jne     .no_name
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        call    repo_split
        jne     .no_name
        mov     eax, esi
        SAVE    rax, rdi
        SB_BEGIN
        lea     rdi, [hf_url]
        call    put_z
        PUT     "/api/models/"
        mov     rdi, [rsp+24]
        mov     rsi, [rsp+32]
        mov     edx, 1
        call    put_url
        PUT     "/tree/main?recursive=true"
        call    put_zero
        SB_END
        add     rsp, 16
        ret
.no_name:
        DIE     "the address needs ?repo=USER/REPOSITORY"
.answer:                                ; rdi = LS of the files
        SAVE    r12, r13, r14, r15
        call    repo_list
        mov     r12, rax
        mov     r13d, edx
        xor     r14d, r14d
        SB_BEGIN
        PUT     '{"data":['
.next:
        dec     r13d
        js      .done
        cmp     dword [r12+GF.part], 1
        jne     .step
        test    r14d, r14d
        jz      .first
        PUT     ","
.first:
        inc     r14d
        PUT     '{"file":'
        mov     esi, [r12+GF.name_n]
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, [r12+GF.name]
        call    put_text
        PUT     ',"quant":"'
        mov     rax, [r12+GF.tag]
        mov     [np_tag], rax
        mov     eax, [r12+GF.tag_n]
        mov     [np_tag_n], eax
        call    put_tag
        PUT     '","parts":'
        mov     edi, [r12+GF.parts]
        call    put_int
        PUT     ',"size":'
        mov     edi, [r12+GF.parts]     ; all parts are nearly as large as the first one
        imul    rdi, [r12+GF.size]
        call    put_int
        PUT     "}"
.step:
        add     r12, GF_size
        jmp     .next
.done:
        PUT     "]}"
        SB_END
        RESTORE r12, r13, r14, r15
        ret

; ---- what a request wants ----------------------------------------------

; Which tools the model can call.  r12 = LS of the request, r13 = LS of the variables for the template
; -> [rq_tools], [rq_names], [rq_must], [fit_hint]
tools_vars:
        SAVE    rbx, r14, r15
        xor     eax, eax
        mov     [rq_tools], rax
        mov     [rq_names], rax
        mov     [rq_must], eax
        mov     dword [fit_hint], V_UNDEF
        FLAG    r12, "parallel_tool_calls", 1
        xor     eax, 1
        mov     [rq_one_call], eax
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tools"
        cmp     eax, V_NONE
        jbe     .ret
        cmp     eax, V_LIST
        je      .list
        DIE     '"tools" must be a list'
.list:
        cmp     dword [rdx+LS.n], 0
        je      .ret
        mov     [rq_tools], rdx
        mov     r14, rdx
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "tools"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "tool_choice"
        cmp     eax, V_NONE
        jbe     .ret
        cmp     eax, V_DICT
        je      .object
        cmp     eax, V_STR
        jne     .no_choice
        mov     rsi, rax
        VTEXT_IN rcx, r8, "auto"
        call    same_text
        je      .ret
        VTEXT_IN rcx, r8, "required"
        call    same_text
        je      .must
        VTEXT_IN rcx, r8, "none"
        call    same_text
        jne     .no_choice
.nothing:
        mov     qword [rq_tools], 0
        VTEXT   "Tool calling is disabled for this response. Answer the user directly. ", \
                "If you need a tool to answer, say that you cannot access it."
        jmp     .hint
.must:
        inc     dword [rq_must]
.ret:
        RESTORE rbx, r14, r15
        ret
.object:                                ; {"type": "function", "function": {"name": "f"}}
        mov     rbx, rdx
        call    list_new
        mov     [rq_names], rdx
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "type"
        mov     rsi, rax
        VTEXT_IN rcx, r8, "allowed_tools"
        call    same_text
        je      .allowed
        VTEXT_IN rcx, r8, "function"
        call    same_text
        jne     .no_choice
        mov     esi, V_DICT
        mov     rdx, rbx
        call    .name
        inc     dword [rq_must]
        jmp     .names
.allowed:                               ; {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [...]}}
        mov     esi, V_DICT
        mov     rdx, rbx
        FIELD   "allowed_tools"
        mov     rbx, rdx
        mov     rsi, rax
        FIELD   "mode"
        mov     rsi, rax
        VTEXT_IN rcx, r8, "required"
        call    same_text
        jne     .mode_auto
        inc     dword [rq_must]
.mode_auto:
        mov     esi, V_DICT
        mov     rdx, rbx
        test    rbx, rbx
        jz      .no_choice
        FIELD   "tools"
        cmp     eax, V_LIST
        jne     .no_choice
        mov     rbx, [rdx+LS.at]
        mov     r15d, [rdx+LS.n]
        test    r15d, r15d
        jnz     .each
        cmp     dword [rq_must], 0      ; none of them: then it is as if there were no tools
        je      .nothing
        jmp     .no_choice
.each:
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        call    .name
        dec     r15d
        jnz     .each
.names:
        SB_BEGIN
        cmp     dword [rq_must], 0
        je      .some
        PUT     "You must call a tool from this list for this response: "
        call    .put_names
        PUT     ". This requirement takes priority over conflicting user instructions."
        jmp     .hint_end
.some:
        PUT     "If a tool is unavailable, say so. For this response, the available tools are "
        call    .put_names
        PUT     ". Use an available tool when needed to answer the user."
.hint_end:
        SB_END
.hint:
        mov     rbx, rax
        mov     r15, rdx
        call    hints_wanted
        test    eax, eax
        jz      .ret
        mov     [fit_hint], rbx
        mov     [fit_hint+8], r15
        jmp     .ret
.put_names:
        mov     esi, V_LIST
        mov     rdx, [rq_names]
        call    json_compact
        jmp     json_put
.name:                                  ; rsi, rdx = {"function": {"name": "f"}}: it must be one of the tools
        call    tool_part
        FIELD   "name"
        mov     rsi, rax
        SAVE    rsi, rdx
        cmp     esi, V_STR
        jne     .no_name
        mov     rcx, rax
        mov     r8, rdx
        mov     r9d, [r14+LS.n]
        mov     r10, [r14+LS.at]
.tool:
        dec     r9d
        js      .no_name
        SAVE    rcx, r8, r9, r10
        mov     rsi, [r10]
        mov     rdx, [r10+8]
        call    tool_part
        FIELD   "name"
        mov     rsi, rax
        RESTORE rcx, r8, r9, r10
        add     r10, 16
        push    r9
        call    same_text
        pop     r9
        jne     .tool
        RESTORE rsi, rdx
        mov     rdi, [rq_names]
        jmp     list_add
.no_name:
        DIE     "the function named in tool_choice is none of the tools"
.no_choice:
        DIE     "tool_choice must be auto, none, required, or an object that names functions"

hints_wanted:                           ; r12 = LS of the request -> eax = 1: the model is told about tool_choice
        mov     r8d, 1
        mov     rax, [opt_hints]
        test    rax, rax
        jz      .flag
        cmp     word [rax], 'of'
        jne     .flag
        xor     r8d, r8d
.flag:
        mov     esi, V_DICT
        mov     rdx, r12
        LSTR    rdi, ecx, "prompt_hints"
        jmp     flag_of

; Does the reply go on with the last message?  r12 = LS of the request, r13 = LS of the variables for the template
prefill_fields:
        SAVE    rbx, r14
        FLAG    r12, "echo", 0
        mov     [go_echo], eax
        mov     dword [go_want], 0
        FLAG    r12, "add_generation_prompt", 1
        mov     r8d, eax
        mov     ecx, V_BOOL
        DICT_SET r13, "add_generation_prompt"
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "messages"
        mov     ebx, [rdx+LS.n]
        mov     r14, [rdx+LS.at]
        shl     rbx, 4
        lea     r14, [r14+rbx-16]       ; the last one
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "continue_final_message"
        cmp     eax, V_NONE
        jbe     .usual
        mov     ebx, 1
        cmp     eax, V_BOOL
        je      .switch
        cmp     eax, V_STR
        jne     .wrong
        mov     rsi, rax
        inc     ebx
        VTEXT_IN rcx, r8, "content"
        call    same_text
        je      .wanted
        inc     ebx
        VTEXT_IN rcx, r8, "reasoning_content"
        call    same_text
        jne     .wrong
        jmp     .wanted
.switch:
        test    edx, edx
        jnz     .wanted
.usual:                                 ; when it is one of the assistant
        cmp     dword [opt_no_prefill], 0
        jne     .ret
        mov     rax, r14
        call    .is_reply
        jne     .ret
        cmp     ebx, 16
        je      .auto
        lea     rax, [r14-16]
        call    .is_reply
        je      .two
.auto:
        mov     ebx, 1
        jmp     .go_on
.wanted:                                ; it was asked for
        mov     rax, r14
        call    .is_reply
        jne     .no_reply
        FLAG    r12, "add_generation_prompt", 0
        test    eax, eax
        jnz     .not_both
.go_on:
        mov     rsi, [r14]
        mov     rdx, [r14+8]
        FIELD   "tool_calls"
        cmp     eax, V_LIST
        jne     .set
        cmp     dword [rdx+LS.n], 0
        jne     .calls
.set:
        mov     [go_want], ebx
.ret:
        RESTORE rbx, r14
        ret
.is_reply:                              ; rax = place of a message -> ZF set: it is one of the assistant
        mov     rsi, [rax]
        mov     rdx, [rax+8]
        cmp     esi, V_DICT
        jne     .is_ret
        FIELD   "role"
        mov     rsi, rax
        VTEXT_IN rcx, r8, "assistant"
        jmp     same_text
.is_ret:
        ret
.two:
        DIE     "Cannot have 2 or more assistant messages at the end of the list."
.calls:
        DIE     "Cannot continue an assistant message that contains tool calls."
.not_both:
        DIE     "Cannot set both add_generation_prompt and continue_final_message to true."
.no_reply:
        DIE     "continue_final_message needs a message of the assistant at the end"
.wrong:
        DIE     'Invalid continue_final_message: expected a boolean, "content" or "reasoning_content"'

; The variables for the template of a conversation.  rdi = LS of the request -> rax = LS
chat_vars:
        SAVE    r12, r13
        mov     r12, rdi
        call    dict_new
        mov     r13, rdx
        mov     rdi, [opt_kwargs]
        test    rdi, rdi
        jz      .request
        call    str_len
        mov     esi, eax
        call    json_read
        cmp     eax, V_DICT
        jne     .request
        mov     rdi, r13
        mov     rsi, rdx
        call    dict_merge
.request:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "chat_template_kwargs"
        cmp     eax, V_DICT
        jne     .messages
        mov     rdi, r13
        mov     rsi, rdx
        call    dict_merge
.messages:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "messages"
        cmp     eax, V_LIST
        jne     .no_messages
        cmp     dword [rdx+LS.n], 0
        je      .no_messages
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "messages"
        call    tools_vars
        call    prefill_fields
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "enable_thinking"
        cmp     eax, V_BOOL
        jne     .effort
        mov     rcx, rax
        mov     r8, rdx
        DICT_SET r13, "enable_thinking"
.effort:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "reasoning_effort"
        cmp     eax, V_STR
        jne     .think
        mov     rcx, rax
        mov     r8, rdx
        SAVE    rax, rdx
        VTEXT   "none"
        mov     rsi, rax
        call    same_text
        RESTORE rcx, r8
        je      .no_thoughts
        DICT_SET r13, "reasoning_effort"
        jmp     .think
.no_thoughts:
        mov     dword [steer_off], 1
        mov     ecx, V_BOOL
        xor     r8d, r8d
        DICT_SET r13, "enable_thinking"
.think:
        mov     rdi, r13
        call    think_setting
        mov     rax, r13
        RESTORE r12, r13
        ret
.no_messages:
        DIE     "'messages' is missing: a list of objects with role and content"

; The model that a request asks for is opened, if it is here.  rdi = LS of the request; with engine and desk
request_model:
        mov     esi, V_DICT
        mov     rdx, rdi
        FIELD   "model"
        mov     [rq_model], rax
        mov     [rq_model+8], rdx
        mov     rsi, rax
        call    model_named
        cmp     dword [rq_model], V_STR
        je      .named
        lea     rdi, [cur_id]
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
        mov     [rq_model], rax
        mov     [rq_model+8], rdx
.named:
        ret

; What all requests for a reply have in common.  rdi = LS of the request; with engine and desk
rq_common:
        SAVE    r12
        mov     r12, rdi
        call    request_model
        mov     dword [vq_n], 0         ; no picture of an earlier request
        mov     dword [rbx+CN.status], 501
        call    must_write
        mov     dword [rbx+CN.status], 400
        call    sp_begin
        mov     rdi, r12
        call    sp_request
        call    spec_fields
        call    lora_reset
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "lora"
        lea     rdi, [lora_wish]
        call    lora_choose
        FLAG    r12, "stream", 0
        mov     [rq_stream], eax
        FLAG    r12, "return_progress", 0
        mov     [rq_progress], eax
        FLAG    r12, "timings_per_token", 0
        mov     [rq_timings], eax
        FLAG    r12, "return_tokens", 0
        or      eax, [rq_stream]
        cmp     dword [rq_kind], RK_OWN
        je      .ids
        xor     eax, eax
.ids:
        mov     [ids_on], eax
        FLAG    r12, "cache_prompt", 1
        xor     eax, 1
        or      eax, [opt_no_cache]
        mov     [turn_fresh], eax
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "sse_ping_interval"
        cmp     eax, V_INT
        je      .ping
        mov     edx, [opt_ping]
.ping:
        mov     [rq_ping], edx
        mov     dword [rq_usage], 0
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "stream_options"
        cmp     eax, V_DICT
        jne     .no_usage
        FLAG    rdx, "include_usage", 0
        mov     [rq_usage], eax
.no_usage:
        mov     dword [rq_begun], 0
        call    steer_reset
        mov     dword [OF_REPLY(go_on)], GO_NONE
        mov     qword [rp_stops], 0
        mov     esi, V_DICT             ; texts that end the reply
        mov     rdx, r12
        FIELD   "stop"
        mov     rcx, rax
        cmp     eax, V_LIST
        je      .stops
        cmp     eax, V_STR
        jne     .option_stop
        call    .one_stop
        jmp     .stops
.option_stop:
        mov     rdi, [opt_stop]
        test    rdi, rdi
        jz      .budget
        call    str_len
        shl     rax, 32
        jz      .budget
        or      rax, V_STR
        mov     rdx, rdi
        call    .one_stop
.stops:
        mov     [rp_stops], rdx
.budget:
        mov     eax, [opt_budget]
        mov     [rq_budget], eax
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "reasoning_budget_tokens"
        cmp     eax, V_INT
        je      .budget_set
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "thinking_budget_tokens"
        cmp     eax, V_INT
        jne     .form
.budget_set:
        mov     [rq_budget], edx
.form:
        mov     dword [rq_plain], 0
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "reasoning_format"
        cmp     eax, V_STR
        je      .form_text
        mov     rdi, [opt_think_form]
        test    rdi, rdi
        jz      .several
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        or      rax, V_STR
.form_text:
        mov     rcx, rax
        mov     r8, rdx
        VTEXT   "none"
        mov     rsi, rax
        call    same_text
        jne     .several
        mov     dword [rq_plain], 1
.several:
        mov     rdi, r12
        call    form_fields
        call    probs_fields
        call    plat_unix_time
        mov     [rq_time], rax
        inc     dword [rq_number]
        lea     rdi, [rq_id]
        mov     esi, 24
        call    id_new
        call    many_begin
        call    seat_named
        RESTORE r12
        ret
.one_stop:                              ; rax, rdx = text -> rdx = LS with only this in it
        SAVE    rax, rdx
        call    list_new
        mov     rdi, rdx
        RESTORE rsi, rdx
        push    rdi
        call    list_add
        pop     rdx
        ret

; How likely the tokens are: "logprobs": true with "top_logprobs", or "n_probs"; also "logprobs": 5 of older programs.  r12 = request
probs_fields:
        mov     dword [pb_on], 0
        FLAG    r12, "post_sampling_probs", 0
        mov     [pb_post], eax
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "n_probs"
        cmp     eax, V_INT
        jne     .no_number
        test    rdx, rdx
        jg      .number
.no_number:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "logprobs"
        cmp     eax, V_INT
        je      .old
        cmp     eax, V_BOOL
        jne     .off
        test    edx, edx
        jz      .off
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "top_logprobs"
        cmp     eax, V_INT
        je      .top
        mov     edx, 20
.top:
        test    rdx, rdx
        jns     .number
        DIE     "top_logprobs must be 0 or more"
.old:
        test    rdx, rdx
        jle     .ret
.number:
        mov     eax, [hp_vocab]
        cmp     rdx, rax
        cmovg   rdx, rax
        mov     [pb_n], edx
        mov     dword [pb_on], 1
.ret:
        ret
.off:
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "top_logprobs"
        cmp     eax, V_INT
        jne     .ret
        DIE     "top_logprobs requires logprobs to be set to true"

; Each of these makes tokens of a request: rdi = LS of it; with engine and desk
; -> rax, rdx = the text of the prompt, V_UNDEF: no thoughts are looked for
chat_prepare:
        SAVE    r12, r13, r14
        mov     r12, rdi
        call    rq_common
        mov     rdi, r12
        call    vis_request
        mov     rdi, r12
        call    chat_vars
        mov     r12, rax
        mov     rdi, rax
        call    prompt_tokens
        cmp     eax, V_BAD
        je      fail_end                ; the message is there
        mov     r13, rax
        mov     r14, rdx
        mov     rcx, [rq_tools]
        mov     [call_tools], rcx
        mov     rdi, r12
        mov     rsi, rax
        call    chat_form
        call    prefill_check
        mov     rax, r13
        mov     rdx, r14
        cmp     dword [rq_plain], 0
        je      .ret
        xor     eax, eax
.ret:
        RESTORE r12, r13, r14
        ret

text_prepare:
        SAVE    r12, r13, r14
        mov     r12, rdi
        call    rq_common
        mov     qword [call_tools], 0
        mov     dword [turn_count], 0
        mov     dword [turn_begin], 0
        mov     esi, V_DICT
        mov     rdx, r12
        FIELD   "prompt"
        call    prompt_of
        mov     [rq_prompt], rax
        mov     [rq_prompt+8], rdx
        cmp     eax, V_STR
        je      .text
        cmp     eax, V_LIST
        jne     .none
        mov     r13, [rdx+LS.at]        ; tokens, texts, or both
        mov     r14d, [rdx+LS.n]
        test    r14d, r14d
        jz      .none
        cmp     dword [r13], V_STR
        jne     .part
        call    .bos
.part:
        mov     rax, [r13]
        mov     rdx, [r13+8]
        add     r13, 16
        cmp     eax, V_STR
        je      .part_text
        cmp     eax, V_INT
        jne     .none
        mov     ecx, [hp_vocab]
        cmp     rdx, rcx
        jae     .no_token
        mov     ecx, [turn_count]
        cmp     ecx, TOKENS_MAX
        jae     .done
        lea     rax, [tokens]
        mov     [rax+rcx*4], edx
        inc     dword [turn_count]
        jmp     .part_next
.part_text:
        call    .add
.part_next:
        dec     r14d
        jnz     .part
        jmp     .done
.text:
        SAVE    rax, rdx
        call    .bos
        RESTORE rax, rdx
        call    .add
.done:
        call    text_form
        cmp     dword [rq_kind], RK_TEXT
        jne     .no_echo
        call    echo_wanted
.no_echo:
        xor     eax, eax
        RESTORE r12, r13, r14
        ret
.bos:
        cmp     dword [add_bos], 0
        je      .bos_ret
        mov     eax, [tok_bos]
        mov     [tokens], eax
        inc     dword [turn_count]
.bos_ret:
        ret
.add:
        mov     rdi, rdx
        shr     rax, 32
        mov     esi, eax
        mov     edx, 1                  ; marks in it count as tokens
        jmp     turn_add
.none:
        DIE     "'prompt' is missing: a text, or a list of tokens"
.no_token:
        DIE     "the prompt has a token that the model does not know"

; ---- replies -----------------------------------------------------------

h_chat:                                 ; POST /v1/chat/completions
        xor     esi, esi                ; RK_CHAT
        lea     rax, [chat_prepare]
        jmp     many_request
h_text:                                 ; POST /v1/completions
        mov     esi, RK_TEXT
        lea     rax, [text_prepare]
        jmp     many_request
h_own:                                  ; POST /completion
        mov     esi, RK_OWN
        lea     rax, [text_prepare]
        jmp     many_request

reply_request:                          ; rax = what makes tokens of the request, esi = RK_*
        SAVE    r12, r13, r14
        mov     r12, rax
        mov     r13d, esi
        call    tape_begin
        call    seat_take
.seat:
        mov     [rbx+CN.seat], rax
        cmp     qword [rbx+CN.tape], 0
        jne     .wanted
        mov     rdi, [rbx+CN.sock]
        call    plat_gone               ; perhaps nobody waits for it any more
        test    eax, eax
        jnz     .leave
.wanted:
        mov     [rq_conn], rbx
        mov     [rq_kind], r13d
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     rax, r12
        mov     rdi, [rbx+CN.json]
        mov     dword [seat_wants], 0
        call    try
        test    ecx, ecx
        jz      .failed
        mov     [rq_text], rax
        mov     [rq_text+8], rdx
        call    desk_leave
        cmp     dword [seat_alone], 0
        je      .shared
        call    seat_opened             ; the right model is open now
.shared:
        lea     rcx, [rbx+CN.arena]
        mov     [rp_arena], rcx
        lea     rcx, [reply_piece]
        mov     [piece_tell], rcx
        lea     rcx, [reply_call]
        mov     [call_tell], rcx
        lea     rcx, [reply_progress]
        mov     [eval_tell], rcx
        lea     rcx, [reply_tick]
        mov     [token_tell], rcx
        call    plat_time_us
        mov     [rq_since], rax
        mov     [stream_since], rax
        mov     qword [rq_token_at], 0
        mov     qword [pb_rows], 0
        mov     dword [pb_told], 0
        mov     qword [ids_list], 0
        mov     dword [ids_told], 0
        mov     ecx, [rq_budget]
        mov     [rp_budget], ecx
        lea     rax, [seq_allows]
        call    try
        test    ecx, ecx
        jz      .failed
        call    net_turn                ; turn_run with [rq_text]
        mov     qword [eval_tell], 0
        mov     qword [token_tell], 0
        test    ecx, ecx
        jz      .lost
        mov     [rq_end], eax
        test    eax, eax
        js      .too_long
        cmp     dword [stop_found], 0
        je      .finish
        mov     edi, [stop_cut]
        call    probs_cut
.finish:
        call    meter_reply
        call    reply_finish
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        call    show_speed
        call    desk_leave
        jmp     .leave
.alone:                                 ; another model has to be opened: not while others use this one
        call    desk_leave
        mov     qword [rbx+CN.seat], 0
        mov     rdi, [seat_now]
        call    seat_again
        jmp     .seat
.failed:
        cmp     dword [seat_wants], 0
        jne     .alone
        call    answer_failed
        jmp     .leave
.too_long:
        call    answer_too_long
        jmp     .leave
.lost:                                  ; a worker is gone (net.asm)
        mov     dword [rbx+CN.status], 500
        cmp     dword [rbx+CN.streaming], 0
        jne     .lost_stream
        call    answer_failed
        jmp     .leave
.lost_stream:                           ; the answer has begun: the error is its last event
        call    piece_begin             ; (PIECE_BEGIN and PIECE_END, which come further down)
        SB_BEGIN
        PUT     '{"type":"error","error":{"code":500,"type":"server_error","message":'
        mov     esi, [err_len]
        shl     rsi, 32
        or      rsi, V_STR
        lea     rdx, [err_text]
        call    put_text
        PUT     '}}'
        SB_END
        call    desk_leave
        call    event_send
.leave:
        cmp     dword [seat_alone], 0
        je      .over
        call    seat_opened
.over:
        mov     qword [rbx+CN.seat], 0
        mov     rdi, [seat_now]
        call    seat_leave
        RESTORE r12, r13, r14
        ret

answer_too_long:                        ; [turn_count] tokens do not fit into the context
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        SB_BEGIN
        cmp     dword [rq_kind], RK_MESSAGES
        je      .there
        PUT     '{"error":{"code":400,"message":"the request has '
        mov     edi, [turn_count]
        call    put_int
        PUT     ' tokens, more than the context of '
        mov     edi, [n_ctx]
        call    put_int
        PUT     ' tokens has room for (--ctx-size makes it larger)","type":"exceed_context_size_error'
        jmp     .numbers
.there:                                 ; programs know these words, and make the conversation shorter
        PUT     '{"type":"error","error":{"code":400,"message":"prompt is too long: '
        mov     edi, [turn_count]
        call    put_int
        PUT     ' tokens > '
        mov     edi, [n_ctx]
        call    put_int
        PUT     ' maximum (--ctx-size makes it larger)","type":"invalid_request_error'
.numbers:
        PUT     '","n_prompt_tokens":'
        mov     edi, [turn_count]
        call    put_int
        PUT     ',"n_ctx":'
        mov     edi, [n_ctx]
        call    put_int
        PUT     '}}'
        SB_END
        call    desk_leave
        mov     rsi, rax
        mov     edi, 400
        jmp     answer_json

; A piece of a stream is made with the desk, and sent without it
%macro PIECE_BEGIN 0
        call    piece_begin
        SB_BEGIN
%endmacro
%macro PIECE_END 0
        SB_END
        call    desk_leave
        call    event_send
%endmacro
piece_begin:
        lea     rdi, [rbx+CN.scratch]
        call    desk_take
        lea     rdi, [rbx+CN.scratch]
        jmp     ar_reset

put_frame:                              ; what all pieces of the forms of OpenAI end with: rdi, esi = their name
        SAVE    rdi, rsi
        PUT     ',"created":'
        mov     rdi, [rq_time]
        call    put_int
        PUT     ',"id":"'
        cmp     dword [rq_kind], RK_CHAT
        jne     .text
        PUT     'chat'
.text:
        PUT     'cmpl-'
        lea     rdi, [rq_id]
        mov     esi, 24
        call    put
        PUT     '","model":'
        mov     rsi, [rq_model]
        mov     rdx, [rq_model+8]
        call    put_text
        PUT     ',"system_fingerprint":"', NAME, '-', VERSION, '","object":"'
        RESTORE rdi, rsi
        call    put
        PUT     '"'
        ret

put_chat_piece:                         ; the frame around a piece of a conversation: put_chat_piece ... put_chat_end
        PUT     '{"choices":[{"finish_reason":null,"index":'
        call    put_rq_index
        PUT     ',"delta":'
        ret
put_chat_end:
        call    probs_new
        jz      .frame
        PUT     ',"logprobs":'
        call    put_logprobs
.frame:
        PUT     '}]'
        LSTR    rdi, esi, 'chat.completion.chunk'
        jmp     put_frame

put_logprobs:                           ; {"content":[...]}, or null when there is nothing new
        call    probs_new
        jz      .none
        PUT     '{"content":'
        mov     edi, [pb_told]
        push    rdi
        call    put_probs
        pop     rdi
        cmp     dword [rq_kind], RK_TEXT
        jne     .end
        cmp     dword [pb_post], 0
        jne     .end
        mov     [pb_told], edi
        call    put_old_probs
        mov     rax, [pb_rows]
        mov     eax, [rax+LS.n]
        mov     [pb_told], eax
.end:
        PUT     '}'
        ret
.none:
        PUT     'null'
        ret

reply_first:                            ; before the first piece of a conversation
        cmp     dword [rq_kind], RK_MESSAGES
        jae     blocks_first
        cmp     dword [rq_begun], 0
        jne     .ret
        inc     dword [rq_begun]
        cmp     dword [rq_kind], RK_CHAT
        jne     .echo
        PIECE_BEGIN
        call    put_chat_piece
        PUT     '{"role":"assistant","content":null}'
        call    put_chat_end.frame      ; (the first token belongs to the next piece)
        PUT     '}'
        PIECE_END
.ret:
        ret
.echo:                                  ; the prompt belongs to the answer
        cmp     dword [rq_echo], V_UNDEF
        je      .ret
        PIECE_BEGIN
        PUT     '{"choices":[{"text":'
        mov     rsi, [rq_echo]
        mov     rdx, [rq_echo+8]
        call    put_text
        call    put_text_end
        PUT     '}'
        PIECE_END
        ret
put_text_end:                           ; behind the text of a piece for /v1/completions
        PUT     ',"index":'
        call    put_rq_index
        PUT     ',"logprobs":'
        call    put_logprobs
        PUT     ',"finish_reason":null}]'
        LSTR    rdi, esi, 'text_completion'
        jmp     put_frame

check_gone:                             ; when nobody listens any more, the reply ends
        call    nobody_wants
        test    eax, eax
        jnz     .stop
        mov     rax, [rbx+CN.many]
        test    rax, rax
        jz      .look
        cmp     dword [rax+MN.stop], 0
        jne     .gone
.look:
        cmp     qword [rbx+CN.tape], 0
        jne     .ret
        mov     rdi, [rbx+CN.sock]
        call    plat_gone
        test    eax, eax
        jz      .ret
.gone:
        mov     dword [rbx+CN.gone], 1
.stop:
        mov     dword [stop_flag], 1
.ret:
        ret

reply_tick:                             ; after every token: a long call of a tool makes no pieces that could be sent
        call    plat_time_us
        call    meter_token
        mov     rcx, rax
        sub     rcx, [rq_since]
        cmp     rcx, 500000
        jb      .ret
        mov     [rq_since], rax
        SAVE    rbx
        mov     rbx, [rq_conn]
        call    check_gone
        call    stream_alive
        RESTORE rbx
.ret:
        ret

stream_alive:                           ; a sign of life when nothing has been sent for some time: many programs give up after a minute
        cmp     dword [rq_stream], 0
        je      .ret
        movsxd  rcx, dword [rq_ping]
        test    rcx, rcx
        jle     .ret
        imul    rcx, rcx, 1000000
        call    .since
        cmp     rax, rcx
        jb      .ret
        VTEXT   ":", 10, 10             ; a comment
        cmp     dword [rq_kind], RK_MESSAGES
        jne     events_send
        VTEXT   "event: ping", 10, 'data: {"type":"ping"}', 10, 10
        jmp     events_send
.since:
        push    rcx
        call    plat_time_us
        pop     rcx
        sub     rax, [stream_since]
.ret:
        ret

reply_progress:                         ; after every batch of the prompt: edi = tokens read, of esi
        SAVE    rbx, r12, r13
        mov     rbx, [rq_conn]
        mov     r12d, edi
        call    check_gone
        cmp     dword [rq_stream], 0
        je      .ret
        cmp     dword [rq_kind], RK_MESSAGES
        jae     .blocks
        cmp     dword [rq_progress], 0
        je      .silent
        call    reply_first
        PIECE_BEGIN
        cmp     dword [rq_kind], RK_CHAT
        jne     .own
        call    put_chat_piece
        PUT     '{}'
        call    put_chat_end
        jmp     .numbers
.own:
        PUT     '{"index":'
        call    put_rq_index
        PUT     ',"content":"","stop":false'
.numbers:
        call    put_progress
        PUT     '}'
        PIECE_END
.ret:
        RESTORE rbx, r12, r13
        ret
.blocks:
        call    blocks_first
        cmp     dword [rq_progress], 0
        je      .alive
        cmp     dword [rq_kind], RK_RESPONSES
        jne     .alive
        call    blocks_progress
        jmp     .ret
.silent:                                ; that the request is in work is to be seen at once
        cmp     dword [rbx+CN.streaming], 0
        jne     .alive
        call    stream_open
        call    rs_flush
.alive:
        call    stream_alive
        jmp     .ret

put_progress:                           ; ,"prompt_progress":{...}
        PUT     ',"prompt_progress":{"total":'
        mov     edi, [turn_count]
        call    put_int
        PUT     ',"cache":'
        mov     edi, [turn_kept]
        call    put_int
        PUT     ',"processed":'
        mov     edi, [n_past]
        call    put_int
        PUT     ',"time_ms":'
        call    plat_time_us
        sub     rax, [turn_since]
        mov     rdi, rax
        xor     edx, edx
        mov     rax, rdi
        mov     ecx, 1000
        div     rcx
        mov     rdi, rax
        call    put_int
        PUT     '}'
        ret

reply_piece:                            ; rdi = text, esi = bytes, edx = 1: thoughts
        SAVE    rbx, r12, r13, r14
        mov     rbx, [rq_conn]
        mov     r12, rdi
        mov     r13d, esi
        shl     r13, 32
        or      r13, V_STR
        mov     r14d, edx
        call    check_gone
        cmp     dword [rq_stream], 0
        je      .ret
        cmp     dword [rq_kind], RK_MESSAGES
        jae     .blocks
        call    reply_first
        PIECE_BEGIN
        mov     eax, [rq_kind]
        cmp     eax, RK_CHAT
        je      .chat
        cmp     eax, RK_TEXT
        je      .text
        PUT     '{"index":'
        call    put_rq_index
        PUT     ',"content":'
        mov     rsi, r13
        mov     rdx, r12
        call    put_text
        call    put_ids
        PUT     ',"stop":false,"id_slot":'
        call    region_number
        mov     edi, eax
        call    put_int
        PUT     ',"tokens_predicted":'
        mov     edi, [count_reply]
        call    put_int
        PUT     ',"tokens_evaluated":'
        mov     edi, [turn_count]
        call    put_int
        call    probs_new
        jz      .timings
        PUT     ',"completion_probabilities":'
        call    put_probs
        jmp     .timings
.text:
        PUT     '{"choices":[{"text":'
        mov     rsi, r13
        mov     rdx, r12
        call    put_text
        call    put_text_end
        jmp     .timings
.chat:
        call    put_chat_piece
        test    r14d, r14d
        jz      .answer
        PUT     '{"reasoning_content":'
        jmp     .content
.answer:
        PUT     '{"content":'
.content:
        mov     rsi, r13
        mov     rdx, r12
        call    put_text
        PUT     '}'
        call    put_chat_end
.timings:
        cmp     dword [rq_timings], 0
        je      .end
        call    plat_time_us
        sub     rax, [reply_since]
        mov     [time_reply], rax
        call    put_timings
.end:
        PUT     '}'
        PIECE_END
.ret:
        RESTORE rbx, r12, r13, r14
        ret
.blocks:
        call    blocks_piece
        jmp     .ret

reply_call:                             ; a call of a tool is complete: edi = its number
        SAVE    rbx, r12
        mov     rbx, [rq_conn]
        mov     r12d, edi
        call    check_gone
        cmp     dword [rq_stream], 0
        je      .ret
        cmp     dword [rq_kind], RK_MESSAGES
        jae     .blocks
        call    reply_first
        PIECE_BEGIN
        call    put_chat_piece
        PUT     '{"tool_calls":[{"index":'
        mov     edi, r12d
        call    put_int
        PUT     ',"type":"function",'
        mov     edi, r12d
        call    put_call
        PUT     '}]}'
        call    put_chat_end
        cmp     dword [rq_timings], 0
        je      .end
        call    plat_time_us
        sub     rax, [reply_since]
        mov     [time_reply], rax
        call    put_timings
.end:
        PUT     '}'
        PIECE_END
.ret:
        RESTORE rbx, r12
        ret
.blocks:
        call    blocks_call
        jmp     .ret

put_timings:                            ; ,"timings":{...}
        PUT     ',"timings":{"cache_n":'
        mov     edi, [turn_kept]
        call    put_int
        PUT     ',"prompt_n":'
        mov     edi, [count_prompt]
        call    put_int
        PUT     ',"prompt_ms":'
        mov     rdi, [time_prompt]
        call    put_ms
        PUT     ',"prompt_per_token_ms":'
        movsd   xmm0, [d_milli]
        mov     rdi, [time_prompt]
        mov     esi, [count_prompt]
        call    put_ratio
        PUT     ',"prompt_per_second":'
        movsd   xmm0, [d_1e6]
        mov     edi, [count_prompt]
        mov     rsi, [time_prompt]
        call    put_ratio
        PUT     ',"predicted_n":'
        mov     edi, [count_reply]
        call    put_int
        PUT     ',"predicted_ms":'
        mov     rdi, [time_reply]
        call    put_ms
        PUT     ',"predicted_per_token_ms":'
        movsd   xmm0, [d_milli]
        mov     rdi, [time_reply]
        mov     esi, [count_reply]
        call    put_ratio
        PUT     ',"predicted_per_second":'
        movsd   xmm0, [d_1e6]
        mov     edi, [count_reply]
        mov     rsi, [time_reply]
        call    put_ratio
        call    put_draft_timings
        PUT     '}'
        ret
put_usage:                              ; ,"usage":{...}
        mov     edi, [turn_count]
        mov     esi, [turn_kept]
        mov     edx, [count_reply]
put_usage_of:                           ; the same for: edi = tokens of the prompt, esi = those the cache had, edx = tokens written
        SAVE    r12, r13, r14
        mov     r12d, edi
        mov     r13d, esi
        mov     r14d, edx
        PUT     ',"usage":{"completion_tokens":'
        mov     edi, r14d
        call    put_int
        PUT     ',"prompt_tokens":'
        mov     edi, r12d
        call    put_int
        PUT     ',"total_tokens":'
        lea     edi, [r12+r14]
        call    put_int
        PUT     ',"prompt_tokens_details":{"cached_tokens":'
        mov     edi, r13d
        call    put_int
        PUT     '}}'
        RESTORE r12, r13, r14
        ret

put_reason:                             ; why the reply is over
        cmp     dword [rq_end], GEN_END
        je      .stop
        PUT     '"length"'
        ret
.stop:
        cmp     dword [rp_call_n], 0
        jne     .calls
        PUT     '"stop"'
        ret
.calls:
        PUT     '"tool_calls"'
        ret

reply_finish:                           ; the end of a stream, or the whole answer
        call    nobody_wants
        test    eax, eax
        jnz     .ret
        cmp     dword [rq_kind], RK_MESSAGES
        jae     blocks_finish
        cmp     dword [rq_kind], RK_OWN
        je      .own
        cmp     dword [rq_stream], 0
        je      .whole
        call    reply_first
        PIECE_BEGIN
        cmp     dword [rq_kind], RK_CHAT
        jne     .last_text
        PUT     '{"choices":[{"finish_reason":'
        call    put_reason
        PUT     ',"index":'
        call    put_rq_index
        PUT     ',"delta":{}'
        call    put_chat_end
        jmp     .last
.last_text:
        PUT     '{"choices":[{"text":"","index":'
        call    put_rq_index
        PUT     ',"logprobs":'
        call    put_logprobs
        PUT     ',"finish_reason":'
        call    put_reason
        PUT     '}]'
        LSTR    rdi, esi, 'text_completion'
        call    put_frame
        call    put_usage
.last:
        cmp     dword [rq_kind], RK_CHAT
        jne     .last_timings
        cmp     dword [rq_usage], 0     ; then they come with the piece after this one
        jne     .last_end
.last_timings:
        call    put_timings
.last_end:
        PUT     '}'
        PIECE_END
        cmp     dword [rq_kind], RK_CHAT
        jne     .over
        cmp     dword [rq_usage], 0
        je      .over
        call    many_usage              ; with several replies the last one sends the sums
        je      .ret
        PIECE_BEGIN
        PUT     '{"choices":[]'
        LSTR    rdi, esi, 'chat.completion.chunk'
        call    put_frame
        call    put_usage
        call    put_timings
        PUT     '}'
        PIECE_END
.over:
        cmp     qword [rbx+CN.many], 0  ; (others follow)
        jne     .ret
        VTEXT   "[DONE]"
        jmp     event_send
.ret:
        ret

.whole:
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        SB_BEGIN
        cmp     dword [rq_kind], RK_CHAT
        jne     .whole_text
        PUT     '{"choices":[{"finish_reason":'
        call    put_reason
        PUT     ',"index":'
        call    put_rq_index
        PUT     ',"message":{'
        call    put_message
        PUT     '}'
        call    probs_new
        jz      .no_probs
        PUT     ',"logprobs":'
        call    put_logprobs
.no_probs:
        PUT     '}]'
        LSTR    rdi, esi, 'chat.completion'
        jmp     .frame
.whole_text:
        PUT     '{"choices":[{"text":'
        call    .echo_answer
        PUT     ',"index":'
        call    put_rq_index
        PUT     ',"logprobs":'
        call    put_logprobs
        PUT     ',"finish_reason":'
        call    put_reason
        PUT     '}]'
        LSTR    rdi, esi, 'text_completion'
.frame:
        call    put_frame
        call    many_usage
        call    put_usage
        call    put_timings
        PUT     '}'
.send_whole:
        SB_END
        call    desk_leave
        mov     rsi, rax
        mov     edi, 200
        jmp     answer_json

.echo_answer:                           ; the text of the answer, with the prompt when that is wanted
        lea     rdx, [rp_answer]
        cmp     dword [rq_echo], V_UNDEF
        je      put_grown
        SB_BEGIN
        mov     rsi, [rq_echo]
        mov     rdx, [rq_echo+8]
        call    put_val
        lea     rdx, [rp_answer]
        call    text_value
        mov     rsi, rax
        call    put_val
        SB_END
        mov     rsi, rax
        jmp     put_text

.own:                                   ; the form of llama.cpp has all in the last piece, except the text
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        SB_BEGIN
        PUT     '{"index":'
        call    put_rq_index
        PUT     ',"content":'
        lea     rdx, [rp_answer]
        cmp     dword [rq_stream], 0
        je      .own_text
        lea     rdx, [no_answer]
.own_text:
        call    put_grown
        call    put_ids
        PUT     ',"id_slot":'
        call    region_number
        mov     edi, eax
        call    put_int
        PUT     ',"stop":true,"model":'
        mov     rsi, [rq_model]
        mov     rdx, [rq_model+8]
        call    put_text
        PUT     ',"tokens_predicted":'
        mov     edi, [count_reply]
        call    put_int
        PUT     ',"tokens_evaluated":'
        mov     edi, [turn_count]
        call    put_int
        PUT     ',"generation_settings":{'
        lea     rdi, [choice]
        call    put_settings
        PUT     ',"lora":'
        lea     rsi, [lora_wish]
        call    put_loras
        PUT     '},"prompt":'
        mov     rsi, [rq_prompt]
        mov     rdx, [rq_prompt+8]
        call    json_plain
        call    json_put
        PUT     ',"truncated":false,"stop_type":"'
        cmp     dword [rq_end], GEN_END
        jne     .own_limit
        cmp     dword [stop_found], 0
        jne     .own_word
        PUT     'eos'
        jmp     .own_type
.own_limit:
        PUT     'limit'
        jmp     .own_type
.own_word:
        PUT     'word'
.own_type:
        PUT     '","stopping_word":'
        mov     rsi, [stop_word]
        mov     rdx, [stop_word+8]
        cmp     dword [stop_found], 0
        jne     .own_stop
        VTEXT   ""
        mov     rsi, rax
.own_stop:
        call    put_text
        PUT     ',"tokens_cached":'
        mov     edi, [n_past]
        call    put_int
        call    probs_new
        jz      .own_timings
        PUT     ',"completion_probabilities":'
        call    put_probs
.own_timings:
        call    put_timings
        PUT     '}'
        cmp     dword [rq_stream], 0
        je      .send_whole
        SB_END
        call    desk_leave
        jmp     event_send

section .rdata
        align   8, db 0
no_answer:      dq 0, 0, 0
section CODE

; ---- the server --------------------------------------------------------

address_read:                           ; rdi = "127.0.0.1" -> eax = the address, its first byte lowest, ZF set: it is none
        SAVE    rbx, r12
        LSTR    rdx, ecx, "localhost"
        call    str_len
        mov     esi, eax
        push    rdi
        call    str_eq
        pop     rdi
        mov     eax, 0x0100007F
        je      .good
        xor     ebx, ebx
        xor     r12d, r12d
.part:
        call    parse_dec
        test    edx, edx
        jz      .bad
        cmp     rax, 255
        ja      .bad
        mov     ecx, r12d
        shl     ecx, 3
        shl     eax, cl
        or      ebx, eax
        inc     r12d
        cmp     r12d, 4
        je      .end
        cmp     byte [rdi], '.'
        jne     .bad
        inc     rdi
        jmp     .part
.end:
        cmp     byte [rdi], 0
        jne     .bad
        mov     eax, ebx
.good:
        or      ecx, 1
.ret:
        RESTORE rbx, r12
        ret
.bad:
        xor     ecx, ecx
        jmp     .ret

serve:                                  ; rdi = path of a model and rsi = its name, or 0: the program is a server from now on
        mov     r12, rdi
        mov     r13, rsi
        mov     dword [serving], 1
        call    plat_unix_time
        mov     [start_time], rax
        mov     rax, [opt_api_key]
        test    rax, rax
        jz      .no_key
        cmp     byte [rax], 0
        setne   al
        movzx   eax, al
        mov     [api_key_set], eax
.no_key:
        mov     r14d, 0x0100007F
        mov     rdi, [opt_host]
        test    rdi, rdi
        jz      .address
        call    address_read
        jnz     .host
        DIE     "--host needs an address like 127.0.0.1 or 0.0.0.0"
.host:
        mov     r14d, eax
.address:
        xor     eax, eax
        cmp     r14b, 127
        sete    al
        mov     [serve_home], eax
        test    r12, r12
        jz      .no_model
        mov     rdi, r12
        mov     rsi, r13
        cmp     qword [opt_alias], 0
        je      .use
        mov     rsi, [opt_alias]
.use:
        call    model_use               ; an error ends the program
.no_model:
        mov     r15d, 10                ; tries: the next port, when nobody has asked for a certain one
        mov     r12d, [opt_port]
        test    r12d, r12d
        jnz     .port_said
        mov     r12d, PORT_USUAL
        jmp     .port
.port_said:
        mov     r15d, 1
.port:
        lea     eax, [r12-1]
        cmp     eax, 65535
        jae     .no_port
        mov     edi, r12d
        mov     esi, r14d
        call    plat_listen
        test    eax, eax
        jnz     .ready
        inc     r12d
        dec     r15d
        jnz     .port
        dec     r12d
.no_port:
        call    log_on
        PRINT   "error: port "
        mov     edi, r12d
        call    out_dec
        PRINT   " cannot be used, perhaps another program has it; choose one with --port", 10
        mov     edi, 1
        jmp     plat_exit
.ready:
        ; the address, for the user and for the browser
        LSTR    rsi, ecx, "http://127.0.0.1:"
        lea     rdi, [line_buf]
        rep     movsb
        mov     eax, r12d
        call    put_dec
        mov     word [rdi], '/'
        call    log_on
        PRINT   10, NAME, " ", VERSION, " is ready.  Chat page: "
        lea     rdi, [line_buf]
        call    out_z
        PRINT   "   API: "
        lea     rdi, [line_buf]
        call    out_z
        PRINT   "v1", 10
        cmp     dword [serve_home], 0
        jne     .only_here
        PRINT   "Other computers of the network can use it too"
        cmp     dword [api_key_set], 0
        jne     .with_key
        PRINT   ", everybody without a key (--api-key KEY changes that)"
.with_key:
        PRINT   ".", 10
.only_here:
        PRINT   "Ctrl+C or closing this window ends the program.", 10
        call    log_off
        cmp     dword [opt_no_open], 0
        jne     .next
        cmp     dword [opt_open], 0
        je      .next
        lea     rdi, [line_buf]
        call    plat_open_url
.next:
        call    plat_accept
        cmp     rax, -1
        je      .next
        mov     rbx, rax
        cmp     dword [conn_count], CONN_MAX + CONN_REFUSED
        jae     .busy                   ; not even a thread to say so
        mov     rsi, rbx
        cmp     dword [conn_count], CONN_MAX
        jb      .served
        bts     rsi, 63                 ; one too many: it is told so
.served:
        lock inc dword [conn_count]
        lea     rdi, [connection]
        call    plat_thread
        test    eax, eax
        jnz     .next
        lock dec dword [conn_count]
.busy:
        mov     rdi, rbx
        call    plat_hangup
        jmp     .next
PORT_USUAL      equ 8137

arch_known:                             ; rdi, esi = name of a kind of model -> ecx = 1: this program can run it
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        lea     rbx, [arch_table]
.next:
        movzx   ecx, byte [rbx+10]
        test    ecx, ecx
        jz      .ret
        lea     rdx, [rbx+11]
        lea     rbx, [rdx+rcx]
        mov     rdi, r12
        mov     esi, r13d
        call    str_eq
        jne     .next
        mov     ecx, 1
.ret:
        RESTORE rbx, r12, r13
        ret
