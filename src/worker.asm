; ======================================================================
; worker.asm - "freedom worker": runs a range of layers for a program on
;              another computer (see net.asm for the whole of it)
;
; A worker serves one main program after the other.  It loads the model that
; this one names - from its own copy (-m) when that is the same file, else from
; the head of the file and the weights that are sent - builds the plan with the
; same settings, and keeps only the operations of its layers, behind one that
; takes the state that has come (b_take).  Every step then goes through
; decode_alone or batch_run, as it would in the program itself: texts, rewinding,
; snapshots and windows are done as ever.
;
; All that comes over the network is checked before it is used.
; ======================================================================

section .bss
        alignb  8
wk_sock         resq 1
wk_sum          resq 1                  ; the checksum of the plan
wk_first        resd 1                  ; the layers
wk_last         resd 1
wk_in           resd 1                  ; buffers that come
wk_out          resd 1                  ;   and that go back
wk_keeps        resd 1                  ; 1 = these layers remember something
wk_loaded       resd 1
wk_broken       resd 1                  ; 1 = the state did not come
wk_parts        resd 1
wk_exact        resb 8                  ; "f32" or "bf16"
wk_su           resb SU_size
wk_sizes        resb PARTS_MAX * 16     ; of every part: its size, and that of its head
wk_st           resb ST__size + SEATS_MAX * RR_size
wk_runs         resb SEATS_MAX * RUN_size
wk_tokens       resd 4096
wk_path         resb 4096
wk_count        resq 1                  ; of numbers that were given out
wk_none         resb 8                  ; an empty text

section CODE

; ---- waiting --------------------------------------------------------------

worker_run:
        mov     dword [net_worker], 1
        mov     dword [opt_kv_n], 0     ; a model is as the main program reads it
        mov     r14d, 0x0100007F
        mov     rdi, [opt_host]
        test    rdi, rdi
        jz      .host
        call    address_read
        jnz     .said
        DIE     "--host needs an address like 127.0.0.1 or 0.0.0.0"
.said:
        mov     r14d, eax
.host:
        mov     r12d, [opt_port]
        test    r12d, r12d
        jnz     .port
        mov     r12d, NET_PORT
.port:
        mov     edi, r12d
        mov     esi, r14d
        call    plat_listen
        test    eax, eax
        jnz     .listening
        DIE     "cannot listen there: the port is taken, or the address is none of this computer"
.listening:
        call    log_on
        PRINT   "worker: waiting for a main program on "
        mov     edi, r14d
        and     edi, 255
        call    out_dec
        PRINT   "."
        mov     edi, r14d
        shr     edi, 8
        and     edi, 255
        call    out_dec
        PRINT   "."
        mov     edi, r14d
        shr     edi, 16
        and     edi, 255
        call    out_dec
        PRINT   "."
        mov     edi, r14d
        shr     edi, 24
        call    out_dec
        PRINT   ":"
        mov     edi, r12d
        call    out_dec
        PRINT   10
        cmp     r14b, 127
        je      .near
        PRINT   "warning: others in the network can reach this worker, and nothing is encrypted", 10
        cmp     qword [opt_key], 0
        jne     .near
        PRINT   "warning: without --key anybody who reaches it can use it", 10
.near:
        call    log_off
.next:
        call    plat_accept
        cmp     rax, -1
        je      .next
        mov     [wk_sock], rax
        mov     dword [wk_loaded], 0
        lea     rax, [wk_serve]
        call    try
        test    ecx, ecx
        jnz     .over
        ; an error: the main program hears it, if it still listens
        mov     rdi, [wk_sock]
        mov     esi, NM_FAIL
        lea     rdx, [err_text]
        mov     ecx, [err_len]
        call    net_message
        call    log_on
        PRINT   "worker: "
        lea     rdi, [err_text]
        mov     esi, [err_len]
        call    out_str
        PRINT   10
        call    log_off
.over:
        mov     rdi, [wk_sock]
        call    plat_hangup
        call    wk_drop
        call    wk_release
        jmp     .next

wk_drop:                                ; a model, or what was opened to look at it, goes away
        mov     dword [model_open_now], 1
        mov     dword [wk_loaded], 0
        jmp     model_close

wk_release:                             ; the memory of a model that was sent
        SAVE    rbx, r12
        mov     r12d, [net_images_n]
        mov     dword [net_images_n], 0
        xor     ebx, ebx
.next:
        cmp     ebx, [wk_parts]
        jae     .done
        mov     eax, ebx
        shl     eax, 4
        lea     rcx, [net_images]
        mov     rdi, [rcx+rax]
        test    rdi, rdi
        jz      .skip
        mov     qword [rcx+rax], 0
        mov     rsi, [rcx+rax+8]
        add     rsi, 8192
        call    plat_release
.skip:
        inc     ebx
        jmp     .next
.done:
        mov     dword [wk_parts], 0
        RESTORE rbx, r12
        ret

; One main program, from its first message to its last
wk_serve:
        SAVE    rbx, r12, r13, r14
        sub     rsp, 256
        ; CHALLENGE
        mov     rdi, rsp
        mov     ecx, CHL_size / 4
        xor     eax, eax
        rep     stosd
        mov     dword [rsp+CHL.magic], NET_MAGIC
        mov     dword [rsp+CHL.proto], NET_PROTO
        movups  xmm0, [net_version]
        movups  [rsp+CHL.version], xmm0
        call    wk_nonce                ; -> 64 digits at [rsp+128]
        lea     rsi, [rsp+128]
        lea     rdi, [rsp+CHL.nonce]
        mov     ecx, 32
        rep     movsb
        mov     rdi, [wk_sock]
        mov     esi, NM_CHALLENGE
        mov     rdx, rsp
        mov     ecx, CHL_size
        call    net_message
        test    eax, eax
        jz      .gone
        ; the number that the answer has to be: behind the CHALLENGE
        lea     r12, [rsp+CHL.nonce]
        sub     rsp, 256
        mov     rdi, r12
        mov     rsi, rsp
        call    net_answer
        mov     rdi, [wk_sock]
        call    net_take
        cmp     eax, NM_HELLO
        jne     .stranger
        cmp     rdx, HE_size
        jne     .stranger
        mov     rdi, [wk_sock]
        lea     rsi, [rsp+96]
        mov     edx, HE_size
        call    net_get
        test    eax, eax
        jz      .gone2
        cmp     dword [rsp+96+HE.magic], NET_MAGIC
        jne     .stranger
        cmp     dword [rsp+96+HE.proto], NET_PROTO
        jne     .other
        mov     rax, [rsp+96+HE.version]
        cmp     rax, [net_version]
        jne     .other
        xor     eax, eax                ; the answer, in a time that does not tell how much of it is right
        xor     ecx, ecx
.compare:
        mov     dl, [rsp+rcx]
        xor     dl, [rsp+96+HE.answer+rcx]
        or      al, dl
        inc     ecx
        cmp     ecx, 64
        jb      .compare
        test    al, al
        jnz     .key
        add     rsp, 256
        ; (a model that is still here would look like memory that is taken)
        cmp     dword [wk_loaded], 0
        je      .empty
        call    wk_drop
        call    wk_release
.empty:
        ; INFO
        mov     rdi, rsp
        mov     ecx, INF_size / 4
        xor     eax, eax
        rep     stosd
        call    plat_free_memory
        mov     [rsp+INF.free], rax
        call    gpu_room_now
        mov     [rsp+INF.card], rax
        call    wk_what
        mov     rdi, [wk_sock]
        mov     esi, NM_INFO
        mov     rdx, rsp
        mov     ecx, INF_size
        call    net_message
        test    eax, eax
        jz      .gone
        mov     rdi, [wk_sock]
        xor     esi, esi                ; a main program may be quiet for a long time
        call    plat_sock_time
.message:
        mov     rdi, [wk_sock]
        call    net_take
        mov     rbx, rdx
        cmp     eax, NM_SETUP
        je      .setup
        cmp     eax, NM_STEP
        je      .step
        test    eax, eax
        jz      .gone
        DIE     "a message that a worker does not know"
.setup:
        mov     rdi, rbx
        call    wk_setup
        jmp     .message
.step:
        mov     rdi, rbx
        call    wk_step
        jmp     .message
.gone:
        add     rsp, 256
        RESTORE rbx, r12, r13, r14
        ret
.gone2:
        add     rsp, 256
        jmp     .gone
.stranger:
        DIE     "who has connected is not this program"
.other:
        DIE     "the main program is another version than this worker"
.key:
        DIE     "the key is not the right one (--key)"

wk_nonce:                               ; [rsp+8+128] of the caller: 64 digits that have not been before
        SAVE    rbx
        sub     rsp, SHA_size + 40
        call    plat_time_us
        mov     [rsp+SHA_size], rax
        rdtsc
        mov     [rsp+SHA_size+8], eax
        mov     [rsp+SHA_size+12], edx
        mov     rax, [wk_sock]
        mov     [rsp+SHA_size+16], rax
        inc     qword [wk_count]
        mov     rax, [wk_count]
        mov     [rsp+SHA_size+24], rax
        mov     rdi, rsp
        call    sha_begin
        mov     rdi, rsp
        lea     rsi, [rsp+SHA_size]
        mov     edx, 32
        call    sha_add
        mov     rdi, rsp
        lea     rsi, [rsp+SHA_size+40+8+8+128]
        call    sha_end
        add     rsp, SHA_size + 40
        RESTORE rbx
        ret

wk_what:                                ; [rsp+8+INF.what] of the caller = what this computer is, for the main program
        lea     rdi, [rsp+8+INF.what]
        push    rdi
        call    plat_cores
        pop     rdi
        cmp     dword [opt_threads], 0
        jle     .all
        mov     eax, [opt_threads]
.all:
        call    put_dec
        LSTR    rsi, ecx, " processor cores"
        rep     movsb
        cmp     qword [opt_ngl], 0
        je      .ret
        LSTR    rsi, ecx, ", graphics processors (-ngl)"
        rep     movsb
.ret:
        ret

; ---- loading ----------------------------------------------------------------

; rdi = bytes of the SETUP message
wk_setup:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 16
        mov     r15, rdi                ; bytes that are left of it
        cmp     dword [wk_loaded], 0
        je      .fresh
        call    wk_drop
        call    wk_release
.fresh:
        cmp     r15, SU_size + 16
        jb      .bad
        mov     rdi, [wk_sock]
        lea     rsi, [wk_su]
        mov     edx, SU_size
        call    net_get
        test    eax, eax
        jz      .gone
        sub     r15, SU_size
        mov     eax, [wk_su+SU.parts]
        dec     eax
        cmp     eax, PARTS_MAX - 1
        ja      .bad
        mov     eax, [wk_su+SU.layers]
        dec     eax
        cmp     eax, LAYERS_MAX - 1
        ja      .bad
        mov     eax, [wk_su+SU.first]
        cmp     eax, [wk_su+SU.last]
        jae     .bad
        mov     eax, [wk_su+SU.last]
        cmp     eax, [wk_su+SU.layers]
        ja      .bad
        mov     eax, [wk_su+SU.ctx]
        sub     eax, 1
        cmp     eax, TOKENS_MAX - 1
        ja      .bad
        mov     eax, [wk_su+SU.batch]
        sub     eax, 1
        cmp     eax, 4096 - 1
        ja      .bad
        mov     eax, [wk_su+SU.batch]
        cmp     eax, [wk_su+SU.ctx]
        ja      .bad
        cmp     dword [wk_su+SU.exact], 1
        ja      .bad
        cmp     byte [wk_su+SU.name+255], 0
        jne     .bad
        ; the name is that of a file, not a way to another folder
        lea     rsi, [wk_su+SU.name]
        cmp     byte [rsi], 0
        je      .bad
        cmp     byte [rsi], '.'
        je      .bad
.letter:
        mov     al, [rsi]
        inc     rsi
        test    al, al
        jz      .name_ok
        cmp     al, '/'
        je      .bad
        cmp     al, '\'
        je      .bad
        cmp     al, ':'
        je      .bad
        jmp     .letter
.name_ok:
        ; the sizes of the parts
        mov     eax, [wk_su+SU.parts]
        shl     eax, 4
        mov     r12d, eax
        cmp     r15, r12
        jb      .bad
        mov     rdi, [wk_sock]
        lea     rsi, [wk_sizes]
        mov     rdx, r12
        call    net_get
        test    eax, eax
        jz      .gone
        sub     r15, r12
        xor     ebx, ebx
        xor     r13d, r13d              ; bytes of all heads
.sizes:
        mov     eax, ebx
        shl     eax, 4
        lea     rcx, [wk_sizes]
        mov     rdx, [rcx+rax+8]        ; its head
        cmp     rdx, 1 << 30
        ja      .bad
        cmp     rdx, [rcx+rax]
        ja      .bad
        mov     rdx, [rcx+rax]
        mov     rsi, 1 << 42
        cmp     rdx, rsi
        ja      .bad
        add     r13, [rcx+rax+8]
        inc     ebx
        cmp     ebx, [wk_su+SU.parts]
        jb      .sizes
        cmp     r13, r15
        jne     .bad
        ; room for the parts, and their heads
        mov     eax, [wk_su+SU.parts]
        mov     [wk_parts], eax
        lea     rdi, [net_images]
        mov     ecx, PARTS_MAX * 16 / 8
        xor     eax, eax
        rep     stosq
        xor     ebx, ebx
.part:
        mov     eax, ebx
        shl     eax, 4
        lea     rcx, [wk_sizes]
        mov     r12, [rcx+rax]          ; size
        mov     r14, [rcx+rax+8]        ; head
        lea     rdi, [r12+8192]
        call    plat_reserve
        test    rax, rax
        jz      .memory
        mov     rbp, rax
        mov     eax, ebx
        shl     eax, 4
        lea     rcx, [net_images]
        mov     [rcx+rax], rbp
        mov     [rcx+rax+8], r12
        mov     rdi, rbp
        lea     rsi, [r14+4096]
        call    plat_commit
        test    eax, eax
        jz      .memory
        mov     rdi, [wk_sock]
        mov     rsi, rbp
        mov     rdx, r14
        call    net_get
        test    eax, eax
        jz      .gone
        inc     ebx
        cmp     ebx, [wk_su+SU.parts]
        jb      .part
        ; is the same file here?
        call    wk_look
        mov     r12d, eax
        mov     [rsp], eax
        mov     rdi, [wk_sock]
        mov     esi, NM_HAVE
        mov     rdx, rsp
        mov     ecx, 4
        call    net_message
        test    eax, eax
        jz      .gone
        test    r12d, r12d
        jnz     .own
        ; the weights come
        mov     eax, [wk_parts]
        mov     [net_images_n], eax
        lea     rdi, [wk_su+SU.name]
        call    gguf_open
        ; (small ones are there in any case, as zeros: some are looked at while the model is loaded.  So are plain
        ; matrices whose rows are no multiple of 16: they are all rewritten then, see tn_pad)
        mov     rbx, [gg_tens]
        mov     r13, [gg_ntens]
.small:
        test    r13, r13
        jz      .tensors
        cmp     dword [rbx+TN.blkn], 0  ; (a type that is not known: its place was not checked)
        je      .small_next
        cmp     qword [rbx+TN.bytes], 4 << 20
        jbe     .room
        cmp     dword [rbx+TN.class], CL_F
        jne     .small_next
        test    byte [rbx+TN.ne0], 15
        jz      .small_next
.room:
        call    wk_room
        test    eax, eax
        jz      .memory
.small_next:
        add     rbx, TN_size
        dec     r13
        jmp     .small
.tensors:
        mov     rdi, [wk_sock]
        call    net_take
        cmp     eax, NM_LOAD
        je      .loaded
        cmp     eax, NM_TENSOR
        jne     .gone
        mov     r14, rdx
        cmp     r14, 8
        jb      .bad
        mov     rdi, [wk_sock]
        mov     rsi, rsp
        mov     edx, 8
        call    net_get
        test    eax, eax
        jz      .gone
        mov     rax, [rsp]
        cmp     rax, [gg_ntens]
        jae     .bad
        imul    rbx, rax, TN_size
        add     rbx, [gg_tens]
        sub     r14, 8
        cmp     r14, [rbx+TN.bytes]
        jne     .bad
        cmp     dword [rbx+TN.blkn], 0  ; (a type that is not known: its place was not checked)
        je      .bad
        call    wk_room
        test    eax, eax
        jz      .memory
        mov     rdi, [wk_sock]
        mov     rsi, [rbx+TN.data]
        mov     rdx, r14
        call    net_get
        test    eax, eax
        jz      .gone
        jmp     .tensors
.loaded:
        call    wk_drop                 ; (the memory of the parts stays)
        lea     rdi, [wk_su+SU.name]
        jmp     .load
.own:
        lea     rdi, [wk_path]
.load:
        call    wk_load
        mov     rax, [wk_sum]
        mov     [rsp], rax
        mov     rdi, [wk_sock]
        mov     esi, NM_READY
        mov     rdx, rsp
        mov     ecx, RY_size
        call    net_message
        test    eax, eax
        jz      .gone
        call    log_on
        PRINT   "worker: layers "
        mov     edi, [wk_first]
        call    out_dec
        PRINT   "-"
        mov     edi, [wk_last]
        dec     edi
        call    out_dec
        PRINT   " of "
        lea     rdi, [wk_su+SU.name]
        call    out_z
        cmp     r12d, 0
        je      .sent
        PRINT   ", weights from the file here"
        jmp     .told
.sent:
        PRINT   ", weights from the main program"
.told:
        cmp     qword [opt_ngl], 0
        je      .line
        call    gpu_say
.line:
        PRINT   10
        call    log_off
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad:
        DIE     "the description of the model that was sent does not hold together"
.gone:
        DIE     "the connection broke while a model was sent"
.memory:
        DIE     "not enough memory for this model (with a copy of the file here, -m, less is needed)"

; The memory of the tensor rbx in a model that is sent -> eax = 1: it is there
wk_room:
        mov     rdi, [rbx+TN.data]
        mov     rsi, [rbx+TN.bytes]
        add     rsi, 64
        jmp     plat_commit

; Is the file of wk_su here?  -m names it, or a folder that holds it.  -> eax = 1: yes, its path is in wk_path
wk_look:
        SAVE    rbx, r12, r13
        mov     r12, [opt_model]
        test    r12, r12
        jz      .no
        xor     r13d, r13d              ; 0: in that folder, 1: the file itself
.way:
        lea     rdi, [wk_path]
        mov     rsi, r12
        mov     ecx, 3000
.copy:
        mov     al, [rsi]
        test    al, al
        jz      .copied
        mov     [rdi], al
        inc     rsi
        inc     rdi
        dec     ecx
        jnz     .copy
        jmp     .no
.copied:
        test    r13d, r13d
        jnz     .end
        mov     byte [rdi], '/'
        inc     rdi
        lea     rsi, [wk_su+SU.name]
        mov     ecx, 256
        rep     movsb
.end:
        mov     byte [rdi], 0
        lea     rax, [wk_same]
        lea     rdi, [wk_path]
        call    try
        test    ecx, ecx
        jz      .drop
        test    eax, eax
        jz      .drop
        call    wk_drop
        mov     eax, 1
        jmp     .ret
.drop:
        call    wk_drop
        inc     r13d
        cmp     r13d, 2
        jb      .way
.no:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

wk_same:                                ; rdi = path of a model file -> eax = 1: it is the one of wk_su
        push    rdi
        push    rdi
        call    plat_map_file           ; (it has to be there: no message about each place that is looked at)
        pop     rdi
        pop     rdi
        test    rax, rax
        jz      .no
        push    rdi
        push    rdi
        mov     rdi, rax
        mov     rsi, rdx
        call    plat_unmap
        pop     rdi
        pop     rdi
        call    gguf_open
        mov     rax, [gg_size]
        cmp     rax, [wk_su+SU.size]
        jne     .no
        sub     rsp, 80
        mov     rdi, rsp
        call    net_file_sum
        mov     rsi, rsp
        lea     rdi, [wk_su+SU.sum]
        mov     ecx, 64
        repe    cmpsb
        sete    al
        movzx   eax, al
        add     rsp, 80
        ret
.no:
        xor     eax, eax
        ret

; rdi = path of the model (or its name, for one that is in memory): loads the range of wk_su
wk_load:
        SAVE    rbx, r12
        mov     r12, rdi
        mov     eax, [wk_su+SU.first]
        mov     [wk_first], eax
        mov     eax, [wk_su+SU.last]
        mov     [wk_last], eax
        mov     eax, [wk_su+SU.ctx]
        mov     [opt_ctx], eax
        mov     eax, [wk_su+SU.batch]
        mov     [opt_batch], eax
        mov     dword [wk_exact], 'bf16'
        mov     byte [wk_exact+4], 0
        cmp     dword [wk_su+SU.exact], 0
        je      .kv
        mov     dword [wk_exact], 'f32'
.kv:
        lea     rax, [wk_exact]
        mov     [opt_kv], rax
        lea     rax, [wk_none]          ; no vocabulary is needed: tokens come as numbers
        mov     [opt_ids], rax
        mov     eax, [wk_su+SU.rough]
        mov     [opt_rough], eax
        call    act_init                ; (the table of activations follows it)
        lea     rsi, [wk_su+SU.rope]    ; RoPE as the command line of the main program says
        lea     rdi, [rp_said]
        mov     ecx, 9
        rep     movsd
        mov     rdi, r12
        call    model_read
        cmp     qword [gg_ntens], 0
        je      .bad
        mov     eax, [hp_layers]
        cmp     eax, [wk_su+SU.layers]
        jne     .bad
        mov     eax, [wk_su+SU.all]
        mov     [all_logits], eax
        call    model_sizes
        mov     eax, [wk_su+SU.ctx]     ; exactly as the main program has it
        mov     [n_ctx], eax
        mov     eax, [wk_su+SU.batch]
        mov     [n_batch], eax
        mov     dword [ctx_auto], 0
        call    engine_init
        call    regions_begin
        cmp     dword [pool_running], 0
        jne     .running
        inc     dword [pool_running]
        call    pool_start
.running:
        mov     eax, [wk_su+SU.batch]
        cmp     eax, [n_batch]
        jne     .bad
        mov     dword [wk_loaded], 1
        RESTORE rbx, r12
        ret
.bad:
        DIE     "the model here is not the one of the main program"

; The plan of a worker: the operations of its layers, with b_take in front.  (Called as net_cut)
wk_cut:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     eax, [wk_last]
        cmp     eax, [hp_layers]
        ja      .bad
        lea     rcx, [layer_ops]
        mov     r14, [rcx+rax*8]        ; behind the range
        mov     eax, [wk_first]
        mov     r12, [rcx+rax*8]        ; where it begins
        mov     rdi, r12
        call    net_mask
        mov     [wk_in], eax
        mov     rdi, r14
        call    net_mask
        mov     [wk_out], eax
        mov     [plan_after], eax       ; (they have to come back from a graphics processor)
        mov     rdi, r12
        mov     rsi, r14
        mov     edx, [wk_first]
        mov     ecx, [wk_last]
        call    net_sum
        mov     [wk_sum], rax
        ; the other layers have nothing here
        xor     ecx, ecx
        lea     rbx, [layers]
        xor     r8d, r8d                ; 1 = the layers of the range remember something
.layer:
        cmp     ecx, [wk_first]
        jb      .away
        cmp     ecx, [wk_last]
        jae     .away
        mov     eax, [rbx+LY.caches]
        or      eax, [rbx+LY.block]
        or      r8d, eax
        cmp     qword [rbx+LY.state_bytes], 0
        je      .next
        mov     r8d, 1
        jmp     .next
.away:
        mov     dword [rbx+LY.away], 1
        mov     dword [rbx+LY.caches], 0
        mov     dword [rbx+LY.window], 0
        mov     qword [rbx+LY.source], 0
.next:
        add     rbx, LY_size
        inc     ecx
        cmp     ecx, [hp_layers]
        jb      .layer
        mov     [wk_keeps], r8d
        ; the new plan
        mov     rdi, r14
        sub     rdi, r12
        add     rdi, OP_size + 4096
        call    mem_alloc
        mov     r15, rax
        lea     rcx, [b_take]
        mov     [r15+OP.fn], rcx
        mov     dword [r15+OP.wait], 1
        lea     rdi, [r15+OP_size]
        mov     rsi, r12
        mov     rcx, r14
        sub     rcx, r12
        shr     ecx, 3
        rep     movsq
        mov     r13, rdi                ; its end
        ; what was remembered ends here
        mov     rax, [plan_keep]
        cmp     rax, r12
        jbe     .no_keep
        cmp     rax, r14
        jae     .all_keep
        sub     rax, r12
        lea     rax, [r15+rax+OP_size]
        jmp     .keep
.no_keep:
        lea     rax, [r15+OP_size]
        jmp     .keep
.all_keep:
        mov     rax, r13
.keep:
        mov     [plan_keep], rax
        ; where its layers begin now
        xor     ecx, ecx
        lea     r8, [layer_ops]
.at:
        mov     rax, [r8+rcx*8]
        cmp     rax, r12
        cmovb   rax, r12
        cmp     rax, r14
        cmova   rax, r14
        sub     rax, r12
        lea     rax, [r15+rax+OP_size]
        mov     [r8+rcx*8], rax
        inc     ecx
        cmp     ecx, [hp_layers]
        jbe     .at
        mov     [plan_base], r15
        mov     [plan_text], r15
        mov     [plan_end], r13
        mov     [plan_embd], r13
        lea     rcx, [bufs]
        mov     dword [rcx+B_L*BF_size+BF.width], 0
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad:
        DIE     "the model has not so many layers"

; ---- a step ------------------------------------------------------------------

; rdi = bytes of the STEP message
wk_step:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 16
        mov     r15, rdi
        cmp     dword [wk_loaded], 0
        je      .bad
        cmp     r15, ST__size + RR_size
        jb      .bad
        mov     rdi, [wk_sock]
        lea     rsi, [wk_st]
        mov     edx, ST__size
        call    net_get
        test    eax, eax
        jz      .gone
        sub     r15, ST__size
        mov     r12d, [wk_st+ST_.runs]
        lea     eax, [r12-1]
        cmp     eax, SEATS_MAX - 1
        ja      .bad
        test    dword [wk_st+ST_.flags], SF_BATCH
        jnz     .runs
        cmp     r12d, 1
        jne     .bad
.runs:
        imul    r13d, r12d, RR_size
        cmp     r15, r13
        jb      .bad
        mov     rdi, [wk_sock]
        lea     rsi, [wk_st+ST__size]
        mov     rdx, r13
        call    net_get
        test    eax, eax
        jz      .gone
        sub     r15, r13
        ; every run
        lea     rbx, [wk_st+ST__size]
        xor     r13d, r13d              ; tokens of all
        xor     r14d, r14d              ; columns of all
        mov     ebp, r12d
.check:
        mov     eax, [rbx+RR.region]
        cmp     eax, SEATS_MAX
        jae     .bad
        mov     eax, [rbx+RR.n]
        lea     ecx, [rax-1]
        cmp     ecx, [n_batch]
        jae     .bad
        add     r13d, eax
        cmp     r13d, [n_batch]
        ja      .bad
        mov     ecx, [rbx+RR.past]
        cmp     ecx, [n_ctx]
        ja      .bad
        add     ecx, eax
        cmp     ecx, [n_ctx]
        ja      .bad
        cmp     dword [rbx+RR.high], 1 << 30
        ja      .bad
        cmp     dword [rbx+RR.want], 4096
        ja      .bad
        mov     ecx, [rbx+RR.cols]
        cmp     ecx, eax
        ja      .bad
        mov     edx, [rbx+RR.skip]
        add     edx, ecx
        cmp     edx, eax
        ja      .bad
        test    dword [wk_st+ST_.flags], SF_BATCH
        jz      .checked
        cmp     [rbx+RR.first], r14d
        jne     .bad
        add     r14d, ecx
.checked:
        add     rbx, RR_size
        dec     ebp
        jnz     .check
        ; the columns
        mov     eax, [wk_st+ST_.cols]
        test    dword [wk_st+ST_.flags], SF_BATCH
        jz      .alone_cols
        cmp     eax, r14d
        jne     .bad
        jmp     .cols_ok
.alone_cols:
        lea     ecx, [rax-1]
        cmp     ecx, r13d
        jae     .bad
        mov     ecx, [wk_st+ST_.first]
        cmp     ecx, r13d
        jae     .bad
        add     ecx, eax
        cmp     ecx, r13d
        ja      .bad
        cmp     [wk_st+ST_.pick], r13d
        jae     .bad
.cols_ok:
        mov     eax, r13d
        shl     eax, 2
        cmp     r15, rax
        jb      .bad
        cmp     r13d, 4096
        ja      .bad
        mov     rdi, [wk_sock]
        lea     rsi, [wk_tokens]
        mov     edx, r13d
        shl     edx, 2
        call    net_get
        test    eax, eax
        jz      .gone
        mov     eax, r13d
        shl     eax, 2
        sub     r15, rax
        ; tokens that the model has not
        xor     ecx, ecx
        lea     rdx, [wk_tokens]
.token:
        mov     eax, [rdx+rcx*4]
        cmp     eax, [hp_vocab]
        jae     .bad
        inc     ecx
        cmp     ecx, r13d
        jb      .token
        ; and what is left are the state
        mov     edi, [wk_in]
        xor     esi, esi
        mov     ecx, [wk_st+ST_.cols]
        call    net_state
        cmp     rax, r15
        jne     .bad
        ; the texts where the main program has them
        lea     rbx, [wk_st+ST__size]
        lea     r14, [wk_runs]
        lea     r13, [wk_tokens]
        mov     ebp, r12d
.text:
        mov     eax, [rbx+RR.region]
.new:
        cmp     eax, [regions_n]
        jb      .there
        push    rax
        push    rax
        call    region_new
        pop     rax
        pop     rax
        jmp     .new
.there:
        imul    edi, eax, RG_size
        lea     rax, [regions]
        add     rdi, rax
        mov     [r14+RUN.region], rdi
        call    region_enter
        mov     eax, [n_past]
        cmp     eax, [rbx+RR.past]
        je      .placed
        cmp     dword [wk_keeps], 0
        je      .set
        cmp     eax, [rbx+RR.past]
        jb      .lost
        mov     edi, [rbx+RR.past]
        call    cache_rewind
        cmp     eax, [rbx+RR.past]
        je      .placed
        jmp     .lost
.set:
        mov     eax, [rbx+RR.past]
        mov     [n_past], eax
.placed:
        mov     eax, [rbx+RR.high]
        mov     [n_high], eax
        mov     [r14+RUN.tokens], r13
        mov     eax, [rbx+RR.n]
        mov     [r14+RUN.n], eax
        lea     r13, [r13+rax*4]
        mov     eax, [rbx+RR.want]
        mov     [r14+RUN.want], eax
        add     rbx, RR_size
        add     r14, RUN_size
        dec     ebp
        jnz     .text
        mov     dword [wk_broken], 0
        test    dword [wk_st+ST_.flags], SF_BATCH
        jz      .alone
        lea     rdi, [wk_runs]
        mov     esi, r12d
        call    batch_run
        jmp     .done
.alone:
        lea     rdi, [wk_tokens]
        mov     esi, [wk_st+ST__size+RR.n]
        mov     edx, DO_LOGITS
        test    dword [wk_st+ST_.flags], SF_KEEP
        jz      .go
        mov     edx, DO_KEEP
.go:
        call    decode_alone
.done:
        cmp     dword [wk_broken], 0
        jne     .gone
        ; the answer
        xor     eax, eax
        mov     [rsp+SR.cols], eax
        mov     [rsp+SR.cropped], eax
        test    dword [wk_st+ST_.flags], SF_KEEP
        jnz     .kept
        mov     eax, [d_cols]
        xor     ecx, ecx
        test    dword [wk_st+ST_.flags], SF_BATCH
        jz      .alone_out
        mov     eax, [ba_cols]
        mov     ecx, [ba_cropped]
        jmp     .out
.alone_out:
        cmp     eax, [wk_st+ST__size+RR.n]
        setb    cl
.out:
        mov     [rsp+SR.cols], eax
        mov     [rsp+SR.cropped], ecx
        mov     edi, [wk_out]
        xor     esi, esi
        mov     ecx, eax
        call    net_state
        mov     rbx, rax
        mov     rdi, [wk_sock]
        mov     esi, NM_STATE
        lea     rdx, [rbx+SR_size]
        call    net_head
        test    eax, eax
        jz      .gone
        mov     rdi, [wk_sock]
        mov     rsi, rsp
        mov     edx, SR_size
        call    net_put
        test    eax, eax
        jz      .gone
        mov     edi, [wk_out]
        mov     rsi, [wk_sock]
        xor     edx, edx
        mov     ecx, [rsp+SR.cols]
        call    net_state
        test    eax, eax
        jz      .gone
        jmp     .ret
.kept:
        mov     rdi, [wk_sock]
        mov     esi, NM_STATE
        mov     rdx, rsp
        mov     ecx, SR_size
        call    net_message
        test    eax, eax
        jz      .gone
.ret:
        add     rsp, 16
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad:
        DIE     "a step that does not hold together"
.lost:
        DIE     "this worker does not have the text so far (it was started again?)"
.gone:
        DIE     "the connection broke in the middle of a step"

; The first operation of a worker: the state that has come goes into the buffers
b_take:
        mov     edi, [wk_in]
        mov     rsi, [wk_sock]
        mov     edx, 1
        mov     ecx, [wk_st+ST_.cols]
        call    net_state
        test    eax, eax
        jnz     .here
        mov     dword [wk_broken], 1
.here:
        test    dword [wk_st+ST_.flags], SF_BATCH
        jnz     .batch
        mov     eax, [wk_st+ST_.cols]
        mov     [d_cols], eax
        mov     eax, [wk_st+ST_.first]
        mov     [d_first], eax
        mov     eax, [wk_st+ST_.pick]
        mov     [d_pick], eax
        xor     eax, eax
        test    dword [wk_st+ST_.flags], SF_ALL
        setnz   al
        mov     [d_all], eax
        ret
.batch:
        lea     rsi, [wk_st+ST__size]
        lea     rdi, [wk_runs]
        mov     ecx, [wk_st+ST_.runs]
.run:
        mov     eax, [rsi+RR.cols]
        mov     [rdi+RUN.cols], eax
        mov     eax, [rsi+RR.skip]
        mov     [rdi+RUN.skip], eax
        mov     eax, [rsi+RR.first]
        mov     [rdi+RUN.first], eax
        add     rsi, RR_size
        add     rdi, RUN_size
        dec     ecx
        jnz     .run
        mov     eax, [wk_st+ST_.cols]
        mov     [ba_cols], eax
        xor     eax, eax
        test    dword [wk_st+ST_.flags], SF_CROPPED
        setnz   al
        mov     [ba_cropped], eax
        jmp     batch_home
