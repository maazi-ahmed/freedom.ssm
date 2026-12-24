; ======================================================================
; command.asm - what the command line asks for
; ======================================================================

section CODE

command:
        lea     rdi, [talk_arena]
        call    use_arena
        call    read_texts
        cmp     dword [net_worker], 0
        jne     worker_run
        cmp     dword [opt_devices], 0
        jne     command_devices
        cmp     qword [opt_picture_test], 0
        jne     pic_test
        cmp     dword [opt_list], 0
        jne     command_list
        cmp     qword [opt_search], 0
        jne     command_search
        cmp     qword [opt_remove], 0
        jne     command_remove
        cmp     dword [opt_pull], 0
        jne     command_pull

        mov     eax, [opt_bench]
        test    eax, [opt_serve]
        jnz     lg_run
        ; a server, or a conversation in this window?
        mov     rax, [opt_host]
        or      rax, [opt_api_key]
        jnz     .server
        cmp     dword [opt_port], 0
        jne     .server
        cmp     dword [opt_open], 0
        jne     .server
        mov     rax, [opt_model]
        or      rax, [opt_hf]
        or      rax, [opt_prompt]
        jnz     .window
        mov     eax, [opt_run]
        or      eax, [opt_bench]
        or      eax, [opt_info]
        jnz     .window
        cmp     dword [opt_serve], 0
        jne     .server
        mov     dword [opt_open], 1     ; nothing was said at all: the page
.server:
        cmp     dword [opt_run], 0
        jne     .window
        mov     dword [opt_serve], 1
.window:
        call    lora_begin
        call    vis_begin
        call    draft_begin
        mov     rax, [opt_model]
        or      rax, [opt_hf]
        jnz     .model
        xor     edi, edi
        cmp     dword [opt_serve], 0
        jne     serve                   ; it is chosen on the page
        call    model_menu
.model:
        call    model_wanted
        mov     rdi, rax
        mov     rsi, rdx
        cmp     dword [opt_bench], 0
        jne     bench_run
        cmp     dword [opt_serve], 0
        jne     serve

        mov     rax, [opt_tokenize]     ; for these the vocabulary is enough
        or      rax, [opt_detokenize]
        or      rax, [opt_grammars]
        jnz     .look
        cmp     dword [opt_info], 0
        jne     .look
        xor     eax, eax
        cmp     qword [opt_ids], 0
        setne   al
        cmp     dword [opt_embed], 0
        je      .scores
        xor     eax, eax
.scores:
        cmp     dword [opt_seats_test], 0
        je      .every
        xor     eax, eax
        mov     dword [logit_cols], 16
.every:
        mov     [all_logits], eax       ; that test wants the scores of every token
        call    model_open
        call    show_model
        cmp     dword [opt_embed], 0
        jne     .vectors
        call    must_write
.vectors:
        cmp     dword [rc_diffuse], 0
        je      .in_order
        mov     rax, [opt_dump]
        mov     ecx, [opt_embed]
        or      ecx, [opt_bench]
        or      rax, rcx
        jz      diffuse
.in_order:
        cmp     qword [opt_ids], 0
        jne     test_logits
        cmp     dword [opt_embed], 0
        jne     embed_texts
        call    chat_load
        cmp     qword [opt_prompt], 0
        jne     one_answer
        jmp     chat
.look:
        call    model_read
        mov     rax, [opt_tokenize]
        or      rax, [opt_detokenize]
        jnz     show_tokens
        cmp     qword [opt_grammars], 0
        jne     grammars_file
        cmp     qword [gg_ntens], 0
        je      show_vocab
        call    show_model
        jmp     show_ends

; Texts that stand in files, and the one that ends a reply
section .bss
        alignb  8
arg_arena       resb AR_size
section CODE
read_texts:
        push    qword [ar_now]
        lea     rdi, [arg_arena]
        mov     [ar_now], rdi
        lea     rcx, [opt_prompt_file]
        lea     rdx, [opt_prompt]
        call    .file
        lea     rcx, [opt_system_file]
        lea     rdx, [opt_system]
        call    .file
        lea     rcx, [opt_grammar_file]
        lea     rdx, [opt_grammar]
        call    .file
        lea     rcx, [opt_schema_file]
        lea     rdx, [opt_schema]
        call    .file
        call    form_options
        mov     rdi, [opt_stop]
        test    rdi, rdi
        jz      .ret
        call    str_len
        mov     rdx, rdi
        shl     rax, 32
        jz      .ret
        or      rax, V_STR
        SAVE    rax, rdx
        call    list_new
        mov     [arg_stops], rdx
        mov     rdi, rdx
        RESTORE rsi, rdx
        call    list_add
.ret:
        pop     qword [ar_now]
        ret
.file:                                  ; [rcx] = path or 0, [rdx] = where its text belongs
        mov     rdi, [rcx]
        test    rdi, rdi
        jz      .file_ret
        push    rdx
        call    plat_map_file
        test    rax, rax
        jz      .bad
        mov     rdi, rax
        mov     esi, edx
        call    text_z
        pop     rdx
        mov     [rdx], rax
.file_ret:
        ret
.bad:
        DIE     "cannot read the file with the text, the grammar or the schema"

; search WORDS
command_search:
        cmp     dword [opt_offline], 0
        jne     .offline
        mov     rdi, [opt_search]
        call    str_len
        mov     rdx, rdi
        mov     ecx, eax
        call    search_url
        mov     rdi, rdx
        call    http_text
        cmp     ecx, 200
        jne     net_error
        mov     rdi, rax
        mov     rsi, rdx
        call    json_read
        cmp     eax, V_LIST
        jne     .strange
        mov     r12, [rdx+LS.at]
        mov     r13d, [rdx+LS.n]
        xor     r14d, r14d
.next:
        call    found_next
        jz      .done
        inc     r14d
        mov     rdi, [fm_now+FM.id+8]
        mov     esi, [fm_now+FM.id+4]
        call    out_str
        PRINT   "   "
        mov     rdi, [fm_now+FM.weights]
        test    rdi, rdi
        jz      .no_weights
        call    .short
        PRINT   " weights, "
.no_weights:
        mov     rdi, [fm_now+FM.downloads]
        call    .short
        PRINT   " downloads"
        cmp     dword [fm_now+FM.gated], 0
        je      .open
        PRINT   ", restricted access"
.open:
        cmp     dword [fm_now+FM.known], 0
        jne     .line
        PRINT   ", not supported yet ("
        mov     rdi, [fm_now+FM.arch+8]
        mov     esi, [fm_now+FM.arch+4]
        call    out_str
        PRINT   ")"
.line:
        PRINT   10
        jmp     .next
.done:
        call    log_on
        test    r14d, r14d
        jz      .nothing
        PRINT   10, "'freedom run USER/REPO' downloads one of them and starts it, 'freedom run USER/REPO:Q8_0' takes a certain quant.", 10
        jmp     .end
.nothing:
        PRINT   "Nothing found.", 10
.end:
        xor     edi, edi
        jmp     plat_exit
.offline:
        DIE     "--offline forbids to ask Hugging Face"
.strange:
        DIE     "Hugging Face gave an answer that this program does not understand"
.short:                                 ; rdi = number: "4.2 billion", "270 million", "812"
        cvtsi2sd xmm0, rdi
        cmp     rdi, 1000000
        jb      out_dec
        cmp     rdi, 1000000000
        jae     .billions
        divsd   xmm0, [d_1e6]
        mov     edi, 1
        call    out_fix
        PRINT   " M"
        ret
.billions:
        divsd   xmm0, [d_1e9]
        mov     edi, 1
        call    out_fix
        PRINT   " G"
        ret

; No model was named: which one?  -> it stands in [opt_model]
model_menu:
        SAVE    rbx, r12, r13, r14
        call    log_on
        call    models_scan
        mov     rbx, rax
        mov     r14, rax
        xor     r12d, r12d
        test    rbx, rbx
        jz      .picks
        PRINT   10, "Models on this computer:", 10
.mine:
        mov     rdi, [rbx+ML.id]
        mov     rsi, [rbx+ML.size]
        xor     edx, edx
        call    .line
        mov     rbx, [rbx+ML.next]
        test    rbx, rbx
        jnz     .mine
.picks:
        PRINT   10, "Models to download:", 10
        lea     r13, [pick_table]
.pick:
        mov     rax, r13
        call    pick_next
        jz      .ask
        mov     r13, rax
        SAVE    rdi, rdx, rcx, r8
        mov     rdi, rsi
        call    str_len
        mov     esi, eax
        mov     rax, r14
        call    models_find
        mov     rbx, rax
        RESTORE rdi, rdx, rcx, r8
        test    rbx, rbx
        jnz     .pick                   ; it is here already
        mov     rsi, r8
        mov     rdx, rcx
        call    .line
        jmp     .pick
.ask:
        PRINT   10, "Number, or USER/REPO of a model on Hugging Face: "
        call    log_off
        lea     rdi, [menu_line]
        mov     esi, 1000
        call    plat_read_line
        test    eax, eax
        jle     .none
        lea     rdi, [menu_line]
        mov     byte [rdi+rax], 0
        mov     [opt_model], rdi
        call    parse_dec
        test    edx, edx
        jz      .ret
        cmp     byte [rdi], 0
        jne     .ret                    ; a name that begins with digits
        test    eax, eax
        jz      .none
        cmp     eax, r12d
        ja      .none
        mov     ebx, eax
.my_number:
        test    r14, r14
        jz      .pick_number
        mov     rsi, [r14+ML.id]
        mov     r14, [r14+ML.next]
        dec     ebx
        jnz     .my_number
        lea     rdi, [menu_line]        ; a copy: the list does not stay
        mov     ecx, 1000
        call    copy_z
        jmp     .ret
.pick_number:                           ; the lines are counted in the same way as they were shown
        call    models_scan
        mov     r14, rax
        lea     r13, [pick_table]
.pick_again:
        mov     rax, r13
        call    pick_next
        jz      .none
        mov     r13, rax
        push    rsi
        mov     rdi, rsi
        call    str_len
        mov     esi, eax
        mov     rax, r14
        call    models_find
        pop     rsi
        test    rax, rax
        jnz     .pick_again
        mov     [opt_model], rsi
        dec     ebx
        jnz     .pick_again
.ret:
        RESTORE rbx, r12, r13, r14
        ret
.none:
        xor     edi, edi
        jmp     plat_exit
.line:                                  ; rdi = name, rsi = bytes, rdx = note or 0: a line with a number in front
        SAVE    rdi, rsi, rdx
        inc     r12d
        cmp     r12d, 10
        jae     .two
        PRINT   " "
.two:
        PRINT   " "
        mov     edi, r12d
        call    out_dec
        PRINT   "  "
        mov     rdi, [rsp+16]
        call    out_z
        PRINT   "  "
        mov     rdi, [rsp+8]
        call    out_size
        cmp     qword [rsp], 0
        je      .no_note
        PRINT   ", "
        mov     rdi, [rsp]
        call    out_z
.no_note:
        PRINT   10
        add     rsp, 24
        ret
section .bss
menu_line       resb 1024
section CODE
