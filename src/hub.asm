; ======================================================================
; hub.asm - the models on this computer, and those on Hugging Face
; ======================================================================
;
; A model is kept as  models/USER/REPOSITORY/FILE.gguf ; its name is USER/REPOSITORY:QUANT,
; as llama.cpp calls it.  A file that lies in the folder itself has its own name.
; Everything here that makes texts needs the desk (http.asm); in the window there is only one
; thread, and nobody to ask.

section .bss
        alignb  8
md_text         resb 3072               ; the folder of the models, with a slash at its end
md_other        resb 3072               ; where they go when that one cannot be written
md_n            resd 1
md_said         resd 1                  ; 1 = the user has said which folder it is
hf_url          resb 512                ; https://huggingface.co, or what HF_ENDPOINT says
hf_key          resq 1                  ; for models with restricted access, 0 = none
hf_key_room     resb 512

section .text

put_zero:                               ; a 0 behind the text that is being written, it does not count
        xor     edi, edi
        call    put_char
        dec     qword [sb_n]
        ret

put_z:                                  ; rdi = text that ends in 0
        call    str_len
        mov     esi, eax
        jmp     put

; ---- the folder --------------------------------------------------------

folder_text:                            ; rdi = room for 3072 bytes, rsi = path: a copy with a slash at its end
        mov     ecx, 3000
.next:
        lodsb
        stosb
        test    al, al
        jz      .end
        dec     ecx
        jnz     .next
        inc     rdi
.end:
        dec     rdi
        mov     al, [rdi-1]
        cmp     al, '/'
        je      .ret
        cmp     al, '\'
        je      .ret
        mov     word [rdi], '/'
.ret:
        ret

folder_is:                              ; rdi = path -> ZF clear when there is such a folder
        lea     rsi, [.nothing]
        xor     edx, edx
        call    plat_dir
        test    eax, eax
        ret
.nothing:
        ret

hub_init:                               ; where the models are, and where they come from
        SAVE    rbx, r12
        sub     rsp, 3072
        mov     rbx, rsp
        mov     rsi, [opt_models_dir]
        test    rsi, rsi
        jnz     .said
        LSTR    rdi, ecx, "FREEDOM_MODELS", 0
        mov     rsi, rbx
        mov     edx, 3000
        call    plat_env
        mov     rsi, rbx
        test    eax, eax
        jz      .beside
.said:
        mov     dword [md_said], 1
        lea     rdi, [md_text]
        call    folder_text
        jmp     .folder
.beside:                                ; next to the program, or at home
        LSTR    rdi, ecx, HOME_ENV, 0
        mov     rsi, rbx
        mov     edx, 2900
        call    plat_env
        test    eax, eax
        jz      .no_home
        lea     rdi, [md_other]
        mov     rsi, rbx
        call    folder_text
        lea     rdi, [md_other]
        call    str_len
        add     rdi, rax
        LSTR    rsi, ecx, "freedom-models/", 0
        rep     movsb
.no_home:
        call    .program
        call    .is_there
        jnz     .folder
        mov     eax, [r12-4]            ; the program can lie in a folder bin, next to that of the models
        or      eax, 0x00202020
        cmp     eax, 'bin/'
        je      .bin
        cmp     eax, 'bin\'
        jne     .home
.bin:
        sub     r12, 4
        call    .is_there
        jnz     .folder
        call    .program
        mov     rdi, r12
        LSTR    rsi, ecx, "models/", 0
        rep     movsb
.home:
        cmp     byte [md_other], 0
        je      .folder
        lea     rdi, [md_other]
        call    folder_is
        jz      .folder
        lea     rsi, [md_other]
        lea     rdi, [md_text]
        call    folder_text
.folder:
        lea     rdi, [md_text]
        call    str_len
        mov     [md_n], eax
  %ifndef UNIX
        mov     ecx, eax
.slashes:                               ; all of them the same
        dec     ecx
        js      .address
        cmp     byte [rdi+rcx], '\'
        jne     .slashes
        mov     byte [rdi+rcx], '/'
        jmp     .slashes
.address:
  %endif
        LSTR    rdi, ecx, "HF_ENDPOINT", 0
        lea     rsi, [hf_url]
        mov     edx, 500
        call    plat_env
        lea     rdi, [hf_url]
        test    eax, eax
        jnz     .slash
        LSTR    rsi, ecx, "https://huggingface.co", 0
        rep     movsb
        jmp     .key
.slash:
        cmp     byte [rdi+rax-1], '/'
        jne     .key
        mov     byte [rdi+rax-1], 0
.key:
        mov     rax, [opt_hf_token]
        test    rax, rax
        jnz     .key_set
        LSTR    rdi, ecx, "HF_TOKEN", 0
        lea     rsi, [hf_key_room]
        mov     edx, 500
        call    plat_env
        test    eax, eax
        jz      .ret
        lea     rax, [hf_key_room]
.key_set:
        mov     [hf_key], rax
.ret:
        add     rsp, 3072
        RESTORE rbx, r12
        ret
.program:                               ; the folder of the program -> r12 = where its text ends
        lea     rdi, [md_text]
        call    plat_program_dir
        lea     r12, [md_text]
        add     r12, rax
        ret
.is_there:                              ; models/ behind that -> ZF clear: there is such a folder
        mov     rdi, r12
        LSTR    rsi, ecx, "models/", 0
        rep     movsb
        lea     rdi, [md_text]
        jmp     folder_is

folder_ready:                           ; before a download: the folder must be there -> an error if it cannot be
        lea     rdi, [md_text]
        call    plat_make_dir
        lea     rdi, [md_text]
        call    folder_is
        jnz     .ret
        cmp     dword [md_said], 0
        jne     .no
        cmp     byte [md_other], 0
        je      .no
        lea     rdi, [md_other]
        call    plat_make_dir
        lea     rdi, [md_other]
        call    folder_is
        jz      .no
        lea     rsi, [md_other]
        lea     rdi, [md_text]
        call    folder_text
        lea     rdi, [md_text]
        call    str_len
        mov     [md_n], eax
.ret:
        ret
.no:
        call    fail_begin
        PRINT   "cannot make the folder "
        lea     rdi, [md_text]
        call    out_z
        PRINT   " - choose another one with --models-dir"
        jmp     fail_end

; ---- names of files ----------------------------------------------------

section .bss
        alignb  8
np_tag          resq 1                  ; "Q4_K_M" in the name
np_tag_n        resd 1                  ; 0 = there is none
np_base         resd 1                  ; bytes of the name without .gguf and without the numbers of a part
np_part         resd 1                  ; a model can be cut into several files: which one is it,
np_parts        resd 1                  ;   and of how many
section .rdata
; in the names of files that are no models by themselves
no_model_names: NAMES   "mmproj", "imatrix", "mtp-", "eagle3-", "dflash-", "dspark-"
section .text

same_letters:                           ; rdi, esi = rdx, ecx, capital or not? -> ZF; rdi, rdx kept
        cmp     esi, ecx
        jne     .ret
        test    ecx, ecx
        jz      .ret
.next:
        movzx   eax, byte [rdi+rcx-1]
        movzx   r8d, byte [rdx+rcx-1]
        cmp     eax, r8d
        je      .same
        or      eax, 32
        or      r8d, 32
        cmp     eax, r8d
        jne     .ret
        lea     eax, [rax-'a']
        cmp     eax, 25
        ja      .no
.same:
        dec     ecx
        jnz     .next
.ret:
        ret
.no:
        or      eax, 1
        ret

name_only:                              ; rdi, esi = path -> rdi, esi = what follows the last slash
        mov     ecx, esi
.back:
        test    ecx, ecx
        jz      .ret
        mov     al, [rdi+rcx-1]
        cmp     al, '/'
        je      .cut
        cmp     al, '\'
        je      .cut
        dec     ecx
        jmp     .back
.cut:
        add     rdi, rcx
        sub     esi, ecx
.ret:
        ret

model_file:                             ; rdi, esi = name of a file -> ZF set: a model, and np_* say what it is called
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        mov     dword [np_part], 1
        mov     dword [np_parts], 1
        mov     dword [np_tag_n], 0
        cmp     esi, 6
        jb      .no
        lea     rdi, [r12+r13-5]
        mov     esi, 5
        LSTR    rdx, ecx, ".gguf"
        call    same_letters
        jne     .no
        lea     rbx, [no_model_names]
.other:
        movzx   ecx, byte [rbx]
        test    ecx, ecx
        jz      .is
        lea     r8, [rbx+1]
        lea     rbx, [r8+rcx]
        shl     rcx, 32
        or      rcx, V_STR
        mov     rsi, r13
        shl     rsi, 32
        or      rsi, V_STR
        mov     rdx, r12
        xor     edi, edi
        call    find_text
        test    rax, rax
        js      .other
.no:
        or      eax, 1
        jmp     .ret
.is:
        sub     r13d, 5                 ; -00001-of-00003 ?
        cmp     r13d, 16
        jb      .whole
        lea     rdi, [r12+r13-15]
        cmp     byte [rdi], '-'
        jne     .whole
        cmp     dword [rdi+6], '-of-'
        jne     .whole
        inc     rdi
        call    .number
        js      .whole
        mov     r8d, eax
        add     rdi, 9
        call    .number
        js      .whole
        test    eax, eax
        jz      .whole
        mov     [np_part], r8d
        mov     [np_parts], eax
        sub     r13d, 15
.whole:
        mov     [np_base], r13d
        mov     ecx, r13d               ; the tag: letters, digits and _ behind the last - or .
.tag:
        test    ecx, ecx
        jz      .yes
        movzx   eax, byte [r12+rcx-1]
        cmp     eax, '-'
        je      .tag_end
        cmp     eax, '.'
        je      .tag_end
        cmp     eax, '_'
        je      .tag_next
        lea     edx, [rax-'0']
        cmp     edx, 9
        jbe     .tag_next
        or      eax, 32
        sub     eax, 'a'
        cmp     eax, 25
        ja      .yes
.tag_next:
        dec     ecx
        jmp     .tag
.tag_end:
        lea     rax, [r12+rcx]
        mov     [np_tag], rax
        sub     r13d, ecx
        mov     [np_tag_n], r13d
.yes:
        cmp     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret
.number:                                ; five digits at rdi -> eax, SF set: they are something else; rdi, r8 kept
        xor     eax, eax
        xor     ecx, ecx
.digit:
        movzx   edx, byte [rdi+rcx]
        sub     edx, '0'
        cmp     edx, 9
        ja      .bad
        imul    eax, eax, 10
        add     eax, edx
        inc     ecx
        cmp     ecx, 5
        jb      .digit
        test    eax, eax
        ret
.bad:
        or      eax, -1
        ret

put_tag:                                ; the tag in capitals
        SAVE    rbx, r12
        mov     rbx, [np_tag]
        mov     r12d, [np_tag_n]
.next:
        dec     r12d
        js      .ret
        movzx   edi, byte [rbx]
        inc     rbx
        lea     eax, [rdi-'a']
        cmp     eax, 25
        ja      .put
        sub     edi, 32
.put:
        call    put_char
        jmp     .next
.ret:
        RESTORE rbx, r12
        ret

; ---- models on this computer -------------------------------------------

struc ML                                ; a model
  .next         resq 1
  .id           resq 1                  ; both texts end in 0
  .path         resq 1                  ; of its first file
  .size         resq 1                  ; bytes of all its files
  .id_n         resd 1
  .path_n       resd 1
  .parts        resd 1                  ; files there should be,
  .found        resd 1                  ;   and there are
endstruc

struc SD                                ; a folder that is looked through
  .path         resq 1                  ; with a slash at its end
  .path_n       resd 1
  .depth        resd 1                  ; 0 = the folder of all models
  .id           resq 1                  ; "USER/" or "USER/REPOSITORY"
  .id_n         resd 1
                resd 1
endstruc

section .bss
        alignb  8
ms_first        resq 1
section .text

models_scan:                            ; -> rax = the first one (ML), 0 = there are none
        mov     qword [ms_first], 0
        mov     edi, SD_size
        call    ar_alloc
        lea     rcx, [md_text]
        mov     [rax+SD.path], rcx
        mov     ecx, [md_n]
        mov     [rax+SD.path_n], ecx
        mov     rdx, rax
        lea     rsi, [scan_one]
        mov     rdi, [rax+SD.path]
        call    plat_dir
        mov     rax, [ms_first]
        ret

scan_one:                               ; rdi = name, esi = 1 for a folder, rdx = bytes, rcx = SD it is in
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rcx
        mov     r12, rdi
        mov     r13, rdx
        call    str_len
        mov     r14d, eax
        cmp     byte [r12], '.'         ; hidden
        je      .ret
        test    esi, esi
        jz      .file

        cmp     dword [rbx+SD.depth], 5
        jae     .ret
        mov     edi, SD_size
        call    ar_alloc
        mov     r15, rax
        SB_BEGIN
        mov     rdi, [rbx+SD.path]
        mov     esi, [rbx+SD.path_n]
        call    put
        mov     rdi, r12
        mov     esi, r14d
        call    put
        PUT     "/"
        call    put_zero
        SB_END
        mov     [r15+SD.path], rdx
        shr     rax, 32
        mov     [r15+SD.path_n], eax
        mov     eax, [rbx+SD.depth]
        inc     eax
        mov     [r15+SD.depth], eax
        mov     rcx, [rbx+SD.id]
        mov     edx, [rbx+SD.id_n]
        cmp     eax, 2
        ja      .folder_id              ; deeper folders do not change the name
        SB_BEGIN
        mov     rdi, [rbx+SD.id]
        mov     esi, [rbx+SD.id_n]
        call    put
        mov     rdi, r12
        mov     esi, r14d
        call    put
        cmp     dword [r15+SD.depth], 2
        je      .repository
        PUT     "/"
.repository:
        SB_END
        mov     rcx, rdx
        mov     rdx, rax
        shr     rdx, 32
.folder_id:
        mov     [r15+SD.id], rcx
        mov     [r15+SD.id_n], edx
        mov     rdi, [r15+SD.path]
        lea     rsi, [scan_one]
        mov     rdx, r15
        call    plat_dir
        jmp     .ret

.file:
        mov     rdi, r12
        mov     esi, r14d
        call    model_file
        jne     .ret
        ; the path of its first file
        SB_BEGIN
        mov     rdi, [rbx+SD.path]
        mov     esi, [rbx+SD.path_n]
        call    put
        mov     rdi, r12
        mov     esi, r14d
        cmp     dword [np_parts], 1
        je      .one_file
        mov     esi, [np_base]
        call    put
        PUT     "-00001"
        mov     ecx, [np_base]
        lea     rdi, [r12+rcx+6]
        mov     esi, r14d
        sub     esi, ecx
        sub     esi, 6
.one_file:
        call    put
        call    put_zero
        SB_END
        mov     r15, rdx
        shr     rax, 32
        mov     ebp, eax
        mov     rdx, [ms_first]         ; is it known already, by another part?
.known:
        test    rdx, rdx
        jz      .new
        mov     rdi, [rdx+ML.path]
        mov     esi, [rdx+ML.path_n]
        push    rdx
        mov     rdx, r15
        mov     ecx, ebp
        call    str_eq
        pop     rdx
        je      .part
        mov     rdx, [rdx+ML.next]
        jmp     .known
.part:
        inc     dword [rdx+ML.found]
        add     [rdx+ML.size], r13
        jmp     .ret
.new:
        mov     edi, ML_size
        call    ar_alloc
        xchg    r15, rax
        mov     [r15+ML.path], rax
        mov     [r15+ML.path_n], ebp
        mov     [r15+ML.size], r13
        mov     eax, [np_parts]
        mov     [r15+ML.parts], eax
        mov     dword [r15+ML.found], 1
        ; its name
        SB_BEGIN
        mov     rdi, [rbx+SD.id]
        mov     esi, [rbx+SD.id_n]
        call    put
        cmp     dword [rbx+SD.depth], 2
        jb      .own_name
        cmp     dword [np_tag_n], 0
        je      .no_tag
        PUT     ":"
        call    put_tag
        jmp     .named
.no_tag:
        PUT     ":"
.own_name:
        mov     rdi, r12
        mov     esi, [np_base]
        call    put
.named:
        call    put_zero
        SB_END
        call    .place
        jne     .add
        SB_BEGIN                        ; another one has that name: this one is called like its file
        mov     rdi, [rbx+SD.id]
        mov     esi, [rbx+SD.id_n]
        call    put
        PUT     "/"
        mov     rdi, r12
        mov     esi, [np_base]
        call    put
        call    put_zero
        SB_END
        call    .place
.add:                                   ; rcx = where the pointer to it belongs
        mov     rax, [rcx]
        mov     [r15+ML.next], rax
        mov     [rcx], r15
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.place:                                 ; rax, rdx = name of r15 -> rcx = its place, ZF set: it is taken
        mov     [r15+ML.id], rdx
        shr     rax, 32
        mov     [r15+ML.id_n], eax
        lea     rcx, [ms_first]
.place_next:
        mov     rdi, [rcx]
        test    rdi, rdi
        jz      .free
        mov     rsi, [rdi+ML.id]
        mov     r8, rdx
.letter:
        movzx   eax, byte [r8]
        movzx   r9d, byte [rsi]
        inc     r8
        inc     rsi
        call    .small
        xchg    eax, r9d
        call    .small
        cmp     r9d, eax
        jne     .order
        test    eax, eax
        jnz     .letter
        ret                             ; the same
.order:
        jb      .free
        mov     rcx, rdi                ; ML.next is its first field
        jmp     .place_next
.free:
        or      eax, 1
        ret
.small:                                 ; eax = letter -> the small one
        lea     r10d, [rax-'A']
        cmp     r10d, 25
        ja      .small_ret
        add     eax, 32
.small_ret:
        ret

; Which of them is meant?  rax = the first ML, rdi, esi = its name, the name of the repository with
; or without :QUANT and USER/, or the name of the file  -> rax = ML, 0 = none
models_find:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     r15, rax
        xor     ebp, ebp                ; one that would do
        mov     rbx, rax
.next:
        test    rbx, rbx
        jz      .end
        mov     rdi, [rbx+ML.id]
        mov     esi, [rbx+ML.id_n]
        call    .same                   ; its name
        je      .found
        call    name_only               ; without the user
        call    .same
        je      .good
        mov     rdi, [rbx+ML.id]        ; without the quant
        mov     esi, [rbx+ML.id_n]
        call    host_end                ; up to the colon
        call    .same
        je      .some_quant
        call    name_only
        call    .same
        je      .some_quant
        mov     rdi, [rbx+ML.path]      ; the file
        mov     esi, [rbx+ML.path_n]
        call    name_only
        call    .same
        je      .good
        sub     esi, 5
        call    .same
        je      .good
.step:
        mov     rbx, [rbx+ML.next]
        jmp     .next
.some_quant:                            ; the usual one, else the first
        mov     rdi, [rbx+ML.id]
        mov     esi, [rbx+ML.id_n]
        cmp     esi, 7
        jb      .good
        lea     rdi, [rdi+rsi-7]
        mov     esi, 7
        LSTR    rdx, ecx, ":Q4_K_M"
        call    str_eq
        jne     .good
        mov     rbp, rbx
        jmp     .step
.good:
        test    rbp, rbp
        cmovz   rbp, rbx
        jmp     .step
.found:
        mov     rbp, rbx
.end:
        mov     rax, rbp
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.same:                                  ; rdi, esi = the name we look for? both kept
        mov     rdx, r12
        mov     ecx, r13d
        jmp     same_letters

; ---- models worth a try ------------------------------------------------

section .rdata
; short name, repository and quant, bytes, name, what is special about it
%macro PICK 5
        dq      %3
        db      %1, 0, %2, 0, %4, 0, %5, 0
%endmacro
        align   8, db 0
pick_table:
        PICK    "gemma3:270m", "ggml-org/gemma-3-270m-it-GGUF:Q8_0", 291545600, "Gemma 3 270M", \
                "tiny, to try the program"
        PICK    "qwen3.5:0.8b", "unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", 532517120, "Qwen 3.5 0.8B", \
                "small, for slow computers; can think"
        PICK    "lfm2.5:1.2b", "LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M", 730895168, "LFM 2.5 1.2B", \
                "very fast"
        PICK    "gemma3:1b", "ggml-org/gemma-3-1b-it-GGUF:Q4_K_M", 806058240, "Gemma 3 1B", \
                "small, knows many languages"
        PICK    "qwen3.5:2b", "unsloth/Qwen3.5-2B-GGUF:Q4_K_M", 1280835840, "Qwen 3.5 2B", \
                "good for its size; can think"
        PICK    "llama3.2:3b", "unsloth/Llama-3.2-3B-Instruct-GGUF:Q4_K_M", 2019377600, "Llama 3.2 3B", \
                "well known, quick answers"
        PICK    "phi4-mini", "unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M", 2491874272, "Phi 4 mini", \
                "good at mathematics and code"
        PICK    "qwen3.5:4b", "unsloth/Qwen3.5-4B-GGUF:Q4_K_M", 2740937888, "Qwen 3.5 4B", \
                "a good choice for most computers; can think"
        PICK    "gemma4:e2b", "unsloth/gemma-4-E2B-it-GGUF:Q4_K_M", 3106738272, "Gemma 4 E2B", \
                "knows many languages; can think"
        PICK    "gemma4:e4b", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M", 4977171584, "Gemma 4 E4B", \
                "better answers, knows many languages; can think"
        PICK    "lfm2.5:8b", "LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M", 5155564768, "LFM 2.5 8B-A1B", \
                "large but fast: only an eighth of it works on each word"
        PICK    "qwen3.5:9b", "unsloth/Qwen3.5-9B-GGUF:Q4_K_M", 5680522464, "Qwen 3.5 9B", \
                "very good answers; can think"
        PICK    "gemma4:12b", "unsloth/gemma-4-12B-it-GGUF:Q4_K_M", 7121861440, "Gemma 4 12B", \
                "very good answers, for computers with 16 GB; can think"
pick_end:
section .text

pick_next:                              ; rax = pick -> rdi = short name, rsi = repository, rdx = name, rcx = note,
        mov     rdi, rax                ;   r8 = bytes, rax = the one after it; ZF set: that was all
        lea     rcx, [pick_end]
        cmp     rax, rcx
        jae     .none
        mov     r8, [rdi]
        add     rdi, 8
        push    rdi
        call    .skip
        push    rdi
        call    .skip
        push    rdi
        call    .skip
        push    rdi
        call    .skip
        mov     rax, rdi
        pop     rcx
        pop     rdx
        pop     rsi
        pop     rdi
        or      r9d, 1
        ret
.skip:
        push    rcx
        xor     eax, eax
        mov     ecx, 1024
        repne   scasb
        pop     rcx
        ret
.none:
        cmp     eax, eax
        ret

pick_find:                              ; rdi, esi = short name -> rdi, esi = the repository, ZF clear: there is none
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        lea     rax, [pick_table]
.next:
        call    pick_next
        jz      .none
        mov     rbx, rax
        push    rsi
        call    str_len
        mov     esi, eax
        mov     rdx, r12
        mov     ecx, r13d
        call    same_letters
        pop     rdi
        je      .found
        mov     rax, rbx
        jmp     .next
.found:
        call    str_len
        mov     esi, eax
        cmp     eax, eax
        jmp     .ret
.none:
        mov     rdi, r12
        mov     esi, r13d
        or      eax, 1
.ret:
        RESTORE rbx, r12, r13
        ret

; ---- questions to Hugging Face -----------------------------------------

struc GT                                ; an answer that is collected
  .at           resq 1
  .n            resq 1
  .room         resq 1
endstruc
GT_MOST         equ 64 << 20

section .text

; The answer to an address.  rdi = address -> ecx = status of HTTP (0: no connection),
; rax = the data (plat_free gives it back; 0 = none), rdx = bytes
http_text:
        SAVE    rbx
        sub     rsp, GT_size
        mov     rbx, rsp
        xor     eax, eax
        mov     [rbx+GT.at], rax
        mov     [rbx+GT.n], rax
        mov     [rbx+GT.room], rax
        xor     esi, esi
        lea     rdx, [.more]
        mov     rcx, rbx
        mov     r8, [hf_key]
        call    plat_http
        mov     ecx, eax
        mov     rax, [rbx+GT.at]
        mov     rdx, [rbx+GT.n]
        add     rsp, GT_size
        RESTORE rbx
        ret
.more:                                  ; rdi = data, rsi = bytes, rdx = GT
        SAVE    rbx, r12, r13
        mov     rbx, rdx
        mov     r12, rdi
        mov     r13, rsi
        mov     rax, [rbx+GT.n]
        add     rax, r13
        cmp     rax, [rbx+GT.room]
        jbe     .fits
        cmp     rax, GT_MOST
        ja      .stop
        lea     rdi, [rax*2+65536]
        mov     [rbx+GT.room], rdi
        call    plat_alloc
        mov     rdi, rax
        mov     rsi, [rbx+GT.at]
        mov     rcx, [rbx+GT.n]
        mov     [rbx+GT.at], rax
        push    rsi
        rep     movsb
        pop     rdi
        test    rdi, rdi
        jz      .fits
        call    plat_free
.fits:
        mov     rdi, [rbx+GT.at]
        add     rdi, [rbx+GT.n]
        mov     rsi, r12
        mov     rcx, r13
        add     [rbx+GT.n], r13
        rep     movsb
        mov     eax, 1
        jmp     .ret
.stop:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

put_url:                                ; rdi, esi = text, edx = 1: slashes stay: written so that it can stand in an address
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        lea     r12, [rdi+rsi]
        mov     r13d, edx
.next:
        cmp     rbx, r12
        jae     .ret
        movzx   edi, byte [rbx]
        inc     rbx
        mov     eax, edi
        sub     eax, '0'
        cmp     eax, 9
        jbe     .plain
        mov     eax, edi
        or      eax, 32
        sub     eax, 'a'
        cmp     eax, 25
        jbe     .plain
        cmp     edi, '-'
        je      .plain
        cmp     edi, '.'
        je      .plain
        cmp     edi, '_'
        je      .plain
        cmp     edi, '~'
        je      .plain
        cmp     edi, '/'
        jne     .code
        test    r13d, r13d
        jnz     .plain
.code:
        push    rdi
        mov     edi, '%'
        call    put_char
        mov     edi, [rsp]
        shr     edi, 4
        call    .digit
        pop     rdi
        and     edi, 15
        call    .digit
        jmp     .next
.plain:
        call    put_char
        jmp     .next
.digit:
        cmp     edi, 10
        jb      .low
        add     edi, 'A'-'0'-10
.low:
        add     edi, '0'
        jmp     put_char
.ret:
        RESTORE rbx, r12, r13
        ret

net_error:                              ; ecx = status that is no answer: the error for it
        push    rcx
        call    fail_begin
        pop     rcx
        cmp     ecx, 0
        jle     .no_net
        cmp     ecx, 401
        je      .closed
        cmp     ecx, 403
        je      .closed
        cmp     ecx, 404
        je      .nothing
        push    rcx
        PRINT   "Hugging Face does not answer the question (status "
        pop     rdi
        call    out_dec
        PRINT   "), try it again later"
        jmp     fail_end
.no_net:
        PRINT   "no connection to "
        lea     rdi, [hf_url]
        call    out_z
  %ifdef NET_HINT
        PRINT   NET_HINT
  %endif
        jmp     fail_end
.closed:
        PRINT   "there is no such model on Hugging Face, or access to it is restricted: ", \
                "then accept its terms there and use --hf-token KEY"
        jmp     fail_end
.nothing:
        PRINT   "there is no such model on Hugging Face"
        jmp     fail_end

; Is this the name of a repository, USER/NAME, perhaps with :QUANT?  rdi, esi -> ZF set, rdi kept,
; esi = bytes without the quant, rdx, ecx = the quant, or 0
repo_split:
        xor     r8d, r8d                ; slashes
        xor     r9d, r9d
        xor     edx, edx
        xor     ecx, ecx
.next:
        cmp     r9d, esi
        jae     .end
        movzx   eax, byte [rdi+r9]
        cmp     eax, ':'
        je      .quant
        cmp     eax, '/'
        je      .slash
        cmp     eax, '-'
        je      .good
        cmp     eax, '.'
        je      .point
        cmp     eax, '_'
        je      .good
        lea     r10d, [rax-'0']
        cmp     r10d, 9
        jbe     .good
        or      eax, 32
        sub     eax, 'a'
        cmp     eax, 25
        jbe     .good
        jmp     .no
.point:                                 ; ".." is for folders, not for names
        cmp     byte [rdi+r9+1], '.'
        je      .no
        jmp     .good
.slash:
        inc     r8d
        test    r9d, r9d
        jz      .no
.good:
        inc     r9d
        jmp     .next
.quant:
        lea     rdx, [rdi+r9+1]
        mov     ecx, esi
        sub     ecx, r9d
        dec     ecx
        mov     esi, r9d
.end:
        test    esi, esi
        jz      .no
        cmp     byte [rdi+rsi-1], '/'
        je      .no
        cmp     r8d, 1
        ret
.no:
        or      eax, 1
        ret

struc GF                                ; a model file of a repository
  .name         resq 1                  ; its path there
  .name_n       resd 1
  .base_n       resd 1                  ; bytes without .gguf and the numbers of a part
  .size         resq 1
  .sha          resq 1                  ; its checksum in 64 digits, 0 = nobody says
  .tag          resq 1
  .tag_n        resd 1
  .part         resd 1
  .parts        resd 1
                resd 1
endstruc

; The model files of a repository.  rdi, rsi = answer of Hugging Face to the question for all files
; -> rax = GF, edx = how many
repo_files:
        call    json_read
        mov     rdi, rdx
        cmp     eax, V_LIST
        je      repo_list
        DIE     "Hugging Face gave an answer that this program does not understand"
repo_list:                              ; the same with rdi = LS of all files
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, [rdi+LS.at]
        mov     r12d, [rdi+LS.n]
        mov     edi, r12d
        imul    rdi, rdi, GF_size
        call    ar_alloc
        mov     r13, rax
        mov     r14, rax
        xor     ebp, ebp
.next:
        dec     r12d
        js      .done
        mov     rsi, [rbx]
        mov     rdx, [rbx+8]
        add     rbx, 16
        FIELD   "path"
        cmp     eax, V_STR
        jne     .next
        mov     [r14+GF.name], rdx
        shr     rax, 32
        mov     [r14+GF.name_n], eax
        mov     rdi, rdx
        mov     esi, eax
        call    name_only
        push    rdi
        call    model_file
        pop     rdi
        jne     .next
        mov     rax, [np_tag]
        mov     [r14+GF.tag], rax
        mov     eax, [np_tag_n]
        mov     [r14+GF.tag_n], eax
        mov     eax, [np_part]
        mov     [r14+GF.part], eax
        mov     eax, [np_parts]
        mov     [r14+GF.parts], eax
        sub     rdi, [r14+GF.name]
        add     edi, [np_base]
        mov     [r14+GF.base_n], edi
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        FIELD   "size"
        cmp     eax, V_INT
        jne     .next
        mov     [r14+GF.size], rdx
        mov     qword [r14+GF.sha], 0
        mov     rsi, [rbx-16]
        mov     rdx, [rbx-8]
        FIELD   "lfs"
        mov     rsi, rax
        FIELD   "oid"
        cmp     eax, V_STR
        jne     .add
        shr     rax, 32
        cmp     eax, 64
        jne     .add
        mov     [r14+GF.sha], rdx
.add:
        add     r14, GF_size
        inc     ebp
        jmp     .next
.done:
        mov     rax, r13
        mov     edx, ebp
        RESTORE rbx, rbp, r12, r13, r14
        ret

; Which of them is wanted?  rdi = GF, esi = how many, rdx, ecx = quant (0 bytes = the usual one), r8, r9d = name of the
; file, or 0 bytes -> rax = GF of the first part, 0 = there is none
repo_choose:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     ebp, esi
        mov     r12, rdx
        mov     r13d, ecx
        mov     r14, r8
        mov     r15d, r9d
        test    r15d, r15d
        jnz     .by_name
        test    r13d, r13d
        jz      .usual
        call    .by_tag
        jnz     .ret
        call    .by_part
        jmp     .ret
.usual:
        LSTR    r12, r13d, "Q4_K_M"
        call    .by_tag
        jnz     .ret
        call    .by_part
        jnz     .ret
        LSTR    r12, r13d, "Q8_0"
        call    .by_tag
        jnz     .ret
        mov     rax, rbx                ; the first one there is
        mov     ecx, ebp
.first:
        dec     ecx
        js      .none
        cmp     dword [rax+GF.part], 1
        je      .ret
        add     rax, GF_size
        jmp     .first
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.by_tag:                                ; the tag is r12, r13d -> rax, ZF set: none
        lea     r10, [.tag_test]
        jmp     .search
.by_part:                               ; it stands somewhere in the name, with - or . behind it
        lea     r10, [.part_test]
        jmp     .search
.by_name:
        lea     r10, [.name_test]
        call    .search
        jmp     .ret
.search:
        mov     r9, rbx
        mov     r11d, ebp
.search_next:
        dec     r11d
        js      .search_none
        cmp     dword [r9+GF.part], 1
        jne     .search_step
        call    r10
        je      .search_found
.search_step:
        add     r9, GF_size
        jmp     .search_next
.search_found:
        mov     rax, r9
        test    rax, rax
        ret
.search_none:
        xor     eax, eax
        ret
.tag_test:
        mov     rdi, [r9+GF.tag]
        mov     esi, [r9+GF.tag_n]
        mov     rdx, r12
        mov     ecx, r13d
        jmp     same_letters
.name_test:
        mov     rdi, [r9+GF.name]
        mov     esi, [r9+GF.name_n]
        mov     rdx, r14
        mov     ecx, r15d
        call    same_letters
        je      .test_ret
        call    name_only
        mov     rdx, r14
        mov     ecx, r15d
        jmp     same_letters
.part_test:
        mov     rdi, [r9+GF.name]
        mov     eax, [r9+GF.name_n]
        sub     eax, r13d               ; places where it can stand with one character behind it
.part_next:
        dec     eax
        js      .test_ret
        push    rax
        lea     rdi, [r9]
        mov     rdi, [r9+GF.name]
        add     rdi, rax
        mov     esi, r13d
        mov     rdx, r12
        mov     ecx, r13d
        call    same_letters
        pop     rax
        jne     .part_next
        mov     cl, [rdi+r13]
        cmp     cl, '-'
        je      .test_ret
        cmp     cl, '.'
        jne     .part_next
.test_ret:
        ret

; ---- downloads ---------------------------------------------------------

DL_FREE         equ 0
DL_ASKS         equ 1                   ; which files are there?
DL_LOADS        equ 2
DL_CHECKS       equ 3                   ; reads what was there already
DL_DONE         equ 4
DL_FAILED       equ 5
DL_STOPPED      equ 6

struc DN                                ; a download
  .state        resd 1
  .stop         resd 1                  ; 1 = it shall end
  .done         resq 1                  ; bytes that are here,
  .total        resq 1                  ;   and that belong to it
  .files        resd 1
  .file         resd 1                  ; the one that comes now, from 1 on
  .tell         resq 1                  ; called often: rdi = DN
  .out          resq 1                  ; the open file, -1 = none
  .bad_disk     resd 1                  ; 1 = it could not be written
  .id_n         resd 1
  .error_n      resd 1
  .name_n       resd 1
  .asked_n      resd 1
                resd 1
  .arena        resb AR_size
  .list         resq 1                  ; GF of its files
  .answer       resq 1                  ; where their names are
  .sum          resb SHA_size
  .error        resb 512
  .id           resb 320                ; USER/REPOSITORY:QUANT
  .asked        resb 320                ; the same as it was asked for, perhaps without :QUANT
  .name         resb 512                ; a certain file of the repository, or ""
  .now          resb 320                ; name of the file that comes now
  .folder       resb 3072
  .path         resb 3584
  .part         resb 3584
  .url          resb 4096
endstruc

section .text

dl_begin:                               ; rdi = DN, rsi, edx = USER/REPOSITORY[:QUANT], rcx = file, ends in 0, or 0
        mov     dword [rdi+DN.state], DL_ASKS
        mov     dword [rdi+DN.stop], 0
        mov     qword [rdi+DN.done], 0
        mov     qword [rdi+DN.total], 0
        mov     dword [rdi+DN.error_n], 0
        mov     r8, rdi
        mov     r9, rcx
        cmp     edx, 319
        jbe     .id
        mov     edx, 319
.id:
        mov     [r8+DN.id_n], edx
        mov     [r8+DN.asked_n], edx
        lea     rdi, [r8+DN.id]
        mov     r10, rsi
        mov     ecx, edx
        rep     movsb
        mov     byte [rdi], 0
        lea     rdi, [r8+DN.asked]
        mov     rsi, r10
        mov     ecx, edx
        rep     movsb
        lea     rdi, [r8+DN.name]
        mov     byte [rdi], 0
        test    r9, r9
        jz      .ret
        mov     rsi, r9
        mov     ecx, 511
.name:
        lodsb
        stosb
        test    al, al
        jz      .ret
        dec     ecx
        jnz     .name
        mov     byte [rdi], 0
.ret:
        ret

text_to:                                ; rax, rdx = text value, rdi = room, ecx = bytes there are: copied, with a 0 at its end
        shr     rax, 32
        dec     ecx
        cmp     eax, ecx
        cmova   eax, ecx
        mov     ecx, eax
        mov     rsi, rdx
        rep     movsb
        mov     byte [rdi], 0
        ret

; Fetches a model; nobody may hold a lock.  rdi = DN -> eax = 1: it is there; else .error says why not
dl_run:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     qword [rbx+DN.out], -1
        mov     qword [rbx+DN.answer], 0
        lea     rdi, [rbx+DN.arena]
        call    desk_take
        lea     rax, [.address]
        call    try
        call    desk_leave
        test    ecx, ecx
        jz      .failed
        lea     rdi, [rbx+DN.url]
        call    http_text
        mov     [rbx+DN.answer], rax
        mov     r12, rdx
        mov     r13d, ecx
        lea     rdi, [rbx+DN.arena]
        call    desk_take
        lea     rax, [.choose]
        call    try
        call    desk_leave
        test    ecx, ecx
        jz      .failed
        mov     dword [rbx+DN.file], 0
.file:
        mov     eax, [rbx+DN.file]
        cmp     eax, [rbx+DN.files]
        jae     .all
        inc     dword [rbx+DN.file]
        imul    r12, rax, GF_size
        add     r12, [rbx+DN.list]
        call    dl_file
        test    eax, eax
        jnz     .file
        jmp     .failed
.all:
        mov     dword [rbx+DN.state], DL_DONE
        call    .clean
        mov     eax, 1
        jmp     .ret
.failed:                                ; the message is there already
        call    .clean
        mov     eax, DL_FAILED
        cmp     dword [rbx+DN.stop], 0
        je      .state
        mov     eax, DL_STOPPED
.state:
        mov     [rbx+DN.state], eax
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.clean:
        mov     rdi, [rbx+DN.answer]
        test    rdi, rdi
        jz      .no_answer
        call    plat_free
        mov     qword [rbx+DN.answer], 0
.no_answer:
        lea     rdi, [rbx+DN.arena]
        jmp     ar_free

; With the desk, errors come back to the one who asked.  dl_error keeps the message for them
.address:                               ; which address says what files there are
        lea     rax, [.address_make]
        jmp     dl_try
.address_make:
        call    folder_ready
        lea     rdi, [rbx+DN.id]
        mov     esi, [rbx+DN.id_n]
        call    repo_split
        jne     .no_name
        mov     r12d, esi
        cmp     dword [opt_offline], 0
        jne     .offline
        SB_BEGIN
        lea     rdi, [hf_url]
        call    put_z
        PUT     "/api/models/"
        lea     rdi, [rbx+DN.id]
        mov     esi, r12d
        mov     edx, 1
        call    put_url
        PUT     "/tree/main?recursive=true"
        SB_END
        lea     rdi, [rbx+DN.url]
        mov     ecx, 4096
        call    text_to
        SB_BEGIN                        ; and where they go
        lea     rdi, [md_text]
        call    put_z
        lea     rdi, [rbx+DN.id]
        mov     esi, r12d
        call    put
        PUT     "/"
        SB_END
        lea     rdi, [rbx+DN.folder]
        mov     ecx, 3072
        jmp     text_to
.no_name:
        DIE     "this is no name of a model on Hugging Face; they look like USER/REPOSITORY or USER/REPOSITORY:Q4_K_M"
.offline:
        DIE     "the model is not on this computer, and --offline forbids to fetch it"

.choose:                                ; the answer is there: r12 bytes, r13d = status
        lea     rax, [.choose_do]
        jmp     dl_try
.choose_do:
        mov     ecx, r13d
        cmp     ecx, 200
        jne     net_error
        mov     rdi, [rbx+DN.answer]
        mov     rsi, r12
        call    repo_files
        mov     r12, rax
        mov     r13d, edx
        lea     rdi, [rbx+DN.id]
        mov     esi, [rbx+DN.id_n]
        call    repo_split
        SAVE    rdx, rcx
        lea     rdi, [rbx+DN.name]
        call    str_len
        mov     r8, rdi
        mov     r9d, eax
        RESTORE rdx, rcx
        mov     rdi, r12
        mov     esi, r13d
        call    repo_choose
        test    rax, rax
        jz      .no_file
        mov     r14, rax
        ; its name on this computer
        lea     rdi, [rbx+DN.id]
        mov     esi, [rbx+DN.id_n]
        call    repo_split
        mov     ebp, esi
        SB_BEGIN
        lea     rdi, [rbx+DN.id]
        mov     esi, ebp
        call    put
        PUT     ":"
        cmp     dword [r14+GF.tag_n], 0
        jne     .tag
        mov     rdi, [r14+GF.name]
        mov     esi, [r14+GF.base_n]
        call    name_only
        call    put
        jmp     .tagged
.tag:
        mov     rax, [r14+GF.tag]
        mov     [np_tag], rax
        mov     eax, [r14+GF.tag_n]
        mov     [np_tag_n], eax
        call    put_tag
.tagged:
        SB_END
        lea     rdi, [rbx+DN.id]
        mov     ecx, 320
        push    rax
        call    text_to
        pop     rax
        shr     rax, 32
        cmp     eax, 319
        ja      .no_name
        mov     [rbx+DN.id_n], eax
        ; all parts of it, one after the other
        mov     edi, r13d
        imul    rdi, rdi, GF_size
        call    ar_alloc
        mov     [rbx+DN.list], rax
        mov     dword [rbx+DN.files], 0
        mov     qword [rbx+DN.total], 0
        mov     ebp, 1                  ; the part that comes next
.part:
        mov     rcx, r12
        mov     edx, r13d
.part_look:
        dec     edx
        js      .part_missing
        cmp     [rcx+GF.part], ebp
        jne     .part_step
        mov     eax, [r14+GF.parts]
        cmp     [rcx+GF.parts], eax
        jne     .part_step
        mov     eax, [r14+GF.base_n]
        cmp     [rcx+GF.base_n], eax
        jne     .part_step
        SAVE    rcx, rdx
        mov     rdi, [rcx+GF.name]
        mov     esi, eax
        mov     rdx, [r14+GF.name]
        mov     ecx, eax
        call    str_eq
        RESTORE rcx, rdx
        je      .part_is
.part_step:
        add     rcx, GF_size
        jmp     .part_look
.part_is:
        mov     eax, [rbx+DN.files]
        inc     dword [rbx+DN.files]
        imul    rdi, rax, GF_size
        add     rdi, [rbx+DN.list]
        mov     rsi, rcx
        mov     rax, [rcx+GF.size]
        add     [rbx+DN.total], rax
        mov     ecx, GF_size / 8
        rep     movsq
        inc     ebp
        cmp     ebp, [r14+GF.parts]
        jbe     .part
        ; is there room for it?
        lea     rdi, [md_text]
        call    plat_disk_free
        mov     r12, rax
        mov     rax, [rbx+DN.total]
        add     rax, 200000000
        cmp     r12, rax
        jb      .no_room
        ; the folders
        lea     rsi, [rbx+DN.folder]
        lea     rdi, [rbx+DN.path]
        mov     ecx, [md_n]
        rep     movsb
.folder:
        lodsb
        test    al, al
        jz      .folders_done
        mov     [rdi], al
        inc     rdi
        cmp     al, '/'
        jne     .folder
        mov     byte [rdi], 0
        SAVE    rsi, rdi
        lea     rdi, [rbx+DN.path]
        call    plat_make_dir
        RESTORE rsi, rdi
        jmp     .folder
.folders_done:
        ret
.no_file:
        call    fail_begin
        PRINT   "this repository has no such GGUF file"
        test    r13d, r13d
        jz      .no_gguf
        PRINT   "; there are:"
        mov     ebp, 24
.show:
        cmp     dword [r12+GF.part], 1
        jne     .show_step
        PRINT   " "
        mov     rdi, [r12+GF.name]
        mov     esi, [r12+GF.name_n]
        cmp     dword [r12+GF.tag_n], 0
        je      .show_name
        mov     rdi, [r12+GF.tag]
        mov     esi, [r12+GF.tag_n]
.show_name:
        call    out_str
        dec     ebp
        jz      fail_end
.show_step:
        add     r12, GF_size
        dec     r13d
        jnz     .show
        jmp     fail_end
.no_gguf:
        PRINT   ": it has no GGUF files at all; look for one whose name ends with -GGUF"
        jmp     fail_end
.part_missing:
        DIE     "a part of this model is missing on Hugging Face"
.no_room:
        call    fail_begin
        PRINT   "not enough room on the disk: "
        mov     rdi, [rbx+DN.total]
        call    out_size
        PRINT   " are needed, "
        mov     rdi, r12
        call    out_size
        PRINT   " are free"
        jmp     fail_end

dl_try:                                 ; with the desk: the function rax; an error is kept in .error and goes on to the caller
        call    try
        test    ecx, ecx
        jz      .failed
        ret
.failed:
        lea     rsi, [err_text]
        lea     rdi, [rbx+DN.error]
        mov     ecx, [err_len]
        cmp     ecx, 511
        jbe     .copy
        mov     ecx, 511
.copy:
        mov     [rbx+DN.error_n], ecx
        rep     movsb
        jmp     fail_end                ; the message is still there

; DL_ERROR "text"      as the reason why a download did not work; without the desk
%macro DL_ERROR 1+
        LSTR    rsi, ecx, %1
        lea     rdi, [rbx+DN.error]
        mov     [rbx+DN.error_n], ecx
        rep     movsb
%endmacro

out_size:                               ; rdi = bytes: "2.50 GB" or "806 MB"
        cvtsi2sd xmm0, rdi
        mov     rax, 1000000000
        cmp     rdi, rax
        jb      .small
        divsd   xmm0, [d_1e9]
        mov     edi, 2
        call    out_fix
        PRINT   " GB"
        ret
.small:
        divsd   xmm0, [d_1e6]
        xor     edi, edi
        call    out_fix
        PRINT   " MB"
        ret

; One file.  rbx = DN, r12 = GF -> eax = 1: it is there
dl_file:
        SAVE    rbp, r13, r14, r15
        mov     rdi, [r12+GF.name]
        mov     esi, [r12+GF.name_n]
        call    name_only
        cmp     esi, 319
        ja      .bad_name
        mov     ecx, esi
        mov     [rbx+DN.name_n], esi
        mov     rsi, rdi
        lea     rdi, [rbx+DN.now]
        rep     movsb
        mov     byte [rdi], 0
        lea     rdi, [rbx+DN.path]      ; folder and name; and the same with .part, as long as it is not complete
        call    .name
        mov     byte [rdi], 0
        lea     rdi, [rbx+DN.part]
        call    .name
        LSTR    rsi, ecx, ".part", 0
        rep     movsb
        lea     rdi, [rbx+DN.path]
        call    plat_file_size
        cmp     rax, [r12+GF.size]
        je      .here

        lea     rdi, [rbx+DN.sum]       ; a part of it can be there from the last time
        call    sha_begin
        lea     rdi, [rbx+DN.part]
        call    plat_file_size
        mov     r13, rax                ; bytes that are here
        test    rax, rax
        jle     .anew
        cmp     rax, [r12+GF.size]
        ja      .anew
        call    .read_part
        jz      .anew
        jmp     .open
.anew:
        xor     r13d, r13d
.open:
        cmp     dword [rbx+DN.stop], 0
        jne     .stopped
        mov     dword [rbx+DN.state], DL_LOADS
        lea     rdi, [rbx+DN.part]
        xor     esi, esi
        test    r13, r13
        setnz   sil
        call    plat_open_write
        mov     [rbx+DN.out], rax
        cmp     rax, -1
        je      .no_write
        mov     dword [rbx+DN.bad_disk], 0

        lea     rdi, [rbx+DN.arena]     ; its address
        call    desk_take
        SB_BEGIN
        lea     rdi, [hf_url]
        call    put_z
        PUT     "/"
        lea     rdi, [rbx+DN.id]
        mov     esi, [rbx+DN.id_n]
        call    host_end
        mov     edx, 1
        call    put_url
        PUT     "/resolve/main/"
        mov     rdi, [r12+GF.name]
        mov     esi, [r12+GF.name_n]
        mov     edx, 1
        call    put_url
        SB_END
        lea     rdi, [rbx+DN.url]
        mov     ecx, 4096
        call    text_to
        call    desk_leave

        mov     ebp, 1                  ; tries without anything new
.go_on:
        cmp     r13, [r12+GF.size]
        jae     .complete
        cmp     dword [rbx+DN.stop], 0
        jne     .stopped
        lea     rdi, [rbx+DN.url]
        mov     rsi, r13
        lea     rdx, [.data]
        mov     rcx, rbx
        mov     r8, [hf_key]
        mov     r14, [rbx+DN.done]
        call    plat_http
        mov     r15d, eax
        mov     rax, [rbx+DN.done]
        sub     rax, r14
        jz      .nothing_new
        add     r13, rax
        mov     ebp, 1
.nothing_new:
        cmp     dword [rbx+DN.stop], 0
        jne     .stopped
        cmp     dword [rbx+DN.bad_disk], 0
        jne     .disk
        cmp     r13, [r12+GF.size]
        jae     .complete
        cmp     r15d, 401
        je      .closed
        cmp     r15d, 403
        je      .closed
        cmp     r15d, 404
        je      .gone
        cmp     ebp, 6                  ; the connection broke: again, after a longer and longer pause
        ja      .no_net
        mov     r14d, 1
        mov     ecx, ebp
        shl     r14d, cl
        imul    r14d, r14d, 5
        inc     ebp
.pause:
        mov     edi, 100
        call    plat_sleep
        cmp     dword [rbx+DN.stop], 0
        jne     .stopped
        dec     r14d
        jnz     .pause
        jmp     .go_on

.complete:
        call    .close
        lea     rdi, [rbx+DN.sum]
        sub     rsp, 64
        mov     rsi, rsp
        call    sha_end
        mov     rdx, [r12+GF.sha]
        test    rdx, rdx
        jz      .sum_ok
        mov     rdi, rsp
        mov     esi, 64
        mov     ecx, 64
        call    str_eq
.sum_ok:
        lea     rsp, [rsp+64]
        jne     .damaged
        lea     rdi, [rbx+DN.part]
        lea     rsi, [rbx+DN.path]
        call    plat_rename
        test    eax, eax
        jz      .no_write
        jmp     .good
.here:
        add     [rbx+DN.done], rax
.good:
        mov     eax, 1
.ret:
        RESTORE rbp, r13, r14, r15
        ret

.damaged:
        lea     rdi, [rbx+DN.part]
        call    plat_delete
        DL_ERROR "the file arrived damaged (its checksum is wrong), try it again"
        jmp     .failed
.disk:
        DL_ERROR "the file cannot be written, perhaps the disk is full"
        jmp     .failed
.no_write:
        DL_ERROR "cannot write into the folder of the models; choose another one with --models-dir"
        jmp     .failed
.closed:
        DL_ERROR "access to this model is restricted: accept its terms on huggingface.co, then use --hf-token KEY"
        jmp     .failed
.gone:
        DL_ERROR "the file is not on Hugging Face any more"
        jmp     .failed
.no_net:
        DL_ERROR "the connection broke; try it again, it goes on where it stopped"
        jmp     .failed
.bad_name:
        DL_ERROR "the name of the file is too long"
        jmp     .failed
.stopped:
        DL_ERROR "stopped; the next time it goes on from here"
.failed:
        call    .close
        xor     eax, eax
        jmp     .ret

.close:
        mov     rdi, [rbx+DN.out]
        cmp     rdi, -1
        je      .close_ret
        call    plat_close
        mov     qword [rbx+DN.out], -1
.close_ret:
        ret
.name:                                  ; folder and name to rdi
        lea     rsi, [rbx+DN.folder]
.name_folder:
        lodsb
        stosb
        test    al, al
        jnz     .name_folder
        dec     rdi
        lea     rsi, [rbx+DN.now]
        mov     ecx, [rbx+DN.name_n]
        rep     movsb
        ret
.read_part:                             ; the r13 bytes that are here count for the checksum too -> ZF set: they cannot be read
        mov     dword [rbx+DN.state], DL_CHECKS
        lea     rdi, [rbx+DN.part]
        call    plat_map_file
        test    rax, rax
        jz      .read_ret
        SAVE    rax, rdx
        mov     r14, rax
        mov     r15, rdx
.read_next:
        cmp     dword [rbx+DN.stop], 0
        jne     .read_end
        mov     ebp, 1 << 22
        cmp     rbp, r15
        cmova   rbp, r15
        test    rbp, rbp
        jz      .read_end
        lea     rdi, [rbx+DN.sum]
        mov     rsi, r14
        mov     rdx, rbp
        call    sha_add
        add     r14, rbp
        sub     r15, rbp
        add     [rbx+DN.done], rbp
        call    .tell
        jmp     .read_next
.read_end:
        RESTORE rdi, rsi
        call    plat_unmap
        or      eax, 1
.read_ret:
        ret
.tell:
        mov     rax, [rbx+DN.tell]
        test    rax, rax
        jz      .read_ret
        mov     rdi, rbx
        jmp     rax

.data:                                  ; rdi = data, rsi = bytes, rdx = DN -> eax = 0: no more
        SAVE    rbx, r12, r13
        mov     rbx, rdx
        mov     r12, rdi
        mov     r13, rsi
        cmp     dword [rbx+DN.stop], 0
        jne     .data_stop
        mov     rdi, [rbx+DN.out]
        mov     rsi, r12
        mov     rdx, r13
        call    plat_write_file
        test    eax, eax
        jz      .data_bad
        lea     rdi, [rbx+DN.sum]
        mov     rsi, r12
        mov     rdx, r13
        call    sha_add
        add     [rbx+DN.done], r13
        call    .tell
        mov     eax, 1
        jmp     .data_ret
.data_bad:
        mov     dword [rbx+DN.bad_disk], 1
.data_stop:
        xor     eax, eax
.data_ret:
        RESTORE rbx, r12, r13
        ret

; ---- in this window ----------------------------------------------------

section .bss
        alignb  8
my_dl           resb DN_size
dl_since        resq 1                  ; when the bytes began to come,
dl_had          resq 1                  ;   and how many there were
dl_shown        resq 1
section .text

show_download:                          ; rdi = DN: one line that is written over again and again
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        call    plat_time_us
        mov     r12, rax
        cmp     dword [rbx+DN.state], DL_LOADS
        je      .loads
        mov     qword [dl_since], 0
        jmp     .often
.loads:
        cmp     qword [dl_since], 0
        jne     .often
        mov     [dl_since], r12
        mov     rax, [rbx+DN.done]
        mov     [dl_had], rax
.often:
        mov     rax, r12
        sub     rax, [dl_shown]
        cmp     rax, 200000
        jb      .ret
        cmp     qword [rbx+DN.total], 0
        je      .ret
        mov     [dl_shown], r12
        call    log_on
        PRINT   13, "  "
        lea     rdi, [rbx+DN.now]
        call    out_z
        PRINT   "  "
        mov     rax, [rbx+DN.done]
        imul    rax, rax, 100
        xor     edx, edx
        div     qword [rbx+DN.total]
        mov     rdi, rax
        call    out_dec
        PRINT   "%  "
        mov     rdi, [rbx+DN.done]
        call    out_size
        PRINT   " of "
        mov     rdi, [rbx+DN.total]
        call    out_size
        mov     rax, [dl_since]
        test    rax, rax
        jz      .checks
        sub     r12, rax
        cmp     r12, 1000000
        jb      .line_end
        mov     rax, [rbx+DN.done]      ; bytes per microsecond are megabytes per second
        sub     rax, [dl_had]
        jz      .line_end
        cvtsi2sd xmm0, rax
        cvtsi2sd xmm1, r12
        divsd   xmm0, xmm1
        sub     rsp, 8
        movsd   [rsp], xmm0
        PRINT   ", "
        movsd   xmm0, [rsp]
        mov     edi, 1
        call    out_fix
        PRINT   " MB/s, "
        mov     rax, [rbx+DN.total]
        sub     rax, [rbx+DN.done]
        cvtsi2sd xmm0, rax
        divsd   xmm0, [rsp]
        add     rsp, 8
        divsd   xmm0, [d_1e6]
        cvtsd2si rax, xmm0
        xor     edx, edx
        mov     ecx, 60
        div     rcx
        push    rdx
        mov     rdi, rax
        call    out_dec
        PRINT   ":"
        pop     rdi
        cmp     edi, 10
        jae     .seconds
        push    rdi
        PRINT   "0"
        pop     rdi
.seconds:
        call    out_dec
        PRINT   " left"
        jmp     .line_end
.checks:
        PRINT   ", checking what is here already"
.line_end:
        PRINT   "     "
        call    log_off
.ret:
        RESTORE rbx, r12, r13
        ret

; Brings a model from Hugging Face.  rdi, esi = USER/REPOSITORY[:QUANT] -> rdi, esi = its name here; or the program ends
fetch_model:
        SAVE    rbx
        lea     rbx, [my_dl]
        mov     rdx, rsi
        mov     rsi, rdi
        mov     rdi, rbx
        mov     rcx, [opt_hf_file]
        call    dl_begin
        lea     rax, [show_download]
        mov     [rbx+DN.tell], rax
        call    log_on
        PRINT   "Looking for "
        lea     rdi, [rbx+DN.id]
        call    out_z
        PRINT   " on "
        lea     rdi, [hf_url]
        call    out_z
        PRINT   10
        call    log_off
        mov     rdi, rbx
        call    dl_run
        test    eax, eax
        jz      .failed
        call    log_on
        PRINT   13, "Downloaded: "
        lea     rdi, [rbx+DN.id]
        call    out_z
        PRINT   ", "
        mov     rdi, [rbx+DN.total]
        call    out_size
        PRINT   "                                                  ", 10
        call    log_off
        lea     rdi, [rbx+DN.id]
        mov     esi, [rbx+DN.id_n]
        RESTORE rbx
        ret
.failed:
        call    log_on
        cmp     qword [dl_shown], 0
        je      .line
        PRINT   10
.line:
        PRINT   "error: "
        lea     rdi, [rbx+DN.error]
        mov     esi, [rbx+DN.error_n]
        call    out_str
        PRINT   10
        mov     edi, 1
        jmp     plat_exit

; The model the user has named: a file, a model on this computer, or one to download.
; -> rax = its path, rdx = its name, both end in 0
model_wanted:
        SAVE    rbx, r12
        lea     rdi, [talk_arena]
        call    use_arena
        mov     rdi, [opt_hf]
        test    rdi, rdi
        jnz     .repository
        mov     rdi, [opt_model]
        call    plat_file_size
        test    rax, rax
        jns     .is_file
        jmp     .name
.repository:
        cmp     qword [opt_hf_file], 0
        jne     .certain
.name:
        mov     r12, rdi
        call    str_len
        mov     esi, eax
        call    pick_find
        mov     r12, rdi
        mov     ebx, esi
        call    .look
        jnz     .found
        mov     rdi, r12
        mov     esi, ebx
        call    repo_split
        jne     .unknown
        mov     rdi, r12
        mov     esi, ebx
        call    fetch_model
        mov     r12, rdi
        mov     ebx, esi
        call    .look
        jnz     .found
.unknown:
        call    fail_begin
        PRINT   "there is no model file, and no model on this computer, with the name "
        mov     rdi, r12
        call    out_z
        PRINT   " - 'freedom list' shows the models, 'freedom search WORDS' looks for others"
        jmp     fail_end
.look:                                  ; r12, ebx -> rax = ML, ZF set: it is not here
        call    models_scan
        mov     rdi, r12
        mov     esi, ebx
        call    models_find
        test    rax, rax
        ret
.certain:                               ; this file of that repository
        mov     r12, rdi
        call    str_len
        mov     esi, eax
        call    repo_split
        jne     .unknown
        push    rsi
        SB_BEGIN
        lea     rdi, [md_text]
        call    put_z
        mov     rdi, r12
        mov     esi, [rsp+24]
        call    put
        PUT     "/"
        mov     rdi, [opt_hf_file]
        call    str_len
        mov     esi, eax
        call    name_only
        call    put
        call    put_zero
        SB_END
        pop     rsi
        mov     rbx, rdx
        mov     rdi, rbx
        push    rsi
        call    plat_file_size
        pop     rsi
        test    rax, rax
        jns     .certain_here
        mov     rdi, r12
        call    str_len
        mov     esi, eax
        call    fetch_model
.certain_here:
        mov     rdi, rbx
        jmp     .is_file
.found:
        mov     ecx, [rax+ML.found]
        cmp     ecx, [rax+ML.parts]
        jne     .parts
        mov     rdx, [rax+ML.id]
        mov     rax, [rax+ML.path]
        jmp     .ret
.parts:
        DIE     "some of the files of this model are missing"
.is_file:                               ; its name is that of the file
        mov     rbx, rdi
        call    str_len
        mov     esi, eax
        call    name_only
        mov     r12, rdi
        push    rsi
        call    model_file
        pop     rsi
        jne     .plain_name
        mov     esi, [np_base]
.plain_name:
        mov     rdi, r12
        mov     r12d, esi
        SB_BEGIN
        mov     esi, r12d
        call    put
        call    put_zero
        SB_END
        mov     rax, rbx
.ret:
        RESTORE rbx, r12
        ret

; list
command_list:
        lea     rdi, [talk_arena]
        call    use_arena
        call    models_scan
        test    rax, rax
        jz      .none
        mov     rbx, rax
.next:
        mov     rdi, [rbx+ML.id]
        call    out_z
        PRINT   "  "
        mov     rdi, [rbx+ML.size]
        call    out_size
        mov     eax, [rbx+ML.found]
        cmp     eax, [rbx+ML.parts]
        je      .whole
        PRINT   "  (files are missing)"
.whole:
        PRINT   10
        mov     rbx, [rbx+ML.next]
        test    rbx, rbx
        jnz     .next
        jmp     .end
.none:
        call    log_on
        PRINT   "No models yet.  'freedom run' shows some to choose from, 'freedom pull USER/REPO' downloads one.", 10
.end:
        call    log_on
        PRINT   "(in "
        lea     rdi, [md_text]
        call    out_z
        PRINT   ")", 10
        xor     edi, edi
        jmp     plat_exit

; rm MODEL
command_remove:
        lea     rdi, [talk_arena]
        call    use_arena
        call    models_scan
        mov     rdi, [opt_remove]
        push    rax
        call    str_len
        mov     esi, eax
        pop     rax
        call    models_find
        test    rax, rax
        jnz     .found
        DIE     "there is no such model here; 'freedom list' shows them"
.found:
        mov     rbx, rax
        call    model_remove
        test    eax, eax
        jnz     .gone
        DIE     "the file cannot be deleted, perhaps a program is using it"
.gone:
        PRINT   "Deleted: "
        mov     rdi, [rbx+ML.id]
        call    out_z
        PRINT   10
        xor     edi, edi
        jmp     plat_exit

model_remove:                           ; rbx = ML: deletes its files -> eax = 0: that did not work; with the desk
        SAVE    r12, r13, r14
        xor     r12d, r12d              ; all parts of it
        mov     r14d, 1
        mov     rdi, [rbx+ML.path]
        mov     esi, [rbx+ML.path_n]
        call    text_z
        mov     r13, rax
.part:
        inc     r12d
        cmp     r12d, [rbx+ML.parts]
        ja      .folders
        cmp     dword [rbx+ML.parts], 1
        je      .delete
        mov     ecx, [rbx+ML.path_n]    ; ...-00001-of-00003.gguf
        lea     rdi, [r13+rcx-19]
        mov     eax, r12d
        mov     esi, 5
        mov     ecx, 10
.digit:
        xor     edx, edx
        div     ecx
        add     edx, '0'
        mov     [rdi+rsi-1], dl
        dec     esi
        jnz     .digit
.delete:
        mov     rdi, r13
        call    plat_delete
        test    eax, eax
        jnz     .part
        cmp     r12d, 1                 ; when the first one stays, so do the others
        ja      .part
        xor     r14d, r14d
        jmp     .ret
.folders:                               ; the folders, when nothing else is in them
        mov     ecx, [rbx+ML.path_n]
.up:
        dec     ecx
        cmp     ecx, [md_n]
        jbe     .ret
        cmp     byte [r13+rcx], '/'
        jne     .up
        mov     byte [r13+rcx], 0
        push    rcx
        mov     rdi, r13
        call    plat_remove_dir
        pop     rcx
        jmp     .up
.ret:
        mov     eax, r14d
        RESTORE r12, r13, r14
        ret

text_z:                                 ; rdi, esi = text -> rax = a copy that ends in 0
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12d, esi
        lea     edi, [rsi+1]
        call    ar_alloc
        mov     rdi, rax
        mov     rsi, rbx
        mov     ecx, r12d
        rep     movsb
        RESTORE rbx, r12
        ret

; pull MODEL
command_pull:
        call    model_wanted
        mov     rbx, rdx
        PRINT   "Ready: "
        mov     rdi, rbx
        call    out_z
        PRINT   10
        xor     edi, edi
        jmp     plat_exit
