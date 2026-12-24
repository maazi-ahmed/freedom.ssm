; ======================================================================
; gguf.asm - reads a GGUF model file: its metadata and its tensors.
;            The file is mapped, not copied; every length found in it is
;            checked against the end of the file before it is used.
;
;   "GGUF", version, tensor count, metadata count
;   metadata:  key, type, value
;   tensors:   name, dimensions, type, offset
;   padding up to the alignment, then the tensor data
;
; A large model may be split into several files: name-00001-of-00003.gguf ...
; All of them have this form.  The metadata of the first one is that of the
; model, the others only say which part they are.
; ======================================================================

KV_MAX          equ 2048
PARTS_MAX       equ 512
PART_PATH       equ 4096
PART_END        equ 20                  ; letters of -00001-of-00003.gguf

struc GP                                ; a file of the model
  .base         resq 1
  .size         resq 1
  .list         resq 1                  ; its list of tensors
  .ntens        resq 1
  .data         resq 1                  ; the tensor data
  .align        resq 1
endstruc

section .mbss
        alignb  8
gg_size         resq 1                  ; bytes of all files together
gg_ntens        resq 1
gg_nkv          resq 1
gg_tens         resq 1                  ; table of TN
gg_path         resq 1
gg_files        resq 1
gg_parts        resb PARTS_MAX * GP_size
kv_new          resq 1                  ; the metadata of the file that was opened last
kv_new_n        resq 1
key_len         resd 1
key_buf         resb 256
        alignb  8
kv_tab          resb KV_MAX * KV_size
type_count      resd T_MAX
part_path       resb PART_PATH

section .rdata
; bytes of a metadata value of each type (0 = text or array)
gv_size:        db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

; the tensor types: class, bytes per block, weights per block, name
%macro TYPEROW 5                        ; number, class, bytes, weights, name
        times   (%1)*16 - ($-type_tab) db 0
        dw      %2, %3, %4, 0
        %%n:    db %5
        times   8-($-%%n) db 0
%endmacro
        align   16, db 0
type_tab:
        TYPEROW T_F32,     CL_F,   4,   1,   "F32"
        TYPEROW T_F16,     CL_F,   2,   1,   "F16"
        TYPEROW T_Q4_0,    CL_B,   18,  32,  "Q4_0"
        TYPEROW T_Q4_1,    CL_O,   20,  32,  "Q4_1"
        TYPEROW T_Q5_0,    CL_B,   22,  32,  "Q5_0"
        TYPEROW T_Q5_1,    CL_O,   24,  32,  "Q5_1"
        TYPEROW T_Q8_0,    CL_B,   34,  32,  "Q8_0"
        TYPEROW T_Q2_K,    CL_K,   84,  256, "Q2_K"
        TYPEROW T_Q3_K,    CL_K,   110, 256, "Q3_K"
        TYPEROW T_Q4_K,    CL_K,   144, 256, "Q4_K"
        TYPEROW T_Q5_K,    CL_K,   176, 256, "Q5_K"
        TYPEROW T_Q6_K,    CL_K,   210, 256, "Q6_K"
        TYPEROW T_IQ2_XXS, CL_B,   66,  256, "IQ2_XXS"
        TYPEROW T_IQ2_XS,  CL_K,   74,  256, "IQ2_XS"
        TYPEROW T_IQ3_XXS, CL_B,   98,  256, "IQ3_XXS"
        TYPEROW T_IQ1_S,   CL_K,   50,  256, "IQ1_S"
        TYPEROW T_IQ4_NL,  CL_B,   18,  32,  "IQ4_NL"
        TYPEROW T_IQ3_S,   CL_B,   110, 256, "IQ3_S"
        TYPEROW T_IQ2_S,   CL_K,   82,  256, "IQ2_S"
        TYPEROW T_IQ4_XS,  CL_B,   136, 256, "IQ4_XS"
        TYPEROW T_I32,     CL_NONE, 4,  1,   "I32"
        TYPEROW T_IQ1_M,   CL_K,   56,  256, "IQ1_M"
        TYPEROW T_BF16,    CL_F,   2,   1,   "BF16"
        TYPEROW T_TQ1_0,   CL_B,   54,  256, "TQ1_0"
        TYPEROW T_TQ2_0,   CL_B,   66,  256, "TQ2_0"
        TYPEROW T_MXFP4,   CL_B,   17,  32,  "MXFP4"
        TYPEROW T_NVFP4,   CL_F,   36,  64,  "NVFP4"
        TYPEROW T_Q1_0,    CL_B,   18,  128, "Q1_0"
        TYPEROW T_Q2_0,    CL_B,   18,  64,  "Q2_0"
        TYPEROW T_F8_E4M3, CL_F,   1,   1,   "F8_E4M3"
        TYPEROW T_PTQ1_0,  CL_B,   28,  128, "PTQ1_0"
        TYPEROW T_PQ2_0,   CL_B,   34,  128, "PQ2_0"
        times   T_MAX*16 - ($-type_tab) db 0

section CODE

; r12 = where we read, r13 = end of the file
%macro NEED 1
        mov     rax, r13
        sub     rax, r12
        cmp     rax, %1
        jb      gg_short
%endmacro

gg_short:
        DIE     "the model file is cut short or damaged"

; Skips a text. r12 -> rax = its address, rdx = its length
gg_text:
        NEED    8
        mov     rdx, [r12]
        add     r12, 8
        NEED    rdx
        mov     rax, r12
        add     r12, rdx
        ret

gguf_open:                              ; rdi = path
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, rdi
        call    part_open
        LSTR    rdi, esi, "split.count"
        call    part_number
        mov     r14, rax                ; how many files
        cmp     rax, 1
        jle     .all
        cmp     rax, PARTS_MAX
        ja      gg_short

        ; the names of the others differ from this one only in their number
        mov     rdi, r12
        call    str_len
        mov     r13d, eax
        cmp     eax, PART_PATH
        jae     .bad_name
        cmp     eax, PART_END
        jb      .bad_name
        lea     rdi, [part_path]
        mov     rsi, r12
        lea     ecx, [rax+1]
        rep     movsb
        lea     r13, [rdi-PART_END]     ; the number begins here
        cmp     byte [r13-1], '-'
        jne     .bad_name
        cmp     dword [r13+5], '-of-'
        jne     .bad_name
        LSTR    rdi, esi, "split.no"
        call    part_number
        test    rax, rax
        jz      .first
        call    gguf_close              ; this is another part
        lea     rdi, [part_path]
        mov     r12, rdi
        mov     eax, 1
        call    part_name
        call    part_open
        LSTR    rdi, esi, "split.no"
        call    part_number
        test    rax, rax
        jnz     .bad_part
.first:
        mov     rax, [kv_new_n]         ; the metadata of the others is not kept
        mov     [gg_nkv], rax
        mov     ebx, 1
.part:
        lea     eax, [rbx+1]
        call    part_name
        lea     rdi, [part_path]
        call    part_open
        LSTR    rdi, esi, "split.no"
        call    part_number
        cmp     rax, rbx
        jne     .bad_part
        inc     ebx
        cmp     ebx, r14d
        jb      .part
.all:
        cmp     qword [gg_nkv], 0
        jne     .tensors
        mov     rax, [kv_new_n]
        mov     [gg_nkv], rax
.tensors:
        mov     rdi, [gg_ntens]
        inc     rdi
        imul    rdi, rdi, TN_size
        call    mem_alloc
        mov     [gg_tens], rax
        mov     rdi, rax
        lea     rbx, [gg_parts]
        mov     ebp, [gg_files]
.list:
        mov     rsi, rbx
        call    part_tensors
        mov     rdi, rax
        add     rbx, GP_size
        dec     ebp
        jnz     .list
        RESTORE rbx, rbp, r12, r13, r14
        ret
.bad_name:
        DIE     "this model is split into several files, and this one does not have the usual name (...-00001-of-00003.gguf)"
.bad_part:
        call    fail_begin
        PRINT   "this file belongs to another model: "
        mov     rdi, [gg_path]
        call    out_z
        jmp     fail_end

part_name:                              ; writes the number eax at r13
        mov     ecx, 5
        mov     r8d, 10
.digit:
        xor     edx, edx
        div     r8d
        add     dl, '0'
        mov     [r13+rcx-1], dl
        dec     ecx
        jnz     .digit
        ret

part_number:                            ; rdi, esi = key -> rax = its value in the last file, 0 without it
        mov     rdx, [kv_new]
        mov     rcx, [kv_new_n]
        call    kv_in
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        jmp     kv_int
.ret:
        ret

gguf_close:                             ; lets go of all files
        SAVE    rbx, rbp
        lea     rbx, [gg_parts]
        mov     ebp, [gg_files]
.next:
        dec     ebp
        js      .done
        mov     rdi, [rbx+GP.base]
        mov     rsi, [rbx+GP.size]
        call    net_unmap
        add     rbx, GP_size
        jmp     .next
.done:
        xor     eax, eax
        mov     [gg_files], rax
        mov     [gg_size], rax
        mov     [gg_ntens], rax
        mov     [gg_nkv], rax
        RESTORE rbx, rbp
        ret

; Opens a file and reads its metadata, up to the list of its tensors.  rdi = path
part_open:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [gg_path], rdi
        call    net_map_file            ; (a worker may have the model only in memory)
        test    rax, rax
        jnz     .mapped
        call    fail_begin
        PRINT   "cannot open the model file "
        mov     rdi, [gg_path]
        call    out_z
        jmp     fail_end
.mapped:
        imul    ebp, [gg_files], GP_size
        inc     dword [gg_files]
        lea     rcx, [gg_parts]
        add     rbp, rcx
        push    rbp
        mov     [rbp+GP.base], rax
        mov     [rbp+GP.size], rdx
        add     [gg_size], rdx
        mov     r12, rax
        lea     r13, [rax+rdx]
        NEED    24
        cmp     dword [r12], 'GGUF'
        je      .magic
        DIE     "this is not a GGUF model file"
.magic:
        mov     eax, [r12+4]
        cmp     eax, 2
        jb      .version
        cmp     eax, 3
        jbe     .version_ok
.version:
        DIE     "this version of the GGUF format is not supported"
.version_ok:
        mov     rax, [r12+8]
        mov     r14, [r12+16]
        add     r12, 24
        cmp     rax, 1000000
        ja      gg_short
        mov     [rbp+GP.ntens], rax
        add     [gg_ntens], rax
        mov     rax, [gg_nkv]           ; behind what is there
        cmp     r14, KV_MAX
        ja      gg_short
        lea     rcx, [rax+r14]
        cmp     rcx, KV_MAX
        ja      gg_short
        imul    rax, rax, KV_size
        lea     rbx, [kv_tab]
        add     rbx, rax
        mov     [kv_new], rbx
        mov     [kv_new_n], r14
.kv:
        test    r14, r14
        jz      .kv_done
        call    gg_text
        mov     [rbx+KV.key], rax
        mov     [rbx+KV.klen], edx
        NEED    4
        mov     ebp, [r12]
        add     r12, 4
        cmp     ebp, GV_F64
        ja      gg_short
        mov     [rbx+KV.type], ebp
        mov     [rbx+KV.val], r12
        cmp     ebp, GV_STR
        je      .kv_str
        cmp     ebp, GV_ARR
        je      .kv_arr
        lea     rax, [gv_size]
        movzx   ecx, byte [rax+rbp]
        NEED    rcx
        add     r12, rcx
        jmp     .kv_next
.kv_str:
        call    gg_text
        jmp     .kv_next
.kv_arr:
        NEED    12
        mov     ebp, [r12]              ; type of the elements
        mov     r15, [r12+4]            ; how many
        add     r12, 12
        cmp     ebp, GV_STR
        je      .arr_str
        cmp     ebp, GV_ARR
        je      gg_short
        cmp     ebp, GV_F64
        ja      gg_short
        mov     rax, r13
        sub     rax, r12
        cmp     r15, rax                ; more elements than bytes left
        ja      gg_short
        lea     rax, [gv_size]
        movzx   ecx, byte [rax+rbp]
        imul    rcx, r15
        NEED    rcx
        add     r12, rcx
        jmp     .kv_next
.arr_str:
        test    r15, r15
        jz      .kv_next
        call    gg_text
        dec     r15
        jmp     .arr_str
.kv_next:
        add     rbx, KV_size
        dec     r14
        jmp     .kv
.kv_done:
        pop     rbp
        mov     [rbp+GP.list], r12
        mov     qword [rbp+GP.align], 32
        LSTR    rdi, esi, "general.alignment"
        mov     rdx, [kv_new]
        mov     rcx, [kv_new_n]
        call    kv_in
        test    rax, rax
        jz      .aligned
        mov     rdi, rax
        call    kv_int
        mov     eax, eax
        mov     [rbp+GP.align], rax
        test    eax, 15                 ; vector instructions want 16 at least
        jnz     .bad_align
        test    eax, eax
        jnz     .aligned
.bad_align:
        DIE     "the alignment of the model file is not supported"
.aligned:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The list of tensors of a file.  rsi = GP, rdi = first TN for it -> rax = the next one
part_tensors:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, rsi
        mov     rbx, rdi
        mov     r12, [r15+GP.list]
        mov     r13, [r15+GP.base]
        add     r13, [r15+GP.size]
        mov     r14, [r15+GP.ntens]
        push    rdi
.tn:
        test    r14, r14
        jz      .tn_done
        call    gg_text
        mov     [rbx+TN.name], rax
        mov     [rbx+TN.nlen], edx
        NEED    4
        mov     ebp, [r12]              ; number of dimensions
        add     r12, 4
        cmp     ebp, 4
        ja      gg_short
        mov     rax, 1
        mov     [rbx+TN.ne0], rax
        mov     [rbx+TN.ne1], rax
        mov     [rbx+TN.ne2], rax
        mov     [rbx+TN.ne3], rax
        xor     ecx, ecx
.dim:
        cmp     ecx, ebp
        jae     .dims
        NEED    8
        mov     rax, [r12]
        add     r12, 8
        mov     rdx, rax
        shr     rdx, 31
        jnz     gg_short
        mov     [rbx+TN.ne0+rcx*8], rax
        inc     ecx
        jmp     .dim
.dims:
        NEED    12
        mov     eax, [r12]
        mov     [rbx+TN.type], eax
        mov     rax, [r12+4]
        mov     [rbx+TN.data], rax      ; an offset for now
        add     r12, 12
        add     rbx, TN_size
        dec     r14
        jmp     .tn
.tn_done:

        ; ---- where the data begins
        mov     rcx, [r15+GP.align]
        mov     rax, r12
        sub     rax, [r15+GP.base]
        add     rax, rcx
        dec     rax
        xor     edx, edx
        div     rcx
        mul     rcx
        mov     rdx, [r15+GP.size]
        cmp     rax, rdx
        jbe     .data_ok
        cmp     qword [r15+GP.ntens], 0 ; nothing follows in a file without tensors
        jne     gg_short
        mov     rax, rdx
.data_ok:
        add     rax, [r15+GP.base]
        mov     [r15+GP.data], rax

        ; ---- sizes and addresses of the tensors
        pop     rbx
        mov     r14, [r15+GP.ntens]
.size:
        test    r14, r14
        jz      .done
        mov     eax, [rbx+TN.type]
        mov     ecx, T_PTQ1_0
        cmp     eax, T_FILE_PTQ1_0
        je      .far_number
        mov     ecx, T_PQ2_0
        cmp     eax, T_FILE_PQ2_0
        je      .far_number
        cmp     eax, T_PTQ1_0
        jae     .no_type                ; kept as unsupported, only matters if used
        jmp     .number
.far_number:
        mov     eax, ecx
        mov     [rbx+TN.type], eax
.number:
        lea     rdx, [type_count]
        inc     dword [rdx+rax*4]
        shl     eax, 4
        lea     rdx, [type_tab]
        add     rdx, rax
        movzx   eax, word [rdx]
        mov     [rbx+TN.class], eax
        movzx   ecx, word [rdx+2]
        mov     [rbx+TN.blkb], ecx
        movzx   ecx, word [rdx+4]
        mov     [rbx+TN.blkn], ecx
        test    ecx, ecx
        jz      .no_type
        mov     rax, [rbx+TN.ne0]
        xor     edx, edx
        div     rcx
        test    rdx, rdx                ; rows are made of whole blocks
        jnz     gg_short
        mov     ecx, [rbx+TN.blkb]
        imul    rax, rcx
        mov     [rbx+TN.rowb], rax
        mul     qword [rbx+TN.ne1]
        jo      gg_short
        mul     qword [rbx+TN.ne2]
        jo      gg_short
        mul     qword [rbx+TN.ne3]
        jo      gg_short
        mov     [rbx+TN.bytes], rax
        mov     rcx, [r15+GP.base]
        add     rcx, [r15+GP.size]
        sub     rcx, [r15+GP.data]      ; bytes of data in the file
        mov     rdx, [rbx+TN.data]
        cmp     rdx, rcx
        ja      gg_short
        sub     rcx, rdx
        cmp     rax, rcx
        ja      gg_short
        mov     rcx, [r15+GP.align]
        dec     rcx
        test    rdx, rcx
        jnz     gg_short
        add     rdx, [r15+GP.data]
        mov     [rbx+TN.data], rdx
        ; The kernels read whole vectors, up to 64 bytes behind a row: what ends where the last page
        ; of the file does gets a copy with room behind it
        lea     rcx, [rdx+rax+64]
        mov     rsi, [r15+GP.base]
        add     rsi, [r15+GP.size]
        add     rsi, 4095
        and     rsi, -4096
        cmp     rcx, rsi
        jbe     .size_next
        lea     rdi, [rax+64]
        call    mem_alloc
        mov     rsi, [rbx+TN.data]
        mov     [rbx+TN.data], rax
        mov     rdi, rax
        mov     rcx, [rbx+TN.bytes]
        rep     movsb
        jmp     .size_next
.no_type:
        mov     dword [rbx+TN.class], CL_NONE
.size_next:
        add     rbx, TN_size
        dec     r14
        jmp     .size
.done:
        mov     rax, rbx
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- metadata by name ------------------------------------------------

kv_find:                                ; rdi, esi = key -> rax = entry or 0; rcx kept
        push    rcx
        lea     rdx, [kv_tab]
        mov     rcx, [gg_nkv]
        call    kv_in
        pop     rcx
        ret

kv_in:                                  ; the same, only among the rcx entries from rdx on
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        mov     rbx, rdx
        mov     r14, rcx
.next:
        test    r14, r14
        jz      .none
        mov     rdi, r12
        mov     esi, r13d
        mov     rdx, [rbx+KV.key]
        mov     ecx, [rbx+KV.klen]
        call    str_eq
        je      .found
        add     rbx, KV_size
        dec     r14
        jmp     .next
.none:
        xor     ebx, ebx
.found:
        mov     rax, rbx
        RESTORE rbx, r12, r13, r14
        ret

; The same for a key that begins with the architecture: ".block_count"
; stands for "gemma3.block_count".
kv_arch:                                ; rdi, esi = rest of the key -> rax = entry or 0
        mov     r8, rdi
        mov     r9d, esi
        lea     rdi, [key_buf]
        mov     rsi, [arch_name]
        mov     ecx, [arch_len]
        rep     movsb
        mov     rsi, r8
        mov     ecx, r9d
        rep     movsb
        mov     rsi, rdi
        lea     rdi, [key_buf]
        sub     rsi, rdi
        jmp     kv_find

kv_int:                                 ; rdi = entry -> rax = its value as an integer
        mov     ecx, [rdi+KV.type]
        mov     rdx, [rdi+KV.val]
        cmp     ecx, GV_U8
        je      .u8
        cmp     ecx, GV_BOOL
        je      .u8
        cmp     ecx, GV_I8
        je      .i8
        cmp     ecx, GV_U16
        je      .u16
        cmp     ecx, GV_I16
        je      .i16
        cmp     ecx, GV_U32
        je      .u32
        cmp     ecx, GV_I32
        je      .i32
        cmp     ecx, GV_U64
        je      .u64
        cmp     ecx, GV_I64
        je      .u64
        DIE     "a number was expected in the model's metadata"
.u8:    movzx   eax, byte [rdx]
        ret
.i8:    movsx   rax, byte [rdx]
        ret
.u16:   movzx   eax, word [rdx]
        ret
.i16:   movsx   rax, word [rdx]
        ret
.u32:   mov     eax, [rdx]
        ret
.i32:   movsxd  rax, dword [rdx]
        ret
.u64:   mov     rax, [rdx]
        ret

kv_flt:                                 ; rdi = entry -> xmm0 = its value as a float
        mov     rdx, [rdi+KV.val]
        cmp     dword [rdi+KV.type], GV_F32
        je      .f32
        cmp     dword [rdi+KV.type], GV_F64
        je      .f64
        call    kv_int
        cvtsi2ss xmm0, rax
        ret
.f32:   movss   xmm0, [rdx]
        ret
.f64:   cvtsd2ss xmm0, [rdx]
        ret

kv_text:                                ; rdi = entry -> rax = text, edx = bytes
        cmp     dword [rdi+KV.type], GV_STR
        jne     .bad
        mov     rax, [rdi+KV.val]
        mov     edx, [rax]
        add     rax, 8
        ret
.bad:
        DIE     "a text was expected in the model's metadata"

; ---- tensors by name -------------------------------------------------

tensor_find:                            ; rdi, esi = name -> rax = TN or 0
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        mov     rbx, [gg_tens]
        mov     r14, [gg_ntens]
.next:
        test    r14, r14
        jz      .none
        mov     rdi, r12
        mov     esi, r13d
        mov     rdx, [rbx+TN.name]
        mov     ecx, [rbx+TN.nlen]
        call    str_eq
        je      .found
        add     rbx, TN_size
        dec     r14
        jmp     .next
.none:
        xor     ebx, ebx
.found:
        mov     rax, rbx
        RESTORE rbx, r12, r13, r14
        ret
