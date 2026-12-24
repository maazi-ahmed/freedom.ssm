; ======================================================================
; gguf.asm - reads a GGUF model file: its metadata and its tensors.
;            The file is mapped, not copied; every length found in it is
;            checked against the end of the file before it is used.
;
;   "GGUF", version, tensor count, metadata count
;   metadata:  key, type, value
;   tensors:   name, dimensions, type, offset
;   padding up to the alignment, then the tensor data
; ======================================================================

KV_MAX          equ 2048

section .mbss
        alignb  8
gg_base         resq 1
gg_size         resq 1
gg_data         resq 1                  ; address of the tensor data
gg_ntens        resq 1
gg_nkv          resq 1
gg_tens         resq 1                  ; table of TN
gg_path         resq 1
gg_align        resd 1
key_len         resd 1
key_buf         resb 256
kv_tab          resb KV_MAX * KV_size
type_count      resd T_MAX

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
        TYPEROW T_F32,  CL_F,   4,   1,   "F32"
        TYPEROW T_F16,  CL_F,   2,   1,   "F16"
        TYPEROW T_Q4_0, CL_B,   18,  32,  "Q4_0"
        TYPEROW T_Q4_1, CL_O,   20,  32,  "Q4_1"
        TYPEROW T_Q5_0, CL_B,   22,  32,  "Q5_0"
        TYPEROW T_Q5_1, CL_O,   24,  32,  "Q5_1"
        TYPEROW T_Q8_0, CL_B,   34,  32,  "Q8_0"
        TYPEROW T_Q2_K, CL_K,   84,  256, "Q2_K"
        TYPEROW T_Q3_K, CL_K,   110, 256, "Q3_K"
        TYPEROW T_Q4_K, CL_K,   144, 256, "Q4_K"
        TYPEROW T_Q5_K, CL_K,   176, 256, "Q5_K"
        TYPEROW T_Q6_K, CL_K,   210, 256, "Q6_K"
        TYPEROW T_BF16, CL_F,   2,   1,   "BF16"
        times   T_MAX*16 - ($-type_tab) db 0

section .text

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
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [gg_path], rdi
        call    plat_map_file
        test    rax, rax
        jnz     .mapped
        call    fail_begin
        PRINT   "cannot open the model file "
        mov     rdi, [gg_path]
        call    out_z
        jmp     fail_end
.mapped:
        mov     [gg_base], rax
        mov     [gg_size], rdx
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
        mov     [gg_ntens], rax
        mov     rax, [r12+16]
        mov     [gg_nkv], rax
        add     r12, 24
        cmp     qword [gg_ntens], 1000000
        ja      gg_short
        cmp     qword [gg_nkv], KV_MAX
        ja      gg_short

        ; ---- metadata
        lea     rbx, [kv_tab]
        mov     r14, [gg_nkv]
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

        ; ---- tensors
        mov     rdi, [gg_ntens]
        inc     rdi
        imul    rdi, rdi, TN_size
        call    mem_alloc
        mov     [gg_tens], rax
        mov     rbx, rax
        mov     r14, [gg_ntens]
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
        mov     ecx, 32
        LSTR    rdi, esi, "general.alignment"
        call    kv_find
        test    rax, rax
        jz      .aligned
        mov     rdi, rax
        call    kv_int
        mov     ecx, eax
.aligned:
        test    ecx, 15                 ; vector instructions want 16 at least
        jnz     .bad_align
        test    ecx, ecx
        jnz     .align_ok
.bad_align:
        DIE     "the alignment of the model file is not supported"
.align_ok:
        mov     [gg_align], ecx
        mov     rax, r12
        sub     rax, [gg_base]
        add     rax, rcx
        dec     rax
        xor     edx, edx
        div     rcx
        mul     rcx
        mov     rdx, [gg_size]
        cmp     rax, rdx
        jbe     .data_ok
        cmp     qword [gg_ntens], 0     ; nothing follows in a file without tensors
        jne     gg_short
        mov     rax, rdx
.data_ok:
        add     rax, [gg_base]
        mov     [gg_data], rax

        ; ---- sizes and addresses of the tensors
        mov     rbx, [gg_tens]
        mov     r14, [gg_ntens]
.size:
        test    r14, r14
        jz      .done
        mov     eax, [rbx+TN.type]
        cmp     eax, T_MAX
        jae     .no_type                ; kept as unsupported, only matters if used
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
        mov     rcx, [gg_base]
        add     rcx, [gg_size]
        sub     rcx, [gg_data]          ; bytes of data in the file
        mov     rdx, [rbx+TN.data]
        cmp     rdx, rcx
        ja      gg_short
        sub     rcx, rdx
        cmp     rax, rcx
        ja      gg_short
        mov     ecx, [gg_align]
        dec     ecx
        test    rdx, rcx
        jnz     gg_short
        add     rdx, [gg_data]
        mov     [rbx+TN.data], rdx
        jmp     .size_next
.no_type:
        mov     dword [rbx+TN.class], CL_NONE
.size_next:
        add     rbx, TN_size
        dec     r14
        jmp     .size
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- metadata by name ------------------------------------------------

kv_find:                                ; rdi, esi = key -> rax = entry or 0; rcx kept
        SAVE    rbx, rcx, r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        lea     rbx, [kv_tab]
        mov     r14, [gg_nkv]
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
        RESTORE rbx, rcx, r12, r13, r14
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
