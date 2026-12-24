; ======================================================================
; spirv.asm - makes programs for graphics processors: from the lists of
;             instructions that gpu.inc writes to SPIR-V, the binary form
;             that Vulkan takes
;
; Four pieces grow side by side and are put together at the end: the head,
; types and constants, variables, and the instructions.
; ======================================================================

JT_REGS         equ 0x1000
JT_CONSTS       equ 1024
JT_ROOM         equ 1 << 20             ; bytes of a piece

; types of registers
JT_U32          equ 0
JT_F32          equ 1
JT_BOOL         equ 2

; numbers of what every program has
%assign ID_AT 1
%macro ID 1-*
  %rep %0
ID_%1           equ ID_AT
    %assign ID_AT ID_AT+1
    %rotate 1
  %endrep
%endmacro
        ID      VOID, FVOID, U32, F32, BOOL, V3, V2F, WORDS, BLOCK, PBLOCK, PWORD, VU32, VF32, VBOOL
        ID      IV3, IU32, PUSH, PPUSH, PUSHP, PUSHU, SHARR, PSHARR, PSHF, GLSL
        ID      VPUSH, GID, LID, WID, SGID, SGN, SGIN, SHARED, MAIN, FIRST
        ID      U16, HALVES, HBLOCK, PHBLOCK, PHALF, V4U, V4F, PV4U, PV4F
        ID      F16, HARR, PHARR, PHF, HSHA, HSHB, CMA, CMB, CMPART, CMSUM, PCMPART, PCMSUM, CNPART, CNSUM
ID_FREE         equ ID_AT

section .bss
        alignb  8
jt_mem          resq 1                  ; the four pieces, and the result
jt_vars         resq 1                  ; where the variables end
jt_head         resq 1
jt_code         resq 1                  ; the program that is being made
jt_subs         resq 8                  ; the parts that "guse" puts in,
jt_back         resq 8                  ;   and where they go back to
jt_level        resd 1
jt_blocks       resd 1                  ; open loops and conditions
jt_block        resd 3*32               ; numbers of their ends, where they go on, what they are
jt_reps         resd 1
jt_rep          resq 3*16               ; where a repetition begins, its counter, how often
jt_consts       resd 1
jt_const        resd 3*JT_CONSTS        ; value, type, number
jt_reg          resq JT_REGS            ; number, type, 1 = a variable
jt_params       resd 48                 ; numbers of the addresses, then of the numbers of the plan
jt_builtin      resd 16
jt_first_ptr    resd 1
jit_j           resd 64                 ; J(0) ...
jt_left         resd 16                 ; the matrices that were loaded last,
jt_right        resd 1
JT_SUMS         equ 64
jt_psum         resd JT_SUMS            ;   the sums with 16 bits (J(21) = 2), and the others
jt_csum         resd JT_SUMS
jt_factor       resd 1                  ; the matrix that gcfactor loaded

section CODE

%macro W 1+                             ; a word of the instructions
        mov     dword [r13], %1
        add     r13, 4
%endmacro
%macro T 1-*                            ; an instruction among the types:  number, words
        mov     dword [r12], (%0 << 16) | %1
  %assign %%n 1
  %rep %0-1
    %rotate 1
        mov     dword [r12+4*%%n], %1
    %assign %%n %%n+1
  %endrep
        add     r12, 4*%%n
%endmacro
%macro O 1-*                            ; an instruction of the program; changes no register
        mov     dword [r13], (%0 << 16) | %1
  %assign %%n 1
  %rep %0-1
    %rotate 1
        mov     dword [r13+4*%%n], %1
    %assign %%n %%n+1
  %endrep
        add     r13, 4*%%n
%endmacro
%macro NEW 1                            ; a new number
        mov     %1, ebx
        inc     ebx
%endmacro

; rdi = the program, the numbers J(k) are in jit_j, the parts for "guse" in jt_subs
; -> rax = SPIR-V, edx = bytes.  It stays until the next call.
spv_make:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r14, rdi
        cmp     qword [jt_mem], 0
        jne     .memory
        mov     edi, 5 * JT_ROOM
        call    plat_alloc
        mov     [jt_mem], rax
.memory:
        mov     rax, [jt_mem]
        mov     [jt_head], rax
        lea     r12, [rax+JT_ROOM]
        lea     rcx, [r12+JT_ROOM]
        mov     [jt_vars], rcx
        lea     r13, [rcx+JT_ROOM]
        xor     eax, eax
        mov     [jt_level], eax
        mov     [jt_blocks], eax
        mov     [jt_reps], eax
        mov     [jt_consts], eax
        lea     rdi, [jt_reg]
        mov     ecx, JT_REGS
        rep     stosq
        lea     rdi, [jt_psum]
        mov     ecx, JT_SUMS
        rep     stosq
        mov     ebx, ID_FREE
        call    jt_begin
.next:
        movzx   eax, word [r14]
        add     r14, 2
        lea     rcx, [jt_table]
        mov     eax, [rcx+rax*4]
        lea     rcx, [image_base]
        add     rax, rcx
        lea     rcx, [.next]
        push    rcx
        jmp     rax
.finish:                                ; (the instruction END comes here)
        pop     rcx
        O       253                     ; return
        O       56
        ; the pieces one after the other
        mov     rax, [jt_mem]
        lea     rdi, [rax+4*JT_ROOM]
        mov     rdx, rdi
        mov     dword [rax+12], ebx     ; numbers below this one are in use
        mov     rsi, rax
        mov     rcx, [jt_head]
        sub     rcx, rsi
        rep     movsb
        mov     rsi, [jt_mem]
        add     rsi, JT_ROOM
        mov     rcx, r12
        sub     rcx, rsi
        rep     movsb
        mov     dword [rdi], (5 << 16) | 54     ; the function, and its first label
        mov     dword [rdi+4], ID_VOID
        mov     dword [rdi+8], ID_MAIN
        mov     dword [rdi+12], 0
        mov     dword [rdi+16], ID_FVOID
        mov     dword [rdi+20], (2 << 16) | 248
        mov     dword [rdi+24], ID_FIRST
        add     rdi, 28
        mov     rsi, [jt_mem]
        add     rsi, 2*JT_ROOM
        mov     rcx, [jt_vars]
        sub     rcx, rsi
        rep     movsb
        mov     rsi, [jt_mem]
        add     rsi, 3*JT_ROOM
        mov     rcx, r13
        sub     rcx, rsi
        rep     movsb
        mov     rax, rdx
        sub     rdi, rax
        mov     edx, edi
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

%macro HD 1-*                           ; an instruction of the head, at rdi
        mov     dword [rdi], (%0 << 16) | %1
  %assign %%n 1
  %rep %0-1
    %rotate 1
        mov     dword [rdi+4*%%n], %1
    %assign %%n %%n+1
  %endrep
        add     rdi, 4*%%n
%endmacro

; what stands before every program; r14 -> how many addresses and numbers it gets
jt_begin:
        movzx   ebp, word [r14]         ; addresses
        movzx   r15d, word [r14+2]      ; numbers
        add     r14, 4
        mov     rdi, [jt_head]
        mov     dword [rdi], 0x07230203
        mov     dword [rdi+4], 0x00010500
        mov     dword [rdi+8], 0
        mov     dword [rdi+16], 0
        add     rdi, 20
        HD      17, 1                   ; Shader,
        HD      17, 61                  ;   GroupNonUniform,
        HD      17, 63                  ;   GroupNonUniformArithmetic,
        HD      17, 5347                ;   PhysicalStorageBufferAddresses,
        HD      17, 4433                ;   StorageBuffer16BitAccess
        mov     r8d, 1                  ; the model of memory
        cmp     dword [jit_j+28*4], 0
        je      .no_matrices
        HD      17, 9                   ; Float16,
        HD      17, 5345                ;   VulkanMemoryModel,
        HD      17, 6022                ;   CooperativeMatrixKHR
        HD      10, 'SPV_', 'KHR_', 'coop', 'erat', 'ive_', 'matr', 'ix'
        mov     r8d, 3
.no_matrices:
        HD      11, ID_GLSL, 'GLSL', '.std', '.450', 0
        HD      14, 5348, r8d
        mov     eax, (13 << 16) | 15
        cmp     dword [jit_j+4], 0
        jne     .shared
        sub     eax, 1 << 16
.shared:
        cmp     dword [jit_j+28*4], 0
        je      .no_halves
        add     eax, 2 << 16
.no_halves:
        mov     [rdi], eax
        mov     dword [rdi+4], 5
        mov     dword [rdi+8], ID_MAIN
        mov     dword [rdi+12], 'main'
        mov     dword [rdi+16], 0
        mov     dword [rdi+20], ID_VPUSH
        mov     dword [rdi+24], ID_GID
        mov     dword [rdi+28], ID_LID
        mov     dword [rdi+32], ID_WID
        mov     dword [rdi+36], ID_SGID
        mov     dword [rdi+40], ID_SGN
        mov     dword [rdi+44], ID_SGIN
        add     rdi, 48
        cmp     dword [jit_j+4], 0
        je      .entry_done
        mov     dword [rdi], ID_SHARED
        add     rdi, 4
.entry_done:
        cmp     dword [jit_j+28*4], 0
        je      .entry_end
        mov     dword [rdi], ID_HSHA
        mov     dword [rdi+4], ID_HSHB
        add     rdi, 8
.entry_end:
        mov     eax, [jit_j]
        HD      16, ID_MAIN, 17, eax, 1, 1
        HD      71, ID_WORDS, 6, 4
        HD      71, ID_BLOCK, 2
        HD      72, ID_BLOCK, 0, 35, 0
        HD      71, ID_HALVES, 6, 2
        HD      71, ID_HBLOCK, 2
        HD      72, ID_HBLOCK, 0, 35, 0
        HD      71, ID_GID, 11, 28
        HD      71, ID_LID, 11, 27
        HD      71, ID_WID, 11, 26
        HD      71, ID_SGID, 11, 40
        HD      71, ID_SGN, 11, 38
        HD      71, ID_SGIN, 11, 41
        HD      71, ID_PUSH, 2
        xor     ecx, ecx                ; the places of addresses and numbers
        xor     edx, edx
        lea     r8d, [rbp+r15]
.offset:
        cmp     ecx, r8d
        jae     .offsets_done
        HD      72, ID_PUSH, ecx, 35, edx
        add     edx, 4
        cmp     ecx, ebp
        jae     .small
        add     edx, 4
.small:
        inc     ecx
        jmp     .offset
.offsets_done:
        mov     [jt_head], rdi
        ; types
        T       19, ID_VOID
        T       33, ID_FVOID, ID_VOID
        T       21, ID_U32, 32, 0
        T       21, ID_U16, 16, 0
        T       22, ID_F32, 32
        T       20, ID_BOOL
        T       23, ID_V3, ID_U32, 3
        T       23, ID_V2F, ID_F32, 2
        T       29, ID_WORDS, ID_U32
        T       30, ID_BLOCK, ID_WORDS
        T       32, ID_PBLOCK, 5349, ID_BLOCK
        T       32, ID_PWORD, 5349, ID_U32
        T       23, ID_V4U, ID_U32, 4
        T       23, ID_V4F, ID_F32, 4
        T       32, ID_PV4U, 5349, ID_V4U
        T       32, ID_PV4F, 5349, ID_V4F
        T       29, ID_HALVES, ID_U16
        T       30, ID_HBLOCK, ID_HALVES
        T       32, ID_PHBLOCK, 5349, ID_HBLOCK
        T       32, ID_PHALF, 5349, ID_U16
        T       32, ID_VU32, 7, ID_U32
        T       32, ID_VF32, 7, ID_F32
        T       32, ID_VBOOL, 7, ID_BOOL
        T       32, ID_IV3, 1, ID_V3
        T       32, ID_IU32, 1, ID_U32
        lea     eax, [r8+2]
        shl     eax, 16
        or      eax, 30
        mov     [r12], eax              ; the numbers that come with the dispatch
        mov     dword [r12+4], ID_PUSH
        add     r12, 8
        xor     ecx, ecx
.member:
        cmp     ecx, r8d
        jae     .members_done
        mov     eax, ID_U32
        mov     edx, ID_PBLOCK
        cmp     ecx, ebp
        cmovb   eax, edx
        mov     [r12], eax
        add     r12, 4
        inc     ecx
        jmp     .member
.members_done:
        T       32, ID_PPUSH, 9, ID_PUSH
        T       32, ID_PUSHP, 9, ID_PBLOCK
        T       32, ID_PUSHU, 9, ID_U32
        T       59, ID_PPUSH, ID_VPUSH, 9
        T       59, ID_IV3, ID_GID, 1
        T       59, ID_IV3, ID_LID, 1
        T       59, ID_IV3, ID_WID, 1
        T       59, ID_IU32, ID_SGID, 1
        T       59, ID_IU32, ID_SGN, 1
        T       59, ID_IU32, ID_SGIN, 1
        mov     eax, [jit_j+4]
        test    eax, eax
        jz      .no_shared
        xor     edx, edx
        call    jt_constant
        T       28, ID_SHARR, ID_F32, eax
        T       32, ID_PSHARR, 4, ID_SHARR
        T       32, ID_PSHF, 4, ID_F32
        T       59, ID_PSHARR, ID_SHARED, 4
.no_shared:
        cmp     dword [jit_j+28*4], 0
        je      .no_coop
        call    jt_coop
.no_coop:
        ; what comes with the dispatch
        xor     r10d, r10d
.param:
        lea     r8d, [rbp+r15]
        cmp     r10d, r8d
        jae     .params_done
        mov     eax, r10d
        xor     edx, edx
        call    jt_constant
        mov     r8d, ID_PUSHU
        mov     r9d, ID_U32
        mov     ecx, r10d
        sub     ecx, ebp
        add     ecx, 16                 ; numbers have the places from 16 on
        cmp     r10d, ebp
        jae     .number
        mov     r8d, ID_PUSHP
        mov     r9d, ID_PBLOCK
        mov     ecx, r10d
.number:
        NEW     edx
        O       65, r8d, edx, ID_VPUSH, eax
        NEW     r8d
        O       61, r9d, r8d, edx
        lea     rax, [jt_params]
        mov     [rax+rcx*4], r8d
        inc     r10d
        jmp     .param
.params_done:
        ; where the invocation stands
        lea     rdi, [jt_builtin]
        NEW     eax
        O       61, ID_V3, eax, ID_GID
        xor     ecx, ecx
.place:
        NEW     edx
        O       81, ID_U32, edx, eax, ecx
        mov     [rdi+rcx*4], edx
        inc     ecx
        cmp     ecx, 3
        jb      .place
        NEW     eax
        O       61, ID_V3, eax, ID_LID
        NEW     edx
        O       81, ID_U32, edx, eax, 0
        mov     [rdi+3*4], edx
        NEW     eax
        O       61, ID_V3, eax, ID_WID
        xor     ecx, ecx
.group:
        NEW     edx
        O       81, ID_U32, edx, eax, ecx
        mov     [rdi+rcx*4+4*4], edx
        inc     ecx
        cmp     ecx, 3
        jb      .group
        NEW     eax
        O       61, ID_U32, eax, ID_SGID
        mov     [rdi+7*4], eax
        NEW     eax
        O       61, ID_U32, eax, ID_SGN
        mov     [rdi+8*4], eax
        NEW     eax
        O       61, ID_U32, eax, ID_SGIN
        mov     [rdi+9*4], eax
        ret

; the types for matrices of a subgroup
jt_coop:
        SAVE    rbp, r15
        mov     eax, [jit_j+20*4]
        shl     eax, 6
        xor     edx, edx
        call    jt_constant
        T       22, ID_F16, 16
        T       28, ID_HARR, ID_F16, eax
        T       32, ID_PHARR, 4, ID_HARR
        T       32, ID_PHF, 4, ID_F16
        T       59, ID_PHARR, ID_HSHA, 4
        T       59, ID_PHARR, ID_HSHB, 4
        xor     eax, eax                ; (which numbers become constants)
        call    jt_constant
        mov     eax, 1
        call    jt_constant
        mov     r11d, eax
        mov     eax, 2
        call    jt_constant
        mov     ebp, eax
        mov     eax, 3
        call    jt_constant
        mov     r15d, eax               ; in the subgroup
        mov     eax, [jit_j+16*4]
        call    jt_constant
        mov     r8d, eax
        mov     eax, [jit_j+17*4]
        call    jt_constant
        mov     r9d, eax
        mov     eax, [jit_j+18*4]
        call    jt_constant
        mov     r10d, eax
        xor     eax, eax
        call    jt_constant
        T       4456, ID_CMA, ID_F16, r15d, r8d, r10d, eax
        T       4456, ID_CMB, ID_F16, r15d, r10d, r9d, r11d
        mov     edx, [jit_j+21*4]
        cmp     edx, 2
        jne     .one
        T       4456, ID_CMPART, ID_F16, r15d, r8d, r9d, ebp
        T       32, ID_PCMPART, 7, ID_CMPART
        T       46, ID_CMPART, ID_CNPART
.one:
        mov     eax, ID_F32
        mov     ecx, ID_F16
        cmp     edx, 3
        cmove   eax, ecx
        T       4456, ID_CMSUM, eax, r15d, r8d, r9d, ebp
        T       32, ID_PCMSUM, 7, ID_CMSUM
        T       46, ID_CMSUM, ID_CNSUM
        RESTORE rbp, r15
        ret

; eax = value, edx = JT_U32 or JT_F32 -> eax = number of the constant.  Keeps the others
jt_constant:
        SAVE    rcx, rsi, r8
        lea     rsi, [jt_const]
        mov     ecx, [jt_consts]
.next:
        test    ecx, ecx
        jz      .new
        cmp     [rsi], eax
        jne     .other
        cmp     [rsi+4], edx
        je      .found
.other:
        add     rsi, 12
        dec     ecx
        jmp     .next
.new:
        cmp     dword [jt_consts], JT_CONSTS
        jae     jt_bad
        inc     dword [jt_consts]
        mov     [rsi], eax
        mov     [rsi+4], edx
        mov     [rsi+8], ebx
        lea     r8d, [rdx+ID_U32]       ; F32 follows
        T       43, r8d, ebx, eax
        inc     ebx
.found:
        mov     eax, [rsi+8]
        RESTORE rcx, rsi, r8
        ret

jt_bad:
        DIE     "a program for the graphics processor cannot be made"

; The register that the next operand names -> rax = its place in the table
jt_place:
        movzx   eax, word [r14]
        add     r14, 2
        test    eax, 0xC000
        jz      .plain
        and     eax, 0x3FFF
        movzx   ecx, byte [r14]
        movzx   edx, byte [r14+1]
        add     r14, 2
        lea     r8, [jit_j]
        imul    edx, [r8+rcx*4]
        add     eax, edx
.plain:
        cmp     eax, JT_REGS
        jae     jt_bad
        lea     rcx, [jt_reg]
        lea     rax, [rcx+rax*8]
        ret

; The next operand -> eax = its number, edx = its type.  Changes rcx r8
jt_value:
        movzx   eax, word [r14]
        cmp     eax, 0xC000
        jae     .register
        cmp     eax, 0x1000
        jae     .other
.register:
        call    jt_place
        mov     rcx, rax
        mov     eax, [rcx]
        movzx   edx, byte [rcx+4]
        cmp     byte [rcx+5], 0
        je      .ret
        lea     ecx, [rdx+ID_U32]
        NEW     r8d
        O       61, ecx, r8d, eax
        mov     eax, r8d
.ret:
        ret
.other:
        add     r14, 2
        xor     edx, edx
        cmp     eax, 0x2000
        jb      .param
        cmp     eax, 0x5000
        jb      .whole
        cmp     eax, 0x5400
        jb      .jit
        cmp     eax, 0x6000
        jb      .jit_float
        lea     rcx, [jt_builtin]
        mov     eax, [rcx+rax*4-0x6000*4]
        ret
.param:
        lea     rcx, [jt_params]
        mov     eax, [rcx+rax*4-0x1000*4+16*4]
        ret
.whole:
        sub     eax, 0x2000
        jmp     jt_constant
.jit:
        lea     rcx, [jit_j]
        mov     eax, [rcx+rax*4-0x5000*4]
        jmp     jt_constant
.jit_float:
        inc     edx
        lea     rcx, [jit_j]
        mov     eax, [rcx+rax*4-0x5400*4]
        jmp     jt_constant

; rdi = place of a register, eax = number, edx = type: that is what it holds now
jt_put:
        cmp     byte [rdi+5], 0
        jne     .variable
        mov     [rdi], eax
        mov     [rdi+4], dl
        ret
.variable:
        cmp     [rdi+4], dl
        jne     jt_bad
        mov     ecx, [rdi]
        O       62, ecx, eax
        ret

; the operands of an instruction:  -> rdi = place of the result, r9d/r10d = numbers, edx = type of the last one
jt_two:
        call    jt_place
        mov     rdi, rax
        call    jt_value
        mov     r9d, eax
        call    jt_value
        mov     r10d, eax
        ret

; ---- the instructions --------------------------------------------------

%macro BINARY 4                         ; name, opcode for whole numbers, floats, yes/no; the result has the same type
jt_%1:
        mov     esi, %2 | (%3 << 10) | (%4 << 20)
        jmp     jt_binary
%endmacro
        BINARY  ADD, 128, 129, 0
        BINARY  SUB, 130, 131, 0
        BINARY  MUL, 132, 133, 0
        BINARY  DIV, 134, 136, 0
        BINARY  MOD, 137, 141, 0
        BINARY  AND, 199, 0, 167
        BINARY  OR, 197, 0, 166
        BINARY  XOR, 198, 0, 165
        BINARY  SHL, 196, 0, 0
        BINARY  SHR, 194, 0, 0
        BINARY  SAR, 195, 0, 0
jt_binary:
        push    rsi
        call    jt_two
        pop     rsi
        imul    ecx, edx, 10
        shr     esi, cl
        and     esi, 1023
        jz      jt_bad
        or      esi, 5 << 16
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        mov     [r13], esi
        mov     [r13+4], ecx
        mov     [r13+8], eax
        mov     [r13+12], r9d
        mov     [r13+16], r10d
        add     r13, 20
        jmp     jt_put

%macro COMPARE 3
jt_%1:
        mov     esi, %2 | (%3 << 10)
        jmp     jt_compare
%endmacro
        COMPARE LT, 176, 184
        COMPARE LE, 178, 188
        COMPARE GT, 172, 186
        COMPARE GE, 174, 190
        COMPARE EQ, 170, 180
        COMPARE NE, 171, 182
        COMPARE ILT, 177, 0
        COMPARE IGE, 175, 0
jt_compare:
        push    rsi
        call    jt_two
        pop     rsi
        imul    ecx, edx, 10
        shr     esi, cl
        and     esi, 1023
        jz      jt_bad
        or      esi, 5 << 16
        NEW     eax
        mov     [r13], esi
        mov     dword [r13+4], ID_BOOL
        mov     [r13+8], eax
        mov     [r13+12], r9d
        mov     [r13+16], r10d
        add     r13, 20
        mov     edx, JT_BOOL
        jmp     jt_put

%macro CONVERT 3                        ; name, opcode, type of the result
jt_%1:
        mov     esi, %2 | (%3 << 16)
        jmp     jt_convert
%endmacro
        CONVERT UTOF, 112, JT_F32
        CONVERT ITOF, 111, JT_F32
        CONVERT FTOU, 109, JT_U32
        CONVERT FTOI, 110, JT_U32
        CONVERT ASF, 124, JT_F32
        CONVERT ASU, 124, JT_U32
jt_convert:
        push    rsi
        call    jt_place
        mov     rdi, rax
        call    jt_value
        pop     rsi
        mov     r9d, eax
        mov     ecx, esi
        shr     ecx, 16
        and     esi, 0xFFFF
        cmp     esi, 124                ; the same type already?
        jne     .change
        cmp     ecx, edx
        je      jt_put
.change:
        mov     edx, ecx
        or      esi, 4 << 16
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        mov     [r13], esi
        mov     [r13+4], ecx
        mov     [r13+8], eax
        mov     [r13+12], r9d
        add     r13, 16
        jmp     jt_put

jt_NEG:
        mov     esi, 126 | (127 << 10)
        jmp     jt_unary
jt_NOT:
        mov     esi, 200 | (168 << 20)
jt_unary:
        push    rsi
        call    jt_place
        mov     rdi, rax
        call    jt_value
        pop     rsi
        mov     r9d, eax
        imul    ecx, edx, 10
        shr     esi, cl
        and     esi, 1023
        jz      jt_bad
        or      esi, 4 << 16
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        mov     [r13], esi
        mov     [r13+4], ecx
        mov     [r13+8], eax
        mov     [r13+12], r9d
        add     r13, 16
        jmp     jt_put

jt_MOV:
        call    jt_place
        mov     rdi, rax
        call    jt_value
        jmp     jt_put

jt_VAR:
        call    jt_place
        mov     rdi, rax
        call    jt_value
        mov     byte [rdi+5], 0
        lea     ecx, [rdx+ID_VU32]
        NEW     r8d
        mov     r9, [jt_vars]
        mov     dword [r9], (4 << 16) | 59
        mov     [r9+4], ecx
        mov     [r9+8], r8d
        mov     dword [r9+12], 7
        add     qword [jt_vars], 16
        mov     [rdi], r8d
        mov     [rdi+4], dl
        mov     byte [rdi+5], 1
        jmp     jt_put

jt_LOADK:
        call    jt_place
        mov     rdi, rax
        mov     eax, [r14]
        add     r14, 4
        mov     edx, JT_F32
        call    jt_constant
        jmp     jt_put

jt_LOADI:
        call    jt_place
        mov     rdi, rax
        mov     eax, [r14]
        add     r14, 4
        xor     edx, edx
        call    jt_constant
        jmp     jt_put

jt_MAD:                                 ; a * b + c, floats or whole numbers
        call    jt_place
        push    rax
        call    jt_value
        mov     r11d, eax
        call    jt_value
        mov     r9d, eax
        call    jt_value
        mov     r10d, eax
        pop     rdi
        mov     esi, (5 << 16) | 132
        cmp     edx, JT_F32
        jne     .whole
        inc     esi
.whole:
        NEW     r8d
        lea     ecx, [rdx+ID_U32]
        mov     [r13], esi
        mov     [r13+4], ecx
        mov     [r13+8], r8d
        mov     [r13+12], r11d
        mov     [r13+16], r9d
        sub     esi, 4                  ; and the addition
        NEW     eax
        mov     [r13+20], esi
        mov     [r13+24], ecx
        mov     [r13+28], eax
        mov     [r13+32], r8d
        mov     [r13+36], r10d
        add     r13, 40
        jmp     jt_put

jt_SEL:
        call    jt_place
        push    rax
        call    jt_value
        mov     r11d, eax
        call    jt_value
        mov     r9d, eax
        call    jt_value
        mov     r10d, eax
        pop     rdi
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        O       169, ecx, eax, r11d, r9d, r10d
        jmp     jt_put

jt_SBITS:
        mov     esi, (6 << 16) | 202
        jmp     jt_bits
jt_UBITS:
        mov     esi, (6 << 16) | 203
jt_bits:
        push    rsi
        call    jt_place
        push    rax
        call    jt_value
        mov     r11d, eax
        call    jt_value
        mov     r9d, eax
        call    jt_value
        mov     r10d, eax
        pop     rdi
        pop     rsi
        NEW     eax
        xor     edx, edx
        mov     [r13], esi
        mov     dword [r13+4], ID_U32
        mov     [r13+8], eax
        mov     [r13+12], r11d
        mov     [r13+16], r9d
        mov     [r13+20], r10d
        add     r13, 24
        jmp     jt_put

; functions of the library: opcode for floats, for whole numbers
%macro LIBRARY1 2
jt_%1:
        mov     esi, %2
        jmp     jt_library1
%endmacro
        LIBRARY1 SQRT, 31
        LIBRARY1 RSQRT, 32
        LIBRARY1 EXP, 27
        LIBRARY1 LOG, 28
        LIBRARY1 TANH, 21
        LIBRARY1 SIN, 13
        LIBRARY1 COS, 14
        LIBRARY1 ABS, 4
        LIBRARY1 FLOOR, 8
        LIBRARY1 RND, 2
jt_library1:
        push    rsi
        call    jt_place
        mov     rdi, rax
        call    jt_value
        pop     rsi
        cmp     edx, JT_F32
        jne     jt_bad
        mov     r9d, eax
        NEW     eax
        O       12, ID_F32, eax, ID_GLSL, esi, r9d
        jmp     jt_put
%macro LIBRARY2 3
jt_%1:
        mov     esi, %2 | (%3 << 8)
        jmp     jt_library2
%endmacro
        LIBRARY2 POW, 0, 26
        LIBRARY2 MIN, 38, 37
        LIBRARY2 MAX, 41, 40
        LIBRARY2 IMIN, 39, 0
        LIBRARY2 IMAX, 42, 0
jt_library2:
        push    rsi
        call    jt_two
        pop     rsi
        lea     ecx, [rdx*8]
        shr     esi, cl
        and     esi, 255
        jz      jt_bad
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        O       12, ecx, eax, ID_GLSL, esi, r9d, r10d
        jmp     jt_put
jt_CLAMP:
        call    jt_place
        push    rax
        call    jt_value
        mov     r11d, eax
        call    jt_value
        mov     r9d, eax
        call    jt_value
        mov     r10d, eax
        pop     rdi
        NEW     eax
        O       12, ID_F32, eax, ID_GLSL, 43, r11d, r9d, r10d
        jmp     jt_put

jt_HALF:                                ; the float in the lower 16 bits
        xor     esi, esi
        jmp     jt_half
jt_HALFHI:
        mov     esi, 1
jt_half:
        push    rsi
        call    jt_place
        mov     rdi, rax
        call    jt_value
        pop     rsi
        mov     r9d, eax
        NEW     r10d
        O       12, ID_V2F, r10d, ID_GLSL, 62, r9d
        NEW     eax
        O       81, ID_F32, eax, r10d, esi
        mov     edx, JT_F32
        jmp     jt_put
jt_PACK:                                ; two floats with 16 bits in one word
        call    jt_two
        NEW     eax
        O       80, ID_V2F, eax, r9d, r10d
        mov     r9d, eax
        NEW     eax
        O       12, ID_U32, eax, ID_GLSL, 58, r9d
        xor     edx, edx
        jmp     jt_put

; the address of a word: operands PTR(k), number -> eax
jt_address:
        movzx   eax, word [r14]
        add     r14, 2
        lea     rcx, [jt_params]
        mov     r9d, [rcx+rax*4-0x1800*4]
        call    jt_value
        mov     r10d, eax
        xor     eax, eax
        xor     edx, edx
        call    jt_constant
        mov     r11d, eax
        NEW     eax
        O       65, ID_PWORD, eax, r9d, r11d, r10d
        ret
jt_LD:
        call    jt_place
        mov     rdi, rax
        call    jt_address
        mov     r9d, eax
        NEW     eax
        O       61, ID_U32, eax, r9d, 2, 4
        xor     edx, edx
        jmp     jt_put
jt_LDF:
        call    jt_place
        mov     rdi, rax
        call    jt_address
        mov     r9d, eax
        NEW     r10d
        O       61, ID_U32, r10d, r9d, 2, 4
        NEW     eax
        O       124, ID_F32, eax, r10d
        mov     edx, JT_F32
        jmp     jt_put
jt_LD4:                                 ; the type of the numbers, of four, of a place with four
        mov     esi, ID_U32
        mov     r11d, ID_V4U
        push    ID_PV4U
        jmp     jt_four
jt_LDF4:
        mov     esi, ID_F32
        mov     r11d, ID_V4F
        push    ID_PV4F
jt_four:
        push    r11
        push    rsi
        call    jt_place
        push    rax
        call    jt_address
        push    rax
        call    jt_number
        mov     r11d, eax               ; a multiple of that
        pop     r9
        pop     rdi                     ; first register
        pop     rsi
        pop     r8
        pop     rcx
        NEW     r10d
        O       124, ecx, r10d, r9d
        NEW     r9d
        O       61, r8d, r9d, r10d, 2, r11d
        xor     r10d, r10d
.next:
        NEW     eax
        O       81, esi, eax, r9d, r10d
        lea     edx, [rsi-ID_U32]
        SAVE    rsi, r9, r10
        call    jt_put
        RESTORE rsi, r9, r10
        add     rdi, 8
        inc     r10d
        cmp     r10d, 4
        jb      .next
        ret
jt_ST:
        call    jt_address
        push    rax
        call    jt_value
        pop     r9
        cmp     edx, JT_F32
        jne     .store
        mov     r10d, eax
        NEW     eax
        O       124, ID_U32, eax, r10d
.store:
        O       62, r9d, eax, 2, 4
        ret
jt_half_address:                        ; the same for halves of words
        movzx   eax, word [r14]
        add     r14, 2
        lea     rcx, [jt_params]
        mov     r9d, [rcx+rax*4-0x1800*4]
        NEW     ecx
        O       124, ID_PHBLOCK, ecx, r9d
        push    rcx
        call    jt_value
        mov     r10d, eax
        xor     eax, eax
        xor     edx, edx
        call    jt_constant
        mov     r11d, eax
        pop     r9
        NEW     eax
        O       65, ID_PHALF, eax, r9d, r11d, r10d
        ret
jt_LDH:                                 ; 16 bits, as a whole number
        call    jt_place
        mov     rdi, rax
        call    jt_half_address
        mov     r9d, eax
        NEW     r10d
        O       61, ID_U16, r10d, r9d, 2, 2
        NEW     eax
        O       113, ID_U32, eax, r10d
        xor     edx, edx
        jmp     jt_put
jt_STH:
        call    jt_half_address
        push    rax
        call    jt_value
        pop     r9
        mov     r10d, eax
        NEW     eax
        O       113, ID_U16, eax, r10d
        O       62, r9d, eax, 2, 2
        ret

jt_SLD:
        call    jt_place
        mov     rdi, rax
        call    jt_value
        mov     r9d, eax
        cmp     dword [jit_j+28*4], 0
        jne     .seen
        NEW     r10d
        O       65, ID_PSHF, r10d, ID_SHARED, r9d
        NEW     eax
        O       61, ID_F32, eax, r10d
        mov     edx, JT_F32
        jmp     jt_put
.seen:                                  ; (this model of memory wants to be told what others have written)
        call    jt_stage
        call    jt_group
        mov     r9d, eax
        cmp     dword [jit_j+21*4], 3
        je      .half
        NEW     eax
        O       61, ID_F32, eax, r10d, 0x30, r9d
        mov     edx, JT_F32
        jmp     jt_put
.half:
        NEW     r11d
        O       61, ID_F16, r11d, r10d, 0x30, r9d
        NEW     eax
        O       115, ID_F32, eax, r11d
        mov     edx, JT_F32
        jmp     jt_put
jt_group:                               ; -> eax = number of the constant for "in the group"
        mov     eax, 2
        xor     edx, edx
        jmp     jt_constant
jt_HSST:
        call    jt_number
        add     eax, ID_HSHA
        push    rax
        call    jt_value
        mov     r9d, eax
        pop     rax
        NEW     r10d
        O       65, ID_PHF, r10d, eax, r9d
        push    r10
        call    jt_value
        mov     r9d, eax
        call    jt_group
        pop     r10
        NEW     r11d
        O       115, ID_F16, r11d, r9d
        O       62, r10d, r11d, 0x28, eax
        ret

; matrices of a subgroup
jt_coop_load:                           ; r8d = array, esi = type, edi = 0: its rows lie one after the other, 1: its columns
        push    rdi                     ;   -> eax
        push    rsi
        push    r8
        call    jt_value
        mov     r9d, eax
        pop     r8
        NEW     r10d
        O       65, ID_PHF, r10d, r8d, r9d
        call    jt_group
        mov     r11d, eax
        mov     eax, [jit_j+20*4]
        call    jt_constant
        mov     r9d, eax
        pop     rsi
        pop     rax
        call    jt_constant
        mov     r8d, eax
        NEW     eax
        O       4457, esi, eax, r10d, r8d, r9d, 0x30, r11d
        ret
jt_CLOADA:
        call    jt_number
        cmp     eax, 16
        jae     jt_bad
        push    rax
        mov     r8d, ID_HSHA
        mov     esi, ID_CMA
        xor     edi, edi
        call    jt_coop_load
        pop     rcx
        lea     rdx, [jt_left]
        mov     [rdx+rcx*4], eax
        ret
jt_CLOADB:
        mov     r8d, ID_HSHB
        mov     esi, ID_CMB
        mov     edi, 1
        call    jt_coop_load
        mov     [jt_right], eax
        ret
jt_coop_sum:                            ; rdi = jt_csum or jt_psum, ecx = which one -> eax = the variable
        cmp     ecx, JT_SUMS
        jae     jt_bad
        lea     rdi, [rdi+rcx*4]
        mov     eax, [rdi]
        test    eax, eax
        jnz     .ret
        mov     esi, ID_PCMSUM
        lea     rax, [jt_csum]
        mov     edx, ID_PCMPART
        cmp     rdi, rax
        cmovb   esi, edx
        NEW     eax
        mov     [rdi], eax
        mov     r9, [jt_vars]
        mov     dword [r9], (4 << 16) | 59
        mov     [r9+4], esi
        mov     [r9+8], eax
        mov     dword [r9+12], 7
        add     qword [jt_vars], 16
.ret:
        ret
jt_CZERO:
        call    jt_number
        mov     ecx, eax
        push    rcx
        lea     rdi, [jt_csum]
        call    jt_coop_sum
        O       62, eax, ID_CNSUM
        pop     rcx
        cmp     dword [jit_j+21*4], 2
        jne     .ret
        lea     rdi, [jt_psum]
        call    jt_coop_sum
        O       62, eax, ID_CNPART
.ret:
        ret
jt_CMUL:
        call    jt_number
        mov     ecx, eax
        lea     rdi, [jt_csum]
        lea     rax, [jt_psum]
        mov     r8d, ID_CMSUM
        mov     edx, ID_CMPART
        cmp     dword [jit_j+21*4], 2
        cmove   rdi, rax
        cmove   r8d, edx
        call    jt_coop_sum
        mov     r11d, eax
        call    jt_number
        lea     rcx, [jt_left]
        mov     r9d, [rcx+rax*4]
        mov     r10d, [jt_right]
        NEW     ecx
        O       61, r8d, ecx, r11d
        NEW     eax
        O       4459, r8d, eax, r9d, r10d, ecx
        O       62, r11d, eax
        ret
jt_CFACTOR:                             ; a matrix of sums from the memory of the group, row after row
        call    jt_value
        mov     r9d, eax
        call    jt_stage
        call    jt_group
        mov     r9d, eax
        mov     eax, [jit_j+17*4]
        call    jt_constant
        mov     r8d, eax
        xor     eax, eax
        call    jt_constant
        NEW     r11d
        O       4457, ID_CMSUM, r11d, r10d, eax, r8d, 0x30, r9d
        mov     [jt_factor], r11d
        ret
jt_CSCALE:                              ; every number of a sum times the one there
        call    jt_number
        mov     ecx, eax
        lea     rdi, [jt_csum]
        call    jt_coop_sum
        mov     r11d, eax
        NEW     r8d
        O       61, ID_CMSUM, r8d, r11d
        mov     r9d, [jt_factor]
        NEW     eax
        O       133, ID_CMSUM, eax, r8d, r9d
        O       62, r11d, eax
        ret
jt_CTAKE:
        call    jt_number
        cmp     dword [jit_j+21*4], 2
        jne     .ret
        mov     ecx, eax
        push    rcx
        lea     rdi, [jt_csum]
        call    jt_coop_sum
        mov     r11d, eax
        pop     rcx
        lea     rdi, [jt_psum]
        call    jt_coop_sum
        NEW     r8d
        O       61, ID_CMPART, r8d, eax
        O       62, eax, ID_CNPART
        NEW     r9d
        O       115, ID_CMSUM, r9d, r8d
        NEW     r8d
        O       61, ID_CMSUM, r8d, r11d
        NEW     eax
        O       129, ID_CMSUM, eax, r8d, r9d
        O       62, r11d, eax
.ret:
        ret
jt_stage:                               ; r9d = place -> r10d = where sums stay: with 16 bits they go over the left factors
        NEW     r10d
        cmp     dword [jit_j+21*4], 3
        je      .halves
        O       65, ID_PSHF, r10d, ID_SHARED, r9d
        ret
.halves:
        O       65, ID_PHF, r10d, ID_HSHA, r9d
        ret
jt_CSTAGE:
        call    jt_number
        mov     ecx, eax
        lea     rdi, [jt_csum]
        call    jt_coop_sum
        NEW     r11d
        O       61, ID_CMSUM, r11d, eax
        push    r11
        call    jt_value
        mov     r9d, eax
        call    jt_stage
        call    jt_group
        mov     r9d, eax
        mov     eax, [jit_j+29*4]
        call    jt_constant
        mov     r8d, eax
        xor     eax, eax
        call    jt_constant
        pop     r11
        O       4458, r10d, r11d, eax, r8d, 0x28, r9d
        ret
jt_SST:
        call    jt_value
        mov     r9d, eax
        NEW     r10d
        O       65, ID_PSHF, r10d, ID_SHARED, r9d
        call    jt_value
        O       62, r10d, eax
        ret
jt_BARRIER:
        mov     eax, 2
        xor     edx, edx
        call    jt_constant
        mov     r9d, eax
        mov     eax, 0x148              ; (memory of the group, and all other)
        call    jt_constant
        O       224, r9d, r9d, eax
        ret

%macro SUBGROUP 3                       ; name, for whole numbers, for floats
jt_%1:
        mov     esi, %2 | (%3 << 10)
        jmp     jt_subgroup
%endmacro
        SUBGROUP SGADD, 349, 350
        SUBGROUP SGMAX, 357, 358
        SUBGROUP SGMIN, 354, 355
jt_subgroup:
        push    rsi
        call    jt_place
        mov     rdi, rax
        call    jt_value
        pop     rsi
        mov     r9d, eax
        imul    ecx, edx, 10
        shr     esi, cl
        and     esi, 1023
        or      esi, 6 << 16
        push    rdx
        mov     eax, 3                  ; in the subgroup
        xor     edx, edx
        call    jt_constant
        pop     rdx
        mov     r10d, eax
        NEW     eax
        lea     ecx, [rdx+ID_U32]
        mov     [r13], esi
        mov     [r13+4], ecx
        mov     [r13+8], eax
        mov     [r13+12], r10d
        mov     dword [r13+16], 0
        mov     [r13+20], r9d
        add     r13, 24
        jmp     jt_put

; loops and conditions.  jt_block: number of the end, where it goes on (loops) or the other branch, kind
jt_open:                                ; eax = end, ecx = other, edx = kind
        mov     esi, [jt_blocks]
        cmp     esi, 32
        jae     jt_bad
        inc     dword [jt_blocks]
        imul    esi, esi, 12
        lea     rdi, [jt_block]
        add     rdi, rsi
        mov     [rdi], eax
        mov     [rdi+4], ecx
        mov     [rdi+8], edx
        ret
jt_top:                                 ; edx = kind -> rdi = the block that was opened last
        mov     esi, [jt_blocks]
        dec     esi
        js      jt_bad
        imul    esi, esi, 12
        lea     rdi, [jt_block]
        add     rdi, rsi
        cmp     [rdi+8], edx
        jne     jt_bad
        ret
jt_LOOP:
        NEW     r9d                     ; the head of the loop
        O       249, r9d
        O       248, r9d
        NEW     eax                     ; behind it
        NEW     ecx                     ; where it goes on
        O       246, eax, ecx, 0
        NEW     r10d
        O       249, r10d
        O       248, r10d
        xor     edx, edx
        call    jt_open
        push    r9
        mov     eax, r9d
        xor     ecx, ecx
        mov     edx, 9                  ; its head, on top of it
        call    jt_open
        pop     r9
        ret
jt_BREAKIF:
        call    jt_value
        mov     r9d, eax
        mov     edx, 9
        call    jt_top
        mov     r10d, [rdi-12]          ; the end
        NEW     ecx
        O       250, r9d, r10d, ecx
        O       248, ecx
        ret
jt_ENDLOOP:
        mov     edx, 9
        call    jt_top
        mov     r9d, [rdi]
        mov     r10d, [rdi-12]
        mov     ecx, [rdi-12+4]
        sub     dword [jt_blocks], 2
        O       249, ecx
        O       248, ecx
        O       249, r9d
        O       248, r10d
        ret
jt_IF:
        call    jt_value
        mov     r9d, eax
        NEW     r10d
        NEW     eax                     ; the end
        NEW     ecx                     ; the other branch
        O       247, eax, 0
        O       250, r9d, r10d, ecx
        O       248, r10d
        mov     edx, 1
        jmp     jt_open
jt_ELSE:
        mov     edx, 1
        call    jt_top
        mov     dword [rdi+8], 2
        mov     eax, [rdi]
        mov     ecx, [rdi+4]
        O       249, eax
        O       248, ecx
        ret
jt_ENDIF:
        mov     esi, [jt_blocks]
        dec     esi
        js      jt_bad
        mov     [jt_blocks], esi
        imul    esi, esi, 12
        lea     rdi, [jt_block]
        add     rdi, rsi
        mov     eax, [rdi]
        mov     ecx, [rdi+4]
        O       249, eax
        cmp     dword [rdi+8], 1
        jne     .end
        O       248, ecx                ; there was no other branch
        O       249, eax
.end:
        O       248, eax
        ret

; ---- while the program is made -------------------------------------------

jt_number:                              ; the next operand, I or J -> eax
        movzx   eax, word [r14]
        add     r14, 2
        cmp     eax, 0x5000
        jae     .jit
        sub     eax, 0x2000
        ret
.jit:
        lea     rcx, [jit_j]
        mov     eax, [rcx+rax*4-0x5000*4]
        ret
jt_JSET:
        movzx   r9d, word [r14]
        add     r14, 2
        call    jt_number
        mov     r8d, eax
        call    jt_number
        imul    r8d, eax
        call    jt_number
        add     eax, r8d
        lea     rcx, [jit_j]
        mov     [rcx+r9*4], eax
        ret
jt_JREP:
        movzx   r9d, word [r14]
        add     r14, 2
        call    jt_number
        mov     ecx, [jt_reps]
        inc     dword [jt_reps]
        imul    ecx, ecx, 24
        lea     rdi, [jt_rep]
        add     rdi, rcx
        mov     [rdi], r14
        mov     [rdi+8], r9
        mov     [rdi+16], rax
        lea     rcx, [jit_j]
        mov     dword [rcx+r9*4], 0
        ret                             ; (at least once)
jt_JEND:
        mov     ecx, [jt_reps]
        dec     ecx
        js      jt_bad
        mov     edx, ecx
        imul    ecx, ecx, 24
        lea     rdi, [jt_rep]
        add     rdi, rcx
        mov     r9, [rdi+8]
        lea     rcx, [jit_j]
        mov     eax, [rcx+r9*4]
        inc     eax
        cmp     eax, [rdi+16]
        jae     .done
        mov     [rcx+r9*4], eax
        mov     r14, [rdi]
        ret
.done:
        mov     [jt_reps], edx
        ret
jt_JWHEN:
        call    jt_number
        mov     r9d, eax
        movzx   r10d, word [r14]
        add     r14, 2
        call    jt_number
        cmp     r9d, eax
        sete    cl
        cmp     r10d, G_EQ
        je      .known
        cmp     r9d, eax
        setne   cl
        cmp     r10d, G_NE
        je      .known
        cmp     r9d, eax
        setb    cl
        cmp     r10d, G_LT
        je      .known
        cmp     r9d, eax
        setae   cl
.known:
        test    cl, cl
        jz      jt_skip
jt_JFI:
        ret
jt_JELSE:                               ; the first part was taken
jt_skip:                                ; on behind the next jelse or jfi of the same level
        xor     r9d, r9d
.next:
        movzx   eax, word [r14]
        cmp     eax, G_JWHEN
        je      .deeper
        cmp     eax, G_JFI
        je      .end
        cmp     eax, G_JELSE
        jne     .on
        test    r9d, r9d
        jnz     .on
        add     r14, 2
        ret
.end:
        dec     r9d
        js      .out
        jmp     .on
.out:
        add     r14, 2
        ret
.deeper:
        inc     r9d
.on:                                    ; over the instruction: its operands may look like instructions
        lea     rcx, [jt_words]
        movzx   ecx, byte [rcx+rax]
        cmp     eax, G_LOADK
        je      .float
        cmp     eax, G_LOADI
        je      .float
        add     r14, 2
.operand:
        dec     ecx
        js      .next
        cmp     word [r14], 0xC000
        jb      .single
        add     r14, 2
.single:
        add     r14, 2
        jmp     .operand
.float:
        add     r14, 2
        cmp     word [r14], 0xC000
        jb      .single_float
        add     r14, 2
.single_float:
        add     r14, 6
        jmp     .next

jt_USE:
        call    jt_number
        mov     ecx, [jt_level]
        cmp     ecx, 8
        jae     jt_bad
        inc     dword [jt_level]
        lea     rdx, [jt_back]
        mov     [rdx+rcx*8], r14
        lea     rdx, [jt_subs]
        mov     r14, [rdx+rax*8]
        ret
jt_RET:
        mov     ecx, [jt_level]
        dec     ecx
        js      jt_bad
        mov     [jt_level], ecx
        lea     rdx, [jt_back]
        mov     r14, [rdx+rcx*8]
        ret
jt_END: jmp     spv_make.finish

section .rdata
        align   4, db 0
jt_table:
%assign JT_N 0
%macro JT 2-*                           ; operands, the instructions with so many
  %rep %0-1
    %rotate 1
    %if G_%1 != JT_N
      %error the order of the instructions
    %endif
    %assign JT_N JT_N+1
        dd      jt_%1
  %endrep
%endmacro
        JT      0, END, MOV, VAR, ADD, SUB, MUL, DIV, MOD, AND, OR, XOR, SHL, SHR, SAR
        JT      0, LT, LE, GT, GE, EQ, NE, ILT, IGE, NEG, NOT, UTOF, ITOF, FTOU, FTOI, ASF, ASU
        JT      0, SEL, SBITS, UBITS, HALF, HALFHI, PACK, LOADK
        JT      0, SQRT, RSQRT, EXP, LOG, TANH, SIN, COS, ABS, FLOOR, RND, POW, MIN, MAX, IMIN, IMAX, CLAMP
        JT      0, LD, LDF, ST, SLD, SST, BARRIER, SGADD, SGMAX, SGMIN
        JT      0, LOOP, BREAKIF, ENDLOOP, IF, ELSE, ENDIF
        JT      0, JSET, JREP, JEND, JWHEN, JELSE, JFI, USE, RET
        JT      0, LDH, STH, MAD, LOADI, LD4, LDF4
        JT      0, HSST, CLOADA, CLOADB, CZERO, CMUL, CTAKE, CSTAGE, CFACTOR, CSCALE
jt_words:                               ; how many operands each has
        db      0, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
        db      3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2
        db      4, 4, 4, 2, 2, 3, 1
        db      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4
        db      3, 3, 3, 2, 2, 0, 2, 2, 2
        db      0, 1, 0, 1, 0, 0
        db      4, 2, 0, 3, 0, 0, 1, 0
        db      3, 3, 4, 1, 4, 4
        db      3, 2, 1, 1, 2, 1, 2, 1, 1
  %if $-jt_words != GOPS
    %error jt_words has gaps
  %endif
section CODE
