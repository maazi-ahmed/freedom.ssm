; ======================================================================
; model.asm - which processor, and which model
; ======================================================================

section .bss
        alignb  8
cpu_level       resd 1                  ; 1 = SSSE3, 2 = AVX2
panel_rows      resd 1                  ; rows in a panel, as many as floats in a vector
opt_cpu         resq 1                  ; --cpu

section CODE

; ---- processor -------------------------------------------------------

cpu_detect:
%ifdef ARM64
        mov     dword [cpu_level], 1
        mov     rdi, [opt_cpu]
        test    rdi, rdi
        jz      .table
        mov     eax, [rdi]
        cmp     eax, 'ssse'
        je      .table
        DIE     "on ARM64 only ssse3 kernels are built"
%else
        SAVE    rbx
        mov     eax, 1
        cpuid
        test    ecx, 1 << 9             ; SSSE3
        jnz     .ssse3
        DIE     "the processor is too old: SSSE3 is needed"
.ssse3:
        mov     dword [cpu_level], 1
        mov     eax, ecx
        and     eax, (1<<12) | (1<<27) | (1<<28) | (1<<29)      ; FMA, OSXSAVE, AVX, F16C
        cmp     eax, (1<<12) | (1<<27) | (1<<28) | (1<<29)
        jne     .choose
        xor     ecx, ecx
        xgetbv
        and     eax, 6                  ; the system saves the wide registers
        cmp     eax, 6
        jne     .choose
        mov     eax, 7
        xor     ecx, ecx
        cpuid
        test    ebx, 1 << 5             ; AVX2
        jz      .choose
        mov     dword [cpu_level], 2
.choose:
        mov     rdi, [opt_cpu]
        test    rdi, rdi
        jz      .table
        mov     eax, [rdi]
        cmp     eax, 'ssse'
        jne     .not_ssse3
        mov     dword [cpu_level], 1
        jmp     .table
.not_ssse3:
        cmp     eax, 'avx2'
        jne     .bad
        cmp     dword [cpu_level], 2
        je      .table
        DIE     "this processor has no AVX2"
.bad:
        DIE     "--cpu knows only avx2 and ssse3"
%endif
.table:
        lea     rsi, [kernels_ssse3]
        mov     dword [panel_rows], 4
%ifndef ARM64
        cmp     dword [cpu_level], 2
        jne     .copy
        lea     rsi, [kernels_avx2]
        mov     dword [panel_rows], 8
%endif
.copy:
        lea     rdi, [k_table]
        lea     rdx, [image_base]
        mov     ecx, K_COUNT
.next:
        mov     eax, [rsi]
        add     rsi, 4
        test    eax, eax
        jz      .empty
        add     rax, rdx
.empty:
        mov     [rdi], rax
        add     rdi, 8
        dec     ecx
        jnz     .next
%ifndef ARM64
        RESTORE rbx
%endif
        jmp     act_init

; ---- a short description of the model --------------------------------

model_describe:
        SAVE    rbx, r12
        LSTR    rdi, esi, "general.name"
        call    kv_find
        test    rax, rax
        jz      .no_name
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        call    out_str
        PRINT   ": "
.no_name:
        mov     edi, [hp_depth]
        call    out_dec
        PRINT   " layers, "
        call    count_weights
        cvtsi2sd xmm0, rax
        divsd   xmm0, [d_1e9]
        mov     edi, 2
        call    out_fix
        PRINT   " billion weights ("
        xor     ebx, ebx
        xor     r12d, r12d
.type:
        lea     rax, [type_count]
        mov     edi, [rax+rbx*4]
        test    edi, edi
        jz      .type_next
        test    r12d, r12d
        jz      .first
        push    rdi
        PRINT   ", "
        pop     rdi
.first:
        inc     r12d
        call    out_dec
        PRINT   " "
        mov     eax, ebx
        shl     eax, 4
        lea     rdi, [type_tab+8]
        add     rdi, rax
        call    out_z
.type_next:
        inc     ebx
        cmp     ebx, T_MAX
        jb      .type
        PRINT   "), "
        cvtsi2sd xmm0, qword [gg_size]
        divsd   xmm0, [d_1e9]
        mov     edi, 2
        call    out_fix
        PRINT   " GB", 10
        RESTORE rbx, r12
        ret

count_weights:                          ; -> rax = how many numbers the model consists of
        mov     rcx, [gg_tens]
        mov     rdx, [gg_ntens]
        xor     r8d, r8d
.next:
        dec     rdx
        js      .done
        mov     rax, [rcx+TN.ne0]
        imul    rax, [rcx+TN.ne1]
        imul    rax, [rcx+TN.ne2]
        imul    rax, [rcx+TN.ne3]
        add     r8, rax
        add     rcx, TN_size
        jmp     .next
.done:
        mov     rax, r8
        ret

section .rdata
        align   8, db 0
d_1e9:          dq 1.0e9
section CODE
