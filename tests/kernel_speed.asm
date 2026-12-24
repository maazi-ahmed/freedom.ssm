; The kernels as an object file, for tests/kernel_speed.c.
;   nasm -f win64 -O2 -I src/ tests/kernel_speed.asm -o kernels.obj
        bits    64
        default rel
%include "defs.inc"
section .bss
rms_eps         resd 1
%define CODE .text
section CODE
%include "kernels.asm"
%include "grids.asm"
        global  gw_2xxs, gw_2xs, gw_2s, gw_1, gw_3xxs, gw_3s

; The C side passes six arguments; r10 and r11 come from memory.
section .bss
        global  arg_r10, arg_r11
arg_r10         resq 1
arg_r11         resq 1
section CODE
%macro EXPORT 1
        global  %1
%1:     mov     r10, [arg_r10]
        mov     r11, [arg_r11]
        push    rbx
        call    [k_%1]
        pop     rbx
        ret
%endmacro
        KERNEL_LIST EXPORT
        global  use_kernels
use_kernels:                            ; edi = 1 for AVX2, 0 for SSSE3
        lea     rsi, [offsets_avx2]
        test    edi, edi
        jnz     .copy
        lea     rsi, [offsets_ssse3]
.copy:
        lea     rdi, [k_table]
        mov     ecx, K_COUNT
        rep     movsq
        jmp     grids_make
%macro ADDRESS_AVX2 1
        dq      %1_avx2
%endmacro
%macro ADDRESS_SSSE3 1
        dq      %1_ssse3
%endmacro
section .data
offsets_avx2:
        KERNEL_LIST ADDRESS_AVX2
offsets_ssse3:
        KERNEL_LIST ADDRESS_SSSE3
