; ======================================================================
; spirv.inc - the instructions of programs for graphics processors (SPIR-V)
;             as Vulkan takes them:  SPV number of the instruction, words
; ======================================================================

%macro SPV 1-*
        dd      (%0 << 16) | %1
  %rep %0-1
    %rotate 1
        dd      %1
  %endrep
%endmacro

SP_CAPABILITY   equ 17
SP_MEMORY       equ 14
SP_ENTRY        equ 15
SP_MODE         equ 16
SP_DECORATE     equ 71
SP_MDECORATE    equ 72
SP_VOID         equ 19
SP_BOOL         equ 20
SP_INT          equ 21
SP_FLOAT        equ 22
SP_VECTOR       equ 23
SP_ARRAY        equ 29                  ; of any length
SP_STRUCT       equ 30
SP_POINTER      equ 32
SP_FTYPE        equ 33
SP_CONST        equ 43
SP_FUNCTION     equ 54
SP_END          equ 56
SP_VARIABLE     equ 59
SP_LOAD         equ 61
SP_STORE        equ 62
SP_ACCESS       equ 65
SP_EXTRACT      equ 81
SP_IADD         equ 128
SP_FADD         equ 129
SP_IMUL         equ 132
SP_FMUL         equ 133
SP_BELOW        equ 176
SP_PHI          equ 245
SP_LOOP         equ 246
SP_LABEL        equ 248
SP_BRANCH       equ 249
SP_BRANCH_IF    equ 250
SP_RETURN       equ 253
