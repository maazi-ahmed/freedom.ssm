; ======================================================================
; gpu.inc - the assembly language of the programs for graphics processors
;
; A program is a list of 16-bit words: the number of an instruction, then
; its operands.  spirv.asm makes from it, when a model is loaded, the binary
; form (SPIR-V) that Vulkan takes; what is known then (sizes, the kind of
; weights) is put in as constants, and parts are left out or repeated.
;
; Registers have a type, that of what is put into them: whole numbers of 32
; bits, floats, or yes/no.  One that changes inside a loop or a condition
; and is used after it has to be made with "gvar".
; ======================================================================

%define PAR(k)  (0x1000 + (k))          ; a number that the plan gives for the dispatch,
%define PTR(k)  (0x1800 + (k))          ;   and an address (only in gld*, gst*)
%define I(k)    (0x2000 + (k))          ; a whole number, 0 to 12287
%define J(k)    (0x5000 + (k))          ; a number that is known when the program is made: 0-31 from outside,
%define JF(k)   (0x5400 + (k))          ;   32-63 for jset, jrep; as a float
%define SELF_X  0x6000                  ; where this invocation stands: of all,
%define SELF_Y  0x6001
%define SELF_Z  0x6002
%define IN_X    0x6003                  ;   in its group,
%define GROUP_X 0x6004                  ;   and its group
%define GROUP_Y 0x6005
%define GROUP_Z 0x6006
%define SUB_N   0x6007                  ; its subgroup, and how many there are in the group
%define SUB_MANY 0x6008
%define SUB_IN  0x6009                  ; where it stands in its subgroup
%define R(base, j, times) 0xC000 + (base), (((times) << 8) | (j))       ; register base + J(j) * times

%assign GOPS 0
%macro GOP 1-*
  %rep %0
G_%1            equ GOPS
    %assign GOPS GOPS+1
    %rotate 1
  %endrep
%endmacro
        GOP     END, MOV, VAR, ADD, SUB, MUL, DIV, MOD, AND, OR, XOR, SHL, SHR, SAR
        GOP     LT, LE, GT, GE, EQ, NE, ILT, IGE, NEG, NOT, UTOF, ITOF, FTOU, FTOI, ASF, ASU
        GOP     SEL, SBITS, UBITS, HALF, HALFHI, PACK, LOADK
        GOP     SQRT, RSQRT, EXP, LOG, TANH, SIN, COS, ABS, FLOOR, RND, POW, MIN, MAX, IMIN, IMAX, CLAMP
        GOP     LD, LDF, ST, SLD, SST, BARRIER, SGADD, SGMAX, SGMIN
        GOP     LOOP, BREAKIF, ENDLOOP, IF, ELSE, ENDIF
        GOP     JSET, JREP, JEND, JWHEN, JELSE, JFI, USE, RET
        GOP     LDH, STH, MAD, LOADI, LD4, LDF4
        GOP     HSST, CLOADA, CLOADB, CZERO, CMUL, CTAKE, CSTAGE, CFACTOR, CSCALE

%macro gmov 2+
        dw      G_MOV, %1, %2
%endmacro
%macro gvar 2+                          ; a register that may change, and its first value
        dw      G_VAR, %1, %2
%endmacro
; result, a, b
%macro gadd 3+
        dw      G_ADD, %1, %2, %3
%endmacro
%macro gsub 3+
        dw      G_SUB, %1, %2, %3
%endmacro
%macro gmul 3+
        dw      G_MUL, %1, %2, %3
%endmacro
%macro gmad 4+                          ; result = a * b + c
        dw      G_MAD, %1, %2, %3, %4
%endmacro
%macro gdiv 3+
        dw      G_DIV, %1, %2, %3
%endmacro
%macro gmod 3+
        dw      G_MOD, %1, %2, %3
%endmacro
%macro gand 3+
        dw      G_AND, %1, %2, %3
%endmacro
%macro gor 3+
        dw      G_OR, %1, %2, %3
%endmacro
%macro gxor 3+
        dw      G_XOR, %1, %2, %3
%endmacro
%macro gshl 3+
        dw      G_SHL, %1, %2, %3
%endmacro
%macro gshr 3+
        dw      G_SHR, %1, %2, %3
%endmacro
%macro gsar 3+
        dw      G_SAR, %1, %2, %3
%endmacro
%macro gcmp 4+                          ; LT LE GT GE EQ NE (ILT IGE: whole numbers with a sign), result, a, b
        dw      G_%1, %2, %3, %4
%endmacro
%macro gun 3+                           ; NEG NOT UTOF ITOF FTOU FTOI ASF ASU SQRT RSQRT EXP LOG TANH SIN COS ABS
        dw      G_%1, %2, %3            ;   FLOOR RND HALF HALFHI SGADD SGMAX SGMIN, result, a
%endmacro
%macro gbin 4+                          ; POW MIN MAX IMIN IMAX PACK, result, a, b
        dw      G_%1, %2, %3, %4
%endmacro
%macro gsel 4+                          ; result = condition ? a : b
        dw      G_SEL, %1, %2, %3, %4
%endmacro
%macro gsbits 4+                        ; result = bits of a from b on, c of them, with a sign
        dw      G_SBITS, %1, %2, %3, %4
%endmacro
%macro gubits 4+
        dw      G_UBITS, %1, %2, %3, %4
%endmacro
%macro gfloat 2                         ; a float as a constant
        dw      G_LOADK, %1
        dd      %2
%endmacro
%macro gint 2                           ; a large whole number
        dw      G_LOADI, %1
        dd      %2
%endmacro
%macro gldh 3+                          ; 16 bits: result, PTR(k), number of the half word
        dw      G_LDH, %1, %2, %3
%endmacro
%macro gsth 3+
        dw      G_STH, %1, %2, %3
%endmacro
%macro gld 3+                           ; result, PTR(k), number of the word there
        dw      G_LD, %1, %2, %3
%endmacro
%macro gld4 4+                          ; four words at once, to a register and the three behind it: the last operand
        dw      G_LD4, %1, %2, %3, %4   ;   says that the address is a multiple of so many bytes
%endmacro
%macro gldf4 4+                         ;   as floats
        dw      G_LDF4, %1, %2, %3, %4
%endmacro
%macro gldf 3+                          ; the same as a float
        dw      G_LDF, %1, %2, %3
%endmacro
%macro gst 3+                           ; PTR(k), number of the word, value
        dw      G_ST, %1, %2, %3
%endmacro
%macro gsld 2+                          ; result, place in the memory of the group (floats)
        dw      G_SLD, %1, %2
%endmacro
%macro gsst 2+
        dw      G_SST, %1, %2
%endmacro
; matrices that the invocations of a subgroup multiply together (J(28) = 1).  Two arrays of the group with floats of 16
; bits hold tiles of 64 x J(20): the left factors lie row after row in the first, the right ones column after column in the
; second.  A matrix has J(16) rows, J(17) columns, and J(18) numbers are summed
%macro ghsst 3+                         ; array I(0) or I(1), place, float
        dw      G_HSST, %1, %2, %3
%endmacro
%macro gcloada 2+                       ; left factor number J(k), its place in the first array
        dw      G_CLOADA, %1, %2
%endmacro
%macro gcloadb 1+                       ; the right factor
        dw      G_CLOADB, %1
%endmacro
%macro gczero 1                         ; sum number J(k) = 0
        dw      G_CZERO, %1
%endmacro
%macro gcmul 2                          ; sum number J(k) += left factor J(r) * right factor
        dw      G_CMUL, %1, %2
%endmacro
%macro gctake 1                         ; J(21) = 2: what was summed with 16 bits since the last time goes to the sum with 32
        dw      G_CTAKE, %1
%endmacro
%macro gcfactor 1+                      ; a matrix like a sum, from this place in the memory of the group, row after row
        dw      G_CFACTOR, %1
%endmacro
%macro gcscale 1                        ; sum number J(k) *= it, number by number
        dw      G_CSCALE, %1
%endmacro
%macro gcstage 2+                       ; sum number J(k) to the memory of the group from this place on; J(29) from row to row
        dw      G_CSTAGE, %1, %2
%endmacro
%macro gbarrier 0
        dw      G_BARRIER
%endmacro
%macro gloop 0
        dw      G_LOOP
%endmacro
%macro gbreakif 1+                      ; not inside a condition that began in the loop
        dw      G_BREAKIF, %1
%endmacro
%macro gendloop 0
        dw      G_ENDLOOP
%endmacro
%macro gif 1+
        dw      G_IF, %1
%endmacro
%macro gelse 0
        dw      G_ELSE
%endmacro
%macro gendif 0
        dw      G_ENDIF
%endmacro
; while the program is made:
%macro jset 4                           ; J(k) = a * b + c;  k is given as a plain number
        dw      G_JSET, %1, %2, %3, %4
%endmacro
%macro jrep 2                           ; repeats up to jend with J(k) = 0 .. n-1
        dw      G_JREP, %1, %2
%endmacro
%macro jend 0
        dw      G_JEND
%endmacro
%macro jwhen 3                          ; a, EQ NE LT GE, b: what follows up to jelse or jfi is only there when it is true
        dw      G_JWHEN, %1, G_%2, %3
%endmacro
%macro jelse 0
        dw      G_JELSE
%endmacro
%macro jfi 0
        dw      G_JFI
%endmacro
%macro guse 1                           ; part number k that the maker gives; it ends with gret
        dw      G_USE, %1
%endmacro
%macro gret 0
        dw      G_RET
%endmacro

; A program:  GPROG name, addresses, numbers;  GREG for each register;  ...  GEND
; J(0) = invocations in a group, J(1) = floats of its own memory (0 = none)
%macro GPROG 3
        align   2, db 0
%1:
        dw      %2, %3
  %ifctx gpu_program
    %pop gpu_program
  %endif
  %push gpu_program                     ; the names of the registers belong to it: %$name
  %assign GR_N 0
%endmacro
%macro GREG 1-2 1                       ; a name, and for how many registers
  %xdefine %1 GR_N
  %assign GR_N GR_N + %2
%endmacro
%macro GEND 0
        dw      G_END
%endmacro
