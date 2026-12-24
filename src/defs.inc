; ======================================================================
; defs.inc - conventions, macros and structures shared by every module
; ======================================================================
;
; Calling convention inside the program (not the Windows one):
;   arguments   rdi rsi rdx rcx r8 r9        result  rax (and rdx)
;   preserved   rbx rbp r12 r13 r14 r15      anything else may change
;   floats      xmm0.. in and out, no vector register is preserved
;   rsp needs no alignment: the OS wrappers align it themselves
;
; Addressing: the image is position independent and linked at address 0, so
; a table must be reached with  lea reg,[table]  and then  [reg+index*4].
; [table+index*4] would assemble, and be wrong.  tests/lint.py looks for it.

%macro SAVE 1-*
  %rep %0
        push    %1
    %rotate 1
  %endrep
%endmacro

%macro RESTORE 1-*
  %rep %0
    %rotate -1
        pop     %1
  %endrep
%endmacro

; LSTR ptr_reg, len_reg, "text"...   a literal in .rdata
%macro LSTR 3+
        [section .rdata]
  %%s:  db      %3
  %%e:
        __SECT__
        lea     %1, [%%s]
        mov     %2, %%e - %%s
%endmacro

; PRINT "text"      to the output that is selected (stdout or stderr)
%macro PRINT 1+
        LSTR    rdi, esi, %1
        call    out_str
%endmacro

; DIE "text"        message on stderr, then exit code 1
%macro DIE 1+
        LSTR    rdi, esi, %1
        jmp     die_msg
%endmacro

CTX_MAX         equ 131072              ; longest conversation, in tokens

; ---- GGUF value types ------------------------------------------------
GV_U8           equ 0
GV_I8           equ 1
GV_U16          equ 2
GV_I16          equ 3
GV_U32          equ 4
GV_I32          equ 5
GV_F32          equ 6
GV_BOOL         equ 7
GV_STR          equ 8
GV_ARR          equ 9
GV_U64          equ 10
GV_I64          equ 11
GV_F64          equ 12

; ---- tensor types (numbers fixed by the GGUF format) -----------------
T_F32           equ 0
T_F16           equ 1
T_Q4_0          equ 2
T_Q4_1          equ 3
T_Q5_0          equ 6
T_Q5_1          equ 7
T_Q8_0          equ 8
T_Q2_K          equ 10
T_Q3_K          equ 11
T_Q4_K          equ 12
T_Q5_K          equ 13
T_Q6_K          equ 14
T_IQ2_XXS       equ 16
T_IQ2_XS        equ 17
T_IQ3_XXS       equ 18
T_IQ1_S         equ 19
T_IQ4_NL        equ 20
T_IQ3_S         equ 21
T_IQ2_S         equ 22
T_IQ4_XS        equ 23
T_IQ1_M         equ 29
T_BF16          equ 30
T_TQ1_0         equ 34
T_TQ2_0         equ 35
T_MXFP4         equ 39
T_NVFP4         equ 40
T_Q1_0          equ 41
T_Q2_0          equ 42
T_F8_E4M3       equ 43
T_PTQ1_0        equ 44          ; these two have other numbers in the file:
T_PQ2_0         equ 45
T_I32           equ 26
T_MAX           equ 46
T_FILE_PQ2_0    equ 142
T_FILE_PTQ1_0   equ 143

; how a tensor type is multiplied
CL_NONE         equ 0           ; not supported
CL_K            equ 1           ; Q2_K..Q6_K IQ1 IQ2_XS IQ2_S: integer scales inside blocks of 256
CL_B            equ 2           ; Q4_0 Q5_0 Q8_0 and many more: one float scale per 32 weights
CL_O            equ 3           ; Q4_1 Q5_1: and an offset, value = d*w + o
CL_F            equ 4           ; F32 F16 BF16 F8_E4M3 NVFP4

struc TN                        ; a tensor
  .name         resq 1
  .nlen         resd 1
  .type         resd 1
  .ne0          resq 1          ; columns = size of the input vector
  .ne1          resq 1          ; rows    = size of the output vector
  .ne2          resq 1
  .ne3          resq 1
  .data         resq 1
  .rowb         resq 1          ; bytes per row
  .bytes        resq 1
  .class        resd 1
  .blkb         resd 1          ; bytes per block
  .blkn         resd 1          ; weights per block
  .used         resd 1          ; 1 = the plan has it, 2 = known, but not needed
  .turn         resq 1          ; how vectors are turned for it (turn.asm), or 0
  .turned       resd 1          ;   and which ones, TURN_*
                resd 1
endstruc
TURN_IN         equ 1           ; those that it is multiplied with,
TURN_ROWS       equ 2           ; its rows, back again when tokens are looked up
TURN_DONE       equ 4           ; times one of these: the plan does so

struc KV                        ; a metadata entry
  .key          resq 1
  .klen         resd 1
  .type         resd 1
  .val          resq 1
endstruc

; ---- the calculation: buffers, operations, layers ----------------------
; A buffer holds one vector for every token of a batch ("column").  A place in
; it is written as a reference: number of the buffer and first float.
%define REF(buffer, first) (((buffer) << 24) | (first))
B_X             equ 1           ; the state of the tokens
B_T             equ 2           ; what goes into a part of a layer and comes out of it
B_S             equ 3           ; the same, for parts that stand side by side
B_Q             equ 4           ; queries, then keys, then values
B_W             equ 5           ; the same as the matrices give them, when heads need padding
B_A             equ 6           ; the result of attention
B_G             equ 7           ; feed forward: gate, then up
B_R             equ 8           ; scores of the experts
B_E             equ 9           ; other gates
B_L             equ 10          ; logits
B_P             equ 11          ; inputs that a token has for every layer
B_C             equ 12          ; columns of recurrent layers
B_H             equ 13          ; a vector that is turned for the matrices that want it so
B_MG            equ 14          ; the experts: a column for every token and expert it asks,
B_MD            equ 15          ;   in these two only
LORA_MOST       equ 16                  ; adapters at the same time (lora.asm)
; steps of the chain that chooses a token, 4 bits each, the first one in the lowest bits
SQ_PENALTIES    equ 1
SQ_DRY          equ 2
SQ_SIGMA        equ 3
SQ_TOP_K        equ 4
SQ_TYPICAL      equ 5
SQ_TOP_P        equ 6
SQ_MIN_P        equ 7
SQ_XTC          equ 8
SQ_TEMP         equ 9
SQ_END          equ 15
%define SQ_USUAL 0xF987654321
BUFS            equ 16

struc BF                        ; a buffer
  .ptr          resq 1
  .stride       resd 1          ; bytes between two columns
  .width        resd 1          ; floats in a column
endstruc

struc OP                        ; an operation of the plan
  .fn           resq 1          ; what does it
  .p            resq 1          ; weights, a layer, a rope table ...
  .q            resq 1
  .wait         resd 1          ; 0 = one call per column, 1 = one call when all before it is done
  .to           resd 1          ; references: result (often also an input),
  .from         resd 1          ;             input
  .n            resd 1          ; floats
  .m            resd 1          ; how many times (heads),
  .step         resd 1          ;   and how many floats further on each time
  .f            resd 1          ; numbers
  .g            resd 1
  .i            resd 1
  .j            resd 1
endstruc

struc SL                        ; a tensor of a layer or of the model, by its name
  .w            resq 1          ; name.weight
  .b            resq 1          ; name.bias
  .s            resq 1          ; name.scale
endstruc

struc RC                        ; one kind of rotary positions
  .inv          resq 1          ; angle per position, a double for each pair
  .tab          resq 1          ; for the tokens of a batch: cosines and sines
  .stride       resq 1          ; bytes per token of it
  .key:                         ; from here on what it is made from
  .fac          resq 1          ; factors in the model file, or 0
  .base         resq 1          ; double
  .scale        resq 1          ; double
  .n            resd 1          ; floats that turn
  .adj          resd 1          ; 1 = pairs of neighbours, 0 = of the two halves
  .ext          resd 1          ; 1 = scaled as YaRN does it
  .mul          resd 1          ; cosines and sines are multiplied with this
endstruc

struc MM                        ; one matrix of a multiplication job
  .tensor       resq 1
  .data         resq 1          ; its first row
  .out          resq 1
  .ostride      resq 1          ; bytes between the outputs of two columns
  .unpack       resq 1          ; the kernels for its type
  .tile4        resq 1
  .tile1        resq 1
  .dot          resq 1          ; for a few columns, 0 = there is none: unpack and tile1 do it
  .panel        resq 1          ; and for many columns, 0 = there are none
  .ptile4       resq 1
  .ptile1       resq 1
  .x            resq 1          ; the activations in the form they take
  .xstride      resq 1          ; bytes between two columns of them
  .first        resd 1          ; number of its first chunk
  .chunks       resd 1
  .rpc          resd 1          ; rows per chunk
  .units        resd 1          ; units per row
  .cols         resd 1          ; columns
  .unit:                        ; from here on as in class_tab
  .shift        resd 1          ; weights per unit, as a power of 2
  .wbytes       resd 1          ; bytes per unit: unpacked weights
  .rbytes       resd 1          ;   their scales
  .xbytes       resd 1          ;   activations
  .segmax       resd 1          ; units that are worked on together
  .segpan       resd 1          ;   the same with panels
  .pbytes       resd 1          ; bytes per unit in the file; if a block of it has several units,
  .pshift       resd 1          ;   bytes per block, and how many units as a power of 2
endstruc

; ---- unpacked forms the kernels work on ------------------------------
; Activations for K weights, a block of 256:
XB_Q            equ 0           ; i8  q[256]
XB_SUMS         equ 256         ; i16 sums[16], one per 16 values
XB_D            equ 288         ; f32 scale
XB_SUMS32       equ 304         ; i16 sums[8], one per 32
XB_SIZE         equ 320

; Activations for B and O weights: i8 q[32] for every 32 of them, and in another
; array, xb_dist further on, records of two floats: scale d, and the sum d*sum(q).
; Weights of such a block: i8 w[32], and beside them two floats: d, and the offset.

; Weights of a K block of 256: u8 w[256] in one array, and beside it
DS_SC           equ 0           ; i16 scale[16], one per 16 weights
DS_OFF          equ 32          ; i16 off[16]
DS_D            equ 64          ; f32 d
DS_DM           equ 68          ; f32 dm        value = d*sc*w - dm*off
DS_SIZE         equ 96
