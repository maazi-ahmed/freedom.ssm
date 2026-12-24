; ======================================================================
; shaders.asm - the programs for graphics processors, in the language of
;               gpu.inc
; ======================================================================

section .rdata

; J numbers that count while a program is made
kr              equ 32                  ; row,
kc              equ 33                  ;   column,
kw              equ 34                  ;   weight
ks              equ 35                  ; the sum of a row and a column
kx              equ 36                  ; a number of x

; ---- matrices with vectors ------------------------------------------------
; out[column][row] = sum of w[row][k] * x[column][k]
;
; An invocation works on J(2) rows and J(3) columns at once.  J(4) = 0: on
; whole rows; 1: the invocations of a group share the rows among them and
; add up what they have, for a few columns.  The weights come in "items",
; how many of them each has depends on their kind; part 0 adds one item to
; the sums.  The third dimension with J(5) = 1: the experts that a token asks.

        GPROG   sh_mul, 4, 10           ; PTR: weights, x, out, choice of experts
%define mu_rows     PAR(0)
%define mu_row      PAR(1)              ; words from one row to the next,
%define mu_x        PAR(2)              ; floats from one column to the next: of x,
%define mu_out      PAR(3)              ;   of the results
%define mu_items    PAR(4)              ; items of a row
%define mu_cols     PAR(5)
%define mu_zw       PAR(6)              ; from one expert to the next: words of the weights,
%define mu_zx       PAR(7)              ;   x,
%define mu_zo       PAR(8)              ;   results
%define mu_choice   PAR(9)              ; numbers of a column in the choice of experts
        GREG    %$s, 32                  ; sums
        GREG    %$wb, 8                  ; where the rows begin,
        GREG    %$xb, 8                  ;   and the columns
        GREG    %$i
        GREG    %$r0
        GREG    %$c0
        GREG    %$t
        GREG    %$u
        GREG    %$v
        GREG    %$zw
        GREG    %$zx
        GREG    %$zo
        GREG    %$ok
        GREG    %$k
        GREG    %$x, 64                  ; for the parts
        GREG    %$q, 64
        GREG    %$d, 8
        GREG    %$m, 8
        GREG    %$e, 8
        GREG    %$n, 8
        GREG    %$b, 8
        GREG    %$sx, 16
        GREG    %$y, 16
        jwhen   J(4), EQ, I(1)
        gmul    %$r0, GROUP_X, J(2)
        jelse
        gmul    %$r0, SELF_X, J(2)
        jfi
        gmul    %$c0, SELF_Y, J(3)
        gcmp    LT, %$ok, %$r0, mu_rows
        gif     %$ok
        gmul    %$zx, SELF_Z, mu_zx
        gmul    %$zo, SELF_Z, mu_zo
        jwhen   J(5), EQ, I(1)
        gmad    %$t, %$c0, mu_choice, SELF_Z
        gld     %$t, PTR(3), %$t
        gmul    %$zw, %$t, mu_zw
        jelse
        gmov    %$zw, I(0)
        jfi
        jrep    kr, J(2)
        gadd    %$t, %$r0, J(kr)
        gsub    %$u, mu_rows, I(1)
        gbin    MIN, %$t, %$t, %$u
        gmad    R(%$wb, kr, 1), %$t, mu_row, %$zw
        jend
        jrep    kc, J(3)
        gadd    %$t, %$c0, J(kc)
        gsub    %$u, mu_cols, I(1)
        gbin    MIN, %$t, %$t, %$u
        gmad    R(%$xb, kc, 1), %$t, mu_x, %$zx
        jend
        gfloat  %$v, 0.0
        jset    ks, J(2), J(3), I(0)
        jrep    kx, J(ks)
        gvar    R(%$s, kx, 1), %$v
        jend
        jwhen   J(4), EQ, I(1)
        gvar    %$i, IN_X
        jelse
        gvar    %$i, I(0)
        jfi
        gloop
        gcmp    GE, %$t, %$i, mu_items
        gbreakif %$t
        guse    I(0)
        jwhen   J(4), EQ, I(1)
        gadd    %$i, %$i, J(0)
        jelse
        gadd    %$i, %$i, I(1)
        jfi
        gendloop
        jset    ks, J(2), J(3), I(0)    ; (the parts count with it)
        jwhen   J(4), EQ, I(1)          ; add up: in the subgroup, then in the group
        jrep    kx, J(ks)
        gun     SGADD, %$t, R(%$s, kx, 1)
        gmad    %$u, SUB_N, J(ks), J(kx)
        gsst    %$u, %$t
        jend
        gbarrier
        gcmp    EQ, %$t, IN_X, I(0)
        gif     %$t
        jrep    kx, J(ks)
        gvar    %$k, I(1)
        gsld    %$t, J(kx)
        gmov    R(%$s, kx, 1), %$t
        gloop
        gcmp    GE, %$t, %$k, SUB_MANY
        gbreakif %$t
        gmad    %$t, %$k, J(ks), J(kx)
        gsld    %$t, %$t
        gadd    R(%$s, kx, 1), R(%$s, kx, 1), %$t
        gadd    %$k, %$k, I(1)
        gendloop
        jend
        jfi
        jrep    kr, J(2)
        gadd    %$t, %$r0, J(kr)
        gcmp    LT, %$ok, %$t, mu_rows
        gif     %$ok
        gadd    %$u, %$zo, %$t
        jrep    kc, J(3)
        gadd    %$v, %$c0, J(kc)
        gcmp    LT, %$ok, %$v, mu_cols
        gif     %$ok
        gmad    %$v, %$v, mu_out, %$u
        jset    ks, J(kr), J(3), J(kc)
        gst     PTR(2), %$v, R(%$s, ks, 1)
        gendif
        jend
        gendif
        jend
        jwhen   J(4), EQ, I(1)
        gendif
        jfi
        gendif
        GEND

; Every part: %$i = the item, %$wb = first words of the rows, %$xb = first floats of the columns; adds to %$s.

%macro ADD_SUM 1                        ; to the sum of row kr and column kc
        jset    ks, J(kr), J(3), J(kc)
        gadd    R(%$s, ks, 1), R(%$s, ks, 1), %1
%endmacro

part_f32:                               ; an item is 4 weights
        gshl    %$t, %$i, I(2)
        jrep    kc, J(3)
        gadd    %$u, R(%$xb, kc, 1), %$t
        jrep    kw, I(4)
        gadd    %$v, %$u, J(kw)
        jset    kx, J(kc), I(4), J(kw)
        gldf    R(%$x, kx, 1), PTR(1), %$v
        jend
        jend
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$t
        jrep    kw, I(4)
        gadd    %$v, %$u, J(kw)
        gldf    R(%$q, kw, 1), PTR(0), %$v
        jend
        jrep    kc, J(3)
        gfloat  %$v, 0.0
        jrep    kw, I(4)
        jset    kx, J(kc), I(4), J(kw)
        gmad    %$v, R(%$q, kw, 1), R(%$x, kx, 1), %$v
        jend
        ADD_SUM %$v
        jend
        jend
        gret

%macro PART_HALVES 1                    ; F16 (0) and BF16 (1): an item is 4 weights
        gshl    %$t, %$i, I(2)
        gshl    %$n, %$i, I(1)
        jrep    kc, J(3)
        gadd    %$u, R(%$xb, kc, 1), %$t
        jrep    kw, I(4)
        gadd    %$v, %$u, J(kw)
        jset    kx, J(kc), I(4), J(kw)
        gldf    R(%$x, kx, 1), PTR(1), %$v
        jend
        jend
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$n
        jrep    kw, I(2)
        gadd    %$v, %$u, J(kw)
        gld     %$v, PTR(0), %$v
        jset    kx, J(kw), I(2), I(1)
  %if %1
        gshl    %$y, %$v, I(16)
        gun     ASF, R(%$q, kw, 2), %$y
        gshr    %$y, %$v, I(16)
        gshl    %$y, %$y, I(16)
        gun     ASF, R(%$q, kx, 1), %$y
  %else
        gun     HALF, R(%$q, kw, 2), %$v
        gun     HALFHI, R(%$q, kx, 1), %$v
  %endif
        jend
        jrep    kc, J(3)
        gfloat  %$v, 0.0
        jrep    kw, I(4)
        jset    kx, J(kc), I(4), J(kw)
        gmad    %$v, R(%$q, kw, 1), R(%$x, kx, 1), %$v
        jend
        ADD_SUM %$v
        jend
        jend
        gret
%endmacro
part_f16:
        PART_HALVES 0
part_bf16:
        PART_HALVES 1

; the 64 x of an item come in 8 steps of twice four:  %$k = 0..7, %$t = item * 64.  %$x[c*8 + 0..7], and their sums %$sx[c*2 + 0..1]
%macro LOAD_X8 0
        gmad    %$u, %$k, I(4), %$t
        jrep    kc, J(3)
        gadd    %$v, R(%$xb, kc, 1), %$u
        jrep    kw, I(4)
        gadd    %$y, %$v, J(kw)
        jset    kx, J(kc), I(8), J(kw)
        gldf    R(%$x, kx, 1), PTR(1), %$y
        gadd    %$y, %$y, I(32)
        jset    kx, J(kx), I(1), I(4)
        gldf    R(%$x, kx, 1), PTR(1), %$y
        jend
        jend
%endmacro
%macro SUM_X8 0
        jrep    kc, J(3)
        jrep    kw, I(2)
        jset    kx, J(kc), I(2), J(kw)
        jset    ks, J(kx), I(4), I(0)
        gmov    %$v, R(%$x, ks, 1)
        jrep    37, I(3)
        jset    38, J(ks), I(1), J(37)
        jset    38, J(38), I(1), I(1)
        gadd    %$v, %$v, R(%$x, 38, 1)
        jend
        gmov    R(%$sx, kx, 1), %$v
        jend
        jend
%endmacro

; the sums of row kr: %$q[0..7] = weights as floats, value = %$d * q - %$m for the first four, %$e and %$n for the others
%macro ADD_X8 1                         ; 1 = there is something to subtract
        jrep    kc, J(3)
        gfloat  %$y, 0.0
        gfloat  %$y+1, 0.0
        jrep    kw, I(4)
        jset    kx, J(kc), I(8), J(kw)
        gmad    %$y, R(%$q, kw, 1), R(%$x, kx, 1), %$y
        jset    kx, J(kx), I(1), I(4)
        jset    38, J(kw), I(1), I(4)
        gmad    %$y+1, R(%$q, 38, 1), R(%$x, kx, 1), %$y+1
        jend
        gmul    %$y, %$y, R(%$d, kr, 1)
        gmad    %$y, %$y+1, R(%$e, kr, 1), %$y
  %if %1
        jset    kx, J(kc), I(2), I(0)
        gmul    %$y+1, R(%$sx, kx, 1), R(%$m, kr, 1)
        jset    kx, J(kc), I(2), I(1)
        gmad    %$y+1, R(%$sx, kx, 1), R(%$n, kr, 1), %$y+1
        gsub    %$y, %$y, %$y+1
  %endif
        ADD_SUM %$y
        jend
%endmacro

; Q4_K, Q5_K: blocks of 256 weights begin with two floats of 16 bits and 8 + 8 numbers of 6 bits.  An item is a
; quarter of a block.  %1 = words of a block
%macro BLOCK_SCALES 1
        gshr    %$t, %$i, I(2)
        gand    %$k, %$i, I(3)
        gmul    %$t, %$t, I(%1)
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$t
        gmov    R(%$b, kr, 1), %$u
        gld     %$y, PTR(0), %$u
        gadd    %$v, %$u, I(1)
        gld     %$y+1, PTR(0), %$v
        gadd    %$v, %$u, I(2)
        gld     %$y+2, PTR(0), %$v
        gadd    %$v, %$u, I(3)
        gld     %$y+3, PTR(0), %$v
        gint    %$y+4, 0x3F3F3F3F
        gand    %$y+5, %$y+1, %$y+4        ; scales of the first half,
        gand    %$y+6, %$y+2, %$y+4        ;   and what is subtracted
        gint    %$y+4, 0x0F0F0F0F
        gint    %$y+7, 0x30303030
        gand    %$y+8, %$y+3, %$y+4        ; of the second half
        gshr    %$y+9, %$y+1, I(2)
        gand    %$y+9, %$y+9, %$y+7
        gor     %$y+8, %$y+8, %$y+9
        gshr    %$y+10, %$y+3, I(4)
        gand    %$y+10, %$y+10, %$y+4
        gshr    %$y+9, %$y+2, I(2)
        gand    %$y+9, %$y+9, %$y+7
        gor     %$y+10, %$y+10, %$y+9
        gcmp    LT, %$ok, %$k, I(2)
        gsel    %$y+5, %$ok, %$y+5, %$y+8
        gsel    %$y+6, %$ok, %$y+6, %$y+10
        gand    %$y+7, %$k, I(1)
        gshl    %$y+7, %$y+7, I(4)
        gun     HALF, %$y+11, %$y
        gun     HALFHI, %$y+12, %$y
        gubits  %$y+8, %$y+5, %$y+7, I(8)
        gun     UTOF, %$y+8, %$y+8
        gmul    R(%$d, kr, 1), %$y+8, %$y+11
        gubits  %$y+8, %$y+6, %$y+7, I(8)
        gun     UTOF, %$y+8, %$y+8
        gmul    R(%$m, kr, 1), %$y+8, %$y+12
        gadd    %$y+7, %$y+7, I(8)
        gubits  %$y+8, %$y+5, %$y+7, I(8)
        gun     UTOF, %$y+8, %$y+8
        gmul    R(%$e, kr, 1), %$y+8, %$y+11
        gubits  %$y+8, %$y+6, %$y+7, I(8)
        gun     UTOF, %$y+8, %$y+8
        gmul    R(%$n, kr, 1), %$y+8, %$y+12
        jend
%endmacro

part_q4_k:
        BLOCK_SCALES 36
        gmad    %$zx, %$k, I(8), I(4)     ; the words of this quarter, in the block
        gshl    %$t, %$i, I(6)
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(8)
        gbreakif %$ok
        LOAD_X8
        SUM_X8
        jrep    kr, J(2)
        gadd    %$v, R(%$b, kr, 1), %$zx
        gadd    %$v, %$v, %$k
        gld     %$v, PTR(0), %$v
        jrep    kw, I(4)
        jset    kx, J(kw), I(8), I(0)
        gubits  %$y, %$v, J(kx), I(4)
        gun     UTOF, R(%$q, kw, 1), %$y
        jset    kx, J(kx), I(1), I(4)
        gubits  %$y, %$v, J(kx), I(4)
        jset    kx, J(kw), I(1), I(4)
        gun     UTOF, R(%$q, kx, 1), %$y
        jend
        ADD_X8  1
        jend
        gadd    %$k, %$k, I(1)
        gendloop
        gret

; ---- numbers of a column one by one ------------------------------------------
; For each of m times: n numbers of a (every "step") and of b.  J(2) = what is done, J(3) = the activation
%assign EA 0
%macro EACH 1-*
  %rep %0
EA_%1           equ EA
    %assign EA EA+1
    %rotate 1
  %endrep
%endmacro
        EACH    ADD, ADDF, MUL, COPY, SCALE, SHIFT, MULP, ADDP, DIVP, CLAMP, SOFTCAP, ACT, GATE, HEADS, SPREAD

%macro WHEN_IS 1                            ; for the operation J(2)
        jwhen   J(2), EQ, I(EA_%1)
%endmacro
        GPROG   sh_each, 3, 10          ; PTR: a, b, numbers of the plan
%define ea_n        PAR(0)
%define ea_m        PAR(1)
%define ea_step     PAR(2)              ; from one time to the next: in a,
%define ea_bstep    PAR(3)              ;   in b,
%define ea_pstep    PAR(4)              ;   in the numbers of the plan
%define ea_a        PAR(5)              ; from one column to the next
%define ea_b        PAR(6)
        GREG    %$t
        GREG    %$w
        GREG    %$i
        GREG    %$p
        GREG    %$x
        GREG    %$y
        GREG    %$f
        GREG    %$g
        GREG    %$u
        GREG    %$v
        GREG    %$ok
        gmul    %$t, ea_n, ea_m
        gcmp    LT, %$ok, SELF_X, %$t
        gif     %$ok
        gdiv    %$t, SELF_X, ea_n
        gmul    %$w, %$t, ea_n
        gsub    %$w, SELF_X, %$w
        gmad    %$i, %$t, ea_step, %$w
        gmad    %$i, SELF_Y, ea_a, %$i
        gldf    %$x, PTR(0), %$i
        gun     ASF, %$f, PAR(7)
        gun     ASF, %$g, PAR(8)
        ; the other number
        jwhen   J(4), EQ, I(1)          ;   of a column,
        gmad    %$p, %$t, ea_bstep, %$w
        gmad    %$p, SELF_Y, ea_b, %$p
        gldf    %$y, PTR(1), %$p
        jfi
        jwhen   J(4), EQ, I(2)          ;   of the plan
        gmad    %$p, %$t, ea_pstep, %$w
        gldf    %$y, PTR(2), %$p
        jfi
        jwhen   J(4), EQ, I(3)          ;   of a column, one for each time,
        gmad    %$p, SELF_Y, ea_b, %$t
        gldf    %$y, PTR(1), %$p
        gmul    %$x, %$x, %$y
        jfi
        jwhen   J(4), EQ, I(4)          ;   of a column, with zeros behind PAR(9) of them
        gmad    %$p, %$t, ea_bstep, %$w
        gmad    %$p, SELF_Y, ea_b, %$p
        gldf    %$y, PTR(1), %$p
        gfloat  %$x, 0.0
        gcmp    LT, %$ok, %$w, PAR(9)
        gsel    %$x, %$ok, %$y, %$x
        jfi
        WHEN_IS ADD
        gadd    %$x, %$x, %$y
        jfi
        WHEN_IS ADDF
        gmad    %$x, %$y, %$f, %$x
        jfi
        WHEN_IS MUL
        gmul    %$x, %$x, %$y
        jfi
        WHEN_IS COPY
        gmov    %$x, %$y
        jfi
        WHEN_IS SCALE
        gmul    %$x, %$x, %$f
        jfi
        WHEN_IS SHIFT
        gadd    %$x, %$x, %$g
        gmul    %$x, %$x, %$f
        jfi
        WHEN_IS MULP
        gmul    %$x, %$x, %$y
        jfi
        WHEN_IS ADDP
        gadd    %$x, %$x, %$y
        jfi
        WHEN_IS DIVP
        gdiv    %$x, %$x, %$y
        jfi
        WHEN_IS CLAMP
        gun     ASF, %$f, PAR(7)
        dw      G_CLAMP, %$x, %$x, %$f, %$g
        jfi
        WHEN_IS SOFTCAP
        gmul    %$x, %$x, %$g
        gun     TANH, %$x, %$x
        gmul    %$x, %$x, %$f
        jfi
        WHEN_IS ACT
        guse    I(0)
        jfi
        WHEN_IS GATE
        guse    I(0)
        gmul    %$x, %$x, %$y
        jfi
        gst     PTR(0), %$i, %$x
        gendif
        GEND

; %$x = activation of %$x; changes %$u %$v %$g
%macro GSIGMOID 2
        gfloat  %$u, 1.0
        gun     NEG, %$v, %2
        gun     EXP, %$v, %$v
        gadd    %$v, %$v, %$u
        gdiv    %1, %$u, %$v
%endmacro
act_silu_g:
        GSIGMOID %$v, %$x
        gmul    %$x, %$x, %$v
        gret
act_sigmoid_g:
        GSIGMOID %$x, %$x
        gret
act_gelu_g:                             ; x/2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
        gmul    %$u, %$x, %$x
        gfloat  %$v, 0.044715
        gmul    %$u, %$u, %$v
        gfloat  %$v, 1.0
        gadd    %$u, %$u, %$v
        gfloat  %$v, 0.7978845608
        gmul    %$u, %$u, %$v
        gmul    %$u, %$u, %$x
        gfloat  %$v, 20.0                ; (large ones are no number in some drivers)
        gbin    MIN, %$u, %$u, %$v
        gfloat  %$v, -20.0
        gbin    MAX, %$u, %$u, %$v
        gun     TANH, %$u, %$u
        gfloat  %$v, 1.0
        gadd    %$u, %$u, %$v
        gfloat  %$v, 0.5
        gmul    %$u, %$u, %$v
        gmul    %$x, %$x, %$u
        gret
act_relu_g:
        gfloat  %$u, 0.0
        gbin    MAX, %$x, %$x, %$u
        gret
act_relu2_g:
        gfloat  %$u, 0.0
        gbin    MAX, %$x, %$x, %$u
        gmul    %$x, %$x, %$x
        gret

; ---- norms -------------------------------------------------------------------
; A group for every time and column: a = norm(b) * p + q.  J(1) = room for the sums, J(2) = 1: without the mean,
; J(3) = 1: there are weights p, J(4) = 1: and numbers q
        GPROG   sh_norm, 4, 7           ; PTR: a, b, p, q
%define no_n        PAR(0)
%define no_step     PAR(1)
%define no_pstep    PAR(2)
%define no_a        PAR(3)
%define no_b        PAR(4)
%define no_eps      PAR(5)
        GREG    %$i
        GREG    %$ia
        GREG    %$ib
        GREG    %$s
        GREG    %$mean
        GREG    %$t
        GREG    %$x
        GREG    %$ok
        GREG    %$k
        GREG    %$n
        GREG    %$u
        gmul    %$t, GROUP_X, no_step
        gmad    %$ia, GROUP_Y, no_a, %$t
        gmad    %$ib, GROUP_Y, no_b, %$t
        gun     UTOF, %$n, no_n
%macro GROUP_SUM 1                      ; %1 = the sum of what the invocations have there; changes %$t %$k %$ok
        gun     SGADD, %$t, %1
        gsst    SUB_N, %$t
        gbarrier
        gfloat  %$t, 0.0
        gmov    %1, %$t
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, SUB_MANY
        gbreakif %$ok
        gsld    %$t, %$k
        gadd    %1, %1, %$t
        gadd    %$k, %$k, I(1)
        gendloop
        gbarrier
%endmacro
%macro EACH_MINE 0                      ; for the numbers of this invocation, %$i < n
        gvar    %$i, IN_X
        gloop
        gcmp    GE, %$ok, %$i, no_n
        gbreakif %$ok
%endmacro
%macro EACH_NEXT 0
        gadd    %$i, %$i, J(0)
        gendloop
%endmacro
        gfloat  %$t, 0.0
        gvar    %$s, %$t
        gvar    %$mean, %$t
        jwhen   J(2), EQ, I(1)
        EACH_MINE
        gadd    %$t, %$ib, %$i
        gldf    %$t, PTR(1), %$t
        gadd    %$mean, %$mean, %$t
        EACH_NEXT
        GROUP_SUM %$mean
        gdiv    %$mean, %$mean, %$n
        jfi
        EACH_MINE
        gadd    %$t, %$ib, %$i
        gldf    %$t, PTR(1), %$t
        jwhen   J(2), EQ, I(1)
        gsub    %$t, %$t, %$mean
        jfi
        gmad    %$s, %$t, %$t, %$s
        EACH_NEXT
        GROUP_SUM %$s
        gdiv    %$t, %$s, %$n
        gun     ASF, %$u, no_eps
        gadd    %$t, %$t, %$u
        gun     RSQRT, %$n, %$t
        EACH_MINE
        gadd    %$t, %$ib, %$i
        gldf    %$x, PTR(1), %$t
        jwhen   J(2), EQ, I(1)
        gsub    %$x, %$x, %$mean
        jfi
        gmul    %$x, %$x, %$n
        jwhen   J(3), EQ, I(1)
        gmad    %$t, GROUP_X, no_pstep, %$i
        gldf    %$t, PTR(2), %$t
        gmul    %$x, %$x, %$t
        jfi
        jwhen   J(4), EQ, I(1)
        gldf    %$t, PTR(3), %$i
        gadd    %$x, %$x, %$t
        jfi
        gadd    %$t, %$ia, %$i
        gst     PTR(0), %$t, %$x
        EACH_NEXT
        GEND

; ---- rotary positions --------------------------------------------------------
; Pairs of every head (m, step) turn.  The cosines and sines of the tokens of the batch are in the memory that we
; write.  J(2) = 1: neighbours, 0: of the two halves
        GPROG   sh_rope, 2, 6           ; PTR: a, table
%define ro_n        PAR(0)              ; floats that turn
%define ro_m        PAR(1)
%define ro_step     PAR(2)
%define ro_a        PAR(3)
%define ro_row      PAR(4)              ; floats of a row of the table
%define ro_first    PAR(5)              ; its row for the first column
        GREG    %$p
        GREG    %$t
        GREG    %$i
        GREG    %$j
        GREG    %$x
        GREG    %$y
        GREG    %$c
        GREG    %$s
        GREG    %$u
        GREG    %$v
        GREG    %$ok
        GREG    %$half
        gshr    %$half, ro_n, I(1)
        gmul    %$t, %$half, ro_m
        gcmp    LT, %$ok, SELF_X, %$t
        gif     %$ok
        gdiv    %$t, SELF_X, %$half
        gmul    %$p, %$t, %$half
        gsub    %$p, SELF_X, %$p          ; the pair
        gmul    %$t, %$t, ro_step
        gmad    %$t, SELF_Y, ro_a, %$t
        gadd    %$v, SELF_Y, ro_first
        gmul    %$v, %$v, ro_row
        jwhen   J(2), EQ, I(1)
        gshl    %$u, %$p, I(1)
        gadd    %$i, %$t, %$u
        gadd    %$j, %$i, I(1)
        gadd    %$v, %$v, %$u
        gldf    %$c, PTR(1), %$v
        gadd    %$v, %$v, ro_n
        gadd    %$v, %$v, I(1)
        gldf    %$s, PTR(1), %$v
        jelse
        gadd    %$i, %$t, %$p
        gadd    %$j, %$i, %$half
        gadd    %$v, %$v, %$p
        gldf    %$c, PTR(1), %$v
        gadd    %$v, %$v, %$half
        gldf    %$s, PTR(1), %$v
        jfi
        gldf    %$x, PTR(0), %$i
        gldf    %$y, PTR(0), %$j
        gmul    %$u, %$x, %$c
        gmul    %$t, %$y, %$s
        gsub    %$u, %$u, %$t
        gst     PTR(0), %$i, %$u
        gmul    %$u, %$x, %$s
        gmad    %$u, %$y, %$c, %$u
        gst     PTR(0), %$j, %$u
        gendif
        GEND

; ---- the cache of keys and values ------------------------------------------------
; Floats of a head and column, two of them in a word:  cache[head][position mod ring][float]
        GPROG   sh_store, 3, 5          ; PTR: a, cache, what changes with every batch
%define st_hk       PAR(0)              ; floats of a head
%define st_heads    PAR(1)
%define st_ring     PAR(2)
%define st_a        PAR(3)
        GREG    %$t
        GREG    %$h
        GREG    %$w
        GREG    %$ok
        GREG    %$x
        GREG    %$y
        GREG    %$i
        GREG    %$pos
        gshr    %$w, st_hk, I(1)
        gmul    %$t, %$w, st_heads
        gcmp    LT, %$ok, SELF_X, %$t
        gif     %$ok
        gdiv    %$h, SELF_X, %$w
        gmul    %$i, SELF_X, I(2)
        gmad    %$i, SELF_Y, st_a, %$i
        gldf    %$x, PTR(0), %$i
        gadd    %$i, %$i, I(1)
        gldf    %$y, PTR(0), %$i
        jwhen   J(2), EQ, I(0)
        gbin    PACK, %$x, %$x, %$y
        jfi
        gld     %$pos, PTR(2), I(0)
        gadd    %$pos, %$pos, SELF_Y
        gmod    %$pos, %$pos, st_ring
        gmad    %$pos, %$h, st_ring, %$pos
        gmul    %$t, %$h, %$w
        gsub    %$t, SELF_X, %$t
        gmad    %$t, %$pos, %$w, %$t
        gshl    %$t, %$t, J(2)
        gst     PTR(1), %$t, %$x
        jwhen   J(2), EQ, I(1)          ; as they are
        gadd    %$t, %$t, I(1)
        gst     PTR(1), %$t, %$y
        jfi
        gendif
        GEND

; ---- attention -------------------------------------------------------------------
; A group for every head and block of J(3) columns.  It goes through the cells of the cache in pieces of J(2) = AT_CELLS:
; scores, softmax with the largest score so far, and what the values add.  J(4) = words of values that an
; invocation takes care of.  J(5) = 1: scores are held below a number.  J(6) = 1: the caches hold floats of 32 bits
AT_CELLS        equ 512
%macro PAIR 5                           ; the two floats at base (3) + number (4) of the cache 5
        jwhen   J(6), EQ, I(1)
        gshl    %$d, %4, I(1)
        gadd    %$d, %$d, %3
        gldf    %1, %5, %$d
        gadd    %$d, %$d, I(1)
        gldf    %2, %5, %$d
        jelse
        gadd    %$d, %4, %3
        gld     %$d, %5, %$d
        gun     HALF, %1, %$d
        gun     HALFHI, %2, %$d
        jfi
%endmacro
AT_ROWS         equ 4                   ; cells that an invocation looks at together
        GPROG   sh_attn, 5, 14          ; PTR: queries, keys, values, out, what changes with every batch
%define an_hk       PAR(0)
%define an_hv       PAR(1)
%define an_ring     PAR(2)
%define an_window   PAR(3)              ; 0 = none
%define an_share    PAR(4)              ; heads that share keys
%define an_q        PAR(5)              ; from one column to the next
%define an_out      PAR(6)
%define an_scale    PAR(7)
%define an_cells    PAR(8)              ; cells that hold something
%define an_cols     PAR(9)
%define an_first    PAR(10)             ; the first column is this token of the batch
%define an_cap      PAR(11)
        GREG    %$c0
        GREG    %$qb, 8                  ; where the queries of a column begin
        GREG    %$pos, 8
        GREG    %$acc, 32
        GREG    %$new, 32
        GREG    %$m, 8                   ; the largest score
        GREG    %$l, 8                   ; sum of the weights
        GREG    %$mn, 8
        GREG    %$ln, 8
        GREG    %$kb
        GREG    %$vb
        GREG    %$base
        GREG    %$j
        GREG    %$t
        GREG    %$u
        GREG    %$v
        GREG    %$w
        GREG    %$ok
        GREG    %$s, 32
        GREG    %$r, 4
        GREG    %$k
        GREG    %$x, 8
        GREG    %$y, 16
        GREG    %$last
        GREG    %$hw
        GREG    %$vw
        GREG    %$see
        GREG    %$p, 8
        GREG    %$d
        GREG    %$big
        GREG    %$ago
        GREG    %$kw
        GREG    %$base_r
        gmul    %$c0, GROUP_Y, J(3)
        gdiv    %$t, GROUP_X, an_share
        gshr    %$hw, an_hk, I(1)
        gshr    %$vw, an_hv, I(1)
        gmul    %$t, %$t, an_ring
        gmul    %$kb, %$t, %$hw
        gmul    %$vb, %$t, %$vw
        gshl    %$kb, %$kb, J(6)
        gshl    %$vb, %$vb, J(6)
        gshl    %$kw, %$hw, J(6)
        gld     %$u, PTR(4), I(0)
        gld     %$t, PTR(4), I(1)
        gadd    %$last, %$u, %$t           ; position behind the last one that is stored
        gsub    %$last, %$last, I(1)
        gfloat  %$big, -1.0e30
        jrep    kc, J(3)
        gadd    %$t, %$c0, J(kc)
        gsub    %$v, an_cols, I(1)
        gbin    MIN, %$t, %$t, %$v
        gmul    %$v, %$t, an_q
        gmad    R(%$qb, kc, 1), GROUP_X, an_hk, %$v
        gadd    %$t, %$t, an_first
        gadd    R(%$pos, kc, 1), %$u, %$t
        gvar    R(%$m, kc, 1), %$big
        gfloat  %$t, 0.0
        gvar    R(%$l, kc, 1), %$t
        jend
        gfloat  %$t, 0.0
        jset    ks, J(3), J(4), I(0)
        jset    ks, J(ks), I(2), I(0)
        jrep    kx, J(ks)
        gvar    R(%$acc, kx, 1), %$t
        jend
        gvar    %$base, I(0)
        gloop
        gcmp    GE, %$t, %$base, an_cells
        gbreakif %$t
        ; the scores of my cells:  shared[column * AT_CELLS + cell]
        jrep    kc, J(3)
        gvar    R(%$mn, kc, 1), R(%$m, kc, 1)
        jend
        gmul    %$t, IN_X, I(AT_ROWS)
        gvar    %$j, %$t
        gloop
        gcmp    GE, %$t, %$j, I(AT_CELLS)
        gbreakif %$t
        gadd    %$t, %$base, %$j
        gcmp    LT, %$ok, %$t, an_cells
        gif     %$ok
        gfloat  %$u, 0.0
        jset    ks, J(3), I(AT_ROWS), I(0)
        jrep    kx, J(ks)
        gvar    R(%$s, kx, 1), %$u
        jend
        jrep    kr, I(AT_ROWS)
        gadd    %$u, %$t, J(kr)
        gmad    R(%$r, kr, 1), %$u, %$kw, %$kb
        jend
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$u, %$k, %$hw
        gbreakif %$u
        gshl    %$v, %$k, I(1)
        jrep    kc, J(3)
        gadd    %$u, R(%$qb, kc, 1), %$v
        gldf    R(%$y, kc, 2), PTR(0), %$u
        gadd    %$u, %$u, I(1)
        jset    kx, J(kc), I(2), I(1)
        gldf    R(%$y, kx, 1), PTR(0), %$u
        jend
        jrep    kr, I(AT_ROWS)
        gmov    %$base_r, R(%$r, kr, 1)
        PAIR    %$w, %$u, %$base_r, %$k, PTR(1)
        jrep    kc, J(3)
        jset    ks, J(kr), J(3), J(kc)
        jset    kx, J(kc), I(2), I(1)
        gmul    %$d, %$w, R(%$y, kc, 2)
        gmad    %$d, %$u, R(%$y, kx, 1), %$d
        gadd    R(%$s, ks, 1), R(%$s, ks, 1), %$d
        jend
        jend
        gadd    %$k, %$k, I(1)
        gendloop
        gun     ASF, %$d, an_scale
        jrep    kr, I(AT_ROWS)
        gadd    %$u, %$t, J(kr)
        gcmp    LT, %$ok, %$u, an_cells   ; how many tokens ago was this cell written?
        gadd    %$v, %$last, an_ring
        gsub    %$v, %$v, %$u
        gmod    %$ago, %$v, an_ring
        gcmp    LE, %$see, %$ago, %$last
        gand    %$ok, %$ok, %$see
        gsub    %$ago, %$last, %$ago       ; its position
        gadd    %$w, %$j, J(kr)
        jrep    kc, J(3)
        gcmp    LE, %$see, %$ago, R(%$pos, kc, 1)
        gand    %$see, %$see, %$ok
        gadd    %$u, %$ago, an_window
        gcmp    GT, %$v, %$u, R(%$pos, kc, 1)
        gcmp    EQ, %$u, an_window, I(0)
        gor     %$v, %$v, %$u
        gand    %$see, %$see, %$v
        jset    ks, J(kr), J(3), J(kc)
        gmul    %$u, R(%$s, ks, 1), %$d
        jwhen   J(5), EQ, I(1)          ; cap * tanh(score / cap)
        gun     ASF, %$v, an_cap
        gdiv    %$u, %$u, %$v
        gun     TANH, %$u, %$u
        gmul    %$u, %$u, %$v
        jfi
        gsel    %$u, %$see, %$u, %$big
        gbin    MAX, R(%$mn, kc, 1), R(%$mn, kc, 1), %$u
        jset    kx, J(kc), I(AT_CELLS), I(0)
        gadd    %$v, %$w, J(kx)
        gsst    %$v, %$u
        jend
        jend
        gelse
        gfloat  %$u, -1.0e30
        jrep    kr, I(AT_ROWS)
        jrep    kc, J(3)
        jset    kx, J(kc), I(AT_CELLS), J(kr)
        gadd    %$v, %$j, J(kx)
        gsst    %$v, %$u
        jend
        jend
        gendif
        gmul    %$t, J(0), I(AT_ROWS)
        gadd    %$j, %$j, %$t
        gendloop
        ; the largest of all.  Behind the scores there is room for a number of each subgroup and column
%define AT_MORE     38                  ; J(38) = J(3) * AT_CELLS
        jset    AT_MORE, J(3), I(AT_CELLS), I(0)
        jrep    kc, J(3)
        gun     SGMAX, %$t, R(%$mn, kc, 1)
        gmad    %$u, SUB_N, J(3), J(kc)
        gadd    %$u, %$u, J(AT_MORE)
        gsst    %$u, %$t
        jend
        gbarrier
        jrep    kc, J(3)
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$t, %$k, SUB_MANY
        gbreakif %$t
        gmad    %$u, %$k, J(3), J(kc)
        gadd    %$u, %$u, J(AT_MORE)
        gsld    %$u, %$u
        gbin    MAX, R(%$mn, kc, 1), R(%$mn, kc, 1), %$u
        gadd    %$k, %$k, I(1)
        gendloop
        gfloat  %$t, 0.0
        gvar    R(%$ln, kc, 1), %$t
        jend
        gbarrier
        ; weights
        gvar    %$j, IN_X
        gloop
        gcmp    GE, %$t, %$j, I(AT_CELLS)
        gbreakif %$t
        jrep    kc, J(3)
        jset    kx, J(kc), I(AT_CELLS), I(0)
        gadd    %$u, %$j, J(kx)
        gsld    %$v, %$u
        gsub    %$w, %$v, R(%$mn, kc, 1)
        gun     EXP, %$w, %$w
        gfloat  %$t, -1.0e29
        gcmp    GT, %$ok, %$v, %$t
        gfloat  %$t, 0.0
        gsel    %$w, %$ok, %$w, %$t
        gsst    %$u, %$w
        gadd    R(%$ln, kc, 1), R(%$ln, kc, 1), %$w
        jend
        gadd    %$j, %$j, J(0)
        gendloop
        jrep    kc, J(3)
        gun     SGADD, %$t, R(%$ln, kc, 1)
        gmad    %$u, SUB_N, J(3), J(kc)
        gadd    %$u, %$u, J(AT_MORE)
        gsst    %$u, %$t
        jend
        gbarrier
        ; what was there before counts less now
        jrep    kc, J(3)
        gsub    %$t, R(%$m, kc, 1), R(%$mn, kc, 1)
        gun     EXP, %$t, %$t
        gmov    R(%$m, kc, 1), R(%$mn, kc, 1)
        gmul    R(%$l, kc, 1), R(%$l, kc, 1), %$t
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$v, %$k, SUB_MANY
        gbreakif %$v
        gmad    %$u, %$k, J(3), J(kc)
        gadd    %$u, %$u, J(AT_MORE)
        gsld    %$u, %$u
        gadd    R(%$l, kc, 1), R(%$l, kc, 1), %$u
        gadd    %$k, %$k, I(1)
        gendloop
        jset    37, J(4), I(2), I(0)
        jrep    kr, J(37)
        jset    kx, J(kc), J(37), J(kr)
        gmul    R(%$acc, kx, 1), R(%$acc, kx, 1), %$t
        jend
        jend
        ; the values
        gvar    %$j, I(0)
        gloop
        gadd    %$t, %$base, %$j
        gcmp    GE, %$u, %$t, an_cells
        gcmp    GE, %$v, %$j, I(AT_CELLS)
        gor     %$u, %$u, %$v
        gbreakif %$u
        gshl    %$w, %$vw, J(6)
        gmad    %$w, %$t, %$w, %$vb
        jrep    kc, J(3)
        jset    kx, J(kc), I(AT_CELLS), I(0)
        gadd    %$u, %$j, J(kx)
        gsld    R(%$p, kc, 1), %$u
        jend
        jrep    kr, J(4)
        gmad    %$u, J(0), J(kr), IN_X
        gsub    %$v, %$vw, I(1)
        gbin    MIN, %$u, %$u, %$v
        PAIR    %$v, %$u, %$w, %$u, PTR(2)
        jrep    kc, J(3)
        jset    kx, J(kc), J(4), J(kr)
        jset    kx, J(kx), I(2), I(0)
        gmad    R(%$acc, kx, 1), %$v, R(%$p, kc, 1), R(%$acc, kx, 1)
        jset    kx, J(kx), I(1), I(1)
        gmad    R(%$acc, kx, 1), %$u, R(%$p, kc, 1), R(%$acc, kx, 1)
        jend
        jend
        gadd    %$j, %$j, I(1)
        gendloop
        gbarrier
        gadd    %$base, %$base, I(AT_CELLS)
        gendloop
        ; done
        jrep    kr, J(4)
        gmad    %$u, J(0), J(kr), IN_X
        gcmp    LT, %$ok, %$u, %$vw
        gif     %$ok
        gshl    %$u, %$u, I(1)
        gmad    %$u, GROUP_X, an_hv, %$u
        jrep    kc, J(3)
        gadd    %$v, %$c0, J(kc)
        gcmp    LT, %$ok, %$v, an_cols
        gif     %$ok
        gmad    %$v, %$v, an_out, %$u
        jset    kx, J(kc), J(4), J(kr)
        jset    kx, J(kx), I(2), I(0)
        gdiv    %$t, R(%$acc, kx, 1), R(%$l, kc, 1)
        gst     PTR(3), %$v, %$t
        gadd    %$v, %$v, I(1)
        jset    kx, J(kx), I(1), I(1)
        gdiv    %$t, R(%$acc, kx, 1), R(%$l, kc, 1)
        gst     PTR(3), %$v, %$t
        gendif
        jend
        gendif
        jend
        GEND

; ---- only one column matters from here on -------------------------------------------
        GPROG   sh_pick, 1, 3           ; PTR: a
        GREG    %$t
        GREG    %$ok
        gcmp    LT, %$ok, SELF_X, PAR(0)
        gif     %$ok
        gmad    %$t, PAR(1), PAR(2), SELF_X      ; which one, floats of a column
        gldf    %$t, PTR(0), %$t
        gst     PTR(0), SELF_X, %$t
        gendif
        GEND
section CODE
