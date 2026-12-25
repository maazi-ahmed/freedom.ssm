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
; add up what they have, for a few columns.  J(6) = bytes that places in x are multiples of.  The weights come in "items",
; how many of them each has depends on their kind; part 0 adds one item to
; the sums.  The third dimension: with J(5) = 1 the experts that a token asks,
; with 2 matrices that lie one behind the other.

        GPROG   sh_mul, 5, 12           ; PTR: weights, x, out, choice of experts, tables of the IQ types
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
%define mu_map      PAR(10)             ; J(5) = 3: where sh_sort says who asks which expert,
%define mu_tiles    PAR(11)             ;   and where its tiles are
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
        GREG    %$o
        GREG    %$w, 128
        GREG    %$da, 8                  ; scales of steps 0-3 and of 4-7
        GREG    %$db, 8
        GREG    %$ea, 8
        GREG    %$eb, 8
        GREG    %$ma, 8
        GREG    %$mb, 8
        GREG    %$na, 8
        GREG    %$nb, 8
        GREG    %$at                    ; J(4) = 2: where the weights of an item go,
        GREG    %$it                    ;   and the first item of a round
        GREG    %$nc                    ; J(5) = 3: columns of this tile, and where their list begins
        GREG    %$list
        jwhen   J(4), EQ, I(2)
        guse    I(1)
        jelse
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
        jwhen   J(5), EQ, I(2)
        gmul    %$zw, SELF_Z, mu_zw
        jelse
        gmov    %$zw, I(0)
        jfi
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
        jfi
        GEND

%macro TILE_COLUMN 4                     ; %1 = where column %2 of the list begins: %3 from one column of the batch to the
        gadd    %$u, %$list, %2          ;   next, %4 from one of its experts to the next
        gld     %$u, PTR(3), %$u
        gdiv    %$q, %$u, mu_choice
        gmul    %$q+1, %$q, mu_choice
        gsub    %$q+1, %$u, %$q+1
        gmul    %$q, %$q, %3
        gmad    %1, %$q+1, %4, %$q
%endmacro

; J(4) = 2: many rows and columns, with the matrix units of a device.  A group makes 64 x 64 results: of 64 numbers after
; the other each of its 64 invocations writes down those of a row and those of a column, then every subgroup multiplies
; matrices of J(16) x J(18) and J(18) x J(17).  It has J(19) results: J(22) below each other, J(23) side by side.
; J(7) items are 64 weights, each has J(3); J(25) = numbers of a result, J(26) of them for each invocation,
; J(27) in a subgroup.  J(5) = 3: a tile has columns that ask the same expert
part_tiles:
        gmul    %$r0, GROUP_X, J(0)
        jwhen   J(5), EQ, I(3)
        gld     %$t, PTR(3), mu_map
        gcmp    LT, %$ok, SELF_Y, %$t
        gif     %$ok
        gmad    %$t, SELF_Y, I(3), mu_tiles
        gld     %$zw, PTR(3), %$t
        gmul    %$zw, %$zw, mu_zw
        gadd    %$t, %$t, I(1)
        gld     %$list, PTR(3), %$t
        gadd    %$list, %$list, mu_map
        gadd    %$list, %$list, I(4)
        gadd    %$t, %$t, I(1)
        gld     %$nc, PTR(3), %$t
        gmov    %$c0, I(0)
        gmov    %$zx, I(0)
        gmov    %$zo, I(0)
        gsub    %$u, %$nc, I(1)
        gbin    MIN, %$t, IN_X, %$u
        TILE_COLUMN %$xb, %$t, mu_x, mu_zx
        jelse
        gmov    %$nc, mu_cols
        gmul    %$c0, SELF_Y, J(0)
        gmul    %$zx, SELF_Z, mu_zx
        gmul    %$zo, SELF_Z, mu_zo
        jwhen   J(5), EQ, I(2)
        gmul    %$zw, SELF_Z, mu_zw
        jelse
        gmov    %$zw, I(0)
        jfi
        gadd    %$t, %$c0, IN_X
        gsub    %$u, mu_cols, I(1)
        gbin    MIN, %$t, %$t, %$u
        gmad    %$xb, %$t, mu_x, %$zx
        jfi
        gadd    %$t, %$r0, IN_X
        gsub    %$u, mu_rows, I(1)
        gbin    MIN, %$t, %$t, %$u
        gmad    %$wb, %$t, mu_row, %$zw
        jrep    40, J(19)
        gczero  J(40)
        jend
        gvar    %$it, I(0)
        gloop
        gcmp    GE, %$ok, %$it, mu_items
        gbreakif %$ok
        jrep    45, J(7)
        gadd    %$i, %$it, J(45)
        gmul    %$at, IN_X, J(20)
        jset    46, J(45), J(3), I(0)
        gadd    %$at, %$at, J(46)
        gcmp    LT, %$ok, %$i, mu_items
        gif     %$ok
        guse    I(0)
        gelse
        gfloat  %$v, 0.0
        jrep    46, J(3)
        gadd    %$u, %$at, J(46)
        ghsst   I(0), %$u, %$v
        jend
        gendif
        jend
        gmul    %$t, %$it, J(3)
        gmul    %$u, mu_items, J(3)
        gsub    %$u, %$u, I(4)
        gmul    %$at, IN_X, J(20)
        jrep    45, I(16)
        jset    46, J(45), I(4), I(0)
        gadd    %$v, %$t, J(46)
        gbin    MIN, %$v, %$v, %$u
        gadd    %$v, %$v, %$xb
        gldf4   %$x, PTR(1), %$v, J(6)
        jrep    47, I(4)
        jset    48, J(46), I(1), J(47)
        gadd    %$v, %$at, J(48)
        ghsst   I(1), %$v, R(%$x, 47, 1)
        jend
        jend
        gbarrier
        gvar    %$k, I(0)                ; (as a loop: drivers take long for much code)
        gloop
        gcmp    GE, %$ok, %$k, I(64)
        gbreakif %$ok
        jrep    47, J(22)
        jset    48, J(47), J(16), I(0)
        jset    48, J(48), J(20), I(0)
        gadd    %$t, %$k, J(48)
        gcloada J(47), %$t
        jend
        jrep    49, J(23)
        gmad    %$t, SUB_N, J(23), J(49)
        gmul    %$t, %$t, J(17)
        gadd    %$u, %$c0, %$t
        gcmp    LT, %$ok, %$u, %$nc
        gif     %$ok
        gmad    %$t, %$t, J(20), %$k
        gcloadb %$t
        jrep    47, J(22)
        jset    48, J(49), J(22), J(47)
        gcmul   J(48), J(47)
        jend
        gendif
        jend
        gadd    %$k, %$k, J(18)
        gendloop
        jrep    40, J(19)
        gctake  J(40)
        jend
        gbarrier
        gadd    %$it, %$it, J(7)
        gendloop
        jrep    49, J(23)
        jrep    47, J(22)
        jset    48, J(49), J(22), J(47)
        gmul    %$t, SUB_N, J(25)
        gcstage J(48), %$t
        gbarrier
        jrep    46, J(26)
        jset    48, J(46), J(27), I(0)
        gadd    %$u, SUB_IN, J(48)       ; which one of the matrix
        gadd    %$v, %$t, %$u
        gsld    %$x, %$v
        gdiv    %$x+1, %$u, J(17)
        gmul    %$x+2, %$x+1, J(17)
        gsub    %$x+2, %$u, %$x+2
        jset    48, J(47), J(16), I(0)
        gadd    %$x+1, %$x+1, J(48)
        gadd    %$x+1, %$x+1, %$r0       ; its row,
        gmad    %$x+3, SUB_N, J(23), J(49)
        gmad    %$x+2, %$x+3, J(17), %$x+2
        gadd    %$x+2, %$x+2, %$c0       ;   its column
        gcmp    LT, %$ok, %$x+1, mu_rows
        gcmp    LT, %$x+4, %$x+2, %$nc
        gand    %$ok, %$ok, %$x+4
        gif     %$ok
        jwhen   J(5), EQ, I(3)
        TILE_COLUMN %$v, %$x+2, mu_out, mu_zo
        gadd    %$v, %$v, %$x+1
        jelse
        gmad    %$v, %$x+2, mu_out, %$x+1
        gadd    %$v, %$v, %$zo
        jfi
        gst     PTR(2), %$v, %$x
        gendif
        jend
        gbarrier
        jend
        jend
        jwhen   J(5), EQ, I(3)
        gendif
        jfi
        gret

%macro TILE_ROW 0                       ; four weights of an item with four, %$q
        jrep    kw, I(4)
        gadd    %$v, %$at, J(kw)
        ghsst   I(0), %$v, R(%$q, kw, 1)
        jend
%endmacro

; Every part: %$i = the item, %$wb = first words of the rows, %$xb = first floats of the columns; adds to %$s.

%macro ADD_SUM 1                        ; to the sum of row kr and column kc
        jset    ks, J(kr), J(3), J(kc)
        gadd    R(%$s, ks, 1), R(%$s, ks, 1), %1
%endmacro

part_f32:                               ; an item is 4 weights
        gshl    %$t, %$i, I(2)
        jwhen   J(4), NE, I(2)
        jrep    kc, J(3)
        gadd    %$u, R(%$xb, kc, 1), %$t
        jset    kx, J(kc), I(4), I(0)
        gldf4   R(%$x, kx, 1), PTR(1), %$u, J(6)
        jend
        jfi
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$t
        gldf4   %$q, PTR(0), %$u, I(4)
        jwhen   J(4), EQ, I(2)
        TILE_ROW
        jelse
        jrep    kc, J(3)
        gfloat  %$v, 0.0
        jrep    kw, I(4)
        jset    kx, J(kc), I(4), J(kw)
        gmad    %$v, R(%$q, kw, 1), R(%$x, kx, 1), %$v
        jend
        ADD_SUM %$v
        jend
        jfi
        jend
        gret

%macro PART_HALVES 1                    ; F16 (0) and BF16 (1): an item is 4 weights
        gshl    %$t, %$i, I(2)
        gshl    %$n, %$i, I(1)
        jwhen   J(4), NE, I(2)
        jrep    kc, J(3)
        gadd    %$u, R(%$xb, kc, 1), %$t
        jset    kx, J(kc), I(4), I(0)
        gldf4   R(%$x, kx, 1), PTR(1), %$u, J(6)
        jend
        jfi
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
        jwhen   J(4), EQ, I(2)
        TILE_ROW
        jelse
        jrep    kc, J(3)
        gfloat  %$v, 0.0
        jrep    kw, I(4)
        jset    kx, J(kc), I(4), J(kw)
        gmad    %$v, R(%$q, kw, 1), R(%$x, kx, 1), %$v
        jend
        ADD_SUM %$v
        jend
        jfi
        jend
        gret
%endmacro
part_f16:
        PART_HALVES 0
part_bf16:
        PART_HALVES 1

; The 64 x of an item come in 8 steps of twice four: step %$k + J(kj), %$k = 0 or 4; %$t = item * 64.
; %$x[c*8 + 0..7], and their sums %$sx[c*2 + 0..1]
kj              equ 39
%macro LOAD_X8 0
        jwhen   J(4), NE, I(2)
        gmad    %$u, %$k, I(4), %$t
        jset    38, J(kj), I(4), I(0)
        gadd    %$u, %$u, J(38)
        jrep    kc, J(3)
        gadd    %$v, R(%$xb, kc, 1), %$u
        jset    kx, J(kc), I(8), I(0)
        gldf4   R(%$x, kx, 1), PTR(1), %$v, J(6)
        gadd    %$v, %$v, I(32)
        jset    kx, J(kx), I(1), I(4)
        gldf4   R(%$x, kx, 1), PTR(1), %$v, J(6)
        jend
        jfi
%endmacro
%macro SUM_X8 0
        jwhen   J(4), NE, I(2)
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
        jfi
%endmacro

; the sums of row kr: %$q[0..7] = weights as floats, value = %$d * q - %$m for the first four, %$e and %$n for the others
%macro ADD_X8 1                         ; 1 = there is something to subtract
        jwhen   J(4), EQ, I(2)
        gadd    %$u, %$k, J(kj)
        gmad    %$u, %$u, I(4), %$at
        jrep    kw, I(4)
        gmul    %$v, R(%$q, kw, 1), R(%$d, kr, 1)
  %if %1
        gsub    %$v, %$v, R(%$m, kr, 1)
  %endif
        gadd    %$y, %$u, J(kw)
        ghsst   I(0), %$y, %$v
        jset    38, J(kw), I(1), I(4)
        gmul    %$v, R(%$q, 38, 1), R(%$e, kr, 1)
  %if %1
        gsub    %$v, %$v, R(%$n, kr, 1)
  %endif
        gadd    %$y, %$y, I(32)
        ghsst   I(0), %$y, %$v
        jend
        jelse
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
        jfi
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

; The other kinds: an item is 64 weights as well, and a step takes four from its first half (their bytes in %$y) and
; four from its second (in %$y+1).
%macro STEPS 0
        gshl    %$t, %$i, I(6)
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(8)
        gbreakif %$ok
%endmacro
%macro STEP 0-1                         ; after what is done once for four steps.  1 = the sums of x are needed
        jrep    kj, I(4)
        LOAD_X8
  %if %0
        SUM_X8
  %endif
        jrep    kr, J(2)
%endmacro
%macro STEPS_END 0
        jend
        jend
        gadd    %$k, %$k, I(4)
        gendloop
        gret
%endmacro
%macro FOUR 2                           ; words %2.. of the block of row kr go to %$w[row*16 + %1..]
        gadd    %$v, R(%$b, kr, 1), %2
        jset    kx, J(kr), I(16), I(%1)
        gld4    R(%$w, kx, 1), PTR(0), %$v, I(4)
%endmacro
%macro TAKE 2                           ; %1 = number %2 + step of them
        jset    kx, J(kr), I(16), J(kj)
        jset    kx, J(kx), I(1), I(%2)
        gmov    %1, R(%$w, kx, 1)
%endmacro
%macro BYTES 1                          ; to floats %$q[0..7]; 1 = they have signs
        jrep    kw, I(4)
        jset    kx, J(kw), I(8), I(0)
        jset    38, J(kw), I(1), I(4)
  %if %1
        gsbits  %$v, %$y, J(kx), I(8)
        gun     ITOF, R(%$q, kw, 1), %$v
        gsbits  %$v, %$y+1, J(kx), I(8)
        gun     ITOF, R(%$q, 38, 1), %$v
  %else
        gubits  %$v, %$y, J(kx), I(8)
        gun     UTOF, R(%$q, kw, 1), %$v
        gubits  %$v, %$y+1, J(kx), I(8)
        gun     UTOF, R(%$q, 38, 1), %$v
  %endif
        jend
%endmacro
%macro BLOCK_WORD 2                           ; word %2 of the block of row kr
        gadd    %$v, R(%$b, kr, 1), %2
        gld     %1, PTR(0), %$v
%endmacro
%macro BLOCK_AT 1                       ; items that are blocks of %1 words
        gmul    %$t, %$i, I(%1)
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$t
        gmov    R(%$b, kr, 1), %$u
%endmacro
%macro QUARTER_AT 1                     ; items that are quarters of blocks of %1 words: %$zx = which one
        gand    %$zx, %$i, I(3)
        gshr    %$t, %$i, I(2)
        gmul    %$t, %$t, I(%1)
        jrep    kr, J(2)
        gadd    %$u, R(%$wb, kr, 1), %$t
        gmov    R(%$b, kr, 1), %$u
%endmacro
%macro SCALES16 0                       ; a scale for every 16 weights: which ones hold for this step
        gcmp    LT, %$ok, %$k, I(4)
        gsel    R(%$d, kr, 1), %$ok, R(%$da, kr, 1), R(%$db, kr, 1)
        gsel    R(%$e, kr, 1), %$ok, R(%$ea, kr, 1), R(%$eb, kr, 1)
%endmacro
%macro MINS16 0
        gsel    R(%$m, kr, 1), %$ok, R(%$ma, kr, 1), R(%$mb, kr, 1)
        gsel    R(%$n, kr, 1), %$ok, R(%$na, kr, 1), R(%$nb, kr, 1)
%endmacro
%macro NIBBLES 0                        ; the bytes of the four weights of the first half, of the second: the steps 0-3
        TAKE    %$y, 0                  ;   take the lower halves of the bytes of four words, 4-7 the upper ones
        TAKE    %$y+1, 4
        gshr    %$y, %$y, %$k
        gand    %$y, %$y, %$y+15
        gshr    %$y+1, %$y+1, %$k
        gand    %$y+1, %$y+1, %$y+15
%endmacro
%macro NIBBLES2 0                       ; the same with both in one word
        TAKE    %$y+2, 0
        gand    %$y, %$y+2, %$y+15
        gshr    %$y+1, %$y+2, I(4)
        gand    %$y+1, %$y+1, %$y+15
%endmacro
%macro UPPER 3                          ; more bits for them: %1 = their word, already shifted; %2 = how many for each, of
        gand    %$y+3, %1, %$y+14       ;   which %$y+14 has the mask; they go to bit %3
        gshl    %$y+3, %$y+3, I(%3)
        gor     %$y, %$y, %$y+3
        gshr    %$y+4, %1, I(%2)
        gand    %$y+3, %$y+4, %$y+14
        gshl    %$y+3, %$y+3, I(%3)
        gor     %$y+1, %$y+1, %$y+3
%endmacro

part_q4_k:
        BLOCK_SCALES 36
        gmad    %$zx, %$k, I(8), I(4)     ; the words of this quarter, in the block
        gint    %$y+15, 0x0F0F0F0F
        STEPS
        gadd    %$o, %$zx, %$k
        jrep    kr, J(2)
        FOUR    0, %$o
        jend
        STEP    1
        NIBBLES2
        BYTES   0
        ADD_X8  1
        STEPS_END

part_q5_k:
        BLOCK_SCALES 44
        gmad    %$zx, %$k, I(8), I(12)
        gshl    %$zw, %$k, I(1)           ; which bits of the bytes from word 4 on
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+14, 0x01010101
        STEPS
        gadd    %$o, %$zx, %$k
        gadd    %$y+5, %$k, I(4)
        jrep    kr, J(2)
        FOUR    0, %$o
        FOUR    4, %$y+5
        jend
        STEP    1
        NIBBLES2
        TAKE    %$y+2, 4
        gshr    %$y+2, %$y+2, %$zw
        UPPER   %$y+2, 1, 4
        BYTES   0
        ADD_X8  1
        STEPS_END

; words of a block: 0-31 lower 4 bits, 32-47 upper 2 bits, 48-51 scales, 52 what they are multiplied with
part_q6_k:
        QUARTER_AT 53
        gadd    %$zw, %$zx, I(48)
        BLOCK_WORD    %$y, %$zw
        BLOCK_WORD    %$y+1, I(52)
        gun     HALF, %$y+1, %$y+1
        gsbits  %$y+2, %$y, I(0), I(8)
        gun     ITOF, %$y+2, %$y+2
        gmul    R(%$da, kr, 1), %$y+2, %$y+1
        gsbits  %$y+2, %$y, I(8), I(8)
        gun     ITOF, %$y+2, %$y+2
        gmul    R(%$db, kr, 1), %$y+2, %$y+1
        gsbits  %$y+2, %$y, I(16), I(8)
        gun     ITOF, %$y+2, %$y+2
        gmul    R(%$ea, kr, 1), %$y+2, %$y+1
        gsbits  %$y+2, %$y, I(24), I(8)
        gun     ITOF, %$y+2, %$y+2
        gmul    R(%$eb, kr, 1), %$y+2, %$y+1
        jend
        gshr    %$o, %$zx, I(1)
        gshl    %$o, %$o, I(3)          ; words of the upper bits
        gand    %$zw, %$zx, I(1)
        gshl    %$zw, %$zw, I(2)
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+14, 0x03030303
        gfloat  %$y+13, 32.0
        gshl    %$zx, %$o, I(1)           ; words of the lower ones
        STEPS
        gadd    %$y+4, %$zx, %$k
        gadd    %$y+5, %$y+4, I(8)
        gadd    %$y+6, %$o, %$k
        gadd    %$y+6, %$y+6, I(32)
        jrep    kr, J(2)
        SCALES16
        gmul    R(%$m, kr, 1), R(%$d, kr, 1), %$y+13
        gmul    R(%$n, kr, 1), R(%$e, kr, 1), %$y+13
        FOUR    0, %$y+4
        FOUR    4, %$y+5
        FOUR    8, %$y+6
        jend
        STEP    1
        TAKE    %$y, 0
        TAKE    %$y+1, 4
        TAKE    %$y+2, 8
        gshr    %$y, %$y, %$zw
        gand    %$y, %$y, %$y+15
        gshr    %$y+1, %$y+1, %$zw
        gand    %$y+1, %$y+1, %$y+15
        gshr    %$y+2, %$y+2, %$zw
        UPPER   %$y+2, 2, 4
        BYTES   0
        ADD_X8  1
        STEPS_END

; words of a block: 0-7 upper bit, 8-23 lower 2 bits, 24-26 scales, 27 what they are multiplied with
part_q3_k:
        QUARTER_AT 28
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+14, 0x03030303
        gand    %$zw, %$zx, I(1)
        gadd    %$zw, %$zw, I(24)
        BLOCK_WORD    %$y, %$zw
        gshr    %$zw, %$zx, I(1)
        gshl    %$zw, %$zw, I(2)
        gshr    %$y, %$y, %$zw
        gand    %$y, %$y, %$y+15
        BLOCK_WORD    %$y+1, I(26)
        gshl    %$zw, %$zx, I(1)
        gshr    %$y+1, %$y+1, %$zw
        gand    %$y+1, %$y+1, %$y+14
        gshl    %$y+1, %$y+1, I(4)
        gor     %$y, %$y, %$y+1
        BLOCK_WORD    %$y+1, I(27)
        gun     HALF, %$y+1, %$y+1
  %assign Q3 0
  %rep 4
        gubits  %$y+2+Q3, %$y, I(Q3*8), I(8)
        gsub    %$y+2+Q3, %$y+2+Q3, I(32)
        gun     ITOF, %$y+2+Q3, %$y+2+Q3
    %assign Q3 Q3+1
  %endrep
        gmul    R(%$da, kr, 1), %$y+2, %$y+1
        gmul    R(%$db, kr, 1), %$y+3, %$y+1
        gmul    R(%$ea, kr, 1), %$y+4, %$y+1
        gmul    R(%$eb, kr, 1), %$y+5, %$y+1
        jend
        gshl    %$o, %$zx, I(1)          ; which of the upper bits
        gand    %$zw, %$zx, I(1)
        gshl    %$zw, %$zw, I(2)          ;   and of the lower ones,
        gshr    %$zx, %$zx, I(1)
        gmad    %$zx, %$zx, I(8), I(8)    ;   in which words
        gint    %$y+14, 0x01010101
        gfloat  %$y+12, 4.0
        STEPS
        gadd    %$y+4, %$zx, %$k
        jrep    kr, J(2)
        SCALES16
        gmul    R(%$m, kr, 1), R(%$d, kr, 1), %$y+12
        gmul    R(%$n, kr, 1), R(%$e, kr, 1), %$y+12
        FOUR    0, %$y+4
        FOUR    4, %$k
        jend
        gint    %$y+11, 0x03030303
        STEP    1
        TAKE    %$y+2, 0
        gshr    %$y+2, %$y+2, %$zw
        gand    %$y, %$y+2, %$y+11
        gshr    %$y+2, %$y+2, I(2)
        gand    %$y+1, %$y+2, %$y+11
        TAKE    %$y+2, 4
        gshr    %$y+2, %$y+2, %$o
        UPPER   %$y+2, 1, 2
        BYTES   0
        ADD_X8  1
        STEPS_END

; words of a block: 0-3 scales and what is subtracted, 4-19 weights, 20 the two that those are multiplied with
part_q2_k:
        QUARTER_AT 21
        BLOCK_WORD    %$y, %$zx
        BLOCK_WORD    %$y+1, I(20)
        gun     HALF, %$y+2, %$y+1
        gun     HALFHI, %$y+3, %$y+1
  %assign Q2 0
  %rep 4
        gubits  %$y+4+Q2, %$y, I(Q2*8), I(4)
        gun     UTOF, %$y+4+Q2, %$y+4+Q2
        gmul    %$y+4+Q2, %$y+4+Q2, %$y+2
        gubits  %$y+8+Q2, %$y, I(Q2*8+4), I(4)
        gun     UTOF, %$y+8+Q2, %$y+8+Q2
        gmul    %$y+8+Q2, %$y+8+Q2, %$y+3
    %assign Q2 Q2+1
  %endrep
        gmov    R(%$da, kr, 1), %$y+4
        gmov    R(%$db, kr, 1), %$y+5
        gmov    R(%$ea, kr, 1), %$y+6
        gmov    R(%$eb, kr, 1), %$y+7
        gmov    R(%$ma, kr, 1), %$y+8
        gmov    R(%$mb, kr, 1), %$y+9
        gmov    R(%$na, kr, 1), %$y+10
        gmov    R(%$nb, kr, 1), %$y+11
        jend
        gand    %$zw, %$zx, I(1)
        gshl    %$zw, %$zw, I(2)
        gshr    %$zx, %$zx, I(1)
        gmad    %$zx, %$zx, I(8), I(4)
        gint    %$y+14, 0x03030303
        STEPS
        gadd    %$y+4, %$zx, %$k
        jrep    kr, J(2)
        SCALES16
        MINS16
        FOUR    0, %$y+4
        jend
        STEP    1
        TAKE    %$y+2, 0
        gshr    %$y+2, %$y+2, %$zw
        gand    %$y, %$y+2, %$y+14
        gshr    %$y+2, %$y+2, I(2)
        gand    %$y+1, %$y+2, %$y+14
        BYTES   0
        ADD_X8  1
        STEPS_END

; Kinds with blocks of 32 weights: two of them are an item.  Word 0 has both scales, then come the weights
%macro TWO_SCALES 0
        gld     %$y, PTR(0), %$u
        gun     HALF, %$y+1, %$y
        gmov    R(%$d, kr, 1), %$y+1
        gun     HALFHI, %$y+1, %$y
        gmov    R(%$e, kr, 1), %$y+1
%endmacro
%macro BELOW_ZERO 1                     ; numbers begin at -%1
        gfloat  %$y+2, %1
        gmul    R(%$m, kr, 1), R(%$d, kr, 1), %$y+2
        gmul    R(%$n, kr, 1), R(%$e, kr, 1), %$y+2
%endmacro
%macro SCALES_AND_FIRSTS 0              ; word 0: scale of the first and what is added; word 1: the same of the second
        gld     %$y, PTR(0), %$u
        gun     HALF, %$y+1, %$y
        gmov    R(%$d, kr, 1), %$y+1
        gun     HALFHI, %$y+1, %$y
        gun     NEG, %$y+1, %$y+1
        gmov    R(%$m, kr, 1), %$y+1
        gadd    %$v, %$u, I(1)
        gld     %$y, PTR(0), %$v
        gun     HALF, %$y+1, %$y
        gmov    R(%$e, kr, 1), %$y+1
        gun     HALFHI, %$y+1, %$y
        gun     NEG, %$y+1, %$y+1
        gmov    R(%$n, kr, 1), %$y+1
%endmacro
%macro FIFTH_BIT 2                      ; to the bytes of %2, from number %1 of %$w: four bits, from (%$k + step) * 4 on
        jset    kx, J(kr), I(16), I(%1)
        jset    38, J(kj), I(4), I(0)
        gshl    %$v, %$k, I(2)
        gadd    %$v, %$v, J(38)
        gshr    %$y+2, R(%$w, kx, 1), %$v
        gand    %$y+2, %$y+2, I(15)
        gmul    %$y+2, %$y+2, %$y+13    ; one for each byte
        gand    %$y+2, %$y+2, %$y+14
        gshl    %$y+2, %$y+2, I(4)
        gor     %2, %2, %$y+2
%endmacro
%macro ONE 2                            ; word %2 of the block goes to %$w[row*16 + %1]
        BLOCK_WORD %$y, I(%2)
        jset    kx, J(kr), I(16), I(%1)
        gmov    R(%$w, kx, 1), %$y
%endmacro

part_q8_0:                              ; 1 + 16 words
        BLOCK_AT 17
        TWO_SCALES
        jend
        STEPS
        gadd    %$y+4, %$k, I(1)
        gadd    %$y+5, %$k, I(9)
        jrep    kr, J(2)
        FOUR    0, %$y+4
        FOUR    4, %$y+5
        jend
        STEP
        TAKE    %$y, 0
        TAKE    %$y+1, 4
        BYTES   1
        ADD_X8  0
        STEPS_END

part_q4_0:                              ; 1 + 8
        BLOCK_AT 9
        TWO_SCALES
        BELOW_ZERO 8.0
        FOUR    0, I(1)
        FOUR    4, I(5)
        jend
        gint    %$y+15, 0x0F0F0F0F
        STEPS
        STEP    1
        NIBBLES
        BYTES   0
        ADD_X8  1
        STEPS_END

part_q4_1:                              ; 2 + 8
        BLOCK_AT 10
        SCALES_AND_FIRSTS
        FOUR    0, I(2)
        FOUR    4, I(6)
        jend
        gint    %$y+15, 0x0F0F0F0F
        STEPS
        STEP    1
        NIBBLES
        BYTES   0
        ADD_X8  1
        STEPS_END

part_q5_0:                              ; 1 + 5 + 5: the fifth bits, then the others
        BLOCK_AT 11
        TWO_SCALES
        BELOW_ZERO 16.0
        FOUR    0, I(2)
        FOUR    4, I(7)
        ONE     8, 1
        ONE     9, 6
        jend
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+14, 0x01010101
        gint    %$y+13, 0x00204081
        STEPS
        STEP    1
        NIBBLES
        FIFTH_BIT 8, %$y
        FIFTH_BIT 9, %$y+1
        BYTES   0
        ADD_X8  1
        STEPS_END

part_q5_1:                              ; 2 + 5 + 5
        BLOCK_AT 12
        SCALES_AND_FIRSTS
        FOUR    0, I(3)
        FOUR    4, I(8)
        ONE     8, 2
        ONE     9, 7
        jend
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+14, 0x01010101
        gint    %$y+13, 0x00204081
        STEPS
        STEP    1
        NIBBLES
        FIFTH_BIT 8, %$y
        FIFTH_BIT 9, %$y+1
        BYTES   0
        ADD_X8  1
        STEPS_END

; 4 bits that stand for numbers from a table
%macro IQ4_TABLE 0
        gint    %$sx, 0xBFAD9881        ; -127 -104 -83 -65
        gint    %$sx+1, 0xF6EADDCF      ;  -49  -35 -22 -10
        gint    %$sx+2, 0x26190D01      ;    1   13  25  38
        gint    %$sx+3, 0x71594535      ;   53   69  89 113
%endmacro
%macro IQ4_NUMBERS 0                    ; %$q[0..7] of the bytes
        jrep    kw, I(4)
        jset    kx, J(kw), I(8), I(0)
        jset    38, J(kw), I(1), I(4)
        gubits  %$v, %$y, J(kx), I(8)
        IQ4_NUMBER
        gmov    R(%$q, kw, 1), %$v
        gubits  %$v, %$y+1, J(kx), I(8)
        IQ4_NUMBER
        gmov    R(%$q, 38, 1), %$v
        jend
%endmacro
%macro IQ4_NUMBER 0
        gand    %$y+4, %$v, I(4)
        gcmp    EQ, %$ok, %$y+4, I(0)
        gsel    %$y+5, %$ok, %$sx, %$sx+1
        gsel    %$y+6, %$ok, %$sx+2, %$sx+3
        gcmp    LT, %$ok, %$v, I(8)
        gsel    %$y+5, %$ok, %$y+5, %$y+6
        gand    %$y+4, %$v, I(3)
        gshl    %$y+4, %$y+4, I(3)
        gsbits  %$v, %$y+5, %$y+4, I(8)
        gun     ITOF, %$v, %$v
%endmacro

part_iq4_nl:                            ; like Q4_0
        BLOCK_AT 9
        TWO_SCALES
        FOUR    0, I(1)
        FOUR    4, I(5)
        jend
        gint    %$y+15, 0x0F0F0F0F
        IQ4_TABLE
        STEPS
        STEP
        NIBBLES
        IQ4_NUMBERS
        ADD_X8  0
        STEPS_END

; words of a block: 0 what the scales are multiplied with, and their upper bits; 1 their lower ones; 2-33 weights
part_iq4_xs:
        QUARTER_AT 34
        gld     %$y, PTR(0), %$u
        gun     HALF, %$y+1, %$y
        BLOCK_WORD    %$y+2, I(1)
  %assign IQ 0
  %rep 2
        gmad    %$zw, %$zx, I(8), I(IQ*4)
        gubits  %$y+3+IQ, %$y+2, %$zw, I(4)
        gmad    %$zw, %$zx, I(4), I(16+IQ*2)
        gubits  %$y+5, %$y, %$zw, I(2)
        gshl    %$y+5, %$y+5, I(4)
        gor     %$y+3+IQ, %$y+3+IQ, %$y+5
        gsub    %$y+3+IQ, %$y+3+IQ, I(32)
        gun     ITOF, %$y+3+IQ, %$y+3+IQ
        gmul    %$y+3+IQ, %$y+3+IQ, %$y+1
    %assign IQ IQ+1
  %endrep
        gmov    R(%$d, kr, 1), %$y+3
        gmov    R(%$e, kr, 1), %$y+4
        jend
        gint    %$y+15, 0x0F0F0F0F
        gmul    %$zx, %$zx, I(8)
        IQ4_TABLE
        gadd    %$o, %$zx, I(2)
        gadd    %$zx, %$zx, I(6)
        jrep    kr, J(2)
        FOUR    0, %$o
        FOUR    4, %$zx
        jend
        STEPS
        STEP
        NIBBLES
        IQ4_NUMBERS
        ADD_X8  0
        STEPS_END

%macro MXFP4_NUMBER 0                   ; 0 1 2 3 4 6 8 12 (halves), and the same below zero
        gand    %$y+4, %$v, I(7)
        gshl    %$y+4, %$y+4, I(2)
        gubits  %$y+4, %$y+12, %$y+4, I(4)
        gun     UTOF, %$y+4, %$y+4
        gun     NEG, %$y+5, %$y+4
        gcmp    LT, %$ok, %$v, I(8)
        gsel    %$v, %$ok, %$y+4, %$y+5
%endmacro
part_mxfp4:                             ; 1 + 8; the scales are powers of 2: their exponents, 8 bits each
        BLOCK_AT 9
        gld     %$y, PTR(0), %$u
        gubits  %$y+1, %$y, I(0), I(8)
        gshl    %$y+1, %$y+1, I(23)
        gun     ASF, %$y+2, %$y+1
        gmov    R(%$d, kr, 1), %$y+2
        gubits  %$y+1, %$y, I(8), I(8)
        gshl    %$y+1, %$y+1, I(23)
        gun     ASF, %$y+2, %$y+1
        gmov    R(%$e, kr, 1), %$y+2
        FOUR    0, I(1)
        FOUR    4, I(5)
        jend
        gint    %$y+15, 0x0F0F0F0F
        gint    %$y+12, 0xC8643210
        STEPS
        STEP
        NIBBLES
        jrep    kw, I(4)
        jset    kx, J(kw), I(8), I(0)
        jset    38, J(kw), I(1), I(4)
        gubits  %$v, %$y, J(kx), I(8)
        MXFP4_NUMBER
        gmov    R(%$q, kw, 1), %$v
        gubits  %$v, %$y+1, J(kx), I(8)
        MXFP4_NUMBER
        gmov    R(%$q, 38, 1), %$v
        jend
        ADD_X8  0
        STEPS_END

; ---- IQ1, IQ2 and IQ3: the weights are entries of tables (grids.asm) ----------
;
; A block goes over as in the file, with two empty bytes behind d (devices.asm), which puts what follows at whole
; words; IQ1_M needs none.  PTR(4) are the tables one after the other; here is where each begins, in words
GT_2XXS         equ 0
GT_2XS          equ 512
GT_2S           equ 1536
GT_1            equ 3584
GT_3XXS         equ 11776
GT_3S           equ 12032
GRID_WORDS      equ 12544

%macro IQ_PUT 2                            ; the word %2 of the block of row kr to %$w[row*16 + %1]
        BLOCK_WORD %$y, %2
        jset    kx, J(kr), I(16), I(%1)
        gmov    R(%$w, kx, 1), %$y
%endmacro
%macro IQ_AT_HAND 2                        ; %1 = that word
        jset    kx, J(kr), I(16), I(%2)
        gmov    %1, R(%$w, kx, 1)
%endmacro
%macro IQ_D_OF 2                           ; %1 = d of the block, the 16-bit float in its first word, times %2
        BLOCK_WORD %$y, I(0)
        gun     HALF, %$y+1, %$y
        gfloat  %$y+2, %2
        gmul    %1, %$y+1, %$y+2
%endmacro
%macro IQ_ODD 3+                        ; %3 = %1 * (2 * %2 + 1): the scales are odd numbers
        gmul    %$v, %2, I(2)
        gadd    %$v, %$v, I(1)
        gun     UTOF, %$v, %$v
        gmul    %3, %1, %$v
%endmacro
%macro IQ_STEP_AT 0                        ; %$y+2 = the step 0-7, +3 = its entry of eight weights, +4 = which half of it
        gadd    %$y+2, %$k, J(kj)
        gshr    %$y+3, %$y+2, I(1)
        gand    %$y+4, %$y+2, I(1)
%endmacro
%macro IQ_PARITY 1                         ; seven signs get an eighth that makes their number even
        gshr    %$y+10, %1, I(4)
        gxor    %$y+10, %$y+10, %1
        gshr    %$y+11, %$y+10, I(2)
        gxor    %$y+10, %$y+10, %$y+11
        gshr    %$y+11, %$y+10, I(1)
        gxor    %$y+10, %$y+10, %$y+11
        gshl    %$y+10, %$y+10, I(7)
        gand    %$y+10, %$y+10, I(128)
        gor     %1, %1, %$y+10
%endmacro
%macro IQ_SIGNED 3                         ; %1 = the signs of eight weights, %2 = four of them as bytes (the half %$y+4);
        gmul    %$y+10, %$y+4, I(4)     ;   %3 = those with their signs
        gubits  %$y+10, %1, %$y+10, I(4)
        gmul    %$y+10, %$y+10, %$y+14  ; bit n to byte n
        gand    %$y+10, %$y+10, %$y+15
        gmul    %$y+11, %$y+10, I(255)
        gxor    %3, %2, %$y+11
        gadd    %3, %3, %$y+10
%endmacro
%macro IQ_SPREAD 0                         ; what IQ_SIGNED needs
        gint    %$y+14, 0x00204081
        gint    %$y+15, 0x01010101
%endmacro
%macro IQ_HALF_OF_ENTRY 3                  ; %1 = the four weights of the half %$y+4 of entry %2 in the table at %3
        gshl    %$y+12, %2, I(1)
        gadd    %$y+12, %$y+12, %$y+4
        gadd    %$y+12, %$y+12, I(%3)
        gld     %1, PTR(4), %$y+12
%endmacro
%macro IQ_SCALES4 2                        ; sixteen scales of 4 bits from word %1 on: the four of quarter %$zx, to
        gshr    %$y+3, %$zx, I(1)       ;   %$da, %$db, %$ea and %$eb.  %2 = d
        gadd    %$y+3, %$y+3, I(%1)
        BLOCK_WORD %$y+4, %$y+3
        gand    %$y+5, %$zx, I(1)
        gshl    %$y+5, %$y+5, I(4)
        gubits  %$y+6, %$y+4, %$y+5, I(4)
        IQ_ODD     %2, %$y+6, R(%$da, kr, 1)
        gadd    %$y+7, %$y+5, I(4)
        gubits  %$y+6, %$y+4, %$y+7, I(4)
        IQ_ODD     %2, %$y+6, R(%$db, kr, 1)
        gadd    %$y+7, %$y+5, I(8)
        gubits  %$y+6, %$y+4, %$y+7, I(4)
        IQ_ODD     %2, %$y+6, R(%$ea, kr, 1)
        gadd    %$y+7, %$y+5, I(12)
        gubits  %$y+6, %$y+4, %$y+7, I(4)
        IQ_ODD     %2, %$y+6, R(%$eb, kr, 1)
%endmacro

part_iq2_xxs:                           ; d, 8 x (the numbers of four entries; 4 x 7 signs and a scale of 4 bits)
        QUARTER_AT 17
        gshl    %$zw, %$zx, I(2)        ; four words for the two units of a quarter
        gadd    %$zw, %$zw, I(1)
        FOUR    0, %$zw
        IQ_D_OF    %$y+3, 0.125
        IQ_AT_HAND %$y+4, 1
        gshr    %$y+4, %$y+4, I(28)
        IQ_ODD  %$y+3, %$y+4, R(%$d, kr, 1)
        IQ_AT_HAND %$y+4, 3
        gshr    %$y+4, %$y+4, I(28)
        IQ_ODD  %$y+3, %$y+4, R(%$e, kr, 1)
        jend
        IQ_SPREAD
        STEPS
        STEP
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, H*2              ; the numbers of the entries,
        IQ_AT_HAND %$y+7, H*2+1            ;   and the signs
        gmul    %$y+6, %$y+3, I(8)
        gubits  %$y+6, %$y+5, %$y+6, I(8)
        gmul    %$y+8, %$y+3, I(7)
        gubits  %$y+7, %$y+7, %$y+8, I(7)
        IQ_PARITY  %$y+7
        IQ_HALF_OF_ENTRY %$y+9, %$y+6, GT_2XXS
        IQ_SIGNED  %$y+7, %$y+9, %$y+H
    %assign H H+1
  %endrep
        BYTES   1
        ADD_X8  0
        STEPS_END

part_iq2_xs:                            ; d, 32 x (the number of an entry in 9 bits, 7 signs), 16 scales of 4 bits
        QUARTER_AT 19
        gshl    %$zw, %$zx, I(2)
        gadd    %$zw, %$zw, I(1)
        FOUR    0, %$zw
        IQ_D_OF    %$y+8, 0.125
        IQ_SCALES4 17, %$y+8
        jend
        IQ_SPREAD
        STEPS
        jrep    kr, J(2)
        SCALES16
        jend
        STEP
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, H*2
        IQ_AT_HAND %$y+6, H*2+1
        gcmp    LT, %$ok, %$k, I(4)
        gsel    %$y+5, %$ok, %$y+5, %$y+6
        gand    %$y+6, %$y+3, I(1)
        gshl    %$y+6, %$y+6, I(4)
        gubits  %$y+5, %$y+5, %$y+6, I(16)
        gand    %$y+6, %$y+5, I(511)
        gshr    %$y+7, %$y+5, I(9)
        IQ_PARITY  %$y+7
        IQ_HALF_OF_ENTRY %$y+9, %$y+6, GT_2XS
        IQ_SIGNED  %$y+7, %$y+9, %$y+H
    %assign H H+1
  %endrep
        BYTES   1
        ADD_X8  0
        STEPS_END

part_iq2_s:                             ; d, 32 x 8 bits of numbers, 32 x 8 signs, 32 x 2 bits more, 16 scales
        QUARTER_AT 21
        gshl    %$zw, %$zx, I(1)
        gadd    %$y+8, %$zw, I(1)
        IQ_PUT     0, %$y+8
        gadd    %$y+8, %$zw, I(2)
        IQ_PUT     1, %$y+8
        gadd    %$y+8, %$zw, I(9)
        IQ_PUT     2, %$y+8
        gadd    %$y+8, %$zw, I(10)
        IQ_PUT     3, %$y+8
        gshr    %$y+8, %$zx, I(1)
        gadd    %$y+8, %$y+8, I(17)
        IQ_PUT     4, %$y+8
        IQ_D_OF    %$y+8, 0.125
        IQ_SCALES4 19, %$y+8
        jend
        gand    %$zw, %$zx, I(1)        ; where the bits of the quarter begin in their word
        gshl    %$zw, %$zw, I(4)
        IQ_SPREAD
        STEPS
        jrep    kr, J(2)
        SCALES16
        jend
        STEP
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, H
        gmul    %$y+8, %$y+3, I(8)
        gubits  %$y+6, %$y+5, %$y+8, I(8)
        IQ_AT_HAND %$y+5, H+2
        gubits  %$y+7, %$y+5, %$y+8, I(8)
        IQ_AT_HAND %$y+5, 4
        gshl    %$y+8, %$y+3, I(1)
        gadd    %$y+8, %$y+8, %$zw
        gadd    %$y+8, %$y+8, I(H*8)
        gubits  %$y+8, %$y+5, %$y+8, I(2)
        gshl    %$y+8, %$y+8, I(8)
        gor     %$y+6, %$y+6, %$y+8
        IQ_HALF_OF_ENTRY %$y+9, %$y+6, GT_2S
        IQ_SIGNED  %$y+7, %$y+9, %$y+H
    %assign H H+1
  %endrep
        BYTES   1
        ADD_X8  0
        STEPS_END

part_iq3_xxs:                           ; d, 8 x 8 numbers of entries of four weights, 8 x (4 x 7 signs and a scale)
        QUARTER_AT 25
        gshl    %$zw, %$zx, I(2)
        gadd    %$zw, %$zw, I(1)
        FOUR    0, %$zw
        gshl    %$y+8, %$zx, I(1)
        gadd    %$y+8, %$y+8, I(17)
        IQ_PUT     4, %$y+8
        gadd    %$y+8, %$y+8, I(1)
        IQ_PUT     5, %$y+8
        IQ_D_OF    %$y+3, 0.25
        IQ_AT_HAND %$y+4, 4
        gshr    %$y+4, %$y+4, I(28)
        IQ_ODD  %$y+3, %$y+4, R(%$d, kr, 1)
        IQ_AT_HAND %$y+4, 5
        gshr    %$y+4, %$y+4, I(28)
        IQ_ODD  %$y+3, %$y+4, R(%$e, kr, 1)
        jend
        IQ_SPREAD
        STEPS
        STEP
        IQ_STEP_AT                         ; (here the step is the entry, and +3 says which seven signs)
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, H*2
        IQ_AT_HAND %$y+6, H*2+1
        gcmp    LT, %$ok, %$k, I(4)
        gsel    %$y+5, %$ok, %$y+5, %$y+6
        gmul    %$y+6, J(kj), I(8)
        gubits  %$y+6, %$y+5, %$y+6, I(8)
        IQ_AT_HAND %$y+7, H+4
        gmul    %$y+8, %$y+3, I(7)
        gubits  %$y+7, %$y+7, %$y+8, I(7)
        IQ_PARITY  %$y+7
        gadd    %$y+12, %$y+6, I(GT_3XXS)
        gld     %$y+9, PTR(4), %$y+12
        IQ_SIGNED  %$y+7, %$y+9, %$y+H
    %assign H H+1
  %endrep
        BYTES   1
        ADD_X8  0
        STEPS_END

part_iq3_s:                             ; d, 8 x 8 numbers, 8 x 8 ninth bits, 8 x 32 signs, 8 scales of 4 bits
        QUARTER_AT 28
        gshl    %$zw, %$zx, I(2)
        gadd    %$zw, %$zw, I(1)
        FOUR    0, %$zw
        gshl    %$y+8, %$zx, I(1)
        gadd    %$y+8, %$y+8, I(19)
        IQ_PUT     4, %$y+8
        gadd    %$y+8, %$y+8, I(1)
        IQ_PUT     5, %$y+8
        gshr    %$y+8, %$zx, I(1)
        gadd    %$y+8, %$y+8, I(17)
        IQ_PUT     6, %$y+8
        IQ_D_OF    %$y+3, 1.0
        BLOCK_WORD %$y+4, I(27)
        gmul    %$y+5, %$zx, I(8)
        gubits  %$y+6, %$y+4, %$y+5, I(4)
        IQ_ODD  %$y+3, %$y+6, R(%$d, kr, 1)
        gadd    %$y+5, %$y+5, I(4)
        gubits  %$y+6, %$y+4, %$y+5, I(4)
        IQ_ODD  %$y+3, %$y+6, R(%$e, kr, 1)
        jend
        gand    %$zw, %$zx, I(1)
        gshl    %$zw, %$zw, I(4)
        IQ_SPREAD
        STEPS
        STEP
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, H*2
        IQ_AT_HAND %$y+6, H*2+1
        gcmp    LT, %$ok, %$k, I(4)
        gsel    %$y+5, %$ok, %$y+5, %$y+6
        gmul    %$y+6, J(kj), I(8)
        gubits  %$y+6, %$y+5, %$y+6, I(8)
        IQ_AT_HAND %$y+5, 6
        gadd    %$y+8, %$zw, %$y+2
        gadd    %$y+8, %$y+8, I(H*8)
        gubits  %$y+8, %$y+5, %$y+8, I(1)
        gshl    %$y+8, %$y+8, I(8)
        gor     %$y+6, %$y+6, %$y+8
        IQ_AT_HAND %$y+7, H+4
        gmul    %$y+8, %$y+3, I(8)
        gubits  %$y+7, %$y+7, %$y+8, I(8)
        gadd    %$y+12, %$y+6, I(GT_3S)
        gld     %$y+9, PTR(4), %$y+12
        IQ_SIGNED  %$y+7, %$y+9, %$y+H
    %assign H H+1
  %endrep
        BYTES   1
        ADD_X8  0
        STEPS_END

part_iq1_s:                             ; d, 32 x 8 bits of numbers, 8 x (4 x 3 bits more, a scale, which table)
        QUARTER_AT 13
        gshl    %$zw, %$zx, I(1)
        gadd    %$y+8, %$zw, I(1)
        IQ_PUT     0, %$y+8
        gadd    %$y+8, %$zw, I(2)
        IQ_PUT     1, %$y+8
        gadd    %$y+8, %$zx, I(9)
        IQ_PUT     2, %$y+8
        IQ_D_OF    %$y+3, 0.125
        IQ_AT_HAND %$y+4, 2
        gubits  %$y+5, %$y+4, I(12), I(3)
        IQ_ODD  %$y+3, %$y+5, R(%$d, kr, 1)
        gubits  %$y+5, %$y+4, I(28), I(3)
        IQ_ODD  %$y+3, %$y+5, R(%$e, kr, 1)
        gfloat  %$y+6, 9.0              ; the numbers of this table are all 9 too large
        gmul    R(%$m, kr, 1), R(%$d, kr, 1), %$y+6
        gmul    R(%$n, kr, 1), R(%$e, kr, 1), %$y+6
        jend
        STEPS
        STEP    1
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, 2
        gubits  %$y+5, %$y+5, I(H*16), I(16)
        IQ_AT_HAND %$y+6, H
        gmul    %$y+8, %$y+3, I(8)
        gubits  %$y+6, %$y+6, %$y+8, I(8)
        gmul    %$y+8, %$y+3, I(3)
        gubits  %$y+8, %$y+5, %$y+8, I(3)
        gshl    %$y+8, %$y+8, I(8)
        gor     %$y+6, %$y+6, %$y+8
        gshr    %$y+8, %$y+5, I(15)
        gshl    %$y+8, %$y+8, I(11)
        gor     %$y+6, %$y+6, %$y+8
        IQ_HALF_OF_ENTRY %$y+H, %$y+6, GT_1
    %assign H H+1
  %endrep
        BYTES   0
        ADD_X8  1
        STEPS_END

part_iq1_m:                             ; 32 x 8 bits of numbers, 32 x 4 bits more, 16 scales of 3 bits, and d in
        QUARTER_AT 14                   ;   what is left of their four halfwords
        gshl    %$zw, %$zx, I(1)
        IQ_PUT     0, %$zw
        gadd    %$y+8, %$zw, I(1)
        IQ_PUT     1, %$y+8
        gadd    %$y+8, %$zx, I(8)
        IQ_PUT     2, %$y+8
        BLOCK_WORD %$y+3, I(12)
        BLOCK_WORD %$y+4, I(13)
        gubits  %$y+5, %$y+3, I(12), I(4)
        gubits  %$y+6, %$y+3, I(28), I(4)
        gshl    %$y+6, %$y+6, I(4)
        gor     %$y+5, %$y+5, %$y+6
        gubits  %$y+6, %$y+4, I(12), I(4)
        gshl    %$y+6, %$y+6, I(8)
        gor     %$y+5, %$y+5, %$y+6
        gubits  %$y+6, %$y+4, I(28), I(4)
        gshl    %$y+6, %$y+6, I(12)
        gor     %$y+5, %$y+5, %$y+6
        gun     HALF, %$y+6, %$y+5
        gfloat  %$y+7, 0.125
        gmul    %$y+9, %$y+6, %$y+7     ; d
        gcmp    LT, %$ok, %$zx, I(2)
        gsel    %$y+3, %$ok, %$y+3, %$y+4
        gand    %$y+4, %$zx, I(1)
        gshl    %$y+4, %$y+4, I(4)      ; the four scales of the quarter
        gubits  %$y+5, %$y+3, %$y+4, I(3)
        IQ_ODD  %$y+9, %$y+5, R(%$da, kr, 1)
        gadd    %$y+6, %$y+4, I(3)
        gubits  %$y+5, %$y+3, %$y+6, I(3)
        IQ_ODD  %$y+9, %$y+5, R(%$db, kr, 1)
        gadd    %$y+6, %$y+4, I(6)
        gubits  %$y+5, %$y+3, %$y+6, I(3)
        IQ_ODD  %$y+9, %$y+5, R(%$ea, kr, 1)
        gadd    %$y+6, %$y+4, I(9)
        gubits  %$y+5, %$y+3, %$y+6, I(3)
        IQ_ODD  %$y+9, %$y+5, R(%$eb, kr, 1)
        gfloat  %$y+7, 9.0
        gmul    R(%$ma, kr, 1), R(%$da, kr, 1), %$y+7
        gmul    R(%$mb, kr, 1), R(%$db, kr, 1), %$y+7
        gmul    R(%$na, kr, 1), R(%$ea, kr, 1), %$y+7
        gmul    R(%$nb, kr, 1), R(%$eb, kr, 1), %$y+7
        jend
        STEPS
        jrep    kr, J(2)
        SCALES16
        MINS16
        jend
        STEP    1
        IQ_STEP_AT
  %assign H 0
  %rep 2
        IQ_AT_HAND %$y+5, 2
        gubits  %$y+5, %$y+5, I(H*16), I(16)
        IQ_AT_HAND %$y+6, H
        gmul    %$y+8, %$y+3, I(8)
        gubits  %$y+6, %$y+6, %$y+8, I(8)
        gshl    %$y+8, %$y+3, I(2)
        gubits  %$y+8, %$y+5, %$y+8, I(4)
        gshl    %$y+8, %$y+8, I(8)
        gor     %$y+6, %$y+6, %$y+8
        IQ_HALF_OF_ENTRY %$y+H, %$y+6, GT_1
    %assign H H+1
  %endrep
        BYTES   0
        ADD_X8  1
        STEPS_END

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

act_oai_g:                              ; and these change y, too
        gfloat  %$u, 7.0
        gbin    MIN, %$x, %$x, %$u
        gfloat  %$v, -7.0
        dw      G_CLAMP, %$y, %$y, %$v, %$u
        gfloat  %$u, 1.0
        gadd    %$y, %$y, %$u
        gfloat  %$v, 1.702
        gmul    %$g, %$x, %$v
        GSIGMOID %$g, %$g
        gmul    %$x, %$x, %$g
        gret
act_clamped_g:                          ; %$f = the limit
        GSIGMOID %$v, %$x
        gmul    %$x, %$x, %$v
        gbin    MIN, %$x, %$x, %$f
        gun     NEG, %$v, %$f
        dw      G_CLAMP, %$y, %$y, %$v, %$f
        gret
act_clamped_in_g:
        gbin    MIN, %$x, %$x, %$f
        GSIGMOID %$v, %$x
        gmul    %$x, %$x, %$v
        gun     NEG, %$v, %$f
        dw      G_CLAMP, %$y, %$y, %$v, %$f
        gret
act_softplus_g:                         ; log(1 + e^x)
        gun     ABS, %$u, %$x
        gun     NEG, %$u, %$u
        gun     EXP, %$u, %$u
        gfloat  %$v, 1.0
        gadd    %$u, %$u, %$v
        gun     LOG, %$u, %$u
        gfloat  %$v, 0.0
        gbin    MAX, %$x, %$x, %$v
        gadd    %$x, %$x, %$u
        gret
act_exp_g:
        gun     EXP, %$x, %$x
        gret
act_situ_g:                             ; f tanh(x/f) sigmoid(x), g tanh(y/g) (g = 0: y)
        GSIGMOID %$p, %$x
        gdiv    %$x, %$x, %$f
        gun     TANH, %$x, %$x
        gmul    %$x, %$x, %$f
        gmul    %$x, %$x, %$p
        gfloat  %$u, 0.0
        gcmp    EQ, %$ok, %$g, %$u
        gdiv    %$v, %$y, %$g
        gun     TANH, %$v, %$v
        gmul    %$v, %$v, %$g
        gsel    %$y, %$ok, %$y, %$v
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

; ---- what grows with the position ------------------------------------------------
; a *= ln(floor(position / length) + 1) * scale + 1, or with J(2) = 1: (1 + position / length) ^ scale
        GPROG   sh_grow, 2, 6           ; PTR: a, what changes with every batch
%define gw_n        PAR(0)
%define gw_a        PAR(1)
%define gw_first    PAR(2)              ; what is added to the position,
%define gw_len      PAR(3)
%define gw_scale    PAR(4)
%define gw_skip     PAR(5)              ;   and the token of the first column
        GREG    %$ok
        GREG    %$t
        GREG    %$x
        GREG    %$f
        GREG    %$one
        GREG    %$i
        gcmp    LT, %$ok, SELF_X, gw_n
        gif     %$ok
        gld     %$t, PTR(1), I(0)
        gadd    %$t, %$t, SELF_Y
        gadd    %$t, %$t, gw_skip
        gadd    %$t, %$t, gw_first
        gfloat  %$one, 1.0
        gun     ASF, %$f, gw_scale
        jwhen   J(2), EQ, I(1)
        gun     UTOF, %$x, %$t
        gun     UTOF, %$i, gw_len
        gdiv    %$x, %$x, %$i
        gadd    %$x, %$x, %$one
        gbin    POW, %$x, %$x, %$f
        jelse
        gdiv    %$t, %$t, gw_len
        gadd    %$t, %$t, I(1)
        gun     UTOF, %$x, %$t
        gun     LOG, %$x, %$x
        gmad    %$x, %$x, %$f, %$one
        jfi
        gmad    %$i, SELF_Y, gw_a, SELF_X
        gldf    %$f, PTR(0), %$i
        gmul    %$f, %$f, %$x
        gst     PTR(0), %$i, %$f
        gendif
        GEND

; ---- attention -------------------------------------------------------------------
; A group for every head and block of J(3) columns.  It goes through the cells of the cache in pieces of AT_CELLS:
; scores (J(2) = 1: from vectors of 4 numbers), softmax with the largest score so far, and what the values add.  J(4) = words of values that an
; invocation takes care of.  J(5) = 1: scores are held below a number.  J(6) = 1: the caches hold floats of 32 bits.
; J(7) = 1: every head has a score for nothing at all; 2: the window is a block that begins at a multiple of it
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
        GPROG   sh_attn, 6, 14          ; PTR: queries, keys, values, out, what changes with every batch, scores for nothing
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
%define an_end      PAR(12)             ; word offset in PTR(4) of per-token see_end (J(7) = 3)
        GREG    %$c0
        GREG    %$qb, 8                  ; where the queries of a column begin
        GREG    %$pos, 8
        GREG    %$end, 8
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
        GREG    %$qv, 64
        GREG    %$kv, 8
        GREG    %$kw4, 4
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
        jwhen   J(7), EQ, I(3)
        gadd    %$v, an_end, %$t
        gld     R(%$end, kc, 1), PTR(4), %$v
        jfi
        jwhen   J(7), EQ, I(1)
        gldf    %$t, PTR(5), GROUP_X
        gvar    R(%$m, kc, 1), %$t
        gfloat  %$t, 1.0
        jelse
        gvar    R(%$m, kc, 1), %$big
        gfloat  %$t, 0.0
        jfi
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
        jwhen   J(2), EQ, I(1)          ; 8 floats at a time
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$u, %$k, an_hk
        gbreakif %$u
        jrep    kc, J(3)
        gadd    %$u, R(%$qb, kc, 1), %$k
        gldf4   R(%$qv, kc, 8), PTR(0), %$u, I(16)
        gadd    %$u, %$u, I(4)
        jset    kx, J(kc), I(8), I(4)
        gldf4   R(%$qv, kx, 1), PTR(0), %$u, I(16)
        jend
        jrep    kr, I(AT_ROWS)
        jwhen   J(6), EQ, I(1)
        gadd    %$u, R(%$r, kr, 1), %$k
        gldf4   %$kv, PTR(1), %$u, I(16)
        gadd    %$u, %$u, I(4)
        gldf4   %$kv+4, PTR(1), %$u, I(16)
        jelse
        gshr    %$u, %$k, I(1)
        gadd    %$u, %$u, R(%$r, kr, 1)
        gld4    %$kw4, PTR(1), %$u, I(16)
        jrep    kw, I(4)
        gun     HALF, R(%$kv, kw, 2), R(%$kw4, kw, 1)
        jset    kx, J(kw), I(2), I(1)
        gun     HALFHI, R(%$kv, kx, 1), R(%$kw4, kw, 1)
        jend
        jfi
        jrep    kc, J(3)
        gfloat  %$d, 0.0
        jrep    kw, I(8)
        jset    kx, J(kc), I(8), J(kw)
        gmad    %$d, R(%$kv, kw, 1), R(%$qv, kx, 1), %$d
        jend
        jset    ks, J(kr), J(3), J(kc)
        gadd    R(%$s, ks, 1), R(%$s, ks, 1), %$d
        jend
        jend
        gadd    %$k, %$k, I(8)
        gendloop
        jelse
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
        jfi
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
        jwhen   J(7), EQ, I(3)
        gcmp    LE, %$see, %$ago, R(%$end, kc, 1)
        jelse
        gcmp    LE, %$see, %$ago, R(%$pos, kc, 1)
        jfi
        gand    %$see, %$see, %$ok
        jwhen   J(7), EQ, I(2)
        gdiv    %$u, R(%$pos, kc, 1), an_window
        gmul    %$u, %$u, an_window
        gcmp    GE, %$v, %$ago, %$u
        jelse
        gadd    %$u, %$ago, an_window
        gcmp    GT, %$v, %$u, R(%$pos, kc, 1)
        gcmp    EQ, %$u, an_window, I(0)
        gor     %$v, %$v, %$u
        jfi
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

; The same with the matrix units of a device, for many columns.  A group for a head and 64 columns takes FA_CELLS cells
; after the other: scores = keys * queries, a softmax with the largest score so far, results += weights * values, 64 floats
; of a head at a time.  J(3) = how often there are 64 in a key, J(4) = in a value; J(5) - J(7) as before; J(10) = J(22) / 2.
; Memory of the group: scores (cell, column), then for every column J(17) times the factor for what was there before
FA_CELLS        equ 32
FA_MORE         equ FA_CELLS*64
fa_t            equ 40                  ; which 64 floats
        GPROG   sh_attn_tiles, 6, 14
        GREG    %$c0
        GREG    %$col
        GREG    %$pos
        GREG    %$end
        GREG    %$m
        GREG    %$mn
        GREG    %$l
        GREG    %$last
        GREG    %$kb
        GREG    %$vb
        GREG    %$qb
        GREG    %$kw                     ; words of a key, of a value
        GREG    %$vw
        GREG    %$big
        GREG    %$zero
        GREG    %$base
        GREG    %$t
        GREG    %$u
        GREG    %$v
        GREG    %$w
        GREG    %$d
        GREG    %$ok
        GREG    %$see
        GREG    %$ago
        GREG    %$k
        GREG    %$s
        GREG    %$x, 8
        GREG    %$y, 4
        GREG    %$cell
        GREG    %$half
        GREG    %$scale
; 32 floats of a cell: %1 = the cache, %2 = where the head begins, %3 = words of a cell, %4 = floats of a cell.  The number
; w of them goes to array %5, at cell + w * TILE or cell * TILE + w (%6 = 1)
%macro FA_LOAD 6
        gadd    %$t, %$base, %$cell
        gsub    %$u, an_cells, I(1)
        gbin    MIN, %$t, %$t, %$u
        gmad    %$w, %$t, %3, %2
        jrep    41, I(4)
        jset    42, J(fa_t), I(64), I(0)
        jset    43, J(41), I(8), J(42)
        gshl    %$t, %$half, I(5)
        gadd    %$t, %$t, J(43)          ; the first of eight floats
        gcmp    LT, %$see, %$t, %4
        gsel    %$u, %$see, %$t, I(0)
        jwhen   J(6), EQ, I(1)
        gadd    %$u, %$u, %$w
        gldf4   %$x, %1, %$u, I(16)
        gadd    %$u, %$u, I(4)
        gldf4   %$x+4, %1, %$u, I(16)
        jelse
        gshr    %$u, %$u, I(1)
        gadd    %$u, %$u, %$w
        gld4    %$y, %1, %$u, I(16)
        jrep    44, I(4)
        gun     HALF, R(%$x, 44, 2), R(%$y, 44, 1)
        jset    45, J(44), I(2), I(1)
        gun     HALFHI, R(%$x, 45, 1), R(%$y, 44, 1)
        jend
        jfi
        gsub    %$t, %$t, J(42)
        jrep    44, I(8)
        gsel    %$v, %$see, R(%$x, 44, 1), %$zero
        gadd    %$u, %$t, J(44)
  %if %6
        gmad    %$u, %$cell, J(20), %$u
  %else
        gmad    %$u, %$u, J(20), %$cell
  %endif
        ghsst   %5, %$u, %$v
        jend
        jend
%endmacro
        gmul    %$c0, GROUP_Y, J(0)
        gdiv    %$t, GROUP_X, an_share
        gmul    %$t, %$t, an_ring
        gshr    %$kw, an_hk, I(1)
        gshr    %$vw, an_hv, I(1)
        gshl    %$kw, %$kw, J(6)
        gshl    %$vw, %$vw, J(6)
        gmul    %$kb, %$t, %$kw
        gmul    %$vb, %$t, %$vw
        gld     %$u, PTR(4), I(0)
        gld     %$t, PTR(4), I(1)
        gadd    %$last, %$u, %$t
        gsub    %$last, %$last, I(1)
        gfloat  %$big, -1.0e30
        gfloat  %$zero, 0.0
        gun     ASF, %$scale, an_scale
        gshr    %$cell, IN_X, I(1)
        gand    %$half, IN_X, I(1)
        gadd    %$t, %$c0, IN_X
        gsub    %$v, an_cols, I(1)
        gbin    MIN, %$col, %$t, %$v
        gmul    %$v, %$col, an_q
        gmad    %$qb, GROUP_X, an_hk, %$v
        gadd    %$t, %$col, an_first
        gadd    %$pos, %$u, %$t
        jwhen   J(7), EQ, I(3)
        gadd    %$v, an_end, %$t
        gld     %$end, PTR(4), %$v
        jfi
        jwhen   J(7), EQ, I(1)
        gldf    %$t, PTR(5), GROUP_X
        gvar    %$m, %$t
        gfloat  %$t, 1.0
        gvar    %$l, %$t
        jelse
        gvar    %$m, %$big
        gvar    %$l, %$zero
        jfi
        jset    41, J(4), J(19), I(0)
        jrep    40, J(41)
        gczero  J(40)
        jend
        gvar    %$base, I(0)
        gloop
        gcmp    GE, %$t, %$base, an_cells
        gbreakif %$t
        ; scores: the sums behind those of the results
        jset    29, I(64), I(1), I(0)
        jset    46, J(4), J(19), I(0)
        jset    47, J(10), J(23), I(0)
        jrep    48, J(47)
        jset    49, J(48), I(1), J(46)
        gczero  J(49)
        jend
        jrep    fa_t, J(3)
        FA_LOAD PTR(1), %$kb, %$kw, an_hk, I(0), 1
        jset    42, J(fa_t), I(64), I(0)
        gmul    %$w, IN_X, J(20)
        jrep    41, I(16)
        jset    43, J(41), I(4), J(42)
        gmov    %$t, J(43)
        gcmp    LT, %$see, %$t, an_hk
        gsel    %$u, %$see, %$t, I(0)
        gadd    %$u, %$u, %$qb
        gldf4   %$x, PTR(0), %$u, I(16)
        jset    43, J(41), I(4), I(0)
        jrep    44, I(4)
        gadd    %$u, %$w, J(43)
        gadd    %$u, %$u, J(44)
        ghsst   I(1), %$u, R(%$x, 44, 1)
        jend
        jend
        gbarrier
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(64)
        gbreakif %$ok
        jrep    47, J(10)
        jset    48, J(47), J(16), I(0)
        jset    48, J(48), J(20), I(0)
        gadd    %$t, %$k, J(48)
        gcloada J(47), %$t
        jend
        jrep    49, J(23)
        gmad    %$t, SUB_N, J(23), J(49)
        gmul    %$t, %$t, J(17)
        gmad    %$t, %$t, J(20), %$k
        gcloadb %$t
        jrep    47, J(10)
        jset    48, J(49), J(10), J(47)
        jset    48, J(48), I(1), J(46)
        gcmul   J(48), J(47)
        gctake  J(48)
        jend
        jend
        gadd    %$k, %$k, J(18)
        gendloop
        gbarrier
        jend
        jrep    49, J(23)
        gmad    %$t, SUB_N, J(23), J(49)
        gmul    %$t, %$t, J(17)
        jrep    47, J(10)
        jset    48, J(49), J(10), J(47)
        jset    48, J(48), I(1), J(46)
        jset    45, J(47), J(16), I(0)
        jset    45, J(45), I(64), I(0)
        gadd    %$u, %$t, J(45)
        gcstage J(48), %$u
        jend
        jend
        gbarrier
        ; the largest one of my column
        gvar    %$mn, %$m
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(FA_CELLS)
        gbreakif %$ok
        gmad    %$w, %$k, I(64), IN_X
        gsld    %$s, %$w
        gmul    %$s, %$s, %$scale
        jwhen   J(5), EQ, I(1)
        gun     ASF, %$v, an_cap
        gdiv    %$s, %$s, %$v
        gun     TANH, %$s, %$s
        gmul    %$s, %$s, %$v
        jfi
        gadd    %$u, %$base, %$k
        gcmp    LT, %$ok, %$u, an_cells
        gadd    %$v, %$last, an_ring     ; how many tokens ago was this cell written?
        gsub    %$v, %$v, %$u
        gmod    %$ago, %$v, an_ring
        gcmp    LE, %$see, %$ago, %$last
        gand    %$ok, %$ok, %$see
        gsub    %$ago, %$last, %$ago
        jwhen   J(7), EQ, I(3)
        gcmp    LE, %$see, %$ago, %$end
        jelse
        gcmp    LE, %$see, %$ago, %$pos
        jfi
        gand    %$see, %$see, %$ok
        jwhen   J(7), EQ, I(2)
        gdiv    %$u, %$pos, an_window
        gmul    %$u, %$u, an_window
        gcmp    GE, %$v, %$ago, %$u
        jelse
        gadd    %$u, %$ago, an_window
        gcmp    GT, %$v, %$u, %$pos
        gcmp    EQ, %$u, an_window, I(0)
        gor     %$v, %$v, %$u
        jfi
        gand    %$see, %$see, %$v
        gsel    %$s, %$see, %$s, %$big
        gsst    %$w, %$s
        gbin    MAX, %$mn, %$mn, %$s
        gadd    %$k, %$k, I(1)
        gendloop
        ; the weights, and what those before count now
        gsub    %$d, %$m, %$mn
        gun     EXP, %$d, %$d
        gmul    %$l, %$l, %$d
        gmov    %$m, %$mn
        gmul    %$t, IN_X, J(17)
        gadd    %$t, %$t, I(FA_MORE)
        jrep    44, J(17)
        gadd    %$u, %$t, J(44)
        gsst    %$u, %$d
        jend
        gfloat  %$d, -1.0e29
        gmov    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(FA_CELLS)
        gbreakif %$ok
        gmad    %$w, %$k, I(64), IN_X
        gsld    %$s, %$w
        gcmp    GT, %$see, %$s, %$d
        gsub    %$s, %$s, %$mn
        gun     EXP, %$s, %$s
        gsel    %$s, %$see, %$s, %$zero
        gadd    %$l, %$l, %$s
        gmad    %$w, IN_X, J(20), %$k
        ghsst   I(0), %$w, %$s
        gadd    %$k, %$k, I(1)
        gendloop
        jrep    fa_t, J(4)
        FA_LOAD PTR(2), %$vb, %$vw, an_hv, I(1), 0
        gbarrier
        jwhen   J(fa_t), EQ, I(0)
        jrep    47, J(22)
        jset    48, J(47), J(16), I(0)
        jset    48, J(48), J(17), I(FA_MORE)
        gcfactor J(48)
        jrep    49, J(4)
        jrep    45, J(23)
        jset    48, J(49), J(23), J(45)
        jset    48, J(48), J(22), J(47)
        gcscale J(48)
        jend
        jend
        jend
        jfi
        gmov    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, I(FA_CELLS)
        gbreakif %$ok
        jrep    47, J(22)
        jset    48, J(47), J(16), I(0)
        jset    48, J(48), J(20), I(0)
        gadd    %$t, %$k, J(48)
        gcloada J(47), %$t
        jend
        jrep    49, J(23)
        gmad    %$t, SUB_N, J(23), J(49)
        gmul    %$t, %$t, J(17)
        gmad    %$t, %$t, J(20), %$k
        gcloadb %$t
        jrep    47, J(22)
        jset    48, J(fa_t), J(23), J(49)
        jset    48, J(48), J(22), J(47)
        gcmul   J(48), J(47)
        jend
        jend
        gadd    %$k, %$k, J(18)
        gendloop
        jrep    40+9, J(19)
        jset    48, J(fa_t), J(19), J(49)
        gctake  J(48)
        jend
        gbarrier
        jend
        gadd    %$base, %$base, I(FA_CELLS)
        gendloop
        ; done: my column says what its results are divided by
        gmul    %$t, IN_X, J(17)
        gadd    %$t, %$t, I(FA_MORE)
        gsst    %$t, %$l
        gbarrier
        jset    29, J(17), I(1), I(0)
        jrep    fa_t, J(4)
        jrep    49, J(23)
        jrep    47, J(22)
        jset    48, J(fa_t), J(23), J(49)
        jset    48, J(48), J(22), J(47)
        gmul    %$t, SUB_N, J(25)
        gcstage J(48), %$t
        gbarrier
        jrep    46, J(26)
        jset    48, J(46), J(27), I(0)
        gadd    %$u, SUB_IN, J(48)
        gadd    %$v, %$t, %$u
        gsld    %$x, %$v
        gdiv    %$x+1, %$u, J(17)
        gmul    %$x+2, %$x+1, J(17)
        gsub    %$x+2, %$u, %$x+2
        jset    48, J(47), J(16), I(0)
        gadd    %$x+1, %$x+1, J(48)      ; its column of the 64,
        gmad    %$x+3, SUB_N, J(23), J(49)
        gmad    %$x+2, %$x+3, J(17), %$x+2
        jset    48, J(fa_t), I(64), I(0)
        gadd    %$x+2, %$x+2, J(48)      ;   and its place in the head
        gmul    %$u, %$x+1, J(17)
        gadd    %$u, %$u, I(FA_MORE)
        gsld    %$u, %$u
        gdiv    %$x, %$x, %$u
        gadd    %$x+1, %$x+1, %$c0
        gcmp    LT, %$ok, %$x+1, an_cols
        gcmp    LT, %$see, %$x+2, an_hv
        gand    %$ok, %$ok, %$see
        gif     %$ok
        gmad    %$v, GROUP_X, an_hv, %$x+2
        gmad    %$v, %$x+1, an_out, %$v
        gst     PTR(3), %$v, %$x
        gendif
        jend
        gbarrier
        jend
        jend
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

; ---- experts -----------------------------------------------------------------------
; A group for every column: the scores of the experts become weights (in place, as here), and the best ones are
; chosen, one after the other.  J(2) = GATE_*, J(3) = 1: the weights add up to 1 (2: tiny ones too), J(4) = 1: there
; are numbers that count for the choice only, J(5) = 1: they are added before the scores become weights.
; J(1) = 64 for the sums, then the numbers that decide, then the weights of the chosen ones
        GPROG   sh_route, 3, 5          ; PTR: scores, choice, numbers for it
%define rt_n        PAR(0)              ; experts,
%define rt_m        PAR(1)              ;   and how many are chosen
%define rt_a        PAR(2)              ; from one column to the next
%define rt_scale    PAR(3)
%define rt_weights  PAR(4)              ; where the weights are behind the choice
        GREG    %$i
        GREG    %$ia
        GREG    %$x
        GREG    %$y
        GREG    %$t
        GREG    %$k
        GREG    %$ok
        GREG    %$s
        GREG    %$best
        GREG    %$at
        GREG    %$e
        GREG    %$inf
        GREG    %$one
        GREG    %$mine
        GREG    %$to
        GREG    %$big
        GREG    %$f
%macro RT_EACH 0
        gvar    %$i, IN_X
        gloop
        gcmp    GE, %$ok, %$i, rt_n
        gbreakif %$ok
        gadd    %$t, %$ia, %$i
        gldf    %$x, PTR(0), %$t
%endmacro
%macro RT_NEXT 0
        gadd    %$i, %$i, J(0)
        gendloop
%endmacro
%macro RT_DECIDE 0
        RT_EACH
        jwhen   J(4), EQ, I(1)
        gldf    %$y, PTR(2), %$i
        gadd    %$x, %$x, %$y
        jfi
        gadd    %$t, %$i, I(64)
        gsst    %$t, %$x
        RT_NEXT
%endmacro
%macro GROUP_MAX 1
        gun     SGMAX, %$x, %1
        gsst    SUB_N, %$x
        gbarrier
        gmov    %1, %$inf
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, SUB_MANY
        gbreakif %$ok
        gsld    %$x, %$k
        gbin    MAX, %1, %1, %$x
        gadd    %$k, %$k, I(1)
        gendloop
        gbarrier
%endmacro
        gmul    %$ia, GROUP_X, rt_a
        gfloat  %$inf, -3.0e38
        gfloat  %$one, 1.0
        gvar    %$best, %$inf
        gfloat  %$t, 0.0
        gvar    %$s, %$t
        gint    %$big, 0x7FFFFFFF
        gvar    %$at, %$big
        jwhen   J(5), EQ, I(1)
        RT_DECIDE
        jfi
        jwhen   J(2), EQ, I(GATE_SOFTMAX)
        RT_EACH
        gbin    MAX, %$best, %$best, %$x
        RT_NEXT
        GROUP_MAX %$best
        RT_EACH
        gsub    %$x, %$x, %$best
        gun     EXP, %$x, %$x
        gadd    %$s, %$s, %$x
        gst     PTR(0), %$t, %$x
        RT_NEXT
        GROUP_SUM %$s
        RT_EACH
        gdiv    %$x, %$x, %$s
        gst     PTR(0), %$t, %$x
        RT_NEXT
        jfi
        jwhen   J(2), EQ, I(GATE_SIGMOID)
        RT_EACH
        gun     NEG, %$x, %$x
        gun     EXP, %$x, %$x
        gadd    %$x, %$x, %$one
        gdiv    %$x, %$one, %$x
        gst     PTR(0), %$t, %$x
        RT_NEXT
        jfi
        jwhen   J(2), EQ, I(GATE_SOFTPLUS)
        RT_EACH                         ; sqrt(max(x, 0) + log(1 + exp(-|x|)))
        gun     ABS, %$y, %$x
        gun     NEG, %$y, %$y
        gun     EXP, %$y, %$y
        gadd    %$y, %$y, %$one
        gun     LOG, %$y, %$y
        gfloat  %$f, 0.0
        gbin    MAX, %$x, %$x, %$f
        gadd    %$x, %$x, %$y
        gun     SQRT, %$x, %$x
        gst     PTR(0), %$t, %$x
        RT_NEXT
        jfi
        gbarrier                        ; (what was written there is read again)
        jwhen   J(5), EQ, I(0)
        RT_DECIDE
        jfi
        gbarrier
        gvar    %$e, I(0)
        gloop
        gcmp    GE, %$ok, %$e, rt_m
        gbreakif %$ok
        ; the best one of those this invocation has, then of all
        gmov    %$best, %$inf
        gmov    %$at, %$big
        gvar    %$i, IN_X
        gloop
        gcmp    GE, %$ok, %$i, rt_n
        gbreakif %$ok
        gadd    %$t, %$i, I(64)
        gsld    %$x, %$t
        gcmp    GT, %$ok, %$x, %$best
        gsel    %$best, %$ok, %$x, %$best
        gsel    %$at, %$ok, %$i, %$at
        gadd    %$i, %$i, J(0)
        gendloop
        gmov    %$y, %$best
        GROUP_MAX %$best
        gcmp    EQ, %$ok, %$y, %$best
        gsel    %$at, %$ok, %$at, %$big
        gun     SGMIN, %$t, %$at        ; (the first one if several are as good)
        gun     ASF, %$x, %$t
        gsst    SUB_N, %$x
        gbarrier
        gmov    %$at, %$big
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, SUB_MANY
        gbreakif %$ok
        gsld    %$x, %$k
        gun     ASU, %$t, %$x
        gbin    MIN, %$at, %$at, %$t
        gadd    %$k, %$k, I(1)
        gendloop
        gbarrier
        gsub    %$t, rt_n, I(1)
        gbin    MIN, %$at, %$at, %$t
        gmod    %$t, %$at, J(0)
        gcmp    EQ, %$mine, %$t, IN_X
        gif     %$mine                  ; who has it says what its weight is
        gadd    %$t, %$at, I(64)
        gsst    %$t, %$inf
        gadd    %$t, %$t, %$e
        gsub    %$t, %$t, %$at
        gadd    %$t, %$t, rt_n
        gadd    %$to, %$ia, %$at
        gldf    %$x, PTR(0), %$to
        gsst    %$t, %$x
        gmad    %$t, GROUP_X, rt_m, %$e
        gst     PTR(1), %$t, %$at
        gendif
        gadd    %$e, %$e, I(1)
        gendloop
        gbarrier
        gcmp    EQ, %$mine, IN_X, I(0)
        gif     %$mine                  ; the rest is little
        gadd    %$to, rt_n, I(64)
%macro RT_CHOSEN 0
        gvar    %$e, I(0)
        gloop
        gcmp    GE, %$ok, %$e, rt_m
        gbreakif %$ok
        gadd    %$t, %$to, %$e
        gsld    %$x, %$t
%endmacro
%macro RT_CHOSEN_NEXT 0
        gadd    %$e, %$e, I(1)
        gendloop
%endmacro
        gfloat  %$f, 0.0
        jwhen   J(2), EQ, I(GATE_CHOSEN)
        gmov    %$best, %$inf
        gmov    %$s, %$f
        RT_CHOSEN
        gbin    MAX, %$best, %$best, %$x
        RT_CHOSEN_NEXT
        RT_CHOSEN
        gsub    %$x, %$x, %$best
        gun     EXP, %$x, %$x
        gadd    %$s, %$s, %$x
        gsst    %$t, %$x
        RT_CHOSEN_NEXT
        RT_CHOSEN
        gdiv    %$x, %$x, %$s
        gsst    %$t, %$x
        RT_CHOSEN_NEXT
        jfi
        gmov    %$s, %$one
        jwhen   J(3), NE, I(0)
        gmov    %$s, %$f
        RT_CHOSEN
        gadd    %$s, %$s, %$x
        RT_CHOSEN_NEXT
        jwhen   J(3), EQ, I(1)
        gfloat  %$f, 6.103515625e-5
        gbin    MAX, %$s, %$s, %$f
        jelse
        gfloat  %$f, 1.0e-20
        gadd    %$s, %$s, %$f
        jfi
        jfi
        gun     ASF, %$f, rt_scale
        gdiv    %$f, %$f, %$s
        RT_CHOSEN
        gmul    %$x, %$x, %$f
        gmad    %$t, GROUP_X, rt_m, %$e
        gadd    %$t, %$t, rt_weights
        gst     PTR(1), %$t, %$x
        RT_CHOSEN_NEXT
        gendif
        GEND

; Which columns ask which expert?  One group: first every expert is counted, then its places in the choice (column * m +
; number) are written one after the other, and tiles of up to 64 of them: expert, the first place, how many.
; In front of the places: how many tiles there are.  J(1) = experts
        GPROG   sh_sort, 1, 5           ; PTR: choice
%define so_n        PAR(0)              ; experts
%define so_m        PAR(1)
%define so_cols     PAR(2)
%define so_map      PAR(3)
%define so_tiles    PAR(4)
        GREG    %$e
        GREG    %$i
        GREG    %$k
        GREG    %$t
        GREG    %$u
        GREG    %$ok
        GREG    %$one
        GREG    %$zero
        GREG    %$many
        GREG    %$count
        GREG    %$first
        GREG    %$tile
        GREG    %$c
        GREG    %$x, 4
        gmul    %$many, so_cols, so_m
        gmov    %$one, I(1)
        gmov    %$zero, I(0)
        gvar    %$e, IN_X
        gloop
        gcmp    GE, %$ok, %$e, so_n
        gbreakif %$ok
        gvar    %$count, I(0)
        gvar    %$i, I(0)
        gloop
        gcmp    GE, %$ok, %$i, %$many
        gbreakif %$ok
        gld4    %$x, PTR(0), %$i, I(16)
        jrep    kx, I(4)
        gcmp    EQ, %$ok, R(%$x, kx, 1), %$e
        gadd    %$t, %$i, J(kx)
        gcmp    LT, %$t, %$t, %$many
        gand    %$ok, %$ok, %$t
        gsel    %$t, %$ok, %$one, %$zero
        gadd    %$count, %$count, %$t
        jend
        gadd    %$i, %$i, I(4)
        gendloop
        gun     UTOF, %$t, %$count
        gsst    %$e, %$t
        gadd    %$e, %$e, J(0)
        gendloop
        gbarrier
        gmov    %$e, IN_X
        gloop
        gcmp    GE, %$ok, %$e, so_n
        gbreakif %$ok
        gvar    %$first, I(0)
        gvar    %$tile, I(0)
        gvar    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, %$e
        gbreakif %$ok
        gsld    %$t, %$k
        gun     FTOU, %$t, %$t
        gadd    %$first, %$first, %$t
        gadd    %$t, %$t, I(63)
        gshr    %$t, %$t, I(6)
        gadd    %$tile, %$tile, %$t
        gadd    %$k, %$k, I(1)
        gendloop
        gsld    %$t, %$e
        gun     FTOU, %$c, %$t
        gmov    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, %$c
        gbreakif %$ok
        gmad    %$t, %$tile, I(3), so_tiles
        gst     PTR(0), %$t, %$e
        gadd    %$t, %$t, I(1)
        gadd    %$u, %$first, %$k
        gst     PTR(0), %$t, %$u
        gadd    %$t, %$t, I(1)
        gsub    %$u, %$c, %$k
        gbin    MIN, %$u, %$u, I(64)
        gst     PTR(0), %$t, %$u
        gadd    %$tile, %$tile, I(1)
        gadd    %$k, %$k, I(64)
        gendloop
        gadd    %$t, %$e, I(1)
        gcmp    EQ, %$ok, %$t, so_n
        gif     %$ok
        gst     PTR(0), so_map, %$tile
        gendif
        gadd    %$t, so_map, I(4)
        gvar    %$u, %$t
        gadd    %$u, %$u, %$first
        gmov    %$k, I(0)
        gloop
        gcmp    GE, %$ok, %$k, %$many
        gbreakif %$ok
        gld4    %$x, PTR(0), %$k, I(16)
        jrep    kx, I(4)
        gcmp    EQ, %$ok, R(%$x, kx, 1), %$e
        gadd    %$c, %$k, J(kx)
        gcmp    LT, %$t, %$c, %$many
        gand    %$ok, %$ok, %$t
        gif     %$ok
        gst     PTR(0), %$u, %$c
        gadd    %$u, %$u, I(1)
        gendif
        jend
        gadd    %$k, %$k, I(4)
        gendloop
        gadd    %$e, %$e, J(0)
        gendloop
        GEND

; What stands beside the matrices of the experts.  A number of an expert is added (J(2) = 0) to what it made of a
; column, or it is a factor (1); J(3) = 1: there is one for each expert, 0: one for each row
        GPROG   sh_beside, 3, 6         ; PTR: a, choice, numbers
%define be_n        PAR(0)
%define be_m        PAR(1)              ; experts that a column asks
%define be_slot     PAR(2)              ; floats from one of them to the next,
%define be_a        PAR(3)              ;   and from one column to the next
%define be_row      PAR(4)              ; numbers of an expert
        GREG    %$ok
        GREG    %$t
        GREG    %$u
        GREG    %$x
        GREG    %$y
        gcmp    LT, %$ok, SELF_X, be_n
        gif     %$ok
        gmad    %$t, SELF_Y, be_m, SELF_Z
        gld     %$u, PTR(1), %$t
        gmul    %$u, %$u, be_row
        jwhen   J(3), EQ, I(0)
        gadd    %$u, %$u, SELF_X
        jfi
        gldf    %$y, PTR(2), %$u
        gmad    %$t, SELF_Z, be_slot, SELF_X
        gmad    %$t, SELF_Y, be_a, %$t
        gldf    %$x, PTR(0), %$t
        jwhen   J(2), EQ, I(0)
        gadd    %$x, %$x, %$y
        jelse
        gmul    %$x, %$x, %$y
        jfi
        gst     PTR(0), %$t, %$x
        gendif
        GEND

; Every chosen expert gets the column times its weight
        GPROG   sh_spread, 3, 6         ; PTR: for the experts, columns, choice
%define spr_n        PAR(0)
%define spr_m        PAR(1)
%define spr_slot     PAR(2)
%define spr_a        PAR(3)
%define spr_b        PAR(4)
%define spr_weights  PAR(5)
        GREG    %$ok
        GREG    %$t
        GREG    %$x
        GREG    %$y
        gcmp    LT, %$ok, SELF_X, spr_n
        gif     %$ok
        gmad    %$t, SELF_Y, spr_b, SELF_X
        gldf    %$x, PTR(1), %$t
        gmad    %$t, SELF_Y, spr_m, SELF_Z
        gadd    %$t, %$t, spr_weights
        gldf    %$y, PTR(2), %$t
        gmul    %$x, %$x, %$y
        gmad    %$t, SELF_Y, spr_a, SELF_X
        gmad    %$t, SELF_Z, spr_slot, %$t
        gst     PTR(0), %$t, %$x
        gendif
        GEND

; What the chosen experts made of a column, each times its weight (J(2) = 1: as it is), comes together
        GPROG   sh_total, 3, 6          ; PTR: a, what they made, choice
%define tt_n        PAR(0)
%define tt_m        PAR(1)
%define tt_slot     PAR(2)
%define tt_b        PAR(3)
%define tt_a        PAR(4)
%define tt_weights  PAR(5)
        GREG    %$ok
        GREG    %$t
        GREG    %$i
        GREG    %$w
        GREG    %$e
        GREG    %$x
        GREG    %$y
        GREG    %$s
        gcmp    LT, %$ok, SELF_X, tt_n
        gif     %$ok
        gmul    %$w, SELF_Y, tt_m
        gadd    %$w, %$w, tt_weights
        gmad    %$i, SELF_Y, tt_b, SELF_X
        gfloat  %$t, 0.0
        gvar    %$s, %$t
        gvar    %$e, I(0)
        gloop
        gcmp    GE, %$ok, %$e, tt_m
        gbreakif %$ok
        gadd    %$t, %$w, %$e
        gldf    %$x, PTR(2), %$t
        gmad    %$t, %$e, tt_slot, %$i
        gldf    %$y, PTR(1), %$t
        jwhen   J(2), EQ, I(1)
        gadd    %$s, %$s, %$y
        jelse
        gmad    %$s, %$x, %$y, %$s
        jfi
        gadd    %$e, %$e, I(1)
        gendloop
        gmad    %$t, SELF_Y, tt_a, SELF_X
        gst     PTR(0), %$t, %$s
        gendif
        GEND

; ---- layers with a memory ------------------------------------------------------------
; Every float of a column with the same float of J(m)-1 tokens before, each times its weight.  What came before the
; batch is in the memory of the text: rows of cv_row floats.  J(2) = 1: the memory takes the last rows
        GPROG   sh_conv, 4, 7           ; PTR: a, b, weights, memory
%define cv_n        PAR(0)
%define cv_m        PAR(1)
%define cv_step     PAR(2)              ; tokens that they are apart
%define cv_a        PAR(3)
%define cv_b        PAR(4)
%define cv_row      PAR(5)
%define cv_cols     PAR(6)
        GREG    %$ok
        GREG    %$t
        GREG    %$i
        GREG    %$r
        GREG    %$x
        GREG    %$w
        GREG    %$s
        GREG    %$old
        gcmp    LT, %$ok, SELF_X, cv_n
        gif     %$ok
        gsub    %$old, cv_m, I(1)
        gmul    %$old, %$old, cv_step
        gfloat  %$t, 0.0
        gvar    %$s, %$t
        gvar    %$x, %$t
        gvar    %$i, I(0)
        gloop
        jwhen   J(2), EQ, I(1)
        gcmp    GE, %$ok, %$i, %$old
        gbreakif %$ok
        gadd    %$r, %$i, cv_cols
        jelse
        gcmp    GE, %$ok, %$i, cv_m
        gbreakif %$ok
        gmad    %$r, %$i, cv_step, SELF_Y
        jfi
        gcmp    LT, %$ok, %$r, %$old
        gif     %$ok
        gmad    %$t, %$r, cv_row, SELF_X
        gldf    %$w, PTR(3), %$t
        gmov    %$x, %$w
        gelse
        gsub    %$t, %$r, %$old
        gmad    %$t, %$t, cv_b, SELF_X
        gldf    %$w, PTR(1), %$t
        gmov    %$x, %$w
        gendif
        gmad    %$t, %$i, cv_row, SELF_X
        jwhen   J(2), EQ, I(1)
        gst     PTR(3), %$t, %$x
        jelse
        gldf    %$w, PTR(2), %$t
        gmad    %$s, %$w, %$x, %$s
        jfi
        gadd    %$i, %$i, I(1)
        gendloop
        jwhen   J(2), EQ, I(0)
        gmad    %$t, SELF_Y, cv_a, SELF_X
        gst     PTR(0), %$t, %$s
        jfi
        gendif
        GEND

; The gated delta net: every head has a matrix S; for each token S = S * decay, S += beta (v - S k) k', and the result
; is S q.  An invocation takes care of a row of S, which is in the memory of the group meanwhile: J(1) = J(0) * n.
; J(2) = 1: a decay for every float of a head, 0: one for all; J(3) = 1: neighbours use the same key; J(6) as for sh_mul
        GPROG   sh_delta, 5, 8          ; PTR: queries, keys, values;  decays, betas, a, memory
%define dn_n        PAR(0)
%define dn_m        PAR(1)              ; heads of values,
%define dn_k        PAR(2)              ;   and of keys
%define dn_b        PAR(3)
%define dn_r        PAR(4)
%define dn_a        PAR(5)
%define dn_cols     PAR(6)
%define dn_beta     PAR(7)              ; from one column to the next: of the betas
        GREG    %$ok
        GREG    %$t
        GREG    %$u
        GREG    %$c
        GREG    %$i
        GREG    %$head
        GREG    %$row
        GREG    %$key
        GREG    %$own
        GREG    %$s0
        GREG    %$q0
        GREG    %$k0
        GREG    %$d0
        GREG    %$e
        GREG    %$sum
        GREG    %$beta
        GREG    %$zero
        GREG    %$x, 4
        GREG    %$y, 4
        GREG    %$z, 4
        gmul    %$t, dn_m, dn_n
        gcmp    LT, %$ok, SELF_X, %$t
        gif     %$ok
        gfloat  %$zero, 0.0
        gdiv    %$head, SELF_X, dn_n
        gmul    %$t, %$head, dn_n
        gsub    %$row, SELF_X, %$t
        jwhen   J(3), EQ, I(1)
        gmul    %$t, %$head, dn_k
        gdiv    %$key, %$t, dn_m
        jelse
        gmod    %$key, %$head, dn_k
        jfi
        gmul    %$own, IN_X, dn_n
        gmul    %$s0, SELF_X, dn_n
%macro DN_EACH 0
        gvar    %$i, I(0)
        gloop
        gcmp    GE, %$ok, %$i, dn_n
        gbreakif %$ok
%endmacro
%macro DN_NEXT 0
        gadd    %$i, %$i, I(4)
        gendloop
%endmacro
        DN_EACH
        gadd    %$t, %$s0, %$i
        gldf4   %$x, PTR(4), %$t, I(16)
        gadd    %$u, %$own, %$i
        jrep    kw, I(4)
        gadd    %$t, %$u, J(kw)
        gsst    %$t, R(%$x, kw, 1)
        jend
        DN_NEXT
        gvar    %$sum, %$zero
        gvar    %$c, I(0)
        gloop
        gcmp    GE, %$ok, %$c, dn_cols
        gbreakif %$ok
        gmul    %$q0, %$key, dn_n
        gmad    %$q0, %$c, dn_b, %$q0
        gmad    %$k0, dn_k, dn_n, %$q0
        gmad    %$d0, %$c, dn_beta, %$head
        gldf    %$beta, PTR(2), %$d0
        gmad    %$d0, %$c, dn_r, %$head
        jwhen   J(2), EQ, I(1)
        gmul    %$d0, %$head, dn_n
        gmad    %$d0, %$c, dn_r, %$d0
        jelse
        gldf    %$e, PTR(1), %$d0
        jrep    kw, I(4)
        gmov    R(%$z, kw, 1), %$e
        jend
        jfi
        gmov    %$sum, %$zero
        DN_EACH
        gadd    %$t, %$k0, %$i
        gldf4   %$y, PTR(0), %$t, J(6)
        jwhen   J(2), EQ, I(1)
        gadd    %$t, %$d0, %$i
        gldf4   %$z, PTR(1), %$t, I(4)
        jfi
        gadd    %$u, %$own, %$i
        jrep    kw, I(4)
        gadd    %$t, %$u, J(kw)
        gsld    %$e, %$t
        gmul    %$e, %$e, R(%$z, kw, 1)
        gsst    %$t, %$e
        gmad    %$sum, %$e, R(%$y, kw, 1), %$sum
        jend
        DN_NEXT
        gmul    %$t, dn_k, dn_n
        gshl    %$t, %$t, I(1)
        gadd    %$t, %$t, SELF_X
        gmad    %$t, %$c, dn_b, %$t
        gldf    %$e, PTR(0), %$t
        gsub    %$e, %$e, %$sum
        gmul    %$beta, %$e, %$beta
        gmov    %$sum, %$zero
        DN_EACH
        gadd    %$t, %$k0, %$i
        gldf4   %$y, PTR(0), %$t, J(6)
        gadd    %$t, %$q0, %$i
        gldf4   %$x, PTR(0), %$t, J(6)
        gadd    %$u, %$own, %$i
        jrep    kw, I(4)
        gadd    %$t, %$u, J(kw)
        gsld    %$e, %$t
        gmad    %$e, R(%$y, kw, 1), %$beta, %$e
        gsst    %$t, %$e
        gmad    %$sum, %$e, R(%$x, kw, 1), %$sum
        jend
        DN_NEXT
        gmad    %$t, %$c, dn_a, SELF_X
        gst     PTR(3), %$t, %$sum
        gadd    %$c, %$c, I(1)
        gendloop
        gvar    %$i, I(0)
        gloop
        gcmp    GE, %$ok, %$i, dn_n
        gbreakif %$ok
        gadd    %$t, %$own, %$i
        gsld    %$e, %$t
        gadd    %$t, %$s0, %$i
        gst     PTR(4), %$t, %$e
        gadd    %$i, %$i, I(1)
        gendloop
        gendif
        GEND

; State space layers: every channel x has a state s; for each token s = s * decay + x dt B, a = s C + d x.  An
; invocation takes care of a channel, its state is in the memory of the group meanwhile: J(1) = J(0) * floats of a state.
; J(2) = 0: heads of channels have one decay, and groups of heads a B and a C, behind x; 1: decay = e^(dt A), every
; channel has its dt and a row of A
        GPROG   sh_scan, 7, 10          ; PTR: x, dt, decay or B, a, memory, d, A
%define zn_n        PAR(0)              ; channels of a head,
%define zn_m        PAR(1)              ;   heads,
%define zn_k        PAR(2)              ;   groups
%define zn_g        PAR(3)              ; floats of a state
%define zn_x        PAR(4)              ; from one column to the next: of x,
%define zn_dt       PAR(5)              ;   dt,
%define zn_r        PAR(6)              ;   decay or B,
%define zn_a        PAR(7)              ;   a
%define zn_cols     PAR(8)
        GREG    %$ok
        GREG    %$t
        GREG    %$i
        GREG    %$c
        GREG    %$head
        GREG    %$own
        GREG    %$s0
        GREG    %$b0
        GREG    %$c0
        GREG    %$group
        GREG    %$dt
        GREG    %$decay
        GREG    %$d
        GREG    %$x
        GREG    %$xd
        GREG    %$e
        GREG    %$f
        GREG    %$sum
        GREG    %$zero
        gmul    %$t, zn_n, zn_m
        gcmp    LT, %$ok, SELF_X, %$t
        gif     %$ok
        gfloat  %$zero, 0.0
        gvar    %$sum, %$zero
        gdiv    %$head, SELF_X, zn_n
        jwhen   J(2), EQ, I(0)
        gldf    %$d, PTR(5), %$head
        gmul    %$t, %$head, zn_k
        gdiv    %$t, %$t, zn_m
        gmul    %$group, %$t, zn_g
        gmad    %$group, zn_n, zn_m, %$group
        jelse
        gldf    %$d, PTR(5), SELF_X
        jfi
        gmul    %$own, IN_X, zn_g
        gmul    %$s0, SELF_X, zn_g
%macro ZN_EACH 0
        gvar    %$i, I(0)
        gloop
        gcmp    GE, %$ok, %$i, zn_g
        gbreakif %$ok
%endmacro
%macro ZN_NEXT 0
        gadd    %$i, %$i, I(1)
        gendloop
%endmacro
        ZN_EACH
        gadd    %$t, %$s0, %$i
        gldf    %$e, PTR(4), %$t
        gadd    %$t, %$own, %$i
        gsst    %$t, %$e
        ZN_NEXT
        gvar    %$c, I(0)
        gloop
        gcmp    GE, %$ok, %$c, zn_cols
        gbreakif %$ok
        gmul    %$c0, %$c, zn_x
        gadd    %$t, %$c0, SELF_X
        gldf    %$x, PTR(0), %$t
        jwhen   J(2), EQ, I(0)
        gmad    %$t, %$c, zn_dt, %$head
        gldf    %$dt, PTR(1), %$t
        gmad    %$t, %$c, zn_r, %$head
        gldf    %$decay, PTR(2), %$t
        gadd    %$b0, %$c0, %$group
        gmad    %$c0, zn_k, zn_g, %$b0
        jelse
        gmad    %$t, %$c, zn_dt, SELF_X
        gldf    %$dt, PTR(1), %$t
        gmul    %$b0, %$c, zn_r
        gadd    %$c0, %$b0, I(1024)
        jfi
        gmul    %$xd, %$x, %$dt
        gmov    %$sum, %$zero
        ZN_EACH
        jwhen   J(2), EQ, I(0)
        gadd    %$t, %$b0, %$i
        gldf    %$f, PTR(0), %$t
        jelse
        gadd    %$t, %$s0, %$i
        gldf    %$decay, PTR(6), %$t
        gmul    %$decay, %$decay, %$dt
        gun     EXP, %$decay, %$decay
        gadd    %$t, %$b0, %$i
        gldf    %$f, PTR(2), %$t
        jfi
        gadd    %$t, %$own, %$i
        gsld    %$e, %$t
        gmul    %$e, %$e, %$decay
        gmad    %$e, %$f, %$xd, %$e
        gsst    %$t, %$e
        gadd    %$t, %$c0, %$i
        jwhen   J(2), EQ, I(0)
        gldf    %$f, PTR(0), %$t
        jelse
        gldf    %$f, PTR(2), %$t
        jfi
        gmad    %$sum, %$e, %$f, %$sum
        ZN_NEXT
        gmad    %$e, %$x, %$d, %$sum
        gmad    %$t, %$c, zn_a, SELF_X
        gst     PTR(3), %$t, %$e
        gadd    %$c, %$c, I(1)
        gendloop
        ZN_EACH
        gadd    %$t, %$own, %$i
        gsld    %$e, %$t
        gadd    %$t, %$s0, %$i
        gst     PTR(4), %$t, %$e
        ZN_NEXT
        gendif
        GEND
section CODE
