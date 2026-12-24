; ======================================================================
; offload.asm - layers of the model on graphics processors
;
; The plan (plan.asm) stays what it is.  For every operation we look for a
; program that does the same on the device (a list of GO); where all
; operations of a layer have one, the layer can go there.  Then the plan
; is written once more: pieces that run here, and pieces that a device does
; at one go.  What the next piece needs is copied in between.
; ======================================================================

; what a number of a dispatch, or a dimension, stands for
FX_COLS         equ 1                   ; columns that are calculated,
FX_CELLS        equ 2                   ;   cells of the caches in use,
FX_FIRST        equ 3                   ;   the token of the first column,
FX_PICK         equ 4                   ;   and the one that is wanted

; what an address stands for
SY_BUF          equ 1                   ; a reference to a buffer,
SY_WEIGHT       equ 2                   ;   a tensor,
SY_FLOATS       equ 3                   ;   numbers that are here in memory,
SY_KEYS         equ 4                   ;   the caches of a layer,
SY_VALUES       equ 5
SY_BATCH        equ 6                   ;   what changes with every batch,
SY_ROPE         equ 7                   ;   cosines and sines

struc GY
  .kind         resd 1
  .ref          resd 1                  ; reference, or how many floats
  .what         resq 1
endstruc

struc GO                                ; a program that is run
  .program      resq 1
  .part         resq 1
  .pipe         resq 2                  ; for few columns, and for many
  .j1           resd 8
  .j2           resd 8
  .div          resd 4                  ; x and y of the first one: what an invocation or group does at once, then
                                        ;   of the second
  .many         resd 1                  ; from so many columns on the second one is used, 0 = there is none
  .x            resd 1
  .y            resd 1
  .z            resd 1
  .xk           resd 1                  ; FX_*, instead of the numbers
  .yk           resd 1
  .addrs        resd 1
  .nums         resd 1
  .fixes        resd 1
  .ring         resd 1                  ; the most cells
  .crop         resd 1                  ; 1 = only when one column of many is left, 2 = and from here on it is so
  .beside       resd 1                  ; 1 = does not have to wait for the one before
  .push         resb 128
  .sym          resb 6 * GY_size
  .fix          resd 2 * 6              ; which number, FX_*
  .copy         resd 2                  ; 1 = this buffer comes over, 2 = goes back
endstruc

GO_MOST         equ 40000
GPU_PARTS       equ 1024                ; pieces of the plan
GPU_WEIGHTS     equ 16384
GPU_HOST        equ 4096                ; bytes for what changes with every batch

struc GV                                ; weights that a device has
  .what         resq 1                  ; TN, or numbers in memory
  .address      resq 1
  .bytes        resq 1
endstruc

struc GH                                ; what a model has on a device
  .weights      resq 1                  ; GV
  .count        resd 1
                resd 1
  .bytes        resq 1                  ; of weights,
  .caches       resq 1                  ;   and caches
  .pieces       resb 64 * GM_size
  .piece_n      resd 1
                resd 1
  .bufs         resb BUFS * GM_size
  .batch        resb GM_size            ; numbers and angles that change with every batch
  .up           resb GM_size            ; what goes there,
  .down         resb GM_size            ;   and what comes back
  .cmds         resq 4                  ; commands that were written,
  .keys         resb 4 * 32             ;   and what for
  .after        resd 4 * 2              ;   the columns that are left then, and the first of them
  .turn         resd 1
                resd 1
endstruc

section .bss
        alignb  8
opt_ngl         resq 1                  ; layers for graphics processors: a number, "auto" or "all"
opt_dev         resq 1                  ; which ones
opt_gpu_check   resd 1
opt_gpu_times   resd 1

section .mbss
        alignb  8
go_base         resq 1
go_at           resq 1                  ; the GO being written
go_count            resd 1
go_bad          resd 1                  ; 1 = the operation cannot be done there
gpu_layers      resd 1                  ; layers that are on a device
gpu_all         resd 1                  ; 1 = and all that follows them, too
gpu_used        resd 1                  ; devices with layers
gpu_use         resd GPU_MOST           ;   their numbers in gpus
gpu_has              resb GPU_MOST * GH_size
op_first        resq 1                  ; for every operation of the plan: number of its first GO (dd), and how many
                                        ;   (dd), -1 = it has to be done here
layer_ops       resq LAYERS_MAX + 2     ; where layers begin in the plan
old_plan        resq 1
part_list       resq 1                  ; pieces: see GP2
part_n          resd 1

struc PZ                                ; a piece of the plan for a device
  .dev          resd 1                  ; which GH
  .first        resd 1                  ; GO from .. to
  .last         resd 1
                resd 1
  .op           resq 1                  ; the operations of the old plan
  .op_end       resq 1
  .up           resd 1                  ; buffers (bits) that it needs from here,
  .down         resd 1                  ;   and that are needed here afterwards
endstruc

section CODE

%ifdef VULKAN

; ---- which program does an operation ----------------------------------------

go_new:                                 ; rsi = program, rdi = its part or 0 -> rbx = a new GO
        mov     eax, [go_count]
        cmp     eax, GO_MOST
        jae     jt_bad
        inc     dword [go_count]
        imul    rbx, rax, GO_size
        add     rbx, [go_base]
        mov     [rbx+GO.program], rsi
        mov     [rbx+GO.part], rdi
        mov     eax, 1
        mov     [rbx+GO.y], eax
        mov     [rbx+GO.z], eax
        mov     [rbx+GO.div], eax
        mov     [rbx+GO.div+4], eax
        ret

go_sym:                                 ; eax = SY_*, esi = reference or floats, rdx = what
        mov     ecx, [rbx+GO.addrs]
        inc     dword [rbx+GO.addrs]
        shl     ecx, 4
        lea     rcx, [rbx+rcx+GO.sym]
        mov     [rcx+GY.kind], eax
        mov     [rcx+GY.ref], esi
        mov     [rcx+GY.what], rdx
        ret
go_buf:                                 ; esi = reference; 0 = none
        mov     eax, SY_BUF
        test    esi, esi
        jnz     go_sym
go_none:
        xor     eax, eax
        jmp     go_sym
go_floats:                              ; rdx = numbers here, or 0, esi = how many
        mov     eax, SY_FLOATS
        test    rdx, rdx
        jz      go_none
        jmp     go_sym

go_num:                                 ; eax = the next number.  All addresses must be there already
        mov     ecx, [rbx+GO.nums]
        inc     dword [rbx+GO.nums]
        mov     edx, [rbx+GO.addrs]
        lea     rcx, [rbx+rcx*4]
        mov     [rcx+rdx*8+GO.push], eax
        ret
go_fix:                                 ; eax = FX_*: the next number is this one
        mov     ecx, [rbx+GO.fixes]
        inc     dword [rbx+GO.fixes]
        mov     edx, [rbx+GO.nums]
        mov     [rbx+rcx*8+GO.fix], edx
        mov     [rbx+rcx*8+GO.fix+4], eax
        xor     eax, eax
        jmp     go_num

ref_stride:                             ; eax = reference -> eax = floats from one column of its buffer to the next
        shr     eax, 24
        shl     eax, 4
        lea     rcx, [bufs]
        mov     eax, [rcx+rax+BF.width]
        ret

%macro NUM 1
        mov     eax, %1
        call    go_num
%endmacro
%macro FIX 1
        mov     eax, %1
        call    go_fix
%endmacro
%macro STRIDE 1                         ; floats between the columns of the buffer of a reference
        mov     eax, %1
        call    ref_stride
        call    go_num
%endmacro

; These get r15 = the operation, and write what does it (nothing at all is right, too, where there is nothing to do)
g2_nothing:
        ret
g2_bad: mov     dword [go_bad], 1
        ret

; numbers of a column: edi = EA_*, r8d = where the other number comes from (0 none, 1 b, 2 the plan)
g2_each:
        SAVE    rbx, r12, r13
        mov     r12d, edi
        mov     r13d, r8d
        lea     rsi, [sh_each]
        xor     edi, edi
        cmp     r12d, EA_ACT
        je      .act
        cmp     r12d, EA_GATE
        jne     .known
.act:
        mov     eax, [r15+OP.i]
        cmp     eax, ACT_SIGMOID
        ja      .bad
        lea     rcx, [g2_acts]
        mov     edi, [rcx+rax*4]
        test    edi, edi
        jz      .bad
        lea     rcx, [image_base]
        add     rdi, rcx
.known:
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     [rbx+GO.j1+8], r12d
        mov     [rbx+GO.j1+16], r13d
        mov     dword [rbx+GO.div], 64
        mov     eax, [r15+OP.n]
        imul    eax, [r15+OP.m]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     rdx, [r15+OP.p]
        mov     esi, [r15+OP.n]
        imul    esi, [r15+OP.m]
        cmp     r13d, 2
        je      .numbers
        xor     edx, edx
.numbers:
        call    go_floats
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        NUM     [r15+OP.step]
        NUM     [r15+OP.step]
        NUM     [r15+OP.step]
        STRIDE  [r15+OP.to]
        mov     eax, [r15+OP.from]
        test    eax, eax
        jz      .no_b
        call    ref_stride
.no_b:
        call    go_num
        NUM     [r15+OP.f]
        NUM     [r15+OP.g]
        NUM     0
.ret:
        RESTORE rbx, r12, r13
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

%macro G2EACH 3                         ; name, what, where the other number is from
g2_%1:  mov     edi, EA_%2
        mov     r8d, %3
        jmp     g2_each
%endmacro
        G2EACH  add, ADD, 1
        G2EACH  addf, ADDF, 1
        G2EACH  mulb, MUL, 1
        G2EACH  copy, COPY, 1
        G2EACH  scale, SCALE, 0
        G2EACH  shift, SHIFT, 0
        G2EACH  mulp, MULP, 2
        G2EACH  addp, ADDP, 2
        G2EACH  divp, DIVP, 2
        G2EACH  clamp, CLAMP, 0
        G2EACH  softcap, SOFTCAP, 0
        G2EACH  act, ACT, 0
        G2EACH  gate, GATE, 1
g2_heads_mul:                           ; one number of b for each time
        mov     edi, EA_HEADS
        mov     r8d, 3
        jmp     g2_each
g2_heads:                               ; heads closer together or further apart
        mov     eax, [r15+OP.to]
        cmp     eax, [r15+OP.from]
        je      g2_bad                  ; (they would overwrite each other)
        SAVE    rbx, r12
        mov     r12d, [go_count]
        mov     edi, EA_SPREAD
        mov     r8d, 4
        call    g2_each
        imul    rbx, r12, GO_size
        add     rbx, [go_base]
        mov     eax, [r15+OP.step]      ; with zeros between them
        mov     ecx, eax
        imul    ecx, [r15+OP.m]
        mov     [rbx+GO.x], ecx
        mov     [rbx+GO.push+24], eax
        mov     eax, [r15+OP.i]
        mov     [rbx+GO.push+24+3*4], eax
        mov     eax, [r15+OP.n]
        mov     [rbx+GO.push+24+9*4], eax
        RESTORE rbx, r12
        ret

g2_norm:
        SAVE    rbx
        lea     rsi, [sh_norm]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.j1+4], 64
        xor     eax, eax
        cmp     [r15+OP.i], eax
        setne   al
        mov     [rbx+GO.j1+8], eax
        xor     eax, eax
        cmp     [r15+OP.p], rax
        setne   al
        mov     [rbx+GO.j1+12], eax
        xor     eax, eax
        cmp     [r15+OP.q], rax
        setne   al
        mov     [rbx+GO.j1+16], eax
        mov     eax, [r15+OP.m]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     esi, [r15+OP.from]
        test    esi, esi
        cmovz   esi, [r15+OP.to]
        call    go_buf
        mov     esi, [r15+OP.n]
        cmp     dword [r15+OP.j], 0
        je      .shared
        imul    esi, [r15+OP.m]
.shared:
        mov     rdx, [r15+OP.p]
        call    go_floats
        mov     esi, [r15+OP.n]
        mov     rdx, [r15+OP.q]
        call    go_floats
        NUM     [r15+OP.n]
        NUM     [r15+OP.step]
        NUM     [r15+OP.j]
        STRIDE  [r15+OP.to]
        mov     eax, [r15+OP.from]
        test    eax, eax
        cmovz   eax, [r15+OP.to]
        call    ref_stride
        call    go_num
        NUM     [r15+OP.f]
        NUM     0
        RESTORE rbx
        ret

g2_rope:
        SAVE    rbx, r12
        mov     r12, [r15+OP.p]
        lea     rsi, [sh_rope]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     eax, [r12+RC.adj]
        mov     [rbx+GO.j1+8], eax
        mov     dword [rbx+GO.div], 64
        mov     eax, [r12+RC.n]
        shr     eax, 1
        imul    eax, [r15+OP.m]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     eax, SY_ROPE
        mov     rdx, r12
        call    go_sym
        NUM     [r12+RC.n]
        NUM     [r15+OP.m]
        NUM     [r15+OP.step]
        STRIDE  [r15+OP.to]
        mov     eax, [r12+RC.n]         ; as engine_layout sets RC.stride
        cmp     dword [r12+RC.adj], 0
        je      .halves
        add     eax, eax
.halves:
        add     eax, 7
        and     eax, -8
        call    go_num
        FIX     FX_FIRST
        RESTORE rbx, r12
        ret

g2_store:
        SAVE    rbx, r12
        mov     r12, [r15+OP.p]
        mov     eax, SY_KEYS
        mov     esi, [r15+OP.to]
        mov     edx, [r12+LY.hkp]
        call    .one
        mov     eax, SY_VALUES
        mov     esi, [r15+OP.from]
        mov     edx, [r12+LY.hvp]
        call    .one
        mov     dword [rbx+GO.beside], 1
        RESTORE rbx, r12
        ret
.one:
        push    rdx
        push    rsi
        push    rax
        lea     rsi, [sh_store]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     eax, [kc_exact]
        mov     [rbx+GO.j1+8], eax
        mov     dword [rbx+GO.div], 64
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [rsp+8]
        call    go_buf
        pop     rax
        mov     rdx, r12
        call    go_sym
        mov     eax, SY_BATCH
        call    go_sym
        mov     eax, [rsp+8]
        call    go_num
        mov     eax, [r12+LY.kv_heads]
        mov     ecx, [rsp+8]
        shr     ecx, 1
        imul    ecx, eax
        mov     [rbx+GO.x], ecx
        call    go_num
        call    layer_ring
        call    go_num
        pop     rax
        call    ref_stride
        call    go_num
        NUM     0
        pop     rdx
        ret

layer_ring:                             ; r12 = layer -> eax = positions its cache will hold (as engine_layout says)
        mov     rcx, r12
        mov     rax, [r12+LY.source]
        test    rax, rax
        cmovnz  rcx, rax
        mov     eax, [n_ctx]
        mov     edx, [rcx+LY.window]
        test    edx, edx
        jz      .ret
        mov     ecx, edx
        shr     ecx, 1
        cmp     ecx, [n_batch]
        jae     .room
        mov     ecx, [n_batch]
.room:
        add     ecx, edx
        cmp     eax, ecx
        cmova   eax, ecx
.ret:
        ret

g2_attn:
        SAVE    rbx, r12, r13
        mov     r12, [r15+OP.p]
        mov     eax, [r15+OP.i]
        or      eax, [r15+OP.j]
        or      eax, [rc_alibi]
        or      eax, [r12+LY.chunked]
        or      eax, [r12+LY.block]
        or      rax, [r12+S_SINKS+SL.w]
        jnz     .bad
        cmp     dword [rc_both], BOTH_NONE
        jne     .bad
        mov     eax, [r12+LY.heads]
        xor     edx, edx
        div     dword [r12+LY.kv_heads]
        test    edx, edx
        jnz     .bad
        mov     r13d, eax
        lea     rsi, [sh_attn]
        xor     edi, edi
        call    go_new
        mov     eax, [r12+LY.hvp]
        shr     eax, 1
        mov     ecx, 64                 ; invocations of a group
        cmp     eax, ecx
        jae     .group
        mov     ecx, 32
.group:
        mov     [rbx+GO.j1], ecx
        mov     [rbx+GO.j2], ecx
        lea     eax, [rax+rcx-1]
        xor     edx, edx
        div     ecx
        mov     [rbx+GO.j1+16], eax
        mov     [rbx+GO.j2+16], eax
        cmp     eax, 4
        ja      .bad
        lea     eax, [rcx+AT_CELLS]
        mov     [rbx+GO.j1+4], eax
        mov     dword [rbx+GO.j1+12], 1
        mov     edx, 4
        cmp     dword [rbx+GO.j1+16], 1
        jbe     .columns
        mov     edx, 2
.columns:
        mov     [rbx+GO.j2+12], edx
        mov     [rbx+GO.div+12], edx
        mov     [rbx+GO.many], edx
        imul    eax, edx
        mov     [rbx+GO.j2+4], eax
        mov     dword [rbx+GO.div+8], 1
        xor     eax, eax
        cmp     [rc_softcap], eax
        setne   al
        mov     [rbx+GO.j1+20], eax
        mov     [rbx+GO.j2+20], eax
        mov     eax, [kc_exact]
        mov     [rbx+GO.j1+24], eax
        mov     [rbx+GO.j2+24], eax
        mov     eax, [r12+LY.heads]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     rdx, r12
        mov     eax, SY_KEYS
        call    go_sym
        mov     rdx, r12
        mov     eax, SY_VALUES
        call    go_sym
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     eax, SY_BATCH
        call    go_sym
        NUM     [r12+LY.hkp]
        NUM     [r12+LY.hvp]
        call    layer_ring
        mov     [rbx+GO.ring], eax
        call    go_num
        NUM     [r12+LY.window]
        NUM     r13d
        STRIDE  [r15+OP.from]
        STRIDE  [r15+OP.to]
        mov     eax, [r12+LY.kq]
        cmp     dword [opt_gpu_check], 0
        cmovne  eax, [f_one]            ; (then the queries come from here, scaled)
        call    go_num
        FIX     FX_CELLS
        FIX     FX_COLS
        FIX     FX_FIRST
        NUM     [rc_softcap]
        NUM     0
        NUM     0
.ret:
        RESTORE rbx, r12, r13
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

g2_crop:                                ; the buffers that are needed further on, and from here on there is one column
        SAVE    rbx, r12, r13, r14
        xor     r12d, r12d
        xor     r14d, r14d
.next:
        bt      [r15+OP.i], r12d
        jnc     .skip
        mov     r13d, r12d
        shl     r13d, 24
        mov     eax, r13d
        call    ref_stride
        test    eax, eax
        jz      .skip
        push    rax
        lea     rsi, [sh_pick]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        mov     dword [rbx+GO.crop], 1
        mov     [rbx+GO.beside], r14d   ; (the first one waits)
        mov     r14d, 1
        mov     esi, r13d
        call    go_buf
        mov     eax, [rsp]
        mov     [rbx+GO.x], eax
        call    go_num
        FIX     FX_PICK
        pop     rax
        call    go_num
.skip:
        inc     r12d
        cmp     r12d, B_MG
        jb      .next
        xor     esi, esi                ; (this one runs nothing)
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.crop], 2
        RESTORE rbx, r12, r13, r14
        ret

struc GQ                                ; a kind of weights
  .type         resd 1
  .part         resd 1                  ; the part that reads it
  .shift        resd 1                  ; weights of an item, as a power of 2
  .pack         resd 1                  ; how a row goes over, 0 = as it is
  .block        resd 1                  ; weights and bytes there
  .bytes        resd 1
endstruc

gpu_type:                               ; rdi = TN -> rdx = GQ, 0 = programs cannot read it
        mov     eax, [rdi+TN.type]
        lea     rdx, [gpu_types]
.next:
        cmp     dword [rdx+GQ.part], 0
        je      .none
        cmp     [rdx+GQ.type], eax
        je      .ret
        add     rdx, GQ_size
        jmp     .next
.none:
        xor     edx, edx
.ret:
        ret

gpu_row:                                ; rdi = TN, rdx = GQ -> rax = bytes of a row there, a multiple of 4
        push    rdx
        mov     r8, rdx
        mov     eax, [rdi+TN.ne0]
        mov     ecx, [r8+GQ.block]
        add     eax, ecx
        dec     eax
        xor     edx, edx
        div     ecx
        mov     ecx, [r8+GQ.bytes]
        imul    rax, rcx
        add     rax, 3
        and     rax, -4
        pop     rdx
        ret

; the matrix rdi with the vector esi (n = OP.n), the result goes to edx
g2_matrix:
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        push    rdx
        call    gpu_type
        test    rdx, rdx
        jz      .bad
        mov     r14, rdx
        test    dword [r12+TN.turned], TURN_IN | TURN_ROWS
        jnz     .bad
        lea     rsi, [sh_mul]
        mov     edi, [r14+GQ.part]
        lea     rcx, [image_base]
        add     rdi, rcx
        call    go_new
        ; few columns: the invocations share a row
        mov     ecx, [r14+GQ.shift]
        mov     eax, 1
        shl     eax, cl
        add     eax, [r12+TN.ne0]
        dec     eax
        shr     eax, cl
        push    rax                     ; items
        mov     ecx, 64
        cmp     eax, ecx
        jae     .group
        mov     ecx, 32
        cmp     eax, ecx
        jae     .group
        mov     ecx, 16
.group:
        mov     [rbx+GO.j1], ecx
        shl     ecx, 2
        mov     [rbx+GO.j1+4], ecx
        mov     dword [rbx+GO.j1+8], 4
        mov     dword [rbx+GO.j1+12], 1
        mov     dword [rbx+GO.j1+16], 1
        mov     dword [rbx+GO.div], 4
        ; many: each goes through whole rows, for several columns
        mov     dword [rbx+GO.many], 4
        mov     dword [rbx+GO.j2], 64
        mov     dword [rbx+GO.j2+8], 4
        mov     dword [rbx+GO.j2+12], 4
        mov     dword [rbx+GO.div+8], 4 * 64
        mov     dword [rbx+GO.div+12], 4
        mov     eax, r13d                ; are the numbers of x at multiples of 16 bytes?
        call    ref_stride
        or      eax, r13d
        mov     ecx, 4
        test    eax, 3
        jnz     .loose
        mov     ecx, 16
.loose:
        mov     [rbx+GO.j1+24], ecx
        mov     [rbx+GO.j2+24], ecx
        mov     eax, [r12+TN.ne1]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     eax, SY_WEIGHT
        mov     rdx, r12
        call    go_sym
        mov     esi, r13d
        call    go_buf
        mov     esi, [rsp+8]
        call    go_buf
        xor     esi, esi
        call    go_buf
        NUM     [r12+TN.ne1]
        mov     rdi, r12
        mov     rdx, r14
        call    gpu_row
        shr     eax, 2
        call    go_num
        STRIDE  r13d
        STRIDE  [rsp+8]
        pop     rax
        call    go_num
        FIX     FX_COLS
        NUM     0
        NUM     0
        NUM     0
        NUM     0
.ret:
        pop     rdx
        RESTORE rbx, r12, r13, r14
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

g2_mul:
        SAVE    rbx, r12, r13
        mov     r12, [r15+OP.p]
        xor     r13d, r13d
.next:
        mov     rdi, [r12]
        mov     esi, [r15+OP.to]
        mov     edx, [r12+8]
        call    g2_matrix
        test    r13d, r13d
        jz      .first
        imul    ebx, [go_count], GO_size
        add     rbx, [go_base]
        mov     dword [rbx-GO_size+GO.beside], 1
.first:
        add     r12, 16
        inc     r13d
        cmp     r13d, [r15+OP.m]
        jb      .next
        RESTORE rbx, r12, r13
        ret

section .rdata
        align   4, db 0
g2_acts:        dd act_silu_g, act_gelu_g, act_relu_g, act_relu2_g, 0, act_sigmoid_g
g2_table:                               ; an operation, and who finds the program for it
        dd      c_norm, g2_norm, b_mul, g2_mul, c_quant, g2_nothing, c_add, g2_add, c_addf, g2_addf
        dd      c_mul, g2_mulb, c_copy, g2_copy, c_scale, g2_scale, c_shift, g2_shift, c_mulp, g2_mulp
        dd      c_addp, g2_addp, c_divp, g2_divp, c_clamp, g2_clamp, c_softcap, g2_softcap, c_act, g2_act
        dd      c_gate, g2_gate, c_heads_mul, g2_heads_mul, c_heads, g2_heads, c_rope, g2_rope
        dd      c_query, g2_nothing, c_store, g2_store, b_attn, g2_attn, b_crop, g2_crop
        dd      0
gpu_types:
        dd      T_F32, part_f32, 2, 0, 1, 4
        dd      T_F16, part_f16, 2, 0, 2, 4
        dd      T_BF16, part_bf16, 2, 0, 2, 4
        dd      T_Q4_K, part_q4_k, 6, 0, 256, 144
        dd      T_Q5_K, part_q5_k, 6, 0, 256, 176
        dd      T_IQ4_XS, part_iq4_xs, 6, 0, 256, 136
        dd      T_Q6_K, part_q6_k, 6, pack_blocks, 256, 212
        dd      T_Q3_K, part_q3_k, 6, pack_blocks, 256, 112
        dd      T_Q2_K, part_q2_k, 6, 0, 256, 84
        dd      T_Q8_0, part_q8_0, 6, pack_pairs, 64, 68
        dd      T_Q5_0, part_q5_0, 6, pack_pairs, 64, 44
        dd      T_Q4_0, part_q4_0, 6, pack_pairs, 64, 36
        dd      T_IQ4_NL, part_iq4_nl, 6, pack_pairs, 64, 36
        dd      T_Q4_1, part_q4_1, 6, pack_pairs, 64, 40
        dd      T_Q5_1, part_q5_1, 6, pack_pairs, 64, 48
        dd      T_MXFP4, part_mxfp4, 6, pack_exponents, 64, 36
        dd      0, 0
section CODE

; Goes through the whole plan: op_first
gpu_translate:
        SAVE    rbx, r12, r15
        mov     edi, GO_MOST * GO_size
        call    mem_alloc
        mov     [go_base], rax
        mov     rdi, [plan_end]
        sub     rdi, [plan_base]
        shr     rdi, 3
        add     rdi, 64
        call    mem_alloc
        mov     [op_first], rax
        mov     r12, rax
        mov     r15, [plan_base]
.op:
        cmp     r15, [plan_end]
        jae     .done
        mov     ebx, [go_count]
        mov     [r12], ebx
        mov     dword [go_bad], 0
        mov     rax, [r15+OP.fn]
        lea     rcx, [image_base]
        sub     rax, rcx
        lea     rdx, [g2_table]
.look:
        cmp     dword [rdx], 0
        je      .bad
        cmp     [rdx], eax
        je      .found
        add     rdx, 8
        jmp     .look
.found:
        mov     eax, [rdx+4]
        add     rax, rcx
        push    rbx
        push    r12
        call    rax
        pop     r12
        pop     rbx
        cmp     dword [go_bad], 0
        jne     .bad
        mov     eax, [go_count]
        sub     eax, ebx
        jmp     .set
.bad:
        mov     eax, [go_count]             ; what was written stays there, empty
        sub     eax, ebx
        jz      .none
        imul    rdi, rbx, GO_size
        add     rdi, [go_base]
        imul    ecx, eax, GO_size
        xor     eax, eax
        rep     stosb
        mov     [go_count], ebx
.none:
        mov     eax, -1
.set:
        mov     [r12+4], eax
        add     r12, 8
        add     r15, OP_size
        jmp     .op
.done:
        RESTORE rbx, r12, r15
        ret

op_index:                               ; rax = operation -> rax = its place in op_first
        sub     rax, [plan_base]
        xor     edx, edx
        mov     ecx, OP_size
        div     rcx
        shl     rax, 3
        add     rax, [op_first]
        ret

; ---- which layers go where ----------------------------------------------------

; After plan_build, before memory is handed out: sets LY.dev of the layers
gpu_choose:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     dword [gpu_layers], 0
        call    gpu_wish                ; -> eax = layers that are wanted, -1 = as many as fit
        mov     ebp, eax
        test    eax, eax
        jz      .done
        call    gpu_find
        test    eax, eax
        jz      .done
        call    gpu_translate
        ; from the last layer backwards, as long as they can go
        mov     r14d, [hp_layers]
        lea     rax, [layer_ops]
        lea     rcx, [rax+r14*8]
        mov     rdi, [rcx]              ; what follows the layers
        mov     rsi, [plan_end]
        call    .can
        mov     [gpu_all], eax
.layer:
        test    r14d, r14d
        jz      .done
        test    ebp, ebp
        jz      .done
        dec     r14d
        lea     rax, [layer_ops]
        mov     rdi, [rax+r14*8]
        mov     rsi, [rax+r14*8+8]
        call    .can
        test    eax, eax
        jz      .done
        imul    rax, r14, LY_size
        lea     r15, [layers]
        add     r15, rax
        cmp     qword [r15+LY.source], 0
        jne     .done                   ; (caches that layers share stay here)
        mov     dword [r15+LY.dev], 1
        inc     dword [gpu_layers]
        dec     ebp
        jmp     .layer
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.can:                                   ; rdi, rsi = operations from .. to -> eax = 1: a device can do all of them
        push    rsi
        mov     rax, rdi
        call    op_index
        mov     rdi, rax
        pop     rax
        call    op_index
.op:
        cmp     rdi, rax
        jae     .yes
        cmp     dword [rdi+4], 0
        jl      .no
        add     rdi, 8
        jmp     .op
.yes:
        mov     eax, 1
        ret
.no:
        xor     eax, eax
        ret

gpu_wish:                               ; -> eax = how many layers belong on graphics processors, -1 = all that fit
        mov     rdi, [opt_ngl]
        test    rdi, rdi
        jz      .none
        cmp     dword [rdi], 'auto'
        je      .all
        cmp     dword [rdi], 'all'
        je      .all
        call    parse_dec
        ret
.all:
        mov     eax, -1
        ret
.none:
        xor     eax, eax
        ret

gpu_find:                               ; -> eax = devices that are ready
        call    gpu_open
        test    eax, eax
        jz      .ret
        mov     dword [gpu_use], 0
        lea     rdi, [gpus]
        call    gpu_start
        mov     [gpu_used], eax
.ret:
        ret

; ---- memory there ----------------------------------------------------------------

; rdi = GH, rsi = TN or numbers, rdx = bytes: they belong on this device
gpu_want:
        mov     rax, [rdi+GH.weights]
        mov     ecx, [rdi+GH.count]
.next:
        test    ecx, ecx
        jz      .new
        cmp     [rax+GV.what], rsi
        je      .there
        add     rax, GV_size
        dec     ecx
        jmp     .next
.there:                                 ; (more of the same numbers)
        cmp     [rax+GV.bytes], rdx
        jae     .ret
        mov     [rax+GV.bytes], rdx
.ret:
        ret
.new:
        cmp     dword [rdi+GH.count], GPU_WEIGHTS
        jae     jt_bad
        inc     dword [rdi+GH.count]
        mov     [rax+GV.what], rsi
        mov     [rax+GV.bytes], rdx
        ret

gpu_have:                               ; rdi = GH, rsi = TN or numbers -> rax = address there
        mov     rax, [rdi+GH.weights]
        mov     ecx, [rdi+GH.count]
.next:
        dec     ecx
        js      jt_bad
        cmp     [rax+GV.what], rsi
        je      .there
        add     rax, GV_size
        jmp     .next
.there:
        mov     rax, [rax+GV.address]
        ret

; rdi = GD, rsi = GH, rdx = bytes -> rax = GM of a new piece of memory there, or the end
gpu_piece:
        SAVE    rbx
        mov     ecx, [rsi+GH.piece_n]
        cmp     ecx, 64
        jae     jt_bad
        inc     dword [rsi+GH.piece_n]
        imul    ecx, ecx, GM_size
        lea     rbx, [rsi+rcx+GH.pieces]
        mov     rsi, rdx
        xor     edx, edx
        mov     rcx, rbx
        call    gpu_alloc
        test    eax, eax
        jz      .no
        mov     rax, rbx
        RESTORE rbx
        ret
.no:
        call    fail_begin
        PRINT   "the graphics processor has not enough memory: use fewer layers there (-ngl) or a smaller context (-c).  It has "
        mov     rdi, [r12+GD.heap]
        shr     rdi, 20
        call    out_dec
        PRINT   " MiB, "
        mov     rdi, [r12+GD.taken]
        shr     rdi, 20
        call    out_dec
        PRINT   " are taken, "
        mov     rdi, [gpu_asked]
        shr     rdi, 20
        call    out_dec
        PRINT   " more were asked for (Vulkan error "
        mov     edi, [vk_error]
        neg     edi
        call    out_dec
        PRINT   ")"
        jmp     fail_end

; After engine_layout: memory, weights and programs on the devices, and the new plan
gpu_ready:
        cmp     dword [gpu_layers], 0
        jne     .go
        ret
.go:
        SAVE    rbx, rbp, r12, r13, r14, r15
        call    gpu_cut                 ; the plan in pieces
        lea     r13, [gpu_has]
        mov     eax, [gpu_use]
        imul    rax, rax, GD_size
        lea     r12, [gpus]
        add     r12, rax
        mov     edi, GPU_WEIGHTS * GV_size
        call    mem_alloc
        mov     [r13+GH.weights], rax
        ; what the programs need
        xor     ebp, ebp
.piece:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        mov     r14d, [rbx+PZ.first]
.go_next:
        cmp     r14d, [rbx+PZ.last]
        jae     .piece_next
        imul    r15, r14, GO_size
        add     r15, [go_base]
        xor     ebx, ebx
.sym:
        cmp     ebx, [r15+GO.addrs]
        jae     .syms_done
        mov     eax, ebx
        shl     eax, 4
        lea     rcx, [r15+rax+GO.sym]
        mov     rsi, [rcx+GY.what]
        mov     eax, [rcx+GY.kind]
        cmp     eax, SY_WEIGHT
        je      .weight
        cmp     eax, SY_FLOATS
        jne     .sym_next
        mov     edx, [rcx+GY.ref]
        shl     rdx, 2
        jmp     .want
.weight:
        mov     rdi, rsi
        push    rsi
        call    gpu_type
        call    gpu_row
        pop     rsi
        mov     rdx, rax
        imul    rdx, [rsi+TN.ne1]
        imul    rdx, [rsi+TN.ne2]
.want:
        mov     rdi, r13
        call    gpu_want
.sym_next:
        inc     ebx
        jmp     .sym
.syms_done:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        inc     r14d
        jmp     .go_next
.piece_next:
        inc     ebp
        cmp     ebp, [part_n]
        jb      .piece

        ; weights: as many as fit into one piece of memory go together
        xor     ebp, ebp                ; first one of the piece
.weights:
        cmp     ebp, [r13+GH.count]
        jae     .weights_done
        mov     r14d, ebp
        xor     r15d, r15d              ; bytes
        mov     rbx, 2 << 30
        cmp     rbx, [r12+GD.largest]
        cmova   rbx, [r12+GD.largest]
.more:
        cmp     r14d, [r13+GH.count]
        jae     .enough
        imul    rax, r14, GV_size
        add     rax, [r13+GH.weights]
        mov     rcx, [rax+GV.bytes]
        add     rcx, 255
        and     rcx, -256
        lea     rdx, [r15+rcx]
        cmp     rdx, rbx
        jbe     .fits
        cmp     r14d, ebp
        jne     .enough                 ; (one alone has to go in any case)
.fits:
        mov     [rax+GV.address], r15   ; for now: where in the piece
        mov     r15, rdx
        inc     r14d
        jmp     .more
.enough:
        mov     rdi, r12
        mov     rsi, r13
        mov     rdx, r15
        call    gpu_piece
        mov     r15, rax                ; GM
.fill:
        imul    rbx, rbp, GV_size
        add     rbx, [r13+GH.weights]
        mov     rdi, r12
        mov     rsi, r15
        mov     rdx, [rbx+GV.address]
        mov     rcx, rbx
        call    gpu_load
        mov     rax, [r15+GM.address]
        add     [rbx+GV.address], rax
        inc     ebp
        cmp     ebp, r14d
        jb      .fill
        jmp     .weights
.weights_done:

        ; buffers, and what goes over with every batch
        xor     ebp, ebp
.buffer:
        lea     rcx, [bufs]
        mov     eax, ebp
        shl     eax, 4
        mov     esi, [rcx+rax+BF.width]
        shl     rsi, 2
        jz      .buffer_next
        mov     eax, [n_batch]
        cmp     ebp, B_MG
        jb      .columns
        imul    eax, [moe_used]
.columns:
        imul    rsi, rax
        imul    ecx, ebp, GM_size
        lea     rcx, [r13+rcx+GH.bufs]
        mov     rdi, r12
        mov     edx, GPU_OWN
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
.buffer_next:
        inc     ebp
        cmp     ebp, BUFS
        jb      .buffer
        mov     esi, GPU_HOST
        lea     r15, [ropes]
        mov     ebp, [ropes_n]
.rope:
        test    ebp, ebp
        jz      .ropes
        mov     rax, [r15+RC.stride]
        mov     ecx, [n_batch]
        imul    rax, rcx
        add     rsi, rax
        add     r15, RC_size
        dec     ebp
        jmp     .rope
.ropes:
        mov     rdi, r12
        mov     edx, GPU_BOTH
        lea     rcx, [r13+GH.batch]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
        call    .wide
        mov     rdi, r12
        mov     edx, GPU_BOTH
        lea     rcx, [r13+GH.up]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
        call    .wide
        mov     rdi, r12
        mov     edx, GPU_READ
        lea     rcx, [r13+GH.down]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no

        ; caches
        lea     r15, [layers]
        mov     ebp, [hp_layers]
.layer:
        cmp     dword [r15+LY.dev], 0
        je      .layer_next
        push    r12
        mov     r12, r15
        call    layer_ring
        pop     r12
        mov     ecx, [r15+LY.kv_heads]
        imul    rcx, rax
        mov     eax, [r15+LY.kcell]     ; (as many bytes as here)
        imul    rax, rcx
        add     rax, 255
        and     rax, -256
        mov     edx, [r15+LY.vcell]
        imul    rdx, rcx
        push    rax
        add     rdx, rax
        mov     rdi, r12
        mov     rsi, r13
        push    0
        call    gpu_cache
        pop     rcx
        pop     rcx
        mov     [r15+LY.dkeys], rax
        add     rax, rcx
        mov     [r15+LY.dvalues], rax
.layer_next:
        add     r15, LY_size
        dec     ebp
        jnz     .layer

        ; addresses and programs
        xor     ebp, ebp
.piece2:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        mov     r14d, [rbx+PZ.first]
.go2:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        cmp     r14d, [rbx+PZ.last]
        jae     .piece2_next
        imul    r15, r14, GO_size
        add     r15, [go_base]
        cmp     qword [r15+GO.program], 0
        je      .go2_next
        mov     rdi, r12
        mov     rsi, r13
        call    gpu_settle
.go2_next:
        inc     r14d
        jmp     .go2
.piece2_next:
        inc     ebp
        cmp     ebp, [part_n]
        jb      .piece2
        lea     rbx, [r13+GH.cmds]
        mov     ebp, 4
.cmd:
        mov     rdi, r12
        mov     rsi, rbx
        call    gpu_cmd_new
        call    gpu_check
        add     rbx, 8
        dec     ebp
        jnz     .cmd
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.wide:                                  ; -> rsi = bytes for one column or batch of every buffer
        lea     rcx, [bufs]
        xor     esi, esi
        xor     edx, edx
.wide_next:
        mov     eax, [rcx+BF.width]
        cmp     edx, B_L
        jne     .wide_many
        cmp     dword [all_logits], 0
        je      .wide_one
.wide_many:
        cmp     edx, B_MG
        jae     .wide_skip
        imul    eax, [n_batch]
.wide_one:
        lea     rsi, [rsi+rax*4+64]
.wide_skip:
        add     rcx, BF_size
        inc     edx
        cmp     edx, BUFS
        jb      .wide_next
        ret

; Caches share pieces of memory.  rdi = GD, rsi = GH, rdx = bytes -> rax = address
gpu_cache:
        SAVE    rbx, r12
        mov     rbx, rsi
        add     rdx, 255
        and     rdx, -256
        mov     r12, rdx
        call    gpu_piece
        mov     rax, [rax+GM.address]
        RESTORE rbx, r12
        ret

; Weights go over.  rdi = GD, rsi = GM, rdx = where in it, rcx = GV
gpu_load:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, 40
        mov     [rsp], rdi
        mov     [rsp+8], rsi
        mov     r12, rdx
        mov     r13, [rcx+GV.what]
        mov     r14, [rcx+GV.bytes]
        lea     rax, [gg_parts]         ; a tensor, or numbers?
        mov     rbx, r13
        mov     r15, r13                ; from where
        mov     rax, [gg_tens]
        mov     rcx, [gg_ntens]
        imul    rcx, rcx, TN_size
        add     rcx, rax
        cmp     r13, rax
        jb      .plain
        cmp     r13, rcx
        jae     .maybe_part
.tensor:
        mov     r15, [rbx+TN.data]
        mov     rdi, rbx
        call    gpu_type
        cmp     dword [rdx+GQ.pack], 0
        jne     .packed
        jmp     .plain
.maybe_part:                            ; (slot_part makes tensors, too: their weights are known by the size of a row)
        call    is_tensor
        jc      .tensor
.plain:
        mov     rbp, r14
        cmp     rbp, GPU_LAPS
        jbe     .lap
        mov     ebp, GPU_LAPS
.lap:
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, r12
        call    gpu_place
        mov     rdi, rax
        mov     rsi, r15
        mov     rcx, rbp
        rep     movsb
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, r12
        mov     rcx, rbp
        call    gpu_filled
        add     r15, rbp
        add     r12, rbp
        sub     r14, rbp
        jnz     .plain
.done:
        add     rsp, 40
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.packed:                                ; row by row, in another form
        mov     rdi, rbx
        call    gpu_row
        mov     [rsp+16], rax
        mov     eax, [rdx+GQ.pack]
        lea     rcx, [image_base]
        add     rax, rcx
        mov     [rsp+24], rax
.packed_lap:
        mov     eax, GPU_LAPS           ; whole rows
        xor     edx, edx
        div     qword [rsp+16]
        imul    rax, [rsp+16]
        mov     rbp, r14
        cmp     rbp, rax
        cmova   rbp, rax
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, r12
        call    gpu_place
        mov     [rsp+32], rax
        xor     r13d, r13d
.row:
        mov     rdi, [rsp+32]
        add     rdi, r13
        mov     rsi, r15
        push    rdi
        mov     rdi, rbx
        call    gpu_type
        mov     r8, rdx
        pop     rdi
        mov     rdx, rbx
        call    [rsp+24]
        add     r15, [rbx+TN.rowb]
        add     r13, [rsp+16]
        cmp     r13, rbp
        jb      .row
        mov     rdi, [rsp]
        mov     rsi, [rsp+8]
        mov     rdx, r12
        mov     rcx, rbp
        call    gpu_filled
        add     r12, rbp
        sub     r14, rbp
        jnz     .packed_lap
        jmp     .done

; How a row goes over: rdi = where, rsi = the row in the file, rdx = TN; r8 = GQ
pack_blocks:                            ; blocks that get two more bytes
        SAVE    rbx
        mov     ebx, [rdx+TN.ne0]
        mov     r9d, [r8+GQ.bytes]
        sub     r9d, 2
.next:
        mov     ecx, r9d
        rep     movsb
        mov     word [rdi], 0
        add     rdi, 2
        sub     ebx, 256
        ja      .next
        RESTORE rbx
        ret

pack_pairs:                             ; pairs of blocks of 32: what stands before their weights comes first
        SAVE    rbx, r12
        mov     ebx, [rdx+TN.ne0]
        mov     r9d, [r8+GQ.bytes]
        shr     r9d, 1                  ; bytes of a block
        mov     r10d, 2                 ; scale,
        mov     eax, [r8+GQ.type]
        cmp     eax, T_Q4_1
        je      .four
        cmp     eax, T_Q5_1
        jne     .next
.four:
        mov     r10d, 4                 ;   and what is added
.next:
        xor     r11d, r11d              ; which of the two
.half:
        mov     r12d, r11d
        imul    r12d, r10d
        xor     eax, eax
        test    ebx, ebx
        jle     .first_known            ; (there is no second block)
        mov     eax, [rsi]
.first_known:
        cmp     r10d, 4
        je      .word
        mov     [rdi+r12], ax
        jmp     .weights
.word:
        mov     [rdi+r12], eax
.weights:
        push    rdi
        push    rsi
        mov     ecx, r9d
        sub     ecx, r10d
        mov     eax, ecx
        imul    eax, r11d
        lea     rdi, [rdi+rax]
        lea     rdi, [rdi+r10*2]
        add     rsi, r10
        test    ebx, ebx
        jle     .nothing
        rep     movsb
        pop     rsi
        add     rsi, r9
        jmp     .placed
.nothing:
        xor     eax, eax
        rep     stosb
        pop     rsi
.placed:
        pop     rdi
        sub     ebx, 32
        inc     r11d
        cmp     r11d, 2
        jb      .half
        lea     rdi, [rdi+r9*2]
        test    ebx, ebx
        jg      .next
        RESTORE rbx, r12
        ret

pack_exponents:                         ; MXFP4: an exponent and 16 bytes with weights
        SAVE    rbx
        mov     ebx, [rdx+TN.ne0]
.next:
        call    .one
        mov     [rdi], eax
        push    rdi
        add     rdi, 4
        mov     ecx, 16
        rep     movsb
        xor     eax, eax
        cmp     ebx, 32
        jle     .none
        call    .one
        mov     ecx, 16
        rep     movsb
        jmp     .both
.none:
        mov     ecx, 4
        rep     stosd
        xor     eax, eax
.both:
        pop     rdx
        mov     [rdx+1], al
        sub     ebx, 64
        jg      .next
        RESTORE rbx
        ret
.one:                                   ; numbers are halves: one less.  (Next to nothing becomes nothing)
        movzx   eax, byte [rsi]
        inc     rsi
        test    eax, eax
        jz      .one_ret
        dec     eax
.one_ret:
        ret

is_tensor:                              ; rbx = what a GV names -> carry when it is a tensor (they are all in the list
        mov     eax, [go_count]             ;   of weights with their kind)
        imul    rax, rax, GO_size
        mov     rdx, [go_base]
        add     rax, rdx
.go:
        cmp     rdx, rax
        jae     .no
        mov     ecx, [rdx+GO.addrs]
        lea     rsi, [rdx+GO.sym]
.sym:
        test    ecx, ecx
        jz      .next
        cmp     [rsi+GY.what], rbx
        je      .found
        add     rsi, GY_size
        dec     ecx
        jmp     .sym
.next:
        add     rdx, GO_size
        jmp     .go
.found:
        cmp     dword [rsi+GY.kind], SY_WEIGHT
        jne     .no
        stc
        ret
.no:
        clc
        ret

; The addresses and pipelines of the GO r15.  rdi = GD, rsi = GH
gpu_settle:
        SAVE    rbx, rbp, r12, r13
        mov     r12, rdi
        mov     r13, rsi
        xor     ebp, ebp
.sym:
        cmp     ebp, [r15+GO.addrs]
        jae     .syms_done
        mov     eax, ebp
        shl     eax, 4
        lea     rbx, [r15+rax+GO.sym]
        mov     eax, [rbx+GY.kind]
        mov     rsi, [rbx+GY.what]
        cmp     eax, SY_BUF
        je      .buf
        cmp     eax, SY_WEIGHT
        je      .weight
        cmp     eax, SY_FLOATS
        je      .weight
        cmp     eax, SY_BATCH
        je      .batch
        cmp     eax, SY_ROPE
        je      .rope
        cmp     eax, SY_KEYS
        je      .keys
        cmp     eax, SY_VALUES
        je      .values
        xor     eax, eax
        jmp     .set
.buf:
        mov     eax, [rbx+GY.ref]
        mov     ecx, eax
        shr     ecx, 24
        and     eax, 0xFFFFFF
        shl     rax, 2
        imul    ecx, ecx, GM_size
        add     rax, [r13+rcx+GH.bufs+GM.address]
        jmp     .set
.weight:
        mov     rdi, r13
        call    gpu_have
        jmp     .set
.batch:
        mov     rax, [r13+GH.batch+GM.address]
        jmp     .set
.rope:
        mov     rax, [r13+GH.batch+GM.address]
        add     rax, GPU_HOST
        lea     rcx, [ropes]
.rope_next:
        cmp     rcx, rsi
        je      .set
        mov     edx, [n_batch]
        imul    rdx, [rcx+RC.stride]
        add     rax, rdx
        add     rcx, RC_size
        jmp     .rope_next
.keys:
        mov     rax, [rsi+LY.source]
        test    rax, rax
        cmovnz  rsi, rax
        mov     rax, [rsi+LY.dkeys]
        jmp     .set
.values:
        mov     rax, [rsi+LY.source]
        test    rax, rax
        cmovnz  rsi, rax
        mov     rax, [rsi+LY.dvalues]
.set:
        mov     [r15+rbp*8+GO.push], rax
        inc     ebp
        jmp     .sym
.syms_done:
        lea     rsi, [r15+GO.j1]
        call    .pipe
        mov     [r15+GO.pipe], rax
        cmp     dword [r15+GO.many], 0
        je      .ret
        lea     rsi, [r15+GO.j2]
        call    .pipe
        mov     [r15+GO.pipe+8], rax
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.pipe:
        lea     rdi, [jit_j]
        mov     ecx, 8
        rep     movsd
        mov     rdi, r12
        mov     rsi, [r15+GO.program]
        mov     rdx, [r15+GO.part]
        jmp     gpu_pipe

; ---- the new plan -------------------------------------------------------------------

; Writes the plan again: operations that stay, and b_gpu for the others.  plan_keep and plan_embd have to
; stand between two pieces, for decode stops there
gpu_cut:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     edi, GPU_PARTS * PZ_size
        call    mem_alloc
        mov     [part_list], rax
        mov     rdi, [plan_end]
        sub     rdi, [plan_base]
        add     rdi, 4096
        call    mem_alloc
        mov     r13, rax                ; the new plan
        mov     rax, [plan_base]
        mov     [old_plan], rax
        push    r13
        mov     r15, rax
        ; where the devices begin: the first layer that is there
        mov     eax, [hp_layers]
        sub     eax, [gpu_layers]
        lea     rcx, [layer_ops]
        mov     r12, [rcx+rax*8]        ; from here on
        mov     r14, [plan_end]
        cmp     dword [gpu_all], 0
        jne     .end_known
        mov     eax, [hp_layers]
        mov     r14, [rcx+rax*8]        ;   to here
.end_known:
        xor     ebp, ebp                ; 1 = a piece is open
        xor     r11d, r11d              ; which of the marks have been seen
.op:
        cmp     r15, [plan_keep]
        jne     .not_keep
        test    r11d, 1
        jnz     .not_keep
        or      r11d, 1
        mov     r8, r13
        xor     ebp, ebp
.not_keep:
        cmp     r15, [plan_embd]
        jne     .not_embd
        test    r11d, 2
        jnz     .not_embd
        or      r11d, 2
        mov     r9, r13
        xor     ebp, ebp
.not_embd:
        cmp     r15, [plan_end]
        jae     .done
        cmp     r15, r12
        jb      .here
        cmp     r15, r14
        jae     .here
        mov     rax, r15
        push    rdx
        call    op_index
        pop     rdx
        mov     ecx, [rax]
        add     ecx, [rax+4]
        test    ebp, ebp
        jnz     .longer
        mov     ebp, 1
        mov     edx, [part_n]
        cmp     edx, GPU_PARTS
        jae     jt_bad
        inc     dword [part_n]
        imul    rbx, rdx, PZ_size
        add     rbx, [part_list]
        mov     eax, [rax]
        mov     [rbx+PZ.first], eax
        mov     [rbx+PZ.op], r15
        lea     rax, [b_gpu]
        mov     [r13+OP.fn], rax
        mov     [r13+OP.p], rbx
        mov     dword [r13+OP.wait], 1
        add     r13, OP_size
.longer:
        mov     [rbx+PZ.last], ecx
        lea     rax, [r15+OP_size]
        mov     [rbx+PZ.op_end], rax
        jmp     .next
.here:
        xor     ebp, ebp
        mov     rsi, r15
        mov     rdi, r13
        mov     ecx, OP_size
        rep     movsb
        mov     r13, rdi
.next:
        add     r15, OP_size
        jmp     .op
.done:
        pop     rax
        mov     [plan_base], rax
        mov     [plan_end], r13
        mov     [plan_keep], r8
        mov     [plan_embd], r9
        ; what goes over and comes back.  Everything goes by the state of the tokens, and what is asked for in the end
        mov     rbx, [part_list]
        mov     eax, 1 << B_X
        cmp     dword [hp_layers], 0
        je      .carry
        mov     dword [rbx+PZ.up], eax
.carry:
        mov     rdx, [plan_base]
.piece:                                 ; what comes back when a piece is the last one of a run
        cmp     rdx, [plan_end]
        jae     .ret
        lea     rcx, [b_gpu]
        cmp     [rdx+OP.fn], rcx
        jne     .piece_next
        mov     rbx, [rdx+OP.p]
        add     rdx, OP_size
        mov     eax, 1 << B_L
        cmp     rdx, [plan_end]
        je      .down
        mov     eax, 1 << B_T
        cmp     rdx, [plan_embd]
        je      .down
        mov     eax, (1 << B_T) | (1 << B_X)
.down:
        mov     [rbx+PZ.down], eax
        jmp     .piece
.piece_next:
        add     rdx, OP_size
        jmp     .piece
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- running a piece -------------------------------------------------------------------

section .mbss
        alignb  8
gr_cols         resd 1                  ; what holds while commands are written
gr_first        resd 1
gr_cells        resd 1
gr_last         resq 1                  ; the pipeline that is bound
gr_down         resd 1
gr_which        resd 1
section CODE

; The operation of the plan: r15 = it, r12 = its place in the plan, r13 = where decode stops.  The pieces that
; follow at once are done with it; then r12 moves on
b_gpu:
        SAVE    rbx, rbp, r14
        sub     rsp, 56
        mov     rbx, [r15+OP.p]
        mov     eax, [rbx+PZ.first]
        mov     [rsp], eax
.together:
        mov     rax, [r12+OP.p]
        mov     ecx, [rax+PZ.last]
        mov     [rsp+4], ecx
        mov     ecx, [rax+PZ.down]
        mov     [gr_down], ecx
        lea     rax, [r12+OP_size]
        cmp     rax, r13
        jae     .known
        lea     rcx, [b_gpu]
        cmp     [rax+OP.fn], rcx
        jne     .known
        mov     r12, rax
        jmp     .together
.known:
        mov     eax, [d_n]
        mov     [rsp+8], eax
        mov     eax, [d_cols]
        mov     [rsp+12], eax
        mov     eax, [d_pick]
        mov     [rsp+16], eax
        mov     eax, [all_logits]
        or      eax, [d_all]
        mov     [rsp+20], eax
        mov     eax, [d_pos]            ; cells in use, in steps of 256
        add     eax, [d_n]
        add     eax, 255
        and     eax, -256
        mov     [rsp+24], eax
        mov     [gr_cells], eax
        mov     eax, [d_first]
        mov     [rsp+28], eax
        lea     rbp, [gpu_has]
        mov     eax, [gpu_use]
        imul    rax, rax, GD_size
        lea     r14, [gpus]
        add     r14, rax
        call    .over
        cmp     dword [opt_gpu_check], 0
        jne     .check
.cached_commands:
        ; were these commands written before?
        xor     ecx, ecx
.look:
        mov     eax, ecx
        shl     eax, 5
        lea     rdi, [rbp+rax+GH.keys]
        mov     rsi, rsp
        push    rcx
        mov     ecx, 8
        repe    cmpsd
        pop     rcx
        je      .written
        inc     ecx
        cmp     ecx, 4
        jb      .look
        mov     ecx, [rbp+GH.turn]
        inc     dword [rbp+GH.turn]
        and     ecx, 3
        mov     [rsp+32], ecx
        mov     [gt_cmd], ecx
        call    .write
        mov     ecx, [rsp+32]
        mov     eax, ecx
        shl     eax, 5
        lea     rdi, [rbp+rax+GH.keys]
        mov     rsi, rsp
        push    rcx
        mov     ecx, 8
        rep     movsd
        pop     rcx
        mov     eax, [gr_cols]
        mov     [rbp+rcx*8+GH.after], eax
        mov     eax, [gr_first]
        mov     [rbp+rcx*8+GH.after+4], eax
.written:
        mov     eax, [rbp+rcx*8+GH.after]
        mov     [gr_cols], eax
        mov     eax, [rbp+rcx*8+GH.after+4]
        mov     [gr_first], eax
        mov     rdi, r14
        mov     rsi, [rbp+rcx*8+GH.cmds]
        push    rcx
        push    rcx
        call    gpu_submit
        pop     rdi
        pop     rcx
        call    times_read
        call    .back
        add     rsp, 56
        RESTORE rbx, rbp, r14
        ret

.check:                                 ; --gpu-check: one operation after the other, there and here
        push    r12
        push    r15
        mov     rax, [rbx+PZ.op]
        mov     [rsp+32+16], rax        ; (behind the key)
        mov     rax, [r12+OP.p]
        mov     rax, [rax+PZ.op_end]
        mov     [rsp+40+16], rax
        mov     dword [gr_down], (1 << BUFS) - 2
.check_next:
        mov     r15, [rsp+32+16]
        cmp     r15, [rsp+40+16]
        jae     .checked
        mov     rax, [old_plan]
        xchg    rax, [plan_base]
        push    rax
        mov     rax, r15
        call    op_index
        pop     qword [plan_base]
        mov     ecx, [rax]
        mov     edx, [rax+4]
        add     edx, ecx
        mov     eax, [d_cols]
        push    rax
        sub     rsp, 24
        mov     [rsp], ecx
        mov     [rsp+4], edx
        xor     ecx, ecx
        call    .write
        mov     rdi, r14
        mov     rsi, [rbp+GH.cmds]
        call    gpu_submit
        add     rsp, 24
        pop     rax
        mov     [d_cols], eax
        push    rbx                     ; here
        push    rbp
        cmp     dword [r15+OP.wait], 0
        jne     .check_wait
        mov     [run_from], r15
        lea     rax, [r15+OP_size]
        mov     [run_to], rax
        lea     rdi, [job_columns]
        mov     esi, [d_cols]
        call    pool_run
        jmp     .check_done
.check_wait:
        call    [r15+OP.fn]
.check_done:
        pop     rbp
        pop     rbx
        call    gpu_compare
        ; it goes on with the numbers from here
        mov     r12d, [rbx+PZ.up]
        mov     dword [rbx+PZ.up], (1 << BUFS) - 2
        push    qword [d_cols]
        call    .over
        pop     qword [d_cols]
        push    r12
        mov     eax, [gr_down]
        push    rax
        mov     dword [gr_down], 0
        push    0                       ; (from GO 0 to 0)
        xor     ecx, ecx
        call    .write
        add     rsp, 8
        pop     rax
        mov     [gr_down], eax
        mov     rdi, r14
        mov     rsi, [rbp+GH.cmds]
        call    gpu_submit
        pop     r12
        mov     [rbx+PZ.up], r12d
        add     qword [rsp+32+16], OP_size
        jmp     .check_next
.checked:
        pop     r15
        pop     r12
        add     rsp, 56
        RESTORE rbx, rbp, r14
        ret

.over:                                  ; what this batch needs is put where the device sees it
        mov     rdi, [rbp+GH.batch+GM.map]
        mov     eax, [d_pos]
        mov     [rdi], eax
        mov     eax, [d_n]
        mov     [rdi+4], eax
        add     rdi, GPU_HOST
        lea     rdx, [ropes]
        mov     r8d, [ropes_n]
.rope:
        test    r8d, r8d
        jz      .ropes_done
        mov     rsi, [rdx+RC.tab]
        mov     ecx, [d_n]
        imul    rcx, [rdx+RC.stride]
        push    rdi
        rep     movsb
        pop     rdi
        mov     ecx, [n_batch]
        imul    rcx, [rdx+RC.stride]
        add     rdi, rcx
        add     rdx, RC_size
        dec     r8d
        jmp     .rope
.ropes_done:
        mov     rdi, [rbp+GH.up+GM.map]
        xor     edx, edx
.up:
        bt      [rbx+PZ.up], edx
        jnc     .up_next
        call    .buffer
        mov     rsi, [r8+BF.ptr]
        rep     movsb
        add     rdi, 63
        and     rdi, -64
.up_next:
        inc     edx
        cmp     edx, BUFS
        jb      .up
        ret
.buffer:                                ; edx = buffer -> r8 = BF, rcx = bytes of its columns
        mov     eax, edx
        shl     eax, 4
        lea     r8, [bufs]
        add     r8, rax
        mov     ecx, [r8+BF.width]
        imul    ecx, [d_cols]
        shl     rcx, 2
        ret

.back:                                  ; what is needed here
        mov     eax, [gr_cols]
        mov     [d_cols], eax
        mov     eax, [gr_first]
        mov     [d_first], eax
        mov     rsi, [rbp+GH.down+GM.map]
        xor     edx, edx
.down:
        bt      [gr_down], edx
        jnc     .down_next
        call    .buffer
        test    ecx, ecx
        jz      .down_next
        mov     rdi, [r8+BF.ptr]
        rep     movsb
        add     rsi, 63
        and     rsi, -64
.down_next:
        inc     edx
        cmp     edx, BUFS
        jb      .down
        ret

.write:                                 ; the commands: number ecx, (what for: 8 more bytes on the stack)
        SAVE    r12, r13, r15
        mov     r12, [rbp+rcx*8+GH.cmds]
        mov     eax, [d_cols]
        mov     [gr_cols], eax
        mov     eax, [d_first]
        mov     [gr_first], eax
        mov     qword [gr_last], 0
        mov     rsi, r12
        call    gpu_begin
        call    times_begin
        ; buffers that come over
        xor     r13d, r13d
        xor     r15d, r15d              ; where in the memory for it
.copy_up:
        bt      [rbx+PZ.up], r13d
        jnc     .copy_up_next
        mov     edx, r13d
        call    .buffer
        test    ecx, ecx
        jz      .copy_up_next
        lea     rdx, [vk_info]
        mov     [rdx], r15
        mov     qword [rdx+8], 0
        mov     [rdx+16], rcx
        add     r15, rcx
        add     r15, 63
        and     r15, -64
        imul    eax, r13d, GM_size
        VK      CmdCopyBuffer, r12, qword [rbp+GH.up+GM.buffer], qword [rbp+rax+GH.bufs+GM.buffer], 1, rdx
.copy_up_next:
        inc     r13d
        cmp     r13d, BUFS
        jb      .copy_up
        call    .wait
        mov     r13d, [rsp+4*8+0]       ; first GO (behind three registers and the way back)
.go:
        cmp     r13d, [rsp+4*8+4]
        jae     .gone
        imul    r15, r13, GO_size
        add     r15, [go_base]
        call    .one
        call    times_mark
        inc     r13d
        jmp     .go
.gone:
        ; and those that go back
        call    .wait
        mov     eax, [gr_cols]
        mov     ecx, [d_cols]
        push    rcx
        mov     [d_cols], eax
        xor     r13d, r13d
        xor     r15d, r15d
.copy_down:
        bt      [gr_down], r13d
        jnc     .copy_down_next
        mov     edx, r13d
        call    .buffer
        test    ecx, ecx
        jz      .copy_down_next
        lea     rdx, [vk_info]
        mov     qword [rdx], 0
        mov     [rdx+8], r15
        mov     [rdx+16], rcx
        add     r15, rcx
        add     r15, 63
        and     r15, -64
        imul    eax, r13d, GM_size
        VK      CmdCopyBuffer, r12, qword [rbp+rax+GH.bufs+GM.buffer], qword [rbp+GH.down+GM.buffer], 1, rdx
.copy_down_next:
        inc     r13d
        cmp     r13d, BUFS
        jb      .copy_down
        call    .wait
        pop     rcx
        mov     [d_cols], ecx
        VK      EndCommandBuffer, r12
        call    gpu_check
        RESTORE r12, r13, r15
        ret

.wait:                                  ; everything before is finished, and seen by what follows
        lea     rdx, [vk_info]
        mov     dword [rdx], 46
        mov     qword [rdx+8], 0
        mov     dword [rdx+16], 0x1040  ; written by programs and copies,
        mov     dword [rdx+20], 0x3860  ;   read by them, and here
        mov     ecx, 0x1800
        mov     r8d, 0x5800
        VK      CmdPipelineBarrier, r12, rcx, r8, 0, 1, rdx, 0, 0, 0, 0
        ret

.one:                                   ; r15 = GO
        mov     eax, [r15+GO.crop]
        test    eax, eax
        jz      .runs
        mov     ecx, [all_logits]
        or      ecx, [d_all]
        jnz     .one_ret                ; all columns go on
        cmp     eax, 2
        je      .cropped
        cmp     dword [d_pick], 0
        je      .one_ret                ; the first column is the right one
.runs:
        cmp     dword [r15+GO.beside], 0
        jne     .no_wait
        call    .wait
.no_wait:
        ; numbers that are known now
        xor     ecx, ecx
.fix:
        cmp     ecx, [r15+GO.fixes]
        jae     .fixed
        mov     eax, [r15+rcx*8+GO.fix+4]
        call    .value
        mov     edx, [r15+GO.addrs]
        lea     r8, [r15+rdx*8+GO.push]
        mov     edx, [r15+rcx*8+GO.fix]
        mov     [r8+rdx*4], eax
        inc     ecx
        jmp     .fix
.fixed:
        xor     r10d, r10d              ; which of the two
        cmp     dword [r15+GO.many], 0
        je      .chosen
        mov     eax, [gr_cols]
        cmp     eax, [r15+GO.many]
        jb      .chosen
        inc     r10d
.chosen:
        mov     [gr_which], r10d
        push    r10
        mov     rax, [r15+r10*8+GO.pipe]
        cmp     rax, [gr_last]
        je      .bound
        mov     [gr_last], rax
        VK      CmdBindPipeline, r12, 1, rax
.bound:
        mov     eax, [r15+GO.addrs]
        mov     ecx, [r15+GO.nums]
        lea     eax, [rax*8]
        lea     eax, [rax+rcx*4]
        lea     rdx, [r15+GO.push]
        VK      CmdPushConstants, r12, qword [r14+GD.layout], 0x20, 0, rax, rdx
        pop     r10
        mov     eax, [r15+GO.yk]
        call    .value
        test    eax, eax
        cmovz   eax, [r15+GO.y]
        mov     r9d, [r15+r10*8+GO.div+4]
        lea     eax, [rax+r9-1]
        xor     edx, edx
        div     r9d
        mov     r8d, eax
        mov     eax, [r15+GO.xk]
        call    .value
        test    eax, eax
        cmovz   eax, [r15+GO.x]
        mov     r9d, [r15+r10*8+GO.div]
        lea     eax, [rax+r9-1]
        xor     edx, edx
        div     r9d
        mov     ecx, [r15+GO.z]
        VK      CmdDispatch, r12, rax, r8, rcx
.one_ret:
        ret
.cropped:
        mov     dword [gr_cols], 1
        mov     eax, [d_pick]
        mov     [gr_first], eax
        ret
.value:                                 ; eax = FX_* -> eax
        cmp     eax, FX_COLS
        je      .cols
        cmp     eax, FX_CELLS
        je      .cells
        cmp     eax, FX_FIRST
        je      .first
        cmp     eax, FX_PICK
        je      .pick
        xor     eax, eax
        ret
.cols:
        mov     eax, [gr_cols]
        ret
.first:
        mov     eax, [gr_first]
        ret
.pick:
        mov     eax, [d_pick]
        ret
.cells:
        mov     eax, [gr_cells]
        cmp     eax, [r15+GO.ring]
        cmova   eax, [r15+GO.ring]
        ret

; ---- --gpu-times: what each kind of program takes ------------------------------

GPU_MARKS       equ 4096

struc TK                                ; programs of a kind
  .program      resq 1
  .part         resq 1
  .which        resd 1                  ; for few columns or for many
  .rows         resd 1
  .items        resd 1
  .count        resd 1
  .ticks        resq 1
endstruc

section .mbss
        alignb  8
gt_pool         resq 4                  ; for each of the commands: marks,
gt_n            resd 4                  ;   how many,
gt_cmd          resd 1                  ; which one is being written
gt_kinds        resd 1
gt_go           resq 4                  ;   and what stands before each: GO
gt_which        resd 4 * GPU_MARKS
gt_table        resb 256 * TK_size
gt_ticks        resq GPU_MARKS
section CODE

times_begin:                            ; r12 = commands, r14 = GD
        cmp     dword [opt_gpu_times], 0
        je      .ret
        SAVE    rbx
        mov     ebx, [gt_cmd]
        lea     rax, [gt_pool]
        cmp     qword [rax+rbx*8], 0
        jne     .there
        mov     eax, 11
        call    vk_new
        mov     dword [rdx+20], 2
        mov     dword [rdx+24], GPU_MARKS
        lea     rcx, [gt_pool]
        lea     rcx, [rcx+rbx*8]
        VK      CreateQueryPool, qword [r14+GD.device], rdx, 0, rcx
        call    gpu_check
        mov     edi, 8 * GPU_MARKS
        call    mem_alloc
        lea     rcx, [gt_go]
        mov     [rcx+rbx*8], rax
.there:
        lea     rax, [gt_n]
        mov     dword [rax+rbx*4], 0
        lea     rax, [gt_pool]
        VK      CmdResetQueryPool, r12, qword [rax+rbx*8], 0, GPU_MARKS
        push    r15
        xor     r15d, r15d
        call    times_mark
        pop     r15
        RESTORE rbx
.ret:
        ret

times_mark:                             ; r12 = commands, r15 = GO that was written last
        cmp     dword [opt_gpu_times], 0
        je      .ret
        SAVE    rbx, rbp
        mov     ebx, [gt_cmd]
        lea     rax, [gt_n]
        mov     ebp, [rax+rbx*4]
        cmp     ebp, GPU_MARKS
        jae     .full
        inc     dword [rax+rbx*4]
        lea     rax, [gt_go]
        mov     rax, [rax+rbx*8]
        mov     [rax+rbp*8], r15
        mov     ecx, ebx
        imul    ecx, ecx, GPU_MARKS
        add     ecx, ebp
        lea     rax, [gt_which]
        mov     edx, [gr_which]
        mov     [rax+rcx*4], edx
        lea     rax, [gt_pool]
        VK      CmdWriteTimestamp, r12, 0x800, qword [rax+rbx*8], rbp
.full:
        RESTORE rbx, rbp
.ret:
        ret

times_read:                             ; edi = which commands are done, r14 = GD
        cmp     dword [opt_gpu_times], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13, r15
        mov     ebx, edi
        lea     rax, [gt_n]
        mov     r12d, [rax+rbx*4]
        lea     rax, [gt_pool]
        lea     rdx, [gt_ticks]
        VK      GetQueryPoolResults, qword [r14+GD.device], qword [rax+rbx*8], 0, r12, 8*GPU_MARKS, rdx, 8, 3
        call    gpu_check
        mov     ebp, 1
.next:
        cmp     ebp, r12d
        jae     .done
        lea     rax, [gt_go]
        mov     rax, [rax+rbx*8]
        mov     r15, [rax+rbp*8]
        lea     rax, [gt_ticks]
        mov     r13, [rax+rbp*8]
        sub     r13, [rax+rbp*8-8]
        ; what kind is it?
        mov     ecx, ebx
        imul    ecx, ecx, GPU_MARKS
        add     ecx, ebp
        lea     rax, [gt_which]
        mov     r8d, [rax+rcx*4]
        mov     eax, [r15+GO.addrs]
        lea     rax, [r15+rax*8+GO.push]
        mov     r9d, [rax]              ; rows
        mov     r10d, [rax+16]          ; items
        mov     rsi, [r15+GO.program]
        mov     rdi, [r15+GO.part]
        lea     rdx, [gt_table]
        xor     ecx, ecx
.look:
        cmp     ecx, [gt_kinds]
        jae     .new
        cmp     [rdx+TK.program], rsi
        jne     .other
        cmp     [rdx+TK.part], rdi
        jne     .other
        cmp     [rdx+TK.which], r8d
        jne     .other
        cmp     [rdx+TK.rows], r9d
        jne     .other
        cmp     [rdx+TK.items], r10d
        je      .found
.other:
        add     rdx, TK_size
        inc     ecx
        jmp     .look
.new:
        cmp     ecx, 256
        jae     .skip
        inc     dword [gt_kinds]
        mov     [rdx+TK.program], rsi
        mov     [rdx+TK.part], rdi
        mov     [rdx+TK.which], r8d
        mov     [rdx+TK.rows], r9d
        mov     [rdx+TK.items], r10d
.found:
        inc     dword [rdx+TK.count]
        add     [rdx+TK.ticks], r13
.skip:
        inc     ebp
        jmp     .next
.done:
        RESTORE rbx, rbp, r12, r13, r15
.ret:
        ret

times_show:                             ; at the end
        cmp     dword [opt_gpu_times], 0
        je      .ret
        SAVE    rbx, rbp, r12
        lea     rbx, [gt_table]
        mov     ebp, [gt_kinds]
        lea     r12, [gpus]
        mov     eax, [gpu_use]
        imul    rax, rax, GD_size
        add     r12, rax
.next:
        test    ebp, ebp
        jz      .done
        lea     rcx, [gt_names]
.name:
        mov     eax, [rcx]
        lea     rdi, [rcx+4]
        add     rcx, 12
        test    eax, eax
        jz      .named
        lea     rdx, [image_base]
        add     rax, rdx
        cmp     rax, [rbx+TK.program]
        jne     .name
.named:
        call    out_z
        PRINT   " part "
        mov     edi, [rbx+TK.part]
        lea     rcx, [image_base]
        test    edi, edi
        jz      .no_part
        sub     edi, ecx
.no_part:
        call    out_dec
        mov     edi, [rbx+TK.which]
        test    edi, edi
        jz      .few
        PRINT   " many"
.few:
        PRINT   ", "
        mov     edi, [rbx+TK.rows]
        call    out_dec
        PRINT   " x "
        mov     edi, [rbx+TK.items]
        call    out_dec
        PRINT   ": "
        mov     edi, [rbx+TK.count]
        call    out_dec
        PRINT   " times, ms: "
        cvtsi2ss xmm0, qword [rbx+TK.ticks]
        mulss   xmm0, [r12+GD.tick]
        divss   xmm0, [gt_million]
        mov     edi, 2
        call    out_f32
        PRINT   10
        add     rbx, TK_size
        dec     ebp
        jmp     .next
.done:
        lea     rdi, [gt_table]
        mov     ecx, 256 * TK_size / 8
        xor     eax, eax
        rep     stosq
        mov     [gt_kinds], eax
        RESTORE rbx, rbp, r12
.ret:
        ret

section .rdata
        align   4, db 0
gt_million:     dd 1000000.0
%macro GTNAME 2
        dd      %1
%%at:   db      %2
        times 8-($-%%at) db 0
%endmacro
gt_names:
        GTNAME  sh_mul, "matrix"
        GTNAME  sh_each, "each"
        GTNAME  sh_norm, "norm"
        GTNAME  sh_rope, "rope"
        GTNAME  sh_store, "store"
        GTNAME  sh_attn, "attend"
        GTNAME  sh_pick, "pick"
        GTNAME  0, "?"
section CODE

; --gpu-check: is what the operation r15 left there (it is in GH.down of rbp) the same as here?
gpu_compare:
        SAVE    rbx, r12, r13
        cmp     dword [d_pos], 0
        jne     .ret
        lea     rax, [b_mul]
        cmp     [r15+OP.fn], rax
        je      .matrices
        mov     eax, [r15+OP.to]
        test    eax, eax
        jz      .ret
        mov     ecx, [r15+OP.n]
        imul    ecx, [r15+OP.m]
        lea     rdx, [c_query]          ; (is done elsewhere there)
        cmp     [r15+OP.fn], rdx
        je      .ret
        lea     rdx, [b_attn]
        cmp     [r15+OP.fn], rdx
        jne     .sized
        mov     rdx, [r15+OP.p]
        mov     ecx, [rdx+LY.heads]
        imul    ecx, [rdx+LY.hvp]
.sized:
        test    ecx, ecx
        jz      .ret
        call    .one
.ret:
        RESTORE rbx, r12, r13
        ret
.matrices:
        mov     r12, [r15+OP.p]
        mov     r13d, [r15+OP.m]
.matrix:
        mov     eax, [r12+8]
        mov     rcx, [r12]
        mov     ecx, [rcx+TN.ne1]
        call    .one
        add     r12, 16
        dec     r13d
        jnz     .matrix
        jmp     .ret
.one:                                   ; eax = reference, ecx = floats
        SAVE    r12, r13, rbx
        mov     ebx, ecx
        mov     r13d, eax
        ; where the buffer is among those that came back
        mov     r8d, eax
        shr     r8d, 24
        mov     rsi, [rbp+GH.down+GM.map]
        mov     edx, 1
.skip:
        lea     rdi, [bufs]
        mov     eax, edx
        shl     eax, 4
        mov     ecx, [rdi+rax+BF.width]
        cmp     edx, r8d
        je      .there
        imul    ecx, [gr_cols]
        shl     rcx, 2
        jz      .skip_next
        lea     rsi, [rsi+rcx+63]
        and     rsi, -64
.skip_next:
        inc     edx
        jmp     .skip
.there:
        mov     rdi, [rdi+rax+BF.ptr]
        mov     r12d, ecx               ; stride
        and     r13d, 0xFFFFFF
        lea     rdi, [rdi+r13*4]
        lea     rsi, [rsi+r13*4]
        xorps   xmm0, xmm0              ; largest difference
        xorps   xmm1, xmm1              ;   and number
        pcmpeqd xmm3, xmm3
        psrld   xmm3, 1                 ; without signs
        xor     r8d, r8d
        xor     r9d, r9d
        xor     r10d, r10d
.column:
        xor     ecx, ecx
.float:
        movss   xmm2, [rdi+rcx*4]
        movss   xmm4, [rsi+rcx*4]
        subss   xmm4, xmm2
        andps   xmm2, xmm3
        andps   xmm4, xmm3
        maxss   xmm1, xmm2
        ucomiss xmm4, xmm0
        jp      .worse
        jbe     .good
.worse:
        movaps  xmm0, xmm4
        mov     r10d, ecx
        mov     r9d, r8d
.good:
        inc     ecx
        cmp     ecx, ebx
        jb      .float
        lea     rdi, [rdi+r12*4]
        lea     rsi, [rsi+r12*4]
        inc     r8d
        cmp     r8d, [gr_cols]
        jb      .column
        sub     rsp, 32
        movss   [rsp], xmm0
        movss   [rsp+4], xmm1
        mov     [rsp+8], r10d
        mov     [rsp+12], r9d
        PRINT   "operation "
        mov     rdi, [r15+OP.fn]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   ": difference "
        movss   xmm0, [rsp]
        mov     edi, 7
        call    out_f32
        PRINT   " of "
        movss   xmm0, [rsp+4]
        mov     edi, 3
        call    out_f32
        PRINT   ", number "
        mov     edi, [rsp+8]
        call    out_dec
        PRINT   " of "
        mov     edi, ebx
        call    out_dec
        PRINT   ", column "
        mov     edi, [rsp+12]
        call    out_dec
        PRINT   10
        add     rsp, 32
        RESTORE r12, r13, rbx
        ret

; What a model has on the devices goes away
gpu_close:
        cmp     dword [gpu_layers], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13
        lea     r13, [gpu_has]
        mov     eax, [gpu_use]
        imul    rax, rax, GD_size
        lea     r12, [gpus]
        add     r12, rax
        VK      DeviceWaitIdle, qword [r12+GD.device]
        lea     rbx, [r13+GH.pieces]
        mov     ebp, 64
        call    .free
        lea     rbx, [r13+GH.bufs]
        mov     ebp, BUFS + 3
        call    .free
        RESTORE rbx, rbp, r12, r13
.ret:
        ret
.free:
        mov     rdi, r12
        mov     rsi, rbx
        call    gpu_release
        add     rbx, GM_size
        dec     ebp
        jnz     .free
        ret
%else
gpu_choose:
gpu_ready:
gpu_close:
times_show:
        ret
%endif
