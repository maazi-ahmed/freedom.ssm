; ======================================================================
; offload.asm - layers of the model on graphics processors
;
; The plan (plan.asm) stays what it is.  For every operation we look for a
; program that does the same on the device (a list of GO); where all
; operations of a layer have one, the layer can go there.  Then the plan
; is written once more: pieces that run here, and pieces that a device does
; at one go (devices.asm).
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
  .own          resd 1                  ; 1 = it is run for every text of the batch
  .beside       resd 1                  ; 1 = does not have to wait for the one before
  .push         resb 128
  .sym          resb 6 * GY_size
  .fix          resd 2 * 6              ; which number, FX_*
  .copy         resd 2                  ; 1 = this buffer comes over, 2 = goes back
endstruc

GO_MOST         equ 40000
GPU_PARTS       equ 1024                ; pieces of the plan
GPU_WEIGHTS     equ 16384
GPU_PIECES      equ 1024                ; pieces of memory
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
  .pieces       resb GPU_PIECES * GM_size
  .piece_n      resd 1
                resd 1
  .bufs         resb BUFS * GM_size
  .batch        resb GM_size            ; numbers and angles that change with every batch
  .up           resb GM_size            ; what goes there,
  .down         resb GM_size            ;   and what comes back
  .cmds         resq 4                  ; commands that were written,
  .keys         resq 4                  ;   and what for
  .after        resd 4                  ; 1 = then only the columns that are wanted are left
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
        mov     rax, [r15+OP.p]
        mov     ecx, [rax+LY.same]      ; keys that are values, too, and cells made of several tokens
        or      ecx, [rax+LY.ratio]
        jnz     g2_bad
        SAVE    rbx, r12
        mov     r12, rax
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
        or      eax, [r12+LY.picks]
        or      eax, [r12+LY.same]
        or      eax, [r12+LY.ratio]
        or      eax, [r12+LY.sees]
        or      rax, [r12+LY.bias]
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
%endif
