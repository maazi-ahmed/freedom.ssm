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
FX_SEE          equ 5                   ;   word offset of see_end[] in SY_BATCH (vs_square)

; what an address stands for
SY_BUF          equ 1                   ; a reference to a buffer,
SY_WEIGHT       equ 2                   ;   a tensor,
SY_FLOATS       equ 3                   ;   numbers that are here in memory,
SY_KEYS         equ 4                   ;   the caches of a layer,
SY_VALUES       equ 5
SY_BATCH        equ 6                   ;   what changes with every batch,
SY_ROPE         equ 7                   ;   cosines and sines,
SY_CHOICE       equ 8                   ;   the experts that every column asks,
SY_STATE        equ 9                   ;   the memory of a recurrent layer, from a byte on

struc GY
  .kind         resd 1
  .ref          resd 1                  ; reference, or how many floats
  .what         resq 1
endstruc

struc GO                                ; a program that is run
  .program      resq 1
  .part         resq 1
  .pipe         resq 3                  ; for few columns, for many, and for tiles
  .j1           resd 8
  .j2           resd 8
  .j3           resd 8
  .div          resd 6                  ; x and y of the first one: what an invocation or group does at once, then
                                        ;   of the others
  .many         resd 1                  ; from so many columns on the second one is used, 0 = there is none
  .tiles        resd 1                  ; the same for the third one, when the device multiplies matrices
  .experts      resd 1                  ; and then it is for so many experts,
  .least        resd 1                  ;   and this one only for so many columns, on devices that do that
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
  .sym          resb 8 * GY_size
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
  .choice       resb GM_size            ; the experts of every column, then their weights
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
opt_gpu_list    resd 1
opt_tiles       resd 1                  ; for tests: from so many columns on they are used
opt_no_coop     resd 1                  ; matrix units of the devices are not used
opt_gpu_apart   resd 1                  ; for tests: memory of the devices is only reached with copies
opt_gpu_times   resd 1
opt_gpu_memory  resd 1                  ; --gpu-memory: MiB of each device, the most that is taken

section .mbss
        alignb  8
go_base         resq 1
go_at           resq 1                  ; the GO being written
go_count            resd 1
g2_moe_in       resd 1                  ; what the experts work on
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
plan_after      resd 1                  ; buffers that are read when the plan is done (a worker sends them on)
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
  .wrote        resd 1                  ; those that it, and the pieces before it on the same device, change
                resd 1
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
        cmp     eax, ACT_SITU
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
        cmp     r12d, EA_GATE
        jne     .own_numbers
        cmp     dword [r15+OP.i], ACT_CLAMPED
        jb      .own_numbers
        mov     rax, [r15+OP.q]         ; the limits of the activation
        NUM     [rax]
        mov     rax, [r15+OP.q]
        xor     ecx, ecx
        cmp     dword [r15+OP.i], ACT_SITU
        cmove   ecx, [rax+4]
        NUM     ecx
        jmp     .numbers_there
.own_numbers:
        NUM     [r15+OP.f]
        NUM     [r15+OP.g]
.numbers_there:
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
        or      eax, [r12+LY.block]
        or      eax, [r12+LY.picks]
        or      eax, [r12+LY.same]
        or      eax, [r12+LY.ratio]
        or      eax, [r12+LY.sees]
        or      rax, [r12+LY.bias]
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
        mov     edx, 8
        cmp     dword [rbx+GO.j1+16], 1
        jbe     .columns
        mov     edx, 4
.columns:
        mov     [rbx+GO.j2+12], edx
        mov     [rbx+GO.div+12], edx
        mov     dword [rbx+GO.many], 2
        imul    eax, edx
        mov     [rbx+GO.j2+4], eax
        mov     dword [rbx+GO.div+8], 1
        mov     eax, [r15+OP.from]      ; can queries and keys be read four at a time?
        call    ref_stride
        or      eax, [r12+LY.hkp]
        or      eax, [r15+OP.from]
        test    eax, 7
        setz    al
        movzx   eax, al
        mov     [rbx+GO.j1+8], eax
        mov     [rbx+GO.j2+8], eax
        ; tiles of 64 columns: these are needed for it, and values the same way
        mov     dword [rbx+GO.tiles], 0
        test    eax, eax
        jz      .no_tiles
        test    dword [r12+LY.hvp], 7
        jnz     .no_tiles
        mov     eax, 16
        cmp     dword [opt_tiles], 0
        cmovne  eax, [opt_tiles]
        mov     [rbx+GO.tiles], eax
        mov     dword [rbx+GO.j3], 64
        mov     dword [rbx+GO.j3+8], 1
        mov     eax, [r12+LY.hkp]
        add     eax, 63
        shr     eax, 6
        mov     [rbx+GO.j3+12], eax
        mov     eax, [r12+LY.hvp]
        add     eax, 63
        shr     eax, 6
        mov     [rbx+GO.j3+16], eax
        mov     dword [rbx+GO.div+16], 1
        mov     dword [rbx+GO.div+20], 64
.no_tiles:
        xor     eax, eax
        cmp     [rc_softcap], eax
        setne   al
        mov     [rbx+GO.j1+20], eax
        mov     [rbx+GO.j2+20], eax
        mov     [rbx+GO.j3+20], eax
        mov     eax, [kc_exact]
        mov     [rbx+GO.j1+24], eax
        mov     [rbx+GO.j2+24], eax
        mov     [rbx+GO.j3+24], eax
        xor     eax, eax
        cmp     dword [r12+LY.window], 0
        je      .no_chunks
        cmp     [r12+LY.chunked], eax
        je      .no_chunks
        mov     al, 2
.no_chunks:
        cmp     qword [r12+S_SINKS+SL.w], 0
        je      .no_sinks
        test    eax, eax
        jnz     .bad
        mov     al, 1
.no_sinks:
        cmp     dword [vs_square], 0
        je      .no_square
        test    eax, eax
        jnz     .bad
        mov     al, 3
.no_square:
        mov     [rbx+GO.j1+28], eax
        mov     [rbx+GO.j2+28], eax
        mov     [rbx+GO.j3+28], eax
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
        mov     rdx, [r12+S_SINKS+SL.w]
        test    rdx, rdx
        jz      .sinks_there
        mov     rdx, [rdx+TN.data]
.sinks_there:
        mov     esi, [r12+LY.heads]
        call    go_floats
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
        FIX     FX_SEE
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
  .tables       resd 1                  ; 1 = it needs the tables of grids.asm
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
        mov     ecx, [r14+GQ.shift]     ; an item reads whole vectors: rows have to have as many
        mov     eax, -1
        shl     eax, cl
        not     eax
        and     eax, 3
        test    [r12+TN.ne0], eax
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
        mov     eax, 4                  ; rows
        cmp     dword [r12+TN.ne1], 4 * 65535
        jbe     .rows
        add     eax, eax                ; (some devices take no more groups than that)
.rows:
        imul    ecx, eax
        mov     [rbx+GO.j1+4], ecx
        mov     [rbx+GO.j1+8], eax
        mov     dword [rbx+GO.j1+12], 1
        mov     dword [rbx+GO.j1+16], 1
        mov     [rbx+GO.div], eax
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
        ; still more: tiles of 64 x 64
        mov     [rbx+GO.j3+24], ecx
        mov     eax, 16
        cmp     dword [opt_tiles], 0
        cmovne  eax, [opt_tiles]
        mov     [rbx+GO.tiles], eax
        mov     eax, 64
        mov     [rbx+GO.j3], eax
        mov     [rbx+GO.div+16], eax
        mov     [rbx+GO.div+20], eax
        mov     dword [rbx+GO.j3+8], 1
        mov     dword [rbx+GO.j3+16], 2
        mov     ecx, [r14+GQ.shift]
        mov     edx, eax
        shr     edx, cl
        mov     [rbx+GO.j3+28], edx
        mov     edx, 1
        shl     edx, cl
        mov     [rbx+GO.j3+12], edx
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
        xor     edx, edx                ; weights that are entries of tables need those
        cmp     dword [r14+GQ.tables], 0
        je      .no_tables
        lea     rdx, [grid_2xxs]
.no_tables:
        mov     esi, GRID_WORDS
        call    go_floats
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

; The scores of a column become a choice of experts and their weights: they stay in memory of the device (SY_CHOICE)
g2_route:
        SAVE    rbx, r12
        cmp     dword [r15+OP.g], 1
        ja      .bad
        mov     eax, [r15+OP.i]
        cmp     eax, GATE_SOFTPLUS
        ja      .bad
        lea     rsi, [sh_route]
        xor     edi, edi
        call    go_new
        mov     eax, [r15+OP.n]
        mov     ecx, 64                 ; invocations of a group
        cmp     eax, ecx
        jae     .group
        mov     ecx, 32
.group:
        mov     [rbx+GO.j1], ecx
        add     eax, [r15+OP.m]
        add     eax, 64
        mov     [rbx+GO.j1+4], eax
        mov     eax, [r15+OP.i]
        mov     [rbx+GO.j1+8], eax
        mov     eax, [r15+OP.j]
        mov     [rbx+GO.j1+12], eax
        xor     eax, eax
        cmp     [r15+OP.p], rax
        setne   al
        mov     [rbx+GO.j1+16], eax
        xor     eax, eax
        cmp     [r15+OP.q], rax
        setne   al
        mov     [rbx+GO.j1+20], eax
        mov     dword [rbx+GO.xk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     eax, SY_CHOICE
        call    go_sym
        mov     rdx, [r15+OP.p]
        mov     esi, [r15+OP.n]
        call    go_floats
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        STRIDE  [r15+OP.to]
        NUM     [r15+OP.f]
        call    choice_floats
        call    go_num
        ; for tiles: which columns ask which expert
        mov     ecx, [r15+OP.n]
        mov     eax, [r15+OP.m]
        call    moe_least
        jz      .ret
        mov     r12d, eax
        lea     rsi, [sh_sort]
        xor     edi, edi
        call    go_new
        mov     [rbx+GO.least], r12d
        mov     eax, [r15+OP.n]
        mov     [rbx+GO.j1+4], eax
        mov     dword [rbx+GO.j1], 128
        mov     dword [rbx+GO.x], 1
        mov     eax, SY_CHOICE
        call    go_sym
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        FIX     FX_COLS
        call    choice_map
        call    go_num
        call    choice_tiles
        call    go_num
.ret:
        RESTORE rbx, r12
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

choice_floats:                          ; -> eax = where the weights begin, behind the choice
        mov     eax, [n_batch]
        imul    eax, [moe_used]
        ret
choice_map:                             ; -> eax = where sh_sort writes: number of tiles, 3 empty words, the places,
        call    choice_floats
        add     eax, eax
        ret
choice_tiles:                           ; -> eax = and the tiles
        call    choice_floats
        lea     eax, [rax+rax*2+4]
        ret
choice_words:                           ; -> eax = all of it
        call    choice_floats
        lea     ecx, [rax+63]
        shr     ecx, 6
        add     ecx, MOE_SORTED
        lea     ecx, [rcx+rcx*2]
        lea     eax, [rax+rax*2+4]
        add     eax, ecx
        ret

MOE_SORTED      equ 2048                ; experts of a layer, the most that sh_sort counts
; ecx = experts, eax = how many a column asks -> eax = columns that make tiles worth it, 0 = never (ZF).  A tile costs
; about as much as a column
moe_least:
        cmp     ecx, MOE_SORTED
        ja      .never
        push    rdx
        mov     r8d, eax
        lea     eax, [rcx*2]
        xor     edx, edx
        div     r8d
        pop     rdx
        mov     ecx, 32
        cmp     eax, ecx
        cmovb   eax, ecx
        cmp     dword [opt_tiles], 0
        cmovne  eax, [opt_tiles]
        test    eax, eax
        ret
.never:
        xor     eax, eax
        ret

; Parts of a column: m times n floats, from every i floats of b to every step floats of a
g2_parts:
        SAVE    rbx
        mov     edi, EA_COPY
        mov     r8d, 1
        call    g2_each
        call    go_last
        mov     eax, [r15+OP.i]
        mov     [rbx+GO.push+3*8+3*4], eax
        RESTORE rbx
        ret

; Every head has a matrix
g2_heads_matrix:
        SAVE    rbx
        mov     rdi, [r15+OP.p]
        mov     esi, [r15+OP.from]
        mov     edx, [r15+OP.to]
        call    g2_matrix
        cmp     dword [go_bad], 0
        jne     .ret
        call    go_last
        mov     eax, 2
        mov     [rbx+GO.j1+20], eax
        mov     [rbx+GO.j2+20], eax
        mov     [rbx+GO.j3+20], eax
        mov     eax, [r15+OP.m]
        mov     [rbx+GO.z], eax
        lea     rdx, [rbx+GO.push+5*8]
        mov     rcx, [r15+OP.p]
        mov     eax, [rdx+4]
        imul    eax, [rcx+TN.ne1]
        mov     [rdx+6*4], eax
        mov     eax, [r15+OP.step]
        mov     [rdx+8*4], eax
        mov     eax, [r15+OP.i]
        mov     [rdx+7*4], eax
        test    eax, 3                  ; (then they are not at multiples of 16 bytes)
        jz      .ret
        mov     dword [rbx+GO.j1+24], 4
        mov     dword [rbx+GO.j2+24], 4
        mov     dword [rbx+GO.j3+24], 4
.ret:
        RESTORE rbx
        ret

g2_grow:
        SAVE    rbx
        lea     rsi, [sh_grow]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        xor     eax, eax
        cmp     [rc_temp_pow], eax
        setne   al
        mov     [rbx+GO.j1+8], eax
        mov     eax, [r15+OP.n]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     eax, SY_BATCH
        call    go_sym
        NUM     [r15+OP.n]
        STRIDE  [r15+OP.to]
        NUM     [rc_temp_first]
        NUM     [rc_temp_len]
        NUM     [rc_temp_scale]
        FIX     FX_FIRST
        RESTORE rbx
        ret

; ---- layers with a memory

go_state:                               ; rdx = layer, esi = the byte in its memory
        mov     eax, SY_STATE
        jmp     go_sym

g2_conv:
        SAVE    rbx, r12, r13
        mov     r12, [r15+OP.q]
        mov     eax, [r15+OP.i]
        or      eax, [conv_ahead]
        jnz     .bad
        cmp     qword [r12+LY.source], 0
        jne     .bad
        mov     r13d, [r15+OP.n]
        add     r13d, 15
        and     r13d, -16
        xor     edx, edx
        call    .one
        mov     dword [rbx+GO.yk], FX_COLS
        mov     edx, 1
        call    .one
.ret:
        RESTORE rbx, r12, r13
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret
.one:
        push    rdx
        lea     rsi, [sh_conv]
        xor     edi, edi
        call    go_new
        pop     rdx
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        mov     [rbx+GO.j1+8], edx
        mov     eax, [r15+OP.n]
        mov     [rbx+GO.x], eax
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     rdx, [r15+OP.p]
        mov     esi, [r15+OP.m]
        imul    esi, r13d
        call    go_floats
        mov     rdx, r12
        mov     esi, [r15+OP.j]
        call    go_state
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        NUM     [r15+OP.step]
        STRIDE  [r15+OP.to]
        STRIDE  [r15+OP.from]
        NUM     r13d
        FIX     FX_COLS
        ret

g2_delta:
        SAVE    rbx, r12
        mov     r12, [r15+OP.p]
        mov     eax, [r15+OP.n]
        cmp     eax, 1024
        ja      .bad
        test    eax, 15
        jnz     .bad
        cmp     qword [r12+LY.source], 0
        jne     .bad
        lea     rsi, [sh_delta]
        xor     edi, edi
        call    go_new
        mov     ecx, 64                 ; rows that a group has: 16 KiB of memory are there everywhere
.rows:
        mov     eax, [r15+OP.n]
        imul    eax, ecx
        cmp     eax, 4096
        jbe     .group
        shr     ecx, 1
        jmp     .rows
.group:
        mov     [rbx+GO.j1], ecx
        mov     [rbx+GO.div], ecx
        mov     [rbx+GO.j1+4], eax
        mov     eax, [r15+OP.g]
        mov     [rbx+GO.j1+8], eax
        mov     eax, dword [r15+OP.q]
        mov     [rbx+GO.j1+12], eax
        mov     dword [rbx+GO.j1+24], 4
        mov     eax, [r15+OP.n]
        imul    eax, [r15+OP.m]
        mov     [rbx+GO.x], eax
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     esi, [r15+OP.i]
        call    go_buf
        mov     esi, [r15+OP.j]
        call    go_buf
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     rdx, r12
        mov     esi, [r15+OP.f]
        call    go_state
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        NUM     [r15+OP.step]
        STRIDE  [r15+OP.from]
        STRIDE  [r15+OP.i]
        STRIDE  [r15+OP.to]
        FIX     FX_COLS
        STRIDE  [r15+OP.j]
        mov     eax, [r15+OP.from]
        call    ref_stride
        or      eax, [r15+OP.from]
        test    eax, 3
        jnz     .ret
        mov     dword [rbx+GO.j1+24], 16
.ret:
        RESTORE rbx, r12
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

g2_scan1:
        mov     edx, 1
        jmp     g2_scans
g2_scan:
        xor     edx, edx
g2_scans:
        SAVE    rbx, r12, r13
        mov     r13d, edx
        mov     r12, [r15+OP.p]
        cmp     qword [r12+LY.source], 0
        jne     .bad
        lea     rsi, [sh_scan]
        xor     edi, edi
        call    go_new
        mov     ecx, 64
.rows:
        mov     eax, [r15+OP.g]
        imul    eax, ecx
        cmp     eax, 4096
        jbe     .group
        shr     ecx, 1
        jmp     .rows
.group:
        mov     [rbx+GO.j1], ecx
        mov     [rbx+GO.div], ecx
        mov     [rbx+GO.j1+4], eax
        mov     [rbx+GO.j1+8], r13d
        mov     ecx, 1                  ; heads
        test    r13d, r13d
        cmovz   ecx, [r15+OP.m]
        imul    ecx, [r15+OP.n]
        mov     [rbx+GO.x], ecx
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     esi, [r15+OP.i]
        call    go_buf
        mov     esi, [r15+OP.j]
        call    go_buf
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     rdx, r12
        xor     esi, esi
        call    go_state
        mov     rdx, [r15+OP.q]
        mov     esi, [rbx+GO.x]
        test    r13d, r13d
        cmovz   esi, [r15+OP.m]
        call    go_floats
        xor     edx, edx
        test    r13d, r13d
        jz      .no_a
        mov     edx, [r15+OP.m]
        shl     rdx, 32
        mov     eax, [r15+OP.f]
        or      rdx, rax
.no_a:
        mov     esi, [r15+OP.n]
        imul    esi, [r15+OP.g]
        call    go_floats
        NUM     [r15+OP.n]
        mov     ecx, 1
        test    r13d, r13d
        cmovz   ecx, [r15+OP.m]
        NUM     ecx
        NUM     [r15+OP.step]
        NUM     [r15+OP.g]
        STRIDE  [r15+OP.from]
        STRIDE  [r15+OP.i]
        STRIDE  [r15+OP.j]
        STRIDE  [r15+OP.to]
        FIX     FX_COLS
.ret:
        RESTORE rbx, r12, r13
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

go_last:                                ; -> rbx = the GO that was written last
        imul    ebx, [go_count], GO_size
        add     rbx, [go_base]
        sub     rbx, GO_size
        ret

; What the chosen experts make of a column
g2_moe:
        SAVE    rbx, rbp, r12, r13, r14
        mov     r12, [r15+OP.p]
        cmp     qword [r12+S_EXP_NORM+SL.w], 0
        jne     .bad
        mov     eax, [r15+OP.from]
        mov     [g2_moe_in], eax
        test    dword [r15+OP.j], MOE_FIRST << 16
        jz      .weighed
        lea     rsi, [sh_spread]        ; the weights first
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        mov     eax, [r15+OP.n]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     eax, [r15+OP.m]
        mov     [rbx+GO.z], eax
        mov     esi, REF(B_MD, 0)
        mov     [g2_moe_in], esi
        call    go_buf
        mov     esi, [r15+OP.from]
        call    go_buf
        mov     eax, SY_CHOICE
        call    go_sym
        NUM     [r15+OP.n]
        NUM     [r15+OP.m]
        STRIDE  REF(B_MD, 0)
        mov     eax, REF(B_MD, 0)
        call    .column
        call    go_num
        STRIDE  [r15+OP.from]
        call    choice_floats
        call    go_num
.weighed:
        mov     ebp, REF(B_MG, 0)
        mov     r13d, [r15+OP.step]     ; floats inside
        test    r13d, r13d
        jnz     .inside
        mov     rax, [r12+S_DOWN_EXPS+SL.w]
        mov     r13d, [rax+TN.ne0]
.inside:
        lea     r14d, [r13+15]          ; where "up" begins
        and     r14d, -16
        add     r14d, ebp
        ; the matrices that go in
        lea     rdi, [r12+S_GU_EXPS]
        cmp     qword [rdi+SL.w], 0
        jne     .together
        lea     rdi, [r12+S_GATE_EXPS]
        cmp     qword [rdi+SL.w], 0
        je      .plain
        mov     edx, ebp
        call    .in
        lea     rdi, [r12+S_UP_EXPS]
        mov     edx, r14d
        call    .in
        jmp     .gate
.together:
        mov     edx, ebp
        call    .in
.gate:
        mov     edi, EA_GATE
        mov     r8d, 1
        jmp     .act
.plain:
        lea     rdi, [r12+S_UP_EXPS]
        mov     edx, ebp
        call    .in
        mov     edi, EA_ACT
        xor     r8d, r8d
.act:
        call    .activation
        cmp     dword [go_bad], 0
        jne     .ret
        cmp     dword [r15+OP.step], 0
        jne     .sum
        ; the one that goes out
        lea     rdi, [r12+S_DOWN_EXPS]
        mov     esi, ebp
        mov     edx, REF(B_MD, 0)
        call    .matrix
        mov     ebp, REF(B_MD, 0)
        mov     r13d, [r15+OP.n]
.sum:
        lea     rsi, [sh_total]
        xor     edi, edi
        call    go_new
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        mov     [rbx+GO.x], r13d
        mov     eax, [r15+OP.j]
        shr     eax, 16                 ; MOE_FIRST
        mov     [rbx+GO.j1+8], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     esi, [r15+OP.to]
        call    go_buf
        mov     esi, ebp
        call    go_buf
        mov     eax, SY_CHOICE
        call    go_sym
        NUM     r13d
        NUM     [r15+OP.m]
        STRIDE  ebp
        mov     eax, ebp
        call    .column
        call    go_num
        STRIDE  [r15+OP.to]
        call    choice_floats
        call    go_num
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.bad:
        mov     dword [go_bad], 1
        jmp     .ret

.column:                                ; eax = B_MG or B_MD -> eax = floats of all the experts of a column
        call    ref_stride
        imul    eax, [r15+OP.m]
        ret

.in:                                    ; rdi = slot, edx = where the results go
        mov     esi, [g2_moe_in]
.matrix:                                ; the same with esi = where the vectors are
        SAVE    r12, r13, r14
        mov     r12, rdi
        mov     r13d, esi
        mov     r14d, edx
        mov     rdi, [rdi+SL.w]
        test    rdi, rdi
        jz      .matrix_bad
        call    g2_matrix
        cmp     dword [go_bad], 0
        jne     .matrix_done
        call    go_last
        mov     eax, 1                  ; one column at a time
        mov     [rbx+GO.j1+20], eax
        mov     [rbx+GO.j2+20], eax
        mov     [rbx+GO.j2+12], eax
        mov     [rbx+GO.div+12], eax
        mov     dword [rbx+GO.j3+20], 3
        mov     rcx, [r12+SL.w]
        mov     ecx, [rcx+TN.ne2]
        mov     [rbx+GO.experts], ecx
        mov     eax, [r15+OP.m]
        call    moe_least
        mov     [rbx+GO.tiles], eax
        mov     eax, [r15+OP.m]
        mov     [rbx+GO.z], eax
        mov     dword [rbx+3*GY_size+GO.sym+GY.kind], SY_CHOICE
        lea     r8, [rbx+GO.push+5*8]
        call    choice_map
        mov     [r8+10*4], eax
        call    choice_tiles
        mov     [r8+11*4], eax
        mov     eax, [r15+OP.m]
        mov     [r8+9*4], eax
        mov     rcx, [r12+SL.w]
        mov     eax, [r8+4]             ; words of an expert
        imul    eax, [rcx+TN.ne1]
        mov     [r8+6*4], eax
        mov     eax, r14d
        push    r8
        call    ref_stride
        pop     r8
        mov     [r8+8*4], eax
        imul    eax, [r15+OP.m]
        mov     [r8+3*4], eax
        cmp     r13d, REF(B_MG, 0)
        jb      .shared                 ; (all of them take the same vector)
        mov     eax, r13d
        push    r8
        call    ref_stride
        pop     r8
        mov     [r8+7*4], eax
        imul    eax, [r15+OP.m]
        mov     [r8+2*4], eax
.shared:
        cmp     r14d, REF(B_MG, 0)      ; "up" does not wait for "gate"
        jbe     .waits
        cmp     r14d, REF(B_MD, 0)
        je      .waits
        cmp     qword [r12+S_GATE_EXPS-S_UP_EXPS+SL.s], 0
        jne     .waits
        cmp     qword [r12+S_GATE_EXPS-S_UP_EXPS+SL.b], 0
        jne     .waits
        mov     dword [rbx+GO.beside], 1
.waits:
        mov     rsi, [r12+SL.s]
        test    rsi, rsi
        jz      .no_scale
        mov     edi, 1
        call    .beside
.no_scale:
        mov     rsi, [r12+SL.b]
        test    rsi, rsi
        jz      .matrix_done
        xor     edi, edi
        call    .beside
.matrix_done:
        RESTORE r12, r13, r14
        ret
.matrix_bad:
        mov     dword [go_bad], 1
        jmp     .matrix_done

.beside:                                ; edi = 1: factors, rsi = TN of the numbers, r12 = slot, r14d = results
        push    r13
        push    rdi
        mov     r13, rsi
        lea     rsi, [sh_beside]
        xor     edi, edi
        call    go_new
        pop     rax
        mov     dword [rbx+GO.j1], 64
        mov     dword [rbx+GO.div], 64
        mov     [rbx+GO.j1+8], eax
        mov     ecx, [r13+TN.ne0]       ; numbers of an expert
        test    eax, eax
        jz      .rows
        cmp     qword [r13+TN.ne1], 1
        ja      .rows
        mov     dword [rbx+GO.j1+12], 1
        cmp     ecx, 1                  ; the same for all?
        setne   cl
        movzx   ecx, cl
.rows:
        push    rcx
        mov     rax, [r12+SL.w]
        mov     eax, [rax+TN.ne1]
        mov     [rbx+GO.x], eax
        mov     dword [rbx+GO.yk], FX_COLS
        mov     eax, [r15+OP.m]
        mov     [rbx+GO.z], eax
        mov     esi, r14d
        call    go_buf
        mov     eax, SY_CHOICE
        call    go_sym
        mov     rdx, [r13+TN.data]
        mov     esi, [r13+TN.ne0]
        imul    esi, [r13+TN.ne1]
        call    go_floats
        NUM     [rbx+GO.x]
        NUM     [r15+OP.m]
        STRIDE  r14d
        mov     eax, r14d
        call    .column
        call    go_num
        pop     rax
        call    go_num
        NUM     0
        pop     r13
        ret

.activation:                            ; edi = EA_ACT or EA_GATE, r8d as g2_each takes it: for r13d floats in ebp of each
        sub     rsp, OP_size + 8        ; expert, as many "times" as a column asks
        mov     rcx, rsp
        push    r15
        push    rdi
        mov     r15, rcx
        mov     rdi, rcx
        xor     eax, eax
        mov     ecx, OP_size / 8
        rep     stosq
        pop     rdi
        mov     rcx, [rsp]
        mov     rax, [rcx+OP.q]
        mov     [r15+OP.q], rax
        mov     eax, [rcx+OP.i]
        mov     [r15+OP.i], eax
        mov     eax, [rcx+OP.m]
        mov     [r15+OP.m], eax
        mov     [r15+OP.n], r13d
        mov     [r15+OP.to], ebp
        mov     [r15+OP.from], r14d
        mov     eax, ebp
        call    ref_stride
        mov     [r15+OP.step], eax
        call    g2_each
        cmp     dword [go_bad], 0
        jne     .activation_ret
        call    go_last
        mov     eax, [r15+OP.step]
        imul    eax, [r15+OP.m]
        mov     [rbx+GO.push+3*8+5*4], eax
        mov     [rbx+GO.push+3*8+6*4], eax
.activation_ret:
        pop     r15
        add     rsp, OP_size + 8
        ret

section .rdata
        align   4, db 0
g2_acts:        dd act_silu_g, act_gelu_g, act_relu_g, act_relu2_g, 0, act_sigmoid_g, act_oai_g, act_clamped_g, act_clamped_in_g
                dd act_softplus_g, act_exp_g, 0, act_situ_g
g2_table:                               ; an operation, and who finds the program for it
        dd      c_norm, g2_norm, b_mul, g2_mul, c_quant, g2_nothing, c_add, g2_add, c_addf, g2_addf
        dd      c_mul, g2_mulb, c_copy, g2_copy, c_scale, g2_scale, c_shift, g2_shift, c_mulp, g2_mulp
        dd      c_addp, g2_addp, c_divp, g2_divp, c_clamp, g2_clamp, c_softcap, g2_softcap, c_act, g2_act
        dd      c_gate, g2_gate, c_heads_mul, g2_heads_mul, c_heads, g2_heads, c_rope, g2_rope
        dd      c_query, g2_nothing, c_store, g2_store, b_attn, g2_attn, b_crop, g2_crop
        dd      c_route, g2_route, b_moe, g2_moe, c_parts, g2_parts, b_heads_mul, g2_heads_matrix, c_temp, g2_grow
        dd      b_conv, g2_conv, b_delta, g2_delta, b_scan, g2_scan, b_scan1, g2_scan1
        dd      0
gpu_types:
        dd      T_F32, part_f32, 2, 0, 1, 4, 0
        dd      T_F16, part_f16, 2, 0, 2, 4, 0
        dd      T_BF16, part_bf16, 2, 0, 2, 4, 0
        dd      T_Q4_K, part_q4_k, 6, 0, 256, 144, 0
        dd      T_Q5_K, part_q5_k, 6, 0, 256, 176, 0
        dd      T_IQ4_XS, part_iq4_xs, 6, 0, 256, 136, 0
        dd      T_Q6_K, part_q6_k, 6, pack_blocks, 256, 212, 0
        dd      T_Q3_K, part_q3_k, 6, pack_blocks, 256, 112, 0
        dd      T_Q2_K, part_q2_k, 6, 0, 256, 84, 0
        dd      T_Q8_0, part_q8_0, 6, pack_pairs, 64, 68, 0
        dd      T_Q5_0, part_q5_0, 6, pack_pairs, 64, 44, 0
        dd      T_Q4_0, part_q4_0, 6, pack_pairs, 64, 36, 0
        dd      T_IQ4_NL, part_iq4_nl, 6, pack_pairs, 64, 36, 0
        dd      T_Q4_1, part_q4_1, 6, pack_pairs, 64, 40, 0
        dd      T_Q5_1, part_q5_1, 6, pack_pairs, 64, 48, 0
        dd      T_MXFP4, part_mxfp4, 6, pack_exponents, 64, 36, 0
        dd      T_IQ2_XXS, part_iq2_xxs, 6, pack_shift, 256, 68, 1
        dd      T_IQ2_XS, part_iq2_xs, 6, pack_shift, 256, 76, 1
        dd      T_IQ2_S, part_iq2_s, 6, pack_shift, 256, 84, 1
        dd      T_IQ3_XXS, part_iq3_xxs, 6, pack_shift, 256, 100, 1
        dd      T_IQ3_S, part_iq3_s, 6, pack_shift, 256, 112, 1
        dd      T_IQ1_S, part_iq1_s, 6, pack_shift, 256, 52, 1
        dd      T_IQ1_M, part_iq1_m, 6, 0, 256, 56, 1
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
