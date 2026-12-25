; ======================================================================
; devices.asm - which layers go to which graphics processor, their memory,
;              and the pieces of the plan that run there
;
; Every device has a range of layers.  What goes from one layer to the next
; is the state of the tokens; between devices it goes through the memory of
; the computer.  Every text (region, batch.asm) has caches of its own on
; the devices; a piece does the tokens of all texts of a batch together,
; and only what looks at positions and caches is done text by text.
; ======================================================================

struc DC                                ; the caches of a layer, for one text
  .piece        resq 1                  ; GM they are in,
  .keys         resq 1                  ;   and where in it
  .values       resq 1
  .device       resq 1                  ; GD
  .state        resq 1                  ; what a recurrent layer remembers, where in the piece
endstruc

struc GR                                ; the columns of a text in the batch
  .region       resd 1
  .first        resd 1                  ; its first column now,
  .cols         resd 1                  ;   how many it has,
  .skip         resd 1                  ;   and which token the first of them is
  .n            resd 1                  ; tokens
  .want         resd 1                  ; how many columns are kept in the end, -1 = the one that d_pick says
  .place        resd 1                  ; its first column in the beginning
  .cells        resd 1                  ; cells of the caches in use, in steps of 256
  .pos          resd 1                  ; tokens before it
                resd 3
endstruc

GPU_RUN         equ 64                  ; bytes about each text that go over with a batch

section .data
        align   4, db 0
ba_active       dd 0                    ; 1 = a batch of several texts, see batch_run

section .bss
        alignb  8
opt_shares       resq 1                  ; --tensor-split: 3,1

section .mbss
        alignb  8
gpu_from        resd 1                  ; the first layer that is on a device
gpu_can_from    resd 1                  ;   and that could be there
gpu_all_can     resd 1                  ; 1 = what follows the layers can go
gpu_wished      resd 1                  ; what gpu_wish said for this model
gpu_first_ctx   resd 1                  ; the context before it was made smaller, 0 = it was not,
gpu_ctx_kept    resd 1                  ;   1 = that does not help
gpu_see_off     resd 1                  ; word offset of see_end[] in GH.batch (vs_square)
        alignb  8
gpu_room        resq GPU_MOST           ; bytes that are free,
gpu_part        resq GPU_MOST           ;   and that belong there
gpu_sums        resq LAYERS_MAX + 2     ; bytes of every layer, the last number is what follows them
gpu_texts       resq 1                  ; texts that need caches from the beginning
gpu_regions     resq SEATS_MAX          ; DC of every layer
gr_runs         resb SEATS_MAX * GR_size
gr_n            resd 1                  ; how many of them
gr_cols         resd 1                  ; columns of all, while commands are written
gr_sum          resd 1                  ; tokens of all
gr_all          resd 1                  ; 1 = no column is left out in the end
gr_down         resd 1                  ; buffers that come back
gr_from         resd 1                  ; GO from .. to
gr_to           resd 1
gr_which        resd 1
gr_cropped      resd 1
gr_beside       resd 1
gr_last         resq 1                  ; the pipeline that is bound
gr_push         resb 128
section CODE

%ifdef VULKAN

%macro GPU_OF 2                         ; %1 = GD, %2 = GH of the device eax
        imul    %2, rax, GH_size
        lea     rcx, [gpu_use]
        mov     eax, [rcx+rax*4]
        imul    %1, rax, GD_size
        lea     rcx, [gpus]
        add     %1, rcx
        lea     rcx, [gpu_has]
        add     %2, rcx
%endmacro

; ---- which layers go where ----------------------------------------------------

; -> rax = bytes that are free on the graphics processors that a model would use here, 0 when none would be used
gpu_room_now:
        SAVE    rbx, r12
        xor     ebx, ebx
        call    gpu_wish
        test    eax, eax
        jz      .ret
        call    gpu_find
        test    eax, eax
        jz      .ret
        xor     r12d, r12d
.device:
        mov     eax, r12d
        GPU_OF  rdi, r8
        call    gpu_free
        mov     ecx, [opt_gpu_memory]   ; (millions of bytes, 0 = all of it)
        test    ecx, ecx
        jz      .known
        shl     rcx, 20
        cmp     rax, rcx
        cmova   rax, rcx
.known:
        add     rbx, rax
        inc     r12d
        cmp     r12d, [gpu_used]
        jb      .device
.ret:
        mov     rax, rbx
        RESTORE rbx, r12
        ret

; After plan_build, before memory is handed out: sets LY.dev of the layers
gpu_choose:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     eax, eax
        mov     [gpu_layers], eax
        mov     [gpu_all], eax
        mov     [go_count], eax
        mov     [part_n], eax
        call    gpu_clear
        call    gpu_wish                ; -> eax = layers that are wanted, -1 = as many as fit, -2 = all
        mov     ebp, eax
        mov     [gpu_wished], eax
        mov     dword [gpu_can_from], 0
        test    eax, eax
        jz      .done
        cmp     dword [rc_seq], 0       ; a model in two halves runs on the processor (t5.asm)
        jne     .done
        call    gpu_find
        test    eax, eax
        jz      .done
        ; larger batches pay there
        cmp     dword [opt_batch], 0
        jge     .batch_said
        mov     eax, 512
        cmp     eax, [n_ctx]
        cmova   eax, [n_ctx]
        mov     [n_batch], eax
.batch_said:
        call    gpu_translate
        cmp     dword [opt_gpu_list], 0
        jne     gpu_missing
        ; from the last layer backwards, as long as they can go
        mov     r14d, [hp_layers]
        lea     rax, [layer_ops]
        mov     rdi, [rax+r14*8]        ; what follows the layers
        mov     rsi, [plan_end]
        call    gpu_can
        mov     [gpu_all], eax
        mov     [gpu_all_can], eax
.layer:
        test    r14d, r14d
        jz      .known
        lea     rax, [layer_ops]
        mov     rdi, [rax+r14*8-8]
        mov     rsi, [rax+r14*8]
        call    gpu_can
        test    eax, eax
        jz      .known
        dec     r14d
        test    ebp, ebp
        js      .layer
        mov     eax, [hp_layers]
        sub     eax, r14d
        cmp     eax, ebp
        jb      .layer
.known:
        mov     [gpu_can_from], r14d
        cmp     r14d, [hp_layers]
        je      .none
        call    gpu_measure
.again:
        call    gpu_share
        cmp     dword [gpu_layers], 0
        je      .none
        ; caches that layers share must be on the same device
        lea     r15, [layers]
        mov     ecx, [hp_layers]
.source:
        mov     rax, [r15+LY.source]
        test    rax, rax
        jz      .source_next
        mov     eax, [rax+LY.dev]
        cmp     eax, [r15+LY.dev]
        jne     .apart
.source_next:
        add     r15, LY_size
        dec     ecx
        jnz     .source
        jmp     .done
.apart:
        call    gpu_clear
        cmp     dword [gpu_used], 1
        mov     dword [gpu_used], 1
        ja      .again
.none:
        call    gpu_clear
        cmp     dword [opt_batch], 0
        jge     .done
        mov     eax, 64
        cmp     eax, [n_ctx]
        cmova   eax, [n_ctx]
        mov     [n_batch], eax
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; When the length of the text is ours to choose, a shorter one is better than layers that stay here.
; After gpu_choose: -> eax = 1: n_ctx is another one now, everything has to be planned again
GPU_CTX_LEAST   equ 4096
gpu_tight:
        cmp     dword [ctx_auto], 0
        je      .no
        cmp     dword [gpu_ctx_kept], 0
        jne     .no
        cmp     dword [gpu_wished], -1
        jne     .no
        cmp     dword [gpu_used], 0
        je      .no
        mov     eax, [gpu_can_from]
        cmp     eax, [hp_layers]
        jae     .no
        cmp     dword [gpu_layers], 0
        je      .smaller
        cmp     dword [gpu_all_can], 0
        je      .layers
        cmp     dword [gpu_all], 0
        je      .smaller
.layers:
        cmp     eax, [gpu_from]
        je      .no                     ; all that can go is there
.smaller:
        mov     eax, [n_ctx]
        cmp     eax, GPU_CTX_LEAST
        jbe     .not_enough
        cmp     dword [gpu_first_ctx], 0
        jne     .known
        mov     [gpu_first_ctx], eax
.known:
        lea     eax, [rax+rax*2]
        shr     eax, 2
        and     eax, -256
        mov     ecx, GPU_CTX_LEAST
        cmp     eax, ecx
        cmovb   eax, ecx
.set:
        mov     [n_ctx], eax
        mov     eax, 1
        ret
.not_enough:                            ; the weights alone are too much
        mov     dword [gpu_ctx_kept], 1
        mov     eax, [gpu_first_ctx]
        test    eax, eax
        jnz     .set
.no:
        xor     eax, eax
        mov     [gpu_first_ctx], eax
        mov     [gpu_ctx_kept], eax
        ret

gpu_missing:                            ; --gpu-list: operations that no program does, and that is all
        SAVE    rbx, r12
        mov     rbx, [op_first]
        mov     r12, [plan_base]
.op:
        cmp     r12, [plan_end]
        jae     .done
        cmp     dword [rbx+4], 0
        jge     .next
        PRINT   "no program for operation "
        mov     rdi, [r12+OP.fn]
        lea     rax, [image_base]
        sub     rdi, rax
        call    out_hex
        PRINT   10
.next:
        add     rbx, 8
        add     r12, OP_size
        jmp     .op
.done:
        xor     edi, edi
        call    out_flush
        xor     edi, edi
        jmp     plat_exit

gpu_clear:                              ; no layer is on a device
        lea     rdx, [layers]
        mov     ecx, [hp_layers]
        xor     eax, eax
        mov     [gpu_layers], eax
.next:
        mov     [rdx+LY.dev], eax
        add     rdx, LY_size
        dec     ecx
        jnz     .next
        ret

gpu_can:                                ; rdi, rsi = operations from .. to -> eax = 1: a device can do all of them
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

gpu_wish:                               ; -> eax = how many layers belong on graphics processors, -1 = all that fit,
        mov     rdi, [opt_dev]          ;   -2 = all
        test    rdi, rdi
        jz      .any
        cmp     dword [rdi], 'none'
        je      .none
.any:
        mov     rdi, [opt_ngl]
        test    rdi, rdi
        jz      .fit
        cmp     dword [rdi], 'auto'
        je      .fit
        cmp     dword [rdi], 'all'
        je      .all
        call    parse_dec
        ret
.all:
        mov     eax, -2
        ret
.fit:
        mov     eax, -1
        ret
.none:
        xor     eax, eax
        ret

; The devices to use: those that --device names, else all that have memory of their own; when layers are asked for
; and there is no such device, the first one.  -> eax = how many are ready
gpu_find:
        SAVE    rbx, rbp, r12
        mov     dword [gpu_used], 0
        call    gpu_open
        test    eax, eax
        jz      .ret
        mov     rbx, [opt_dev]
        test    rbx, rbx
        jz      .own
.named:                                 ; numbers, with commas between them; "Vulkan0" is 0, too
        mov     al, [rbx]
        test    al, al
        jz      .ready
        inc     rbx
        lea     ecx, [rax-'0']
        cmp     cl, 9
        ja      .named
        movzx   ebp, cl
.digit:
        movzx   ecx, byte [rbx]
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .number
        inc     rbx
        imul    ebp, ebp, 10
        add     ebp, ecx
        cmp     ebp, 1000
        jb      .digit
.number:
        cmp     ebp, [gpu_n]
        jae     .unknown
        mov     edi, ebp
        call    .take
        test    eax, eax
        jnz     .named
.unknown:
        DIE     "there is no such device that can be used: see `freedom devices`"
.own:
        xor     ebp, ebp
.own_next:
        cmp     ebp, [gpu_n]
        jae     .own_done
        imul    eax, ebp, GD_size
        lea     rcx, [gpus]
        add     rcx, rax
        cmp     dword [rcx+GD.kind], 2
        je      .own_take
        cmp     dword [rcx+GD.kind], 1  ; (one with the memory of the computer is worth it only when it is a large
        jne     .own_skip               ;   one: DGX and the like)
        cmp     dword [rcx+GD.vendor], 0x10DE
        jne     .own_skip
.own_take:
        mov     edi, ebp
        call    .take
.own_skip:
        inc     ebp
        jmp     .own_next
.own_done:
        cmp     dword [gpu_used], 0
        jne     .ready
        cmp     qword [opt_ngl], 0
        je      .ready
        xor     edi, edi
        call    .take
.ready:
        mov     eax, [gpu_used]
.ret:
        RESTORE rbx, rbp, r12
        ret
.take:                                  ; edi = number of a device -> eax = 0: it does not work.  (One that is named twice
                                        ;   counts as two: for tests)
        mov     r12d, edi
        imul    edi, edi, GD_size
        lea     rax, [gpus]
        add     rdi, rax
        call    gpu_start
        test    eax, eax
        jz      .take_ret
        mov     ecx, [gpu_used]
        cmp     ecx, GPU_MOST
        jae     .take_ret
        lea     rdx, [gpu_use]
        mov     [rdx+rcx*4], r12d
        inc     dword [gpu_used]
.take_ret:
        ret

; What every layer needs, and what the devices have
gpu_measure:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     eax, 1
        cmp     dword [opt_parallel], 0
        jle     .texts
        call    seats_want
.texts:
        mov     [gpu_texts], rax
        lea     r13, [gpu_sums]
        mov     ebp, [gpu_can_from]
.layer:
        cmp     ebp, [hp_layers]
        ja      .devices
        lea     rax, [layer_ops]
        mov     rdi, [rax+rbp*8]
        mov     rsi, [rax+rbp*8+8]
        cmp     ebp, [hp_layers]
        jne     .range
        mov     rsi, [plan_end]
.range:
        push    rsi
        mov     rax, rdi
        call    op_index
        mov     r12, rax
        pop     rax
        call    op_index
        mov     r14, rax                ; its operations in op_first
        xor     r15d, r15d
.op:
        cmp     r12, r14
        jae     .op_done
        mov     ecx, [r12+4]
        test    ecx, ecx
        jle     .op_next
        mov     eax, [r12]
        imul    rbx, rax, GO_size
        add     rbx, [go_base]
.go:
        push    rcx
        xor     edx, edx
.sym:
        cmp     edx, [rbx+GO.addrs]
        jae     .go_next
        mov     eax, edx
        shl     eax, 4
        lea     rax, [rbx+rax+GO.sym]
        inc     edx
        mov     ecx, [rax+GY.kind]
        mov     rdi, [rax+GY.what]
        cmp     ecx, SY_WEIGHT
        jne     .sym
        push    rdx
        call    gpu_type
        call    gpu_row
        pop     rdx
        imul    rax, [rdi+TN.ne1]
        imul    rax, [rdi+TN.ne2]
        add     r15, rax
        jmp     .sym
.go_next:
        pop     rcx
        add     rbx, GO_size
        dec     ecx
        jnz     .go
.op_next:
        add     r12, 8
        jmp     .op
.op_done:
        cmp     ebp, [hp_layers]
        je      .no_cache
        imul    r12, rbp, LY_size
        lea     rax, [layers]
        add     r12, rax
        call    gpu_cache_size
        imul    rax, [gpu_texts]
        add     r15, rax
.no_cache:
        mov     [r13+rbp*8], r15
        inc     ebp
        jmp     .layer
.devices:
        call    gpu_extra
        mov     r14, rax
        xor     ebp, ebp
.device:
        mov     eax, ebp
        GPU_OF  r12, r13
        mov     rdi, r12
        call    gpu_free
        mov     rcx, rax                ; (a little is left for others)
        shr     rcx, 5
        sub     rax, rcx
        sub     rax, r14
        jns     .room
        xor     eax, eax
.room:
        mov     ecx, [opt_gpu_memory]   ; (millions of bytes, 0 = all of it)
        test    ecx, ecx
        jz      .room_known
        shl     rcx, 20
        cmp     rax, rcx
        cmova   rax, rcx
.room_known:
        lea     rcx, [gpu_room]
        mov     [rcx+rbp*8], rax
        inc     ebp
        cmp     ebp, [gpu_used]
        jb      .device
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

gpu_cache_size:                         ; r12 = layer -> rax = bytes of its caches there, 0 when it uses those of another
        xor     eax, eax
        cmp     qword [r12+LY.source], 0
        jne     .ret
        cmp     [r12+LY.caches], eax
        je      .state
        call    layer_ring
        mov     ecx, [r12+LY.kv_heads]
        imul    rcx, rax
        mov     eax, [r12+LY.kcell]     ; (as many bytes as here)
        imul    rax, rcx
        add     rax, 255
        and     rax, -256
        mov     edx, [r12+LY.vcell]
        imul    rdx, rcx
        add     rax, rdx
        add     rax, 255
        and     rax, -256
.state:
        mov     rdx, [r12+LY.state_bytes]
        add     rdx, 255
        and     rdx, -256
        add     rax, rdx
.ret:
        ret

gpu_extra:                              ; -> rax = what a device needs besides weights and caches
        SAVE    rbx
        lea     rcx, [bufs]
        xor     edx, edx
        xor     ebx, ebx
.next:
        call    gpu_buffer_size
        lea     rbx, [rbx+rax*2]        ; (and the way there or back)
        inc     edx
        cmp     edx, BUFS
        jb      .next
        lea     rax, [rbx+GPU_LAPS+(64<<20)]
        RESTORE rbx
        ret

gpu_buffer_size:                        ; edx = buffer -> rax = bytes there.  Changes r8, r9
        mov     eax, edx
        shl     eax, 4
        lea     r8, [bufs]
        mov     eax, [r8+rax+BF.width]
        shl     rax, 2
        mov     r9d, [n_batch]
        cmp     edx, B_MG
        jb      .few
        imul    r9d, [moe_used]
.few:
        cmp     edx, B_L
        jne     .set
        cmp     dword [all_logits], 0
        jne     .set
        mov     r9d, [logit_cols]
.set:
        imul    rax, r9
        ret

gpu_split:                              ; the numbers of --tensor-split go to gpu_part -> eax = 0: there are none
        SAVE    rbx, rbp
        mov     rbx, [opt_shares]
        xor     ebp, ebp
        test    rbx, rbx
        jz      .none
.next:
        xor     eax, eax
        cmp     byte [rbx], 0
        je      .set
        xor     ecx, ecx                ; 1 = behind the point
        mov     r8d, 1000
.digit:
        movzx   edx, byte [rbx]
        test    edx, edx
        jz      .number
        inc     rbx
        cmp     edx, '.'
        jne     .no_point
        mov     ecx, 1
        jmp     .digit
.no_point:
        sub     edx, '0'
        cmp     edx, 9
        ja      .number
        test    ecx, ecx
        jnz     .small
        imul    rax, rax, 10
        imul    edx, edx, 1000
        add     rax, rdx
        jmp     .digit
.small:
        push    rax
        mov     eax, r8d
        mov     r9d, edx
        xor     edx, edx
        mov     r8d, 10
        div     r8d
        mov     r8d, eax
        pop     rax
        imul    r9d, r8d
        add     rax, r9
        jmp     .digit
.number:
.set:
        lea     rdx, [gpu_part]
        mov     [rdx+rbp*8], rax
        inc     ebp
        cmp     ebp, [gpu_used]
        jb      .next
        mov     eax, 1
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp
        ret

; The layers go to the devices, the last ones to the last device.  ebp = as gpu_wish says
gpu_share:
        SAVE    rbx, r12, r13, r14, r15
        ; how much is there, in all?
        call    gpu_split
        test    eax, eax
        jnz     .weighed
        lea     rsi, [gpu_room]
        lea     rdi, [gpu_part]
        mov     ecx, [gpu_used]
        rep     movsq
.weighed:
        xor     r8d, r8d                ; numbers of all devices,
        xor     r9d, r9d                ;   and their memory
        xor     ecx, ecx
.sum:
        lea     rax, [gpu_part]
        mov     rax, [rax+rcx*8]
        shr     rax, 10                 ; (so that products fit)
        inc     rax
        lea     rdx, [gpu_part]
        mov     [rdx+rcx*8], rax
        add     r8, rax
        lea     rax, [gpu_room]
        add     r9, [rax+rcx*8]
        inc     ecx
        cmp     ecx, [gpu_used]
        jb      .sum
        xor     r10d, r10d              ; what should go there
        mov     ecx, [gpu_can_from]
        lea     rdx, [gpu_sums]
.need:
        add     r10, [rdx+rcx*8]
        inc     ecx
        cmp     ecx, [hp_layers]
        jbe     .need
        cmp     ebp, -1
        jne     .all_go
        cmp     r10, r9
        cmova   r10, r9
.all_go:
        xor     ecx, ecx                ; the part of each device
.part:
        lea     r11, [gpu_part]
        mov     rax, [r11+rcx*8]
        mul     r10
        div     r8
        mov     [r11+rcx*8], rax
        inc     ecx
        cmp     ecx, [gpu_used]
        jb      .part
        mov     r12d, [gpu_used]
        dec     r12d                    ; device
        xor     r13d, r13d              ; bytes that it has
        mov     r14d, [hp_layers]       ; layer, or what follows them
        inc     r14d
.next:
        cmp     r14d, [gpu_can_from]
        jbe     .done
        dec     r14d
        lea     rax, [gpu_sums]
        mov     r15, [rax+r14*8]
        cmp     r14d, [hp_layers]
        jne     .place
        cmp     dword [gpu_all], 0
        je      .next
.place:
        test    r12d, r12d
        jz      .hard
        test    r13, r13
        jz      .hard
        mov     rax, r15
        shr     rax, 1
        add     rax, r13
        lea     rcx, [gpu_part]
        cmp     rax, [rcx+r12*8]
        ja      .device
.hard:
        cmp     ebp, -1
        jne     .fits
        lea     rax, [r13+r15]
        lea     rcx, [gpu_room]
        cmp     rax, [rcx+r12*8]
        jbe     .fits
        test    r12d, r12d
        jz      .full
.device:
        dec     r12d
        xor     r13d, r13d
        jmp     .place
.fits:
        add     r13, r15
        cmp     r14d, [hp_layers]
        jne     .is_layer
        lea     eax, [r12+1]
        mov     [gpu_all], eax          ; (the device, + 1)
        jmp     .next
.is_layer:
        imul    eax, r14d, LY_size
        lea     rcx, [layers]
        lea     edx, [r12+1]
        mov     [rcx+rax+LY.dev], edx
        inc     dword [gpu_layers]
        mov     [gpu_from], r14d
        jmp     .next
.full:
        cmp     r14d, [hp_layers]
        jne     .done
        mov     dword [gpu_all], 0      ; what follows the layers stays here
        jmp     .next
.done:
        RESTORE rbx, r12, r13, r14, r15
        ret

gpu_say:                                ; a line about it
        cmp     dword [gpu_layers], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13
        xor     ebp, ebp
.device:
        xor     ebx, ebx                ; its layers
        lea     rdx, [layers]
        mov     ecx, [hp_layers]
        lea     eax, [rbp+1]
.count:
        cmp     [rdx+LY.dev], eax
        jne     .other
        inc     ebx
.other:
        add     rdx, LY_size
        dec     ecx
        jnz     .count
        test    ebx, ebx
        jz      .next
        mov     eax, ebp
        GPU_OF  r12, r13
        mov     edi, ebx
        call    out_dec
        PRINT   " of "
        mov     edi, [hp_layers]
        call    out_dec
        PRINT   " layers on "
        lea     rdi, [r12+GD.name]
        call    out_z
        PRINT   ", "
        mov     rdi, [r12+GD.taken]
        shr     rdi, 20
        call    out_dec
        PRINT   " MiB of its memory", 10
.next:
        inc     ebp
        cmp     ebp, [gpu_used]
        jb      .device
        RESTORE rbx, rbp, r12, r13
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
        cmp     ecx, GPU_PIECES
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
        xor     ebx, ebx
.device:
        mov     eax, ebx
        GPU_OF  r12, r13
        lea     ebp, [rbx+1]            ; does it have layers?
        cmp     [gpu_all], ebp
        je      .has
        lea     rdx, [layers]
        mov     ecx, [hp_layers]
.look:
        cmp     [rdx+LY.dev], ebp
        je      .has
        add     rdx, LY_size
        dec     ecx
        jnz     .look
        jmp     .next
.has:
        mov     edi, ebx
        call    gpu_weights
        call    gpu_buffers
        lea     rbp, [r13+GH.cmds]
        mov     r14d, 4
.cmd:
        mov     rdi, r12
        mov     rsi, rbp
        call    gpu_cmd_new
        call    gpu_check
        add     rbp, 8
        dec     r14d
        jnz     .cmd
.next:
        inc     ebx
        cmp     ebx, [gpu_used]
        jb      .device
        xor     edi, edi
        call    gpu_region
        ; addresses and programs
        xor     ebp, ebp
.piece:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        mov     eax, [rbx+PZ.dev]
        GPU_OF  r12, r13
        mov     r14d, [rbx+PZ.first]
.go_next:
        cmp     r14d, [rbx+PZ.last]
        jae     .piece_next
        imul    r15, r14, GO_size
        add     r15, [go_base]
        inc     r14d
        cmp     qword [r15+GO.program], 0
        je      .go_next
        mov     rdi, r12
        mov     rsi, r13
        call    gpu_settle
        jmp     .go_next
.piece_next:
        inc     ebp
        cmp     ebp, [part_n]
        jb      .piece
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

gpu_weights:                            ; edi = number of the device, r12 = GD, r13 = GH: the weights of its pieces
        SAVE    rbx, rbp, r14, r15
        push    rdi
        push    rdi
        mov     edi, GPU_WEIGHTS * GV_size
        call    mem_alloc
        mov     [r13+GH.weights], rax
        xor     ebp, ebp
.piece:
        imul    rbx, rbp, PZ_size
        add     rbx, [part_list]
        mov     eax, [rsp]
        cmp     [rbx+PZ.dev], eax
        jne     .piece_next
        mov     r14d, [rbx+PZ.first]
.go_next:
        cmp     r14d, [rbx+PZ.last]
        jae     .piece_next
        imul    r15, r14, GO_size
        add     r15, [go_base]
        inc     r14d
        push    rbx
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
        pop     rbx
        jmp     .go_next
.piece_next:
        inc     ebp
        cmp     ebp, [part_n]
        jb      .piece

        ; as many as fit into one piece of memory go together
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
        pop     rdi
        pop     rdi
        RESTORE rbx, rbp, r14, r15
        ret

gpu_buffers:                            ; r12 = GD, r13 = GH: buffers, and what goes over with every batch
        SAVE    rbx, rbp, r14, r15
        xor     ebp, ebp
        xor     r14d, r14d              ; bytes of all
.buffer:
        mov     edx, ebp
        call    gpu_buffer_size
        test    rax, rax
        jz      .buffer_next
        cmp     ebp, B_MG
        jae     .own
        lea     r14, [r14+rax+64]
.own:
        lea     rsi, [rax+256]          ; (programs read a little further than they need)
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
        mov     dword [gpu_see_off], 0
        cmp     dword [vs_square], 0
        je      .batch_alloc
        mov     rax, rsi
        shr     rax, 2
        mov     [gpu_see_off], eax
        mov     eax, [n_batch]
        shl     rax, 2
        add     rsi, rax
.batch_alloc:
        mov     rdi, r12
        mov     edx, GPU_BOTH
        lea     rcx, [r13+GH.batch]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
        mov     rdi, r12
        mov     rsi, r14
        mov     edx, GPU_BOTH
        lea     rcx, [r13+GH.up]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
        mov     rdi, r12
        mov     rsi, r14
        mov     edx, GPU_READ
        lea     rcx, [r13+GH.down]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
        cmp     dword [moe_used], 0
        je      .no_experts
        call    choice_words
        mov     esi, eax
        shl     rsi, 2
        mov     rdi, r12
        mov     edx, GPU_OWN
        lea     rcx, [r13+GH.choice]
        call    gpu_alloc
        test    eax, eax
        jz      gpu_piece.no
.no_experts:
        RESTORE rbx, rbp, r14, r15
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

pack_shift:                             ; blocks that begin with 16 bits of d: two empty bytes behind them
        SAVE    rbx
        mov     ebx, [rdx+TN.ne0]
        mov     r9d, [r8+GQ.bytes]
        sub     r9d, 4
.next:
        movzx   eax, word [rsi]
        mov     [rdi], eax
        add     rsi, 2
        add     rdi, 4
        mov     ecx, r9d
        rep     movsb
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
        cmp     eax, SY_CHOICE
        je      .choice
        cmp     eax, SY_KEYS            ; is it different for every text?
        jb      .same
        mov     dword [r15+GO.own], 1
.same:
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
.choice:
        mov     rax, [r13+GH.choice+GM.address]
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
        cmp     dword [r12+GD.coop], 0
        jne     .coop_there
        cmp     dword [r15+GO.least], 0
        je      .coop_there
        mov     dword [r15+GO.least], -1 ; never
.coop_there:
        cmp     dword [r15+GO.tiles], 0
        je      .ret
        cmp     dword [r12+GD.coop], 0
        jne     .coop
        mov     dword [r15+GO.tiles], 0
.ret:
        RESTORE rbx, rbp, r12, r13
        ret
.coop:
        lea     rsi, [r15+GO.j3]
        lea     rdi, [jit_j]
        mov     ecx, 8
        rep     movsd
        mov     rdi, r12
        call    gpu_coop_j
        lea     rax, [part_tiles]
        mov     [jt_subs+8], rax
        lea     rax, [sh_attn]
        cmp     [r15+GO.program], rax
        je      .coop_attn
        call    .pipe_go
.coop_set:
        mov     [r15+GO.pipe+16], rax
        jmp     .ret
.coop_attn:                             ; that is a program of its own, and wants more
        lea     r8, [jit_j]
        cmp     dword [r8+21*4], 3      ; sums with 32 bits
        je      .coop_not
        test    dword [r8+22*4], 1
        jnz     .coop_not
        cmp     dword [r8+18*4], FA_CELLS
        ja      .coop_not
        mov     eax, [r8+22*4]
        shr     eax, 1
        mov     [r8+10*4], eax
        imul    eax, [r8+23*4]          ; sums of a subgroup: scores and results
        mov     ecx, [r8+4*4]
        imul    ecx, [r8+19*4]
        add     eax, ecx
        cmp     eax, JT_SUMS
        ja      .coop_not
        mov     eax, [r8+17*4]
        shl     eax, 6
        add     eax, FA_MORE
        mov     [r8+4], eax
        lea     eax, [rax*4+2*2*64*GPU_TILE_ROW]
        cmp     eax, [r12+GD.shareable]
        ja      .coop_not
        mov     rdi, r12
        lea     rsi, [sh_attn_tiles]
        xor     edx, edx
        call    gpu_pipe
        jmp     .coop_set
.coop_not:
        mov     dword [r15+GO.tiles], 0
        jmp     .ret
.pipe:
        lea     rdi, [jit_j]
        mov     ecx, 8
        rep     movsd
        mov     dword [jit_j+28*4], 0
        cmp     dword [r12+GD.vendor], 0x8086
        jne     .pipe_go
        lea     rax, [sh_attn]
        cmp     [r15+GO.program], rax
        jne     .pipe_go
        mov     dword [jit_j+8], 0      ; (Intel has too few registers for that)
.pipe_go:
        mov     rdi, r12
        mov     rsi, [r15+GO.program]
        mov     rdx, [r15+GO.part]
        jmp     gpu_pipe

; ---- the caches of a text ---------------------------------------------------------

gpu_region:                             ; edi = number of the text: caches for it, on all devices
        cmp     dword [gpu_layers], 0
        jne     .go
        ret
.go:
        SAVE    rbx, rbp, r12, r13, r14, r15
        lea     rbx, [gpu_regions]
        lea     rbx, [rbx+rdi*8]
        cmp     qword [rbx], 0
        jne     .ret
        mov     edi, [hp_layers]
        imul    edi, edi, DC_size
        call    mem_alloc
        mov     [rbx], rax
        mov     rbx, rax                ; DC of the first layer
        xor     ebp, ebp                ; layer, the first of a piece
.piece:
        cmp     ebp, [hp_layers]
        jae     .shared
        imul    eax, ebp, LY_size
        lea     rcx, [layers]
        lea     r12, [rcx+rax]
        mov     r14d, [r12+LY.dev]
        mov     r13d, ebp               ; layer
        xor     r15d, r15d              ; bytes of the piece
        test    r14d, r14d
        jnz     .layer
        inc     ebp
        jmp     .piece
.layer:
        call    gpu_cache_size
        lea     rcx, [r15+rax]
        test    r15, r15
        jz      .fits
        mov     rdx, 1 << 30            ; pieces of about that size
        cmp     rcx, rdx
        ja      .full
.fits:
        test    rax, rax
        jz      .placed
        imul    edx, r13d, DC_size
        mov     [rbx+rdx+DC.keys], r15
        mov     rax, [r12+LY.state_bytes]       ; (it comes last)
        add     rax, 255
        and     rax, -256
        neg     rax
        add     rax, rcx
        mov     [rbx+rdx+DC.state], rax
        push    rcx
        push    rdx
        call    layer_ring
        mov     ecx, [r12+LY.kv_heads]
        imul    rcx, rax
        mov     eax, [r12+LY.kcell]
        imul    rax, rcx
        add     rax, 255
        and     rax, -256
        pop     rdx
        add     rax, r15
        mov     [rbx+rdx+DC.values], rax
        pop     r15
.placed:
        inc     r13d
        add     r12, LY_size
        cmp     r13d, [hp_layers]
        jae     .full
        cmp     [r12+LY.dev], r14d
        je      .layer
.full:
        lea     eax, [r14-1]
        push    r13
        GPU_OF  r12, r13
        mov     rdi, r12
        mov     rsi, r13
        mov     rdx, r15
        add     rdx, 256
        call    gpu_piece
        pop     r13
.note:
        imul    edx, ebp, DC_size
        mov     [rbx+rdx+DC.piece], rax
        mov     [rbx+rdx+DC.device], r12
        inc     ebp
        cmp     ebp, r13d
        jb      .note
        jmp     .piece
.shared:                                ; caches of other layers
        lea     r12, [layers]
        xor     ebp, ebp
.shared_next:
        mov     rax, [r12+LY.source]
        test    rax, rax
        jz      .own
        lea     rcx, [layers]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, LY_size
        div     rcx
        imul    esi, eax, DC_size
        add     rsi, rbx
        imul    edi, ebp, DC_size
        add     rdi, rbx
        mov     ecx, DC_size
        rep     movsb
.own:
        add     r12, LY_size
        inc     ebp
        cmp     ebp, [hp_layers]
        jb      .shared_next
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

gpu_texts_most:                         ; eax = texts at the same time -> eax = those that the devices have room for
        cmp     dword [gpu_layers], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebx, eax
        xor     ebp, ebp
.device:
        xor     r14d, r14d              ; bytes of a text
        lea     r12, [layers]
        mov     r13d, [hp_layers]
.layer:
        lea     eax, [rbp+1]
        cmp     [r12+LY.dev], eax
        jne     .layer_next
        call    gpu_cache_size
        add     r14, rax
.layer_next:
        add     r12, LY_size
        dec     r13d
        jnz     .layer
        test    r14, r14
        jz      .next
        mov     eax, ebp
        GPU_OF  r12, r13
        mov     rdi, r12
        call    gpu_free
        shr     rax, 1                  ; half of what is left
        xor     edx, edx
        div     r14
        inc     rax                     ; (the first one is there already)
        cmp     rax, rbx
        cmovb   ebx, eax
.next:
        inc     ebp
        cmp     ebp, [gpu_used]
        jb      .device
        mov     eax, ebx
        RESTORE rbx, rbp, r12, r13, r14
.ret:
        ret

; What a text has in the caches of the layer rbx goes into an image or comes from it, see keep_heads: r12d = cells of
; each head
keep_device:
        SAVE    rbx, rbp, r13, r14, r15
        mov     rax, [region_now]
        lea     rcx, [regions]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, RG_size
        div     rcx
        lea     rcx, [gpu_regions]
        mov     r15, [rcx+rax*8]
        mov     rax, rbx
        lea     rcx, [layers]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, LY_size
        div     rcx
        imul    eax, eax, DC_size
        add     r15, rax                ; DC
        mov     r13, [r15+DC.keys]
        mov     r14d, [rbx+LY.kcell]
        call    .heads
        mov     r13, [r15+DC.values]
        mov     r14d, [rbx+LY.vcell]
        call    .heads
        RESTORE rbx, rbp, r13, r14, r15
        ret
.heads:                                 ; r13 = where they begin, r14 = bytes of a cell
        mov     ebp, [rbx+LY.kv_heads]
.head:
        mov     r8, [kw_at]
        mov     rdx, r14
        imul    rdx, r12                ; bytes
        lea     rax, [rdx+63]
        and     rax, -64
        add     [kw_at], rax
        cmp     dword [kw_way], KW_SAVE
        jb      .next
        mov     ecx, KW_LOAD
        sub     ecx, [kw_way]           ; 1 = from there
        mov     rdi, [r15+DC.device]
        mov     rsi, [r15+DC.piece]
        mov     r9, r13
        call    gpu_move
.next:
        mov     eax, [rbx+LY.ring]
        imul    rax, r14
        add     r13, rax
        dec     ebp
        jnz     .head
        ret

; What the recurrent layers of the text remember: ecx = 1: it comes from the devices to our memory, 0: it goes there
state_move:
        cmp     dword [gpu_layers], 0
        je      .none
        cmp     qword [state_total], 0
        jne     .go
.none:
        ret
.go:
        SAVE    rbx, rbp, r12, r13
        mov     ebp, ecx
        mov     rax, [region_now]
        test    rax, rax
        jz      .first
        call    gpu_text_n
.first:
        lea     rcx, [gpu_regions]
        mov     r12, [rcx+rax*8]
        test    r12, r12
        jz      .ret
        lea     rbx, [layers]
        mov     r13d, [hp_layers]
.layer:
        cmp     dword [rbx+LY.dev], 0
        je      .next
        cmp     qword [rbx+LY.state_bytes], 0
        je      .next
        mov     rdi, [r12+DC.device]
        mov     rsi, [r12+DC.piece]
        mov     r9, [r12+DC.state]
        mov     rdx, [rbx+LY.state_bytes]
        mov     r8, [rbx+LY.state]
        mov     ecx, ebp
        call    gpu_move
.next:
        add     rbx, LY_size
        add     r12, DC_size
        dec     r13d
        jnz     .layer
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

; rdi = GD, rsi = GM, r9 = from which byte on, rdx = bytes, r8 = our memory, ecx = 1: from the device to it, 0: back
gpu_move:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, r9
        mov     r14, rdx
        mov     r15, r8
        mov     ebp, ecx
.lap:
        test    r14, r14
        jz      .ret
        mov     eax, GPU_LAPS
        cmp     rax, r14
        cmova   rax, r14
        push    rax
        push    rax
        mov     rdi, rbx
        mov     rsi, r12
        mov     rdx, r13
        test    ebp, ebp
        jnz     .back
        call    gpu_place
        mov     rdi, rax
        mov     rsi, r15
        mov     rcx, [rsp]
        rep     movsb
        mov     rdi, rbx
        mov     rsi, r12
        mov     rdx, r13
        mov     rcx, [rsp]
        call    gpu_filled
        jmp     .moved
.back:
        mov     rcx, [rsp]
        call    gpu_fetch
        mov     rsi, rax
        mov     rdi, r15
        mov     rcx, [rsp]
        rep     movsb
.moved:
        pop     rax
        pop     rax
        add     r13, rax
        add     r15, rax
        sub     r14, rax
        jmp     .lap
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- the new plan -------------------------------------------------------------------

; Writes the plan again: operations that stay, and b_gpu for the others.  plan_keep and plan_embd have to
; stand between two pieces, for decode stops there
gpu_cut:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     edi, GPU_PARTS * PZ_size
        call    mem_alloc
        mov     [part_list], rax
        mov     dword [part_n], 0
        mov     rdi, [plan_end]
        sub     rdi, [plan_base]
        add     rdi, 4096
        call    mem_alloc
        mov     r13, rax                ; the new plan
        mov     r15, [plan_base]
        mov     [old_plan], r15
        push    r13
        xor     r14d, r14d              ; layer
        xor     r12d, r12d              ; device + 1 of the operations now
        xor     ebp, ebp                ; device + 1 of the piece that is open, 0 = none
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
.layer:                                 ; does a layer begin here, or what follows them?
        cmp     r14d, [hp_layers]
        ja      .place
        lea     rax, [layer_ops]
        cmp     r15, [rax+r14*8]
        jne     .place
        mov     r12d, [gpu_all]
        cmp     r14d, [hp_layers]
        je      .begins
        imul    eax, r14d, LY_size
        lea     rcx, [layers]
        mov     r12d, [rcx+rax+LY.dev]
.begins:
        inc     r14d
        jmp     .layer
.place:
        test    r12d, r12d
        jz      .here
        mov     rax, r15
        push    rdx
        call    op_index
        pop     rdx
        mov     ecx, [rax]
        add     ecx, [rax+4]
        cmp     ebp, r12d
        je      .longer
        mov     ebp, r12d
        mov     edx, [part_n]
        cmp     edx, GPU_PARTS
        jae     jt_bad
        inc     dword [part_n]
        imul    rbx, rdx, PZ_size
        add     rbx, [part_list]
        mov     eax, [rax]
        mov     [rbx+PZ.first], eax
        mov     [rbx+PZ.op], r15
        lea     eax, [r12-1]
        mov     [rbx+PZ.dev], eax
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
        mov     [plan_text], rax        ; (the same for all models that get here, see gpu_choose)
        mov     [plan_end], r13
        mov     [plan_keep], r8
        mov     [plan_embd], r9
        ; what goes over and comes back.  Everything goes by the state of the tokens, and what is asked for in the end
        mov     rdx, [plan_base]
        mov     r10d, -1                ; the device before
.piece:                                 ; what comes back when a piece is the last one of a run
        cmp     rdx, [plan_end]
        jae     .ret
        lea     rcx, [b_gpu]
        cmp     [rdx+OP.fn], rcx
        jne     .piece_none
        mov     rbx, [rdx+OP.p]
        add     rdx, OP_size
        cmp     r10d, [rbx+PZ.dev]
        je      .no_up
        mov     r11, rbx                ; the first one of a run: all that these read goes over with it
        xor     r9d, r9d
        mov     dword [rbx+PZ.up], 0
.no_up:
        call    piece_touches
        mov     r10d, [rbx+PZ.dev]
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
.piece_none:
        mov     r10d, -1
        add     rdx, OP_size
        jmp     .piece
.ret:                                   ; other buffers that were changed there and are read later on
        mov     r8d, [plan_after]
.back:
        sub     rdx, OP_size
        cmp     rdx, [plan_base]
        jb      .back_done
        lea     rcx, [b_gpu]
        cmp     [rdx+OP.fn], rcx
        je      .back_piece
        mov     ecx, [rdx+OP.to]
        shr     ecx, 24
        bts     r8d, ecx
        mov     ecx, [rdx+OP.from]
        shr     ecx, 24
        bts     r8d, ecx
        jmp     .back
.back_piece:
        mov     rbx, [rdx+OP.p]
        mov     eax, [rbx+PZ.wrote]
        and     eax, r8d
        and     eax, (1 << B_MG) - 2
        or      [rbx+PZ.down], eax
        or      r8d, [rbx+PZ.up]
        jmp     .back
.back_done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; What the programs of the piece rbx read before they write it: to PZ.up of the first piece r11; r9d = buffers that have
; been written since.  Changes rax, rcx, rsi, rdi
piece_touches:
        SAVE    rbx, rbp, r12, r13, r14
        mov     ebp, [rbx+PZ.first]
.go:
        cmp     ebp, [rbx+PZ.last]
        jae     .done
        imul    r12, rbp, GO_size
        add     r12, [go_base]
        inc     ebp
        cmp     qword [r12+GO.program], 0
        je      .go
        mov     r13d, -1                ; which address is only written to
        mov     rax, [r12+GO.program]
        lea     rsi, [go_writes]
.look:
        mov     ecx, [rsi]
        test    ecx, ecx
        jz      .known
        lea     rdi, [image_base]
        add     rcx, rdi
        add     rsi, 8
        cmp     rcx, rax
        jne     .look
        mov     r13d, [rsi-4]
.known:
        lea     rcx, [sh_each]
        cmp     rax, rcx
        jne     .marks
        cmp     dword [r12+GO.j1+8], EA_COPY
        je      .copy
        cmp     dword [r12+GO.j1+8], EA_SPREAD
        jne     .marks
.copy:
        xor     r13d, r13d
.marks:
        xor     r14d, r14d              ; all that it reads
.read:
        cmp     r14d, [r12+GO.addrs]
        jae     .written
        mov     eax, r14d
        shl     eax, 4
        lea     rsi, [r12+rax+GO.sym]
        inc     r14d
        cmp     dword [rsi+GY.kind], SY_BUF
        jne     .read
        mov     ecx, [rsi+GY.ref]
        shr     ecx, 24
        lea     eax, [r14-1]
        cmp     eax, r13d
        je      .read
        bt      r9d, ecx
        jc      .read
        cmp     ecx, B_MG
        jae     .read
        mov     eax, [r11+PZ.up]
        bts     eax, ecx
        mov     [r11+PZ.up], eax
        jmp     .read
.written:
        test    r13d, r13d
        jns     .one
        xor     r13d, r13d              ; (what others change is the first one)
.one:
        mov     eax, r13d
        shl     eax, 4
        lea     rsi, [r12+rax+GO.sym]
        cmp     dword [rsi+GY.kind], SY_BUF
        jne     .go
        mov     ecx, [rsi+GY.ref]
        shr     ecx, 24
        bts     r9d, ecx
        jmp     .go
.done:
        mov     [rbx+PZ.wrote], r9d
        RESTORE rbx, rbp, r12, r13, r14
        ret

section .rdata
        align   4, db 0
go_writes:      dd      sh_mul, 2, sh_conv, 0, sh_delta, 3, sh_scan, 3, sh_norm, 0, sh_attn, 3, sh_total, 0, sh_spread, 0
                dd      0
section CODE

; ---- running a piece -------------------------------------------------------------------

; Who is in this batch: gr_runs
runs_make:
        SAVE    rbx, rbp
        lea     rdi, [gr_runs]
        mov     eax, [d_cols]
        mov     [gr_cols], eax
        mov     dword [gr_cropped], 0
        cmp     dword [ba_active], 0
        jne     .several
        mov     dword [gr_n], 1
        mov     rax, [region_now]       ; (0 until regions_begin)
        test    rax, rax
        jz      .first
        call    gpu_text_n
.first:
        mov     [rdi+GR.region], eax
        mov     dword [rdi+GR.first], 0
        mov     eax, [d_cols]
        mov     [rdi+GR.cols], eax
        mov     eax, [d_first]
        mov     [rdi+GR.skip], eax
        mov     dword [rdi+GR.want], -1
        mov     dword [rdi+GR.place], 0
        mov     eax, [d_n]
        mov     [rdi+GR.n], eax
        mov     [gr_sum], eax
        mov     ecx, [d_pos]
        mov     [rdi+GR.pos], ecx
        call    .cells
        mov     eax, [all_logits]
        or      eax, [d_all]
        mov     [gr_all], eax
        jmp     .ret
.several:
        mov     dword [gr_all], 0
        mov     ebp, [ba_n]
        mov     [gr_n], ebp
        mov     rbx, [ba_runs]
        xor     r8d, r8d
.next:
        mov     rax, [rbx+RUN.region]
        mov     ecx, [rax+RG.past]
        cmp     rax, [region_now]
        cmove   ecx, [n_past]
        mov     [rdi+GR.pos], ecx
        call    gpu_text_n
        mov     [rdi+GR.region], eax
        mov     eax, [rbx+RUN.first]
        mov     [rdi+GR.first], eax
        mov     eax, [rbx+RUN.cols]
        mov     [rdi+GR.cols], eax
        mov     eax, [rbx+RUN.skip]
        mov     [rdi+GR.skip], eax
        mov     eax, [rbx+RUN.want]
        mov     [rdi+GR.want], eax
        mov     eax, [rbx+RUN.place]
        mov     [rdi+GR.place], eax
        mov     eax, [rbx+RUN.n]
        mov     [rdi+GR.n], eax
        add     r8d, eax
        mov     ecx, [rdi+GR.pos]
        call    .cells
        add     rdi, GR_size
        add     rbx, RUN_size
        dec     ebp
        jnz     .next
        mov     [gr_sum], r8d
.ret:
        RESTORE rbx, rbp
        ret
.cells:                                 ; eax tokens after ecx
        lea     eax, [rax+rcx+255]
        and     eax, -256
        mov     [rdi+GR.cells], eax
        ret

gpu_text_n:                          ; rax = region -> eax = its number.  Changes rdx, rcx
        lea     rcx, [regions]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, RG_size
        div     rcx
        ret

run_kept:                               ; rdi = GR -> eax = columns that it keeps, edx = the first of them, counted from
        mov     eax, [rdi+GR.want]      ;   the first one it has
        test    eax, eax
        js      .picked
        cmp     eax, [rdi+GR.cols]
        cmova   eax, [rdi+GR.cols]
        mov     edx, [rdi+GR.cols]
        sub     edx, eax
        ret
.picked:
        mov     eax, 1
        mov     edx, [d_pick]
        ret

runs_crop:                              ; from here on only the columns that are wanted are there, side by side
        cmp     dword [gr_cropped], 0
        jne     .ret
        mov     dword [gr_cropped], 1
        lea     rdi, [gr_runs]
        mov     ecx, [gr_n]
        xor     r8d, r8d
.next:
        call    run_kept
        mov     [rdi+GR.cols], eax
        add     [rdi+GR.skip], edx
        mov     [rdi+GR.first], r8d
        add     r8d, eax
        add     rdi, GR_size
        dec     ecx
        jnz     .next
        mov     [gr_cols], r8d
.ret:
        ret

runs_tell:                              ; the others learn which columns are there now
        mov     eax, [gr_cols]
        mov     [d_cols], eax
        lea     rsi, [gr_runs]
        cmp     dword [ba_active], 0
        jne     .several
        mov     eax, [rsi+GR.skip]
        mov     [d_first], eax
        ret
.several:
        mov     [ba_cols], eax
        mov     eax, [gr_cropped]
        or      [ba_cropped], eax
        mov     rdx, [ba_runs]
        mov     ecx, [ba_n]
.next:
        mov     eax, [rsi+GR.first]
        mov     [rdx+RUN.first], eax
        mov     eax, [rsi+GR.cols]
        mov     [rdx+RUN.cols], eax
        mov     eax, [rsi+GR.skip]
        mov     [rdx+RUN.skip], eax
        add     rsi, GR_size
        add     rdx, RUN_size
        dec     ecx
        jnz     .next
        ret

runs_key:                               ; -> rax = a checksum of all that the commands depend on
        SAVE    rbx
        mov     rax, 0xCBF29CE484222325
        mov     r9, 0x100000001B3
%macro KEY 1
        mov     edx, %1
        xor     rax, rdx
        imul    rax, r9
%endmacro
        KEY     [gr_from]
        KEY     [gr_to]
        KEY     [gr_down]
        KEY     [gr_all]
        KEY     [gr_cols]
        KEY     [gr_n]
        KEY     [d_pick]
        lea     rsi, [gr_runs]
        mov     ecx, [gr_n]
.next:
        xor     ebx, ebx
.number:
        KEY     [rsi+rbx*4]
        inc     ebx
        cmp     ebx, GR.pos / 4         ; (the positions go over with the batch)
        jb      .number
        add     rsi, GR_size
        dec     ecx
        jnz     .next
        mov     rdx, rax
        shr     rdx, 29
        xor     rax, rdx
        or      rax, 1
        RESTORE rbx
        ret

; The operation of the plan: r15 = it, r12 = its place in the plan, r13 = where decode stops.  The pieces that
; follow at once on the same device are done with it; then r12 moves on
b_gpu:
        SAVE    rbx, rbp, r14
        sub     rsp, 16
        mov     rbx, [r15+OP.p]
        mov     eax, [rbx+PZ.first]
        mov     [gr_from], eax
.together:
        mov     rax, [r12+OP.p]
        mov     ecx, [rax+PZ.last]
        mov     [gr_to], ecx
        mov     ecx, [rax+PZ.down]
        mov     [gr_down], ecx
        lea     rax, [r12+OP_size]
        cmp     rax, r13
        jae     .known
        lea     rcx, [b_gpu]
        cmp     [rax+OP.fn], rcx
        jne     .known
        mov     rcx, [rax+OP.p]
        mov     ecx, [rcx+PZ.dev]
        cmp     ecx, [rbx+PZ.dev]
        jne     .known
        mov     r12, rax
        jmp     .together
.known:
        mov     eax, [rbx+PZ.dev]
        mov     [gt_cmd], eax
        shl     dword [gt_cmd], 2
        GPU_OF  r14, rbp
        call    runs_make
        call    piece_over
        cmp     dword [opt_gpu_check], 0
        jne     .check
        ; were these commands written before?
        call    runs_key
        xor     ecx, ecx
.look:
        cmp     [rbp+rcx*8+GH.keys], rax
        je      .written
        inc     ecx
        cmp     ecx, 4
        jb      .look
        mov     ecx, [rbp+GH.turn]
        inc     dword [rbp+GH.turn]
        and     ecx, 3
        mov     [rbp+rcx*8+GH.keys], rax
        mov     [rsp], rcx
        add     [gt_cmd], ecx
        mov     r15, [rbp+rcx*8+GH.cmds]
        call    piece_write
        mov     rcx, [rsp]
        mov     eax, [gr_cropped]
        mov     [rbp+rcx*4+GH.after], eax
        jmp     .submit
.written:
        add     [gt_cmd], ecx
        cmp     dword [rbp+rcx*4+GH.after], 0
        je      .submit
        mov     [rsp], rcx
        call    runs_crop
        mov     rcx, [rsp]
.submit:
        mov     rdi, r14
        mov     rsi, [rbp+rcx*8+GH.cmds]
        call    gpu_submit
        call    times_read
        call    runs_tell
        call    piece_back
.ret:
        add     rsp, 16
        RESTORE rbx, rbp, r14
        ret

.check:                                 ; --gpu-check: one operation after the other, there and here
        SAVE    r12, r13, r15
        mov     r13, [r12+OP.p]
        mov     r13, [r13+PZ.op_end]
        mov     r12, [rbx+PZ.op]
.check_next:
        cmp     r12, r13
        jae     .checked
        mov     rax, [old_plan]
        xchg    rax, [plan_base]
        push    rax
        mov     rax, r12
        call    op_index
        pop     qword [plan_base]
        mov     ecx, [rax]
        mov     [gr_from], ecx
        add     ecx, [rax+4]
        mov     [gr_to], ecx
        call    runs_make
        call    .check_buffers
        mov     [gr_down], eax
        mov     r15, [rbp+GH.cmds]
        call    piece_write
        mov     rdi, r14
        mov     rsi, r15
        call    gpu_submit
        mov     r15, r12
        SAVE    rbx, rbp, r12, r13, r14
        cmp     dword [r15+OP.wait], 0  ; here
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
        RESTORE rbx, rbp, r12, r13, r14
        call    gpu_compare
        ; it goes on with the numbers from here
        call    runs_make
        call    .check_buffers
        push    qword [rbx+PZ.up]
        mov     [rbx+PZ.up], eax
        call    piece_over
        xor     eax, eax
        mov     [gr_from], eax
        mov     [gr_to], eax
        mov     r15, [rbp+GH.cmds]
        push    qword [gr_down]
        mov     dword [gr_down], 0
        call    piece_write
        pop     rax
        mov     [gr_down], eax
        pop     rax
        mov     [rbx+PZ.up], eax
        mov     rdi, r14
        mov     rsi, r15
        call    gpu_submit
        mov     dword [rbx+PZ.up], 0
        add     r12, OP_size
        jmp     .check_next
.checked:
        mov     dword [rbx+PZ.up], 1 << B_X
        RESTORE r12, r13, r15
        jmp     .ret

.check_buffers:                         ; -> eax = all buffers that have room for so many columns
        mov     eax, (1 << BUFS) - 2
        mov     ecx, [gr_cols]
        cmp     dword [all_logits], 0
        jne     .buffers
        cmp     ecx, [logit_cols]
        jbe     .buffers
        and     eax, ~(1 << B_L)
.buffers:
        ret

piece_over:                             ; what this batch needs is put where the device sees it.  rbx = PZ, rbp = GH
        mov     rdi, [rbp+GH.batch+GM.map]
        push    rdi
        lea     rsi, [gr_runs]
        mov     ecx, [gr_n]
.run:
        mov     eax, [rsi+GR.pos]
        mov     [rdi], eax
        mov     eax, [rsi+GR.n]
        mov     [rdi+4], eax
        add     rdi, GPU_RUN
        add     rsi, GR_size
        dec     ecx
        jnz     .run
        pop     rdi
        add     rdi, GPU_HOST
        lea     rdx, [ropes]
        mov     r8d, [ropes_n]
.rope:
        test    r8d, r8d
        jz      .ropes_done
        mov     rsi, [rdx+RC.tab]
        mov     ecx, [gr_sum]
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
        cmp     dword [vs_square], 0
        je      .see_done
        mov     r8d, [gr_runs+GR.pos]   ; first cache position of this batch
        mov     r9d, [gr_runs+GR.n]     ; tokens in this batch
        mov     rsi, [cache_ids]
        xor     ecx, ecx
.see_tok:
        cmp     ecx, r9d
        jae     .see_done
        lea     eax, [r8+rcx]
        mov     edx, [rsi+rax*4]
        cmp     edx, IMG_BASE
        jb      .see_put
        shr     edx, 16                 ; picture serial
        lea     r10d, [rcx+1]
.see_pic:
        cmp     r10d, r9d
        jae     .see_put
        lea     r11d, [r8+r10]
        mov     r11d, [rsi+r11*4]
        shr     r11d, 16
        cmp     r11d, edx
        jne     .see_put
        inc     eax
        inc     r10d
        jmp     .see_pic
.see_put:
        mov     [rdi+rcx*4], eax
        inc     ecx
        jmp     .see_tok
.see_done:
        mov     rdi, [rbp+GH.up+GM.map]
        xor     edx, edx
.up:
        bt      [rbx+PZ.up], edx
        jnc     .up_next
        call    piece_buffer
        mov     rsi, [r8+BF.ptr]
        rep     movsb
        add     rdi, 63
        and     rdi, -64
.up_next:
        inc     edx
        cmp     edx, BUFS
        jb      .up
        ret

piece_buffer:                           ; edx = buffer -> r8 = BF, rcx = bytes of its columns
        mov     eax, edx
        shl     eax, 4
        lea     r8, [bufs]
        add     r8, rax
        mov     ecx, [r8+BF.width]
        imul    ecx, [gr_cols]
        shl     rcx, 2
        ret

piece_back:                             ; what is needed here
        mov     rsi, [rbp+GH.down+GM.map]
        xor     edx, edx
.down:
        bt      [gr_down], edx
        jnc     .down_next
        call    piece_buffer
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

%macro GPU_WAIT 0                       ; everything before is finished, and seen by what follows
        call    piece_wait
%endmacro
piece_wait:                             ; r15 = commands
        lea     rdx, [vk_info]
        mov     dword [rdx], 46
        mov     qword [rdx+8], 0
        mov     dword [rdx+16], 0x1040  ; written by programs and copies,
        mov     dword [rdx+20], 0x3860  ;   read by them, and here
        mov     ecx, 0x1800
        mov     r8d, 0x5800
        VK      CmdPipelineBarrier, r15, rcx, r8, 0, 1, rdx, 0, 0, 0, 0
        ret

; Writes commands: r15 = where, r14 = GD, rbp = GH, rbx = PZ
piece_write:
        SAVE    r12, r13
        mov     qword [gr_last], 0
        mov     rdi, r14
        mov     rsi, r15
        call    gpu_begin
        call    times_begin
        ; buffers that come over
        xor     r13d, r13d
        xor     r12d, r12d              ; where in the memory for it
.copy_up:
        bt      [rbx+PZ.up], r13d
        jnc     .copy_up_next
        mov     edx, r13d
        call    piece_buffer
        test    ecx, ecx
        jz      .copy_up_next
        lea     rdx, [vk_info]
        mov     [rdx], r12
        mov     qword [rdx+8], 0
        mov     [rdx+16], rcx
        add     r12, rcx
        add     r12, 63
        and     r12, -64
        imul    eax, r13d, GM_size
        VK      CmdCopyBuffer, r15, qword [rbp+GH.up+GM.buffer], qword [rbp+rax+GH.bufs+GM.buffer], 1, rdx
.copy_up_next:
        inc     r13d
        cmp     r13d, BUFS
        jb      .copy_up
        GPU_WAIT
        mov     r13d, [gr_from]
.go:
        cmp     r13d, [gr_to]
        jae     .gone
        imul    r12, r13, GO_size
        add     r12, [go_base]
        call    piece_program
        call    times_mark
        inc     r13d
        jmp     .go
.gone:
        ; and those that go back
        GPU_WAIT
        xor     r13d, r13d
        xor     r12d, r12d
.copy_down:
        bt      [gr_down], r13d
        jnc     .copy_down_next
        mov     edx, r13d
        call    piece_buffer
        test    ecx, ecx
        jz      .copy_down_next
        lea     rdx, [vk_info]
        mov     qword [rdx], 0
        mov     [rdx+8], r12
        mov     [rdx+16], rcx
        add     r12, rcx
        add     r12, 63
        and     r12, -64
        imul    eax, r13d, GM_size
        VK      CmdCopyBuffer, r15, qword [rbp+rax+GH.bufs+GM.buffer], qword [rbp+GH.down+GM.buffer], 1, rdx
.copy_down_next:
        inc     r13d
        cmp     r13d, BUFS
        jb      .copy_down
        GPU_WAIT
        VK      EndCommandBuffer, r15
        call    gpu_check
        RESTORE r12, r13
        ret

piece_program:                          ; r12 = GO: for all columns, or for every text
        SAVE    rbx, r13
        mov     eax, [gr_cols]
        cmp     eax, [r12+GO.least]
        jb      .ret
        mov     eax, [r12+GO.beside]
        mov     [gr_beside], eax
        xor     ebx, ebx                ; GR, 0 = all of them
        mov     eax, [r12+GO.crop]
        test    eax, eax
        jnz     .crop
        cmp     dword [r12+GO.own], 0
        jne     .own
        call    .push
        call    .run
.ret:
        RESTORE rbx, r13
        ret
.own:
        lea     rbx, [gr_runs]
        mov     r13d, [gr_n]
.text:
        cmp     dword [rbx+GR.cols], 0
        je      .text_next
        call    .push
        call    .run
        mov     dword [gr_beside], 1    ; (the others do not have to wait for it)
.text_next:
        add     rbx, GR_size
        dec     r13d
        jnz     .text
        jmp     .ret
.crop:
        cmp     dword [gr_all], 0
        jne     .ret                    ; all columns go on
        cmp     dword [gr_cropped], 0
        jne     .ret
        cmp     eax, 2
        je      .cropped
        ; the columns that are kept move to the front, one after the other
        SAVE    rbp, r14, r15
        sub     rsp, 16
        lea     rbx, [gr_runs]
        mov     ebp, [gr_n]
        xor     r13d, r13d              ; where the next one goes
.keep_text:
        mov     rdi, rbx
        call    run_kept
        mov     [rsp], eax              ; so many,
        add     edx, [rbx+GR.first]
        mov     [rsp+4], edx            ;   from there on
        mov     dword [rsp+8], 0
.keep:
        mov     eax, [rsp+8]
        cmp     eax, [rsp]
        jae     .keep_next
        inc     dword [rsp+8]
        add     eax, [rsp+4]
        cmp     eax, r13d
        je      .kept                   ; it is there already
        mov     [rsp+12], eax
        SAVE    rbx
        xor     ebx, ebx
        call    .push
        RESTORE rbx
        mov     eax, [r12+GO.x]         ; floats of a column
        mov     ecx, r13d
        imul    rcx, rax
        shl     rcx, 2
        add     [gr_push], rcx
        mov     eax, [rsp+12]
        sub     eax, r13d
        mov     [gr_push+12], eax       ; so many columns further
        SAVE    rbx
        xor     ebx, ebx
        call    .run
        RESTORE rbx
        cmp     dword [rsp], 2          ; (several of one text follow each other closely: then the next one waits)
        sbb     eax, eax
        neg     eax
        mov     [gr_beside], eax
.kept:
        inc     r13d
        jmp     .keep
.keep_next:
        add     rbx, GR_size
        dec     ebp
        jnz     .keep_text
        add     rsp, 16
        RESTORE rbp, r14, r15
        jmp     .ret
.cropped:
        call    runs_crop
        jmp     .ret

.push:                                  ; what the program gets: to gr_push
        lea     rsi, [r12+GO.push]
        lea     rdi, [gr_push]
        mov     ecx, 16
        rep     movsq
        test    rbx, rbx
        jz      .fix_all
        xor     r8d, r8d
.address:
        cmp     r8d, [r12+GO.addrs]
        jae     .fix_all
        mov     eax, r8d
        shl     eax, 4
        lea     r9, [r12+rax+GO.sym]
        mov     eax, [r9+GY.kind]
        cmp     eax, SY_BUF
        je      .buffer
        cmp     eax, SY_BATCH
        je      .batch
        cmp     eax, SY_ROPE
        je      .rope
        cmp     eax, SY_KEYS
        je      .cache
        cmp     eax, SY_VALUES
        je      .cache
        cmp     eax, SY_STATE
        je      .cache
.address_next:
        inc     r8d
        jmp     .address
.buffer:
        mov     eax, [r9+GY.ref]
        call    ref_stride
        mov     ecx, [rbx+GR.first]
        imul    rax, rcx
        shl     rax, 2
        jmp     .add
.batch:
        mov     rax, rbx
        lea     rcx, [gr_runs]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, GR_size
        div     ecx
        imul    eax, eax, GPU_RUN
        jmp     .add
.rope:
        mov     rcx, [r9+GY.what]
        mov     eax, [rbx+GR.place]
        imul    rax, [rcx+RC.stride]
.add:
        lea     rcx, [gr_push]
        add     [rcx+r8*8], rax
        jmp     .address_next
.cache:
        mov     r10d, eax
        mov     rax, [r9+GY.what]
        lea     rcx, [layers]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, LY_size
        div     rcx
        imul    eax, eax, DC_size
        mov     edx, [rbx+GR.region]
        lea     rcx, [gpu_regions]
        add     rax, [rcx+rdx*8]
        mov     rcx, [rax+DC.keys]
        cmp     r10d, SY_KEYS
        cmovne  rcx, [rax+DC.values]
        cmp     r10d, SY_STATE
        jne     .cache_known
        mov     ecx, [r9+GY.ref]
        add     rcx, [rax+DC.state]
.cache_known:
        mov     rax, [rax+DC.piece]
        add     rcx, [rax+GM.address]
        lea     rax, [gr_push]
        mov     [rax+r8*8], rcx
        jmp     .address_next
.fix_all:                               ; numbers that are known now
        xor     r8d, r8d
.fix:
        cmp     r8d, [r12+GO.fixes]
        jae     .fixed
        mov     eax, [r12+r8*8+GO.fix+4]
        call    .value
        mov     edx, [r12+GO.addrs]
        lea     r9, [gr_push]
        lea     r9, [r9+rdx*8]
        mov     edx, [r12+r8*8+GO.fix]
        mov     [r9+rdx*4], eax
        inc     r8d
        jmp     .fix
.fixed:
        ret

.run:                                   ; the program is run with gr_push
        cmp     dword [gr_beside], 0
        jne     .no_wait
        GPU_WAIT
.no_wait:
        xor     r10d, r10d              ; which of the two
        cmp     dword [r12+GO.many], 0
        je      .chosen
        mov     eax, FX_COLS
        call    .value
        cmp     eax, [r12+GO.many]
        jb      .chosen
        inc     r10d
        mov     ecx, [r12+GO.tiles]
        dec     ecx
        js      .chosen
        cmp     eax, ecx
        jbe     .chosen
        inc     r10d
.chosen:
        mov     [gr_which], r10d
        mov     rax, [r12+r10*8+GO.pipe]
        cmp     rax, [gr_last]
        je      .bound
        mov     [gr_last], rax
        VK      CmdBindPipeline, r15, 1, rax
.bound:
        mov     eax, [r12+GO.addrs]
        mov     ecx, [r12+GO.nums]
        lea     eax, [rax*8]
        lea     eax, [rax+rcx*4]
        lea     rdx, [gr_push]
        VK      CmdPushConstants, r15, qword [r14+GD.layout], 0x20, 0, rax, rdx
        mov     r10d, [gr_which]
        mov     eax, [r12+GO.yk]
        call    .value
        test    eax, eax
        cmovz   eax, [r12+GO.y]
        mov     r9d, [r12+r10*8+GO.div+4]
        lea     eax, [rax+r9-1]
        xor     edx, edx
        div     r9d
        mov     r8d, eax
        mov     eax, [r12+GO.xk]
        call    .value
        test    eax, eax
        cmovz   eax, [r12+GO.x]
        mov     r9d, [r12+r10*8+GO.div]
        lea     eax, [rax+r9-1]
        xor     edx, edx
        div     r9d
        mov     ecx, [r12+GO.z]
        cmp     r10d, 2
        jne     .dispatch
        cmp     dword [r12+GO.experts], 0
        je      .dispatch
        push    rax                     ; all tiles that there can be: some of an expert are not full
        mov     eax, FX_COLS
        call    .value
        imul    eax, ecx
        add     eax, 63
        shr     eax, 6
        add     eax, [r12+GO.experts]
        mov     r8d, eax
        pop     rax
        mov     ecx, 1
.dispatch:
        VK      CmdDispatch, r15, rax, r8, rcx
        ret
.value:                                 ; eax = FX_* -> eax, 0 = none of them.  rbx = the text, 0 = all
        cmp     eax, FX_COLS
        je      .cols
        cmp     eax, FX_SEE
        je      .see_off
        test    rbx, rbx
        jz      .none
        cmp     eax, FX_CELLS
        je      .cells
        cmp     eax, FX_FIRST
        je      .skipped
.none:
        xor     eax, eax
        ret
.see_off:
        mov     eax, [gpu_see_off]
        ret
.cols:
        mov     eax, [gr_cols]
        test    rbx, rbx
        jz      .value_ret
        mov     eax, [rbx+GR.cols]
.value_ret:
        ret
.skipped:
        mov     eax, [rbx+GR.skip]
        ret
.cells:
        mov     eax, [rbx+GR.cells]
        cmp     eax, [r12+GO.ring]
        cmova   eax, [r12+GO.ring]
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
gt_pool         resq 4*GPU_MOST                  ; for each of the commands: marks,
gt_n            resd 4*GPU_MOST                  ;   how many,
gt_cmd          resd 1                  ; which one is being written
gt_kinds        resd 1
gt_go           resq 4*GPU_MOST                  ;   and what stands before each: GO
gt_which        resd 4*GPU_MOST * GPU_MARKS
gt_table        resb 256 * TK_size
gt_ticks        resq GPU_MARKS
section CODE

times_begin:                            ; r15 = commands, r14 = GD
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
        VK      CmdResetQueryPool, r15, qword [rax+rbx*8], 0, GPU_MARKS
        push    r12
        xor     r12d, r12d
        call    times_mark
        pop     r12
        RESTORE rbx
.ret:
        ret

times_mark:                             ; r15 = commands, r12 = GO that was written last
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
        mov     [rax+rbp*8], r12
        mov     ecx, ebx
        imul    ecx, ecx, GPU_MARKS
        add     ecx, ebp
        lea     rax, [gt_which]
        mov     edx, [gr_which]
        mov     [rax+rcx*4], edx
        lea     rax, [gt_pool]
        VK      CmdWriteTimestamp, r15, 0x800, qword [rax+rbx*8], rbp
.full:
        RESTORE rbx, rbp
.ret:
        ret

times_read:                             ; the commands gt_cmd are done, r14 = GD
        cmp     dword [opt_gpu_times], 0
        je      .ret
        SAVE    rbx, rbp, r12, r13, r15
        mov     ebx, [gt_cmd]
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
        cmp     edi, 2
        je      .tiles
        PRINT   " many"
        jmp     .few
.tiles:
        PRINT   " tiles"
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
        GTNAME  sh_route, "route"
        GTNAME  sh_sort, "sort"
        GTNAME  sh_beside, "beside"
        GTNAME  sh_total, "total"
        GTNAME  sh_spread, "spread"
        GTNAME  sh_grow, "grow"
        GTNAME  sh_conv, "conv"
        GTNAME  sh_delta, "delta"
        GTNAME  sh_scan, "scan"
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
        mov     r8d, [r15+OP.n]
        lea     rdx, [c_route]
        cmp     [r15+OP.fn], rdx
        cmove   ecx, r8d
        lea     rdx, [b_moe]
        cmp     [r15+OP.fn], rdx
        cmove   ecx, r8d
        lea     rdx, [b_conv]
        cmp     [r15+OP.fn], rdx
        cmove   ecx, r8d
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
        SAVE    rbx, rbp, r12, r13, r14
        xor     r14d, r14d
.device:
        mov     eax, r14d
        GPU_OF  r12, r13
        VK      DeviceWaitIdle, qword [r12+GD.device]
        lea     rbx, [r13+GH.pieces]
        mov     ebp, GPU_PIECES
        call    .free
        lea     rbx, [r13+GH.bufs]
        mov     ebp, BUFS + 4
        call    .free
        inc     r14d
        cmp     r14d, [gpu_used]
        jb      .device
        RESTORE rbx, rbp, r12, r13, r14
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
gpu_room_now:
gpu_tight:
        xor     eax, eax
gpu_choose:
gpu_ready:
gpu_region:
state_move:
gpu_say:
gpu_close:
keep_device:
gpu_texts_most:
times_show:
        ret
%endif
