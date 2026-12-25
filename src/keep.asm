; ======================================================================
; keep.asm - conversations that are put aside and taken up again
; ======================================================================
;
; What the model remembers of a text - keys, values, states of recurrent layers with their
; snapshots, and the tokens - can be written into one piece of memory, an image (KI).
;
; When a request begins with other tokens than those in the cache, the cache is put aside first,
; as long as --cache-ram has room, and an image that knows more of the new text takes its place:
; so several conversations can take turns without being read again.  The same images go into
; files with POST /slots/0?action=save.

KEEP_MAX        equ 256                 ; images at the same time
KEEP_LEAST      equ 32                  ; fewer tokens than this are read again faster than that
CACHE_RAM_AUTO  equ -0x80000000
KEEP_VERSION    equ 2
KEEP_MAGIC      equ 'FREEKEEP'

struc KI                                ; an image; the tokens, the caches and the states follow
  .magic        resq 1
  .bytes        resq 1                  ; all of it
  .shape        resq 1                  ; a checksum of all that must be the same: the model, the kind of numbers ...
  .rings        resq 1                  ;   and of the lengths of the rings, for one that went round
  .past         resd 1                  ; as n_past,
  .high         resd 1                  ;   n_high,
  .steer        resd 1                  ;   and steer_now
  .snaps        resd 1                  ; how many snapshots there are,
  .snap_pos     resd SNAPS_MAX          ;   and the tokens before them, the oldest first
  .round        resd 1                  ; 1 = a ring went round
  .lora         resd LORA_MOST          ; how much of each adapter
                alignb 64
endstruc

struc KP                                ; an image in memory
  .image        resq 1
  .used         resq 1                  ; the larger, the later
endstruc

section .bss
        alignb  8
cache_ids       resq 1                  ; the tokens in the cache
opt_slot_path   resq 1                  ; --slot-save-path: the folder for images in files
opt_no_slots    resd 1
opt_no_cache    resd 1                  ; --no-cache-prompt
                resd 1
opt_keep_test   resd 1                  ; --keep-test, with --ids
keep_n          resd 1
keep_clock      resd 1
keep_bytes      resq 1                  ; all of them together
kw_at           resq 1                  ; the place in the image
kw_way          resd 1                  ; KW_*
kw_past         resd 1
kw_high         resd 1
                resd 1
kw_image        resq 1
keep_list       resb KEEP_MAX * KP_size

KW_SIZE         equ 0                   ; only how large it is,
KW_SAVE         equ 1                   ;   from the caches into the image,
KW_LOAD         equ 2                   ;   and back

section CODE

; ---- the image ----------------------------------------------------------

keep_can:                               ; ZF set: this model forgets every text at once, there is nothing to keep
        xor     eax, eax
        cmp     dword [rc_whole], 0
        sete    al
        cmp     dword [peers_n], 0      ; nor when workers have a part of it (not yet)
        je      .said
        xor     eax, eax
.said:
        test    eax, eax
        ret

%macro MIX 1                            ; one number more into the checksum r8
        mov     eax, %1
        xor     r8, rax
        imul    r8, r9
%endmacro

keep_shape:                             ; -> rax = the checksum for KI.shape, rdx = that for KI.rings
        SAVE    rbx, r12
        mov     r8, 0xCBF29CE484222325
        mov     r9, 0x100000001B3
        MIX     KEEP_VERSION
        MIX     [lora_sum]
        MIX     [cpu_level]             ; the numbers are woven in different ways
        MIX     [kc_exact]
        MIX     [hp_vocab]
        MIX     [hp_layers]
        MIX     [gg_size]
        MIX     [gg_nkv]
        MIX     [state_total]
        MIX     [idx_size]
        mov     rdx, [gg_parts+GP.base] ; the weights themselves: some of the last ones
        mov     rcx, [gg_parts+GP.size]
        lea     rdx, [rdx+rcx-4096]
        mov     ecx, 1023
        cmp     qword [gg_parts+GP.size], 4096
        jb      .layers
.weight:
        MIX     [rdx+rcx*4]
        dec     ecx
        jns     .weight
.layers:
        lea     rbx, [layers]
        mov     ecx, [hp_layers]
.layer:
        MIX     [rbx+LY.caches]
        MIX     [rbx+LY.kv_heads]
        MIX     [rbx+LY.kcell]
        MIX     [rbx+LY.vcell]
        MIX     [rbx+LY.block]
        MIX     [rbx+LY.ratio]
        MIX     [rbx+LY.window]
        cmp     dword [rbx+LY.dev], 0   ; (other numbers of 16 bits)
        je      .known
        MIX     1
.known:
        add     rbx, LY_size
        dec     ecx
        jnz     .layer
        mov     r12, r8
        lea     rbx, [layers]
        mov     ecx, [hp_layers]
.ring:
        MIX     [rbx+LY.ring]
        add     rbx, LY_size
        dec     ecx
        jnz     .ring
        mov     rdx, r8
        mov     rax, r12
        RESTORE rbx, r12
        ret

keep_part:                              ; rsi = something the model remembers, rdx = bytes; rbx, rbp, r12-r15 kept
        mov     rdi, [kw_at]
        lea     rax, [rdx+63]
        and     rax, -64
        add     [kw_at], rax
        cmp     dword [kw_way], KW_SAVE
        jb      .ret
        je      .copy
        xchg    rsi, rdi
.copy:
        mov     rcx, rdx
        shr     rcx, 3
        rep     movsq
        mov     ecx, edx
        and     ecx, 7
        rep     movsb
.ret:
        ret

keep_heads:                             ; rsi = cache of the layer rbx, eax = bytes of a cell, r12d = cells of each head
        SAVE    r13, r14, r15
        mov     r13, rsi
        mov     r14d, eax
        mov     r15d, [rbx+LY.kv_heads]
.head:
        test    r15d, r15d
        jz      .done
        mov     rsi, r13
        mov     rdx, r14
        imul    rdx, r12
        call    keep_part
        mov     eax, [rbx+LY.ring]
        imul    rax, r14
        add     r13, rax
        dec     r15d
        jmp     .head
.done:
        RESTORE r13, r14, r15
        ret

; Goes through all that belongs to the image rdi = [kw_image] with kw_past and kw_high tokens; rsi = the first
; byte behind the head (0 to measure), edx = KW_* -> rax = the byte behind the last one
keep_walk:
        SAVE    rbx, rbp, r12, r13
        mov     [kw_image], rdi
        mov     [kw_at], rsi
        mov     [kw_way], edx
        mov     rsi, [cache_ids]
        mov     edx, [kw_past]
        shl     rdx, 2
        call    keep_part
        lea     rbx, [layers]
        mov     ebp, [hp_layers]
.layer:
        cmp     dword [rbx+LY.caches], 0
        je      .index
        mov     r12d, [kw_past]         ; a ring that has not gone round has the tokens in order,
        mov     eax, [kw_high]
        cmp     eax, [rbx+LY.ring]
        jbe     .cells
        mov     r12d, [rbx+LY.ring]     ;   else all of it counts
.cells:
        cmp     dword [rbx+LY.dev], 0
        je      .here
        call    keep_device
        jmp     .next
.here:
        mov     rsi, [rbx+LY.kcache]
        mov     eax, [rbx+LY.kcell]
        call    keep_heads
        cmp     dword [rbx+LY.same], 0
        jne     .same
        mov     rsi, [rbx+LY.vcache]
        mov     eax, [rbx+LY.vcell]
        call    keep_heads
.pool:
        mov     ecx, [rbx+LY.block]
        test    ecx, ecx
        jz      .next
        cmp     dword [rbx+LY.ratio], 0
        cmovne  ecx, [rbx+LY.ratio]
        cmp     dword [rbx+LY.follows], 0
        jne     .next
        mov     eax, [kw_past]
        xor     edx, edx
        div     ecx
        inc     eax
        mov     edx, [idx_size]
        imul    rdx, rax
        shl     rdx, 2
        mov     rsi, [rbx+LY.pool]
        call    keep_part
        jmp     .next
.index:                                 ; keys of another layer, but perhaps an index of its own
        cmp     qword [rbx+LY.source], 0
        jne     .pool
        jmp     .next
.same:                                  ; keys that are values, too: cells made of several tokens stand behind them
        cmp     [rbx+LY.maker], rbx
        jne     .next
        mov     ecx, [rbx+LY.ratio]
        test    ecx, ecx
        jz      .pool
        mov     eax, [kw_past]
        xor     edx, edx
        div     ecx
        mov     ecx, [rbx+LY.kcell]
        mov     edx, eax
        imul    rdx, rcx
        mov     esi, [rbx+LY.ring]
        imul    rsi, rcx
        add     rsi, [rbx+LY.kcache]
        call    keep_part
        jmp     .pool
.next:
        add     rbx, LY_size
        dec     ebp
        jnz     .layer
        cmp     qword [state_total], 0
        je      .done
        cmp     dword [kw_way], KW_SAVE
        jne     .state_here
        mov     ecx, 1
        call    state_move
.state_here:
        mov     rsi, [state_base]
        mov     rdx, [state_total]
        call    keep_part
        cmp     dword [kw_way], KW_LOAD
        jne     .state_there
        xor     ecx, ecx
        call    state_move
.state_there:
        ; the snapshots, the oldest first
        xor     ebp, ebp
        mov     r12, [kw_image]
        xor     r13d, r13d              ; how many were found
.snap:
        cmp     dword [kw_way], KW_LOAD
        jne     .own
        cmp     ebp, [r12+KI.snaps]
        jae     .snaps_done
        mov     ecx, ebp
        lea     rax, [r12+KI.snap_pos]
        mov     eax, [rax+rcx*4]
        lea     rdx, [snap_pos]
        mov     [rdx+rcx*4], eax
        jmp     .copy
.own:
        cmp     ebp, [snap_count]
        jae     .snaps_done
        lea     eax, [rbp]
        add     eax, [snap_next]
        cmp     eax, [snap_count]
        jb      .turned
        sub     eax, [snap_count]
.turned:
        mov     ecx, eax
        lea     rdx, [snap_pos]
        mov     eax, [rdx+rcx*4]
        test    eax, eax
        jz      .snap_next
        cmp     eax, [kw_past]          ; (of a text that is gone)
        ja      .snap_next
        cmp     dword [kw_way], KW_SAVE
        jne     .counted
        lea     rdx, [r12+KI.snap_pos]
        mov     [rdx+r13*4], eax
.counted:
        inc     r13d
.copy:
        mov     rdx, [state_total]
        mov     rsi, rdx
        imul    rsi, rcx
        add     rsi, [snap_base]
        call    keep_part
.snap_next:
        inc     ebp
        jmp     .snap
.snaps_done:
        cmp     dword [kw_way], KW_SAVE
        jne     .done
        mov     [r12+KI.snaps], r13d
.done:
        mov     rax, [kw_at]
        RESTORE rbx, rbp, r12, r13
        ret

keep_size:                              ; -> rax = bytes that an image of the cache needs
        mov     eax, [n_past]
        mov     [kw_past], eax
        mov     eax, [n_high]
        mov     [kw_high], eax
        xor     edi, edi
        mov     esi, KI_size
        mov     edx, KW_SIZE
        jmp     keep_walk

keep_save:                              ; rdi = room for it: it becomes the image of the cache; after keep_size
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     ecx, KI_size / 8
        xor     eax, eax
        rep     stosq
        mov     rax, KEEP_MAGIC
        mov     [rbx+KI.magic], rax
        mov     eax, [n_past]
        mov     [rbx+KI.past], eax
        mov     eax, [n_high]
        mov     [rbx+KI.high], eax
        mov     eax, [steer_now]
        mov     [rbx+KI.steer], eax
        mov     rsi, [region_now]
        add     rsi, RG.lora
        lea     rdi, [rbx+KI.lora]
        call    lora_copy
        call    keep_round
        mov     [rbx+KI.round], eax
        call    keep_shape
        mov     [rbx+KI.shape], rax
        mov     [rbx+KI.rings], rdx
        mov     rdi, rbx
        lea     rsi, [rbx+KI_size]
        mov     edx, KW_SAVE
        call    keep_walk
        sub     rax, rbx
        mov     [rbx+KI.bytes], rax
        RESTORE rbx, r12
        ret

keep_round:                             ; -> eax = 1: a layer with kw_high tokens has overwritten the first ones
        lea     rdx, [layers]
        mov     ecx, [hp_layers]
        mov     r8d, [kw_high]
.layer:
        cmp     dword [rdx+LY.caches], 0
        je      .next
        cmp     r8d, [rdx+LY.ring]
        ja      .round
.next:
        add     rdx, LY_size
        dec     ecx
        jnz     .layer
        xor     eax, eax
        ret
.round:
        mov     eax, 1
        ret

; Can the image rdi, rsi = bytes, be taken into this cache?  It may come from a file of a stranger
; -> eax = 1: yes
keep_fits:
        SAVE    rbx, rbp, r12
        mov     rbx, rdi
        mov     r12, rsi
        cmp     rsi, KI_size
        jb      .no
        mov     rax, KEEP_MAGIC
        cmp     [rbx+KI.magic], rax
        jne     .no
        cmp     [rbx+KI.bytes], rsi
        jne     .no
        mov     eax, [rbx+KI.past]
        test    eax, eax
        jz      .no
        cmp     eax, [n_ctx]
        ja      .no
        mov     ecx, [rbx+KI.high]
        cmp     ecx, eax
        jb      .no
        cmp     ecx, 1 << 30
        ja      .no
        mov     [kw_past], eax
        mov     [kw_high], ecx
        call    keep_shape
        cmp     [rbx+KI.shape], rax
        jne     .no
        mov     rbp, rdx
        call    keep_round
        or      eax, [rbx+KI.round]
        jz      .rings_ok
        cmp     [rbx+KI.rings], rbp
        jne     .no
.rings_ok:
        ; how large would it be?  Without the snapshots, whose number stands in it
        xor     ecx, ecx
        mov     edx, [rbx+KI.snaps]
        cmp     qword [state_total], 0
        je      .snaps
        mov     ecx, [snap_count]
.snaps:
        cmp     edx, ecx
        ja      .no
        lea     r8, [rbx+KI.snap_pos]
.snap:
        dec     edx
        js      .measure
        mov     eax, [r8+rdx*4]
        dec     eax
        cmp     eax, [rbx+KI.past]
        jae     .no
        jmp     .snap
.measure:
        push    qword [snap_count]
        mov     dword [snap_count], 0
        xor     edi, edi
        mov     esi, KI_size
        mov     edx, KW_SIZE
        call    keep_walk
        pop     qword [snap_count]
        mov     ecx, [rbx+KI.snaps]
        mov     rdx, [state_total]
        add     rdx, 63
        and     rdx, -64
        imul    rdx, rcx
        add     rax, rdx
        cmp     rax, r12
        jne     .no
        ; the tokens
        mov     ecx, [rbx+KI.past]
        mov     edx, [hp_vocab]
        lea     rsi, [rbx+KI_size]
.token:
        cmp     [rsi+rcx*4-4], edx
        jae     .no
        dec     ecx
        jnz     .token
        mov     eax, 1
        jmp     .ret
.no:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12
        ret

keep_load:                              ; rdi = an image that fits: the cache has its text
        SAVE    rbx
        mov     rbx, rdi
        mov     eax, [rbx+KI.past]
        mov     [n_past], eax
        mov     [kw_past], eax
        mov     eax, [rbx+KI.high]
        mov     [n_high], eax
        mov     [kw_high], eax
        call    keep_round
        test    eax, eax
        jnz     .high
        mov     eax, [kw_past]          ; the cells behind the text are not in the image
        mov     [n_high], eax
.high:
        mov     eax, [rbx+KI.steer]
        mov     [steer_now], eax
        lea     rsi, [rbx+KI.lora]
        mov     rdi, [region_now]
        add     rdi, RG.lora
        call    lora_copy
        lea     rdi, [snap_pos]
        mov     ecx, SNAPS_MAX
        xor     eax, eax
        rep     stosd
        mov     rdi, rbx
        lea     rsi, [rbx+KI_size]
        mov     edx, KW_LOAD
        call    keep_walk
        mov     eax, [rbx+KI.snaps]
        cmp     eax, [snap_count]
        jb      .next
        xor     eax, eax
.next:
        mov     [snap_next], eax
        mov     dword [snap_due], 1
        RESTORE rbx
        ret

keep_test:                              ; puts the text aside, reads another one, and takes the first up again
        SAVE    rbx, r12
        cmp     dword [n_past], 0
        je      .ret
        call    keep_can
        jz      .ret
        cmp     dword [opt_keep_test], 1
        ja      .guesses
        call    keep_size
        mov     r12, rax
        mov     rdi, rax
        call    plat_alloc
        mov     rbx, rax
        mov     rdi, rax
        call    keep_save
        xor     edi, edi
        call    cache_rewind
        mov     esi, [n_batch]          ; (some of the first tokens in other places)
        cmp     esi, 5
        jb      .other
        mov     esi, 5
.other:
        lea     rdi, [tokens+12]
        xor     edx, edx
        call    decode
        mov     rdi, rbx
        mov     rsi, r12
        call    keep_fits
        test    eax, eax
        jnz     .fits
        DIE     "the text that was put aside does not fit"
.fits:
        mov     rdi, rbx
        call    keep_load
        mov     rdi, rbx
        call    plat_free
.ret:
        RESTORE rbx, r12
        ret
.guesses:                               ; --guess-test: so many wrong tokens are read and forgotten again (draft.asm)
        mov     r12d, [n_past]
        mov     esi, [opt_keep_test]
        cmp     esi, [n_batch]
        cmova   esi, [n_batch]
        mov     eax, [n_ctx]
        sub     eax, r12d
        cmp     esi, eax
        cmova   esi, eax
        test    esi, esi
        jz      .ret
        lea     rdi, [tokens+12]
        xor     edx, edx
        call    decode
        mov     eax, [n_past]
        mov     [spec_end], eax
        mov     [n_past], r12d
        mov     dword [spec_left], 1
        call    spec_stop
        jmp     .ret

; ---- the images in memory ------------------------------------------------

keep_common:                            ; rsi = tokens, ecx = how many -> eax = so many of them begin the prompt in tokens[]
        cmp     ecx, [turn_count]
        cmova   ecx, [turn_count]
        lea     rdi, [tokens]
same_tokens:                            ; rsi, rdi = tokens, ecx = how many -> eax = so many are the same from the beginning
        xor     eax, eax
.next:
        cmp     eax, ecx
        jae     .ret
        mov     edx, [rsi+rax*4]
        cmp     edx, [rdi+rax*4]
        jne     .ret
        inc     eax
        jmp     .next
.ret:
        ret

; With eax tokens in common: how many can be kept of a text with kw_past, kw_high tokens and the edx snapshots at r8?
keep_usable:
        cmp     eax, [kw_past]
        jae     .ret
        cmp     qword [state_total], 0
        je      .windows
        xor     ecx, ecx
.snap:                                  ; recurrent layers go back to a snapshot
        dec     edx
        js      .snapped
        mov     r9d, [r8+rdx*4]
        cmp     r9d, eax
        ja      .snap
        cmp     ecx, r9d
        cmovb   ecx, r9d
        jmp     .snap
.snapped:
        mov     eax, ecx
.windows:                               ; as cache_rewind does it
        lea     r8, [layers]
        mov     ecx, [hp_layers]
.layer:
        mov     edx, [r8+LY.window]
        test    edx, edx
        jz      .next
        mov     r9d, [kw_high]
        sub     r9d, [r8+LY.ring]
        jle     .next
        lea     r10d, [rax+1]
        sub     r10d, edx
        cmp     r10d, r9d
        jge     .next
        xor     eax, eax
        ret
.next:
        add     r8, LY_size
        dec     ecx
        jnz     .layer
.ret:
        ret

keep_limit:                             ; -> rax = bytes for all images
        cmp     dword [opt_cache_ram], CACHE_RAM_AUTO
        jne     .said
        call    plat_memory             ; an eighth of the memory, and not more than llama-server takes
        shr     rax, 3
        mov     rcx, 8192 << 20
        cmp     rax, rcx
        cmova   rax, rcx
        ret
.said:
        movsxd  rax, dword [opt_cache_ram]
        test    rax, rax
        js      .all
        shl     rax, 20
        ret
.all:
        mov     rax, 1 << 62
        ret

keep_drop:                              ; edi = number of an image: it goes away, the last one gets its number
        SAVE    rbx
        lea     rbx, [keep_list]
        mov     eax, edi
        shl     eax, 4
        add     rbx, rax
        mov     rdi, [rbx+KP.image]
        mov     rax, [rdi+KI.bytes]
        sub     [keep_bytes], rax
        call    plat_free
        dec     dword [keep_n]
        mov     eax, [keep_n]
        shl     eax, 4
        lea     rdx, [keep_list]
        movups  xmm0, [rdx+rax]
        movups  [rbx], xmm0
        RESTORE rbx
        ret
%if KP_size != 16
  %error "keep_drop counts with 16 bytes"
%endif

keep_clear:                             ; the model goes away, and all images with it
.next:
        mov     edi, [keep_n]
        dec     edi
        js      .ret
        call    keep_drop
        jmp     .next
.ret:
        ret

; Puts the text in the cache aside
keep_put:
        SAVE    rbx, rbp, r12, r13
        cmp     dword [n_past], KEEP_LEAST
        jb      .ret
        ; an image that this text goes on from is not needed any more; and when one has all of it, there is nothing to do
        xor     ebp, ebp
.known:
        cmp     ebp, [keep_n]
        jae     .new
        mov     eax, ebp
        shl     eax, 4
        lea     rbx, [keep_list]
        mov     rbx, [rbx+rax+KP.image]
        mov     eax, [steer_now]
        cmp     eax, [rbx+KI.steer]
        jne     .known_next
        mov     rsi, [region_now]
        add     rsi, RG.lora
        lea     rdi, [rbx+KI.lora]
        call    lora_same
        jne     .known_next
        mov     rsi, [cache_ids]
        lea     rdi, [rbx+KI_size]
        mov     ecx, [n_past]
        mov     r12d, [rbx+KI.past]
        mov     r13d, ecx
        cmp     ecx, r12d
        cmova   ecx, r12d
        call    same_tokens
        cmp     eax, r12d
        jne     .longer
        cmp     eax, r13d
        je      .touch                  ; the same text
        cmp     qword [state_total], 0  ; (recurrent layers could not go back to where it ended)
        jne     .known_next
        cmp     dword [rbx+KI.round], 0
        jne     .known_next
        call    keep_size               ; (kw_high)
        call    keep_round
        test    eax, eax
        jnz     .known_next
        mov     edi, ebp
        call    keep_drop
        jmp     .known
.longer:
        cmp     eax, r13d
        jne     .known_next
        cmp     qword [state_total], 0
        jne     .known_next
        cmp     dword [rbx+KI.round], 0
        je      .touch
.known_next:
        inc     ebp
        jmp     .known
.touch:
        inc     dword [keep_clock]
        mov     eax, ebp
        shl     eax, 4
        lea     rdx, [keep_list]
        mov     ecx, [keep_clock]
        mov     [rdx+rax+KP.used], rcx
        jmp     .ret
.new:
        call    keep_size
        mov     r12, rax
        call    keep_limit
        mov     r13, rax
        cmp     r12, r13
        ja      .ret
.room:                                  ; those that were not needed for the longest time make room
        mov     rax, [keep_bytes]
        add     rax, r12
        cmp     rax, r13
        ja      .drop
        cmp     dword [keep_n], KEEP_MAX
        jb      .take
.drop:
        lea     rbx, [keep_list]
        xor     ecx, ecx
        xor     edi, edi
        mov     rdx, -1
.oldest:
        cmp     [rbx+KP.used], rdx
        jae     .oldest_next
        mov     rdx, [rbx+KP.used]
        mov     edi, ecx
.oldest_next:
        add     rbx, KP_size
        inc     ecx
        cmp     ecx, [keep_n]
        jb      .oldest
        call    keep_drop
        jmp     .room
.take:
        mov     rdi, r12
        call    quiet_alloc
        test    rax, rax
        jz      .ret                    ; there is no memory: then it will be read again
        mov     rbx, rax
        call    keep_size
        mov     rdi, rbx
        call    keep_save
        mov     rax, [rbx+KI.bytes]
        add     [keep_bytes], rax
        inc     dword [keep_clock]
        mov     eax, [keep_n]
        shl     eax, 4
        lea     rdx, [keep_list]
        mov     [rdx+rax+KP.image], rbx
        mov     ecx, [keep_clock]
        mov     [rdx+rax+KP.used], rcx
        inc     dword [keep_n]
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

quiet_alloc:                            ; rdi = bytes -> rax = memory, 0 = there is not enough.  Without the desk
        SAVE    rbx
        mov     rbx, rdi
        mov     rdi, [rp_arena]
        call    desk_take
        lea     rax, [plat_alloc]
        mov     rdi, rbx
        call    try
        cmp     ecx, 1
        sbb     rcx, rcx
        not     rcx
        and     rax, rcx
        call    desk_leave
        RESTORE rbx
        ret

; Before the prompt in tokens[] is read: is there an image that knows more of it than the cache?
keep_choose:
        SAVE    rbx, rbp, r12, r13, r14
        cmp     dword [serving], 0
        je      .ret
        cmp     dword [n_past], 0       ; (perhaps there is no memory for a model yet)
        jne     .some
        cmp     dword [keep_n], 0
        je      .ret
.some:
        call    keep_can
        jz      .ret
        call    keep_limit
        test    rax, rax
        jz      .ret
        ; what the cache has of it
        xor     r12d, r12d
        or      r13d, -1
        cmp     dword [turn_fresh], 0
        jne     .chosen
        mov     eax, [steer_wish]
        cmp     eax, [steer_now]
        jne     .own
        mov     rsi, [region_now]
        add     rsi, RG.lora
        lea     rdi, [lora_wish]
        call    lora_same
        jne     .own
        mov     rsi, [cache_ids]
        mov     ecx, [n_past]
        call    keep_common
        mov     ecx, [n_past]
        mov     [kw_past], ecx
        mov     ecx, [n_high]
        mov     [kw_high], ecx
        lea     r8, [snap_pos]
        mov     edx, [snap_count]
        call    keep_usable
        mov     r12d, eax
.own:
        mov     ebp, r12d               ; and the best image
        add     ebp, KEEP_LEAST / 2
        mov     r13d, -1
        xor     r14d, r14d
.image:
        cmp     r14d, [keep_n]
        jae     .chosen
        mov     eax, r14d
        shl     eax, 4
        lea     rbx, [keep_list]
        mov     rbx, [rbx+rax+KP.image]
        mov     eax, [steer_wish]
        cmp     eax, [rbx+KI.steer]
        jne     .image_next
        lea     rsi, [lora_wish]
        lea     rdi, [rbx+KI.lora]
        call    lora_same
        jne     .image_next
        lea     rsi, [rbx+KI_size]
        mov     ecx, [rbx+KI.past]
        mov     [kw_past], ecx
        mov     eax, [rbx+KI.high]
        mov     [kw_high], eax
        call    keep_common
        lea     r8, [rbx+KI.snap_pos]
        mov     edx, [rbx+KI.snaps]
        call    keep_usable
        cmp     eax, ebp
        jbe     .image_next
        mov     ebp, eax
        mov     r13d, r14d
.image_next:
        inc     r14d
        jmp     .image
.chosen:
        ; what would be lost of the text in the cache?
        mov     eax, [n_past]
        sub     eax, r12d
        cmp     eax, KEEP_LEAST
        jb      .put
        shl     eax, 2
        cmp     eax, [n_past]
        jb      .put
        xor     ebx, ebx
        test    r13d, r13d
        js      .put_it
        mov     eax, r13d               ; keep_put may give the images other numbers
        shl     eax, 4
        lea     rbx, [keep_list]
        mov     rbx, [rbx+rax+KP.image]
        inc     dword [keep_clock]
        lea     rdx, [keep_list]
        mov     ecx, [keep_clock]
        mov     [rdx+rax+KP.used], rcx
.put_it:
        call    keep_put
        test    rbx, rbx
        jz      .ret
        xor     r13d, r13d
.find:                                  ; it is still there, unless the room is very small
        cmp     r13d, [keep_n]
        jae     .ret
        mov     eax, r13d
        shl     eax, 4
        lea     rdx, [keep_list]
        cmp     [rdx+rax+KP.image], rbx
        je      .put
        inc     r13d
        jmp     .find
.put:
        test    r13d, r13d
        js      .ret
        mov     eax, r13d
        shl     eax, 4
        lea     rdx, [keep_list]
        mov     rdi, [rdx+rax+KP.image]
        call    keep_load
        mov     edi, r13d               ; it is in the cache now
        call    keep_drop
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

; ---- images in files: /slots -----------------------------------------------

h_slots:                                ; GET /slots
        cmp     dword [opt_no_slots], 0
        je      .on
        mov     dword [rbx+CN.status], 501
        DIE     "This server does not support slots endpoint. Start it with `--slots`"
.on:
        call    need_model
        QUERY   "fail_on_no_slot"
        test    eax, eax
        jz      .list
        call    replies_now
        cmp     eax, [seats_n]
        jb      .list
        mov     dword [rbx+CN.status], 503
        DIE     "no slot available"
.list:
        SAVE    r12, r13, r14
        call    replies_now
        mov     r14d, edx
        SB_BEGIN
        PUT     '['
        lea     r12, [regions]
        xor     r13d, r13d
.slot:
        PUT     '{"id":'
        mov     edi, r13d
        call    put_int
        PUT     ',"n_ctx":'
        mov     edi, [n_ctx]
        call    put_int
        PUT     ',"speculative":'
        mov     edi, [sp_kinds]
        call    put_bool
        PUT     ',"is_processing":'
        mov     edi, [r12+RG.busy]
        call    put_bool
        PUT     ',"waiting":'
        mov     edi, r14d
        call    put_int
        PUT     ',"n_prompt_tokens_cache":'
        mov     edi, [r12+RG.past]
        cmp     r12, [region_now]
        cmove   edi, [n_past]
        call    put_int
        PUT     '}'
        add     r12, RG_size
        inc     r13d
        cmp     r13d, [seats_n]
        jae     .end
        PUT     ','
        jmp     .slot
.end:
        PUT     ']'
        SB_END
        RESTORE r12, r13, r14
        ret

section .bss
        alignb  8
sl_id           resd 1                  ; the slot, that is the region
                resd 1
sl_name         resb VAL_size
sl_path         resb 4096
section .rdata
slot_words:     NAMES   "save", "restore", "erase"
section CODE

h_slot:                                 ; POST /slots/N?action=save|restore|erase; the first two with {"filename": name}
        cmp     qword [opt_slot_path], 0
        jne     .on
        mov     dword [rbx+CN.unread], 1
        ERROR_ANSWER 501, "This server does not support slots action. Start it with `--slot-save-path`"
        ret
.pictures:
        mov     dword [rbx+CN.unread], 1
        ERROR_ANSWER 501, "This server does not save slots while it reads pictures (--mmproj)"
        ret
.on:
        cmp     dword [vs_on], 0        ; the tokens of a picture mean nothing in another run
        jne     .pictures
        lea     rdi, [rbx+CN.arena]
        call    desk_take
        mov     dword [rbx+CN.unread], 1
        lea     rax, [.action]
        call    try
        test    ecx, ecx
        jz      answer_failed
        call    desk_leave
        cmp     eax, 2
        je      .run
        push    rax
        mov     dword [rbx+CN.unread], 0
        call    read_json
        test    eax, eax
        pop     rax
        jz      .ret
.run:
        lea     rcx, [slot_save]
        lea     rdx, [slot_restore]
        cmp     eax, 1
        cmove   rcx, rdx
        lea     rdx, [slot_erase]
        cmova   rcx, rdx
        mov     rax, rcx
        jmp     with_engine
.ret:
        ret
.action:                                ; -> eax = which one
        call    need_model
        call    keep_can
        jz      .cannot
        call    slot_in_path
        QUERY   "action"
        cmp     eax, V_STR
        jne     .bad
        mov     rsi, rdx
        mov     rdi, rax
        shr     rdi, 32
        lea     r8, [slot_words]
        xor     eax, eax
.word:
        movzx   ecx, byte [r8]
        test    ecx, ecx
        jz      .bad
        inc     r8
        cmp     rcx, rdi
        jne     .word_next
        SAVE    rsi, rdi, rcx
        mov     rdi, r8
        repe    cmpsb
        RESTORE rsi, rdi, rcx
        je      .ret
.word_next:
        add     r8, rcx
        inc     eax
        jmp     .word
.bad:
        DIE     "Invalid action"
.cannot:
        mov     dword [rbx+CN.status], 501
        cmp     dword [peers_n], 0
        je      .whole
        DIE     "conversations cannot be saved or restored while workers have layers of the model (not yet)"
.whole:
        DIE     "this model reads every text at once, there is nothing to save"

slot_region:                            ; with the engine: the slot becomes the text in the cache; rdi kept
        push    rdi
        call    slot_in_path
        mov     [sl_id], eax
.more:
        mov     ecx, [sl_id]
        cmp     ecx, [regions_n]
        jb      .there
        call    region_new
        jmp     .more
.there:
        imul    ecx, ecx, RG_size
        lea     rdi, [regions]
        add     rdi, rcx
        call    region_enter
        pop     rdi
        ret

slot_in_path:                           ; -> eax = the slot in the path of the request, or an error
        mov     rsi, [rbx+CN.path]
        add     rsi, 7                  ; "/slots/"
        xor     eax, eax
        cmp     byte [rsi], 0
        je      .bad
.digit:
        movzx   ecx, byte [rsi]
        inc     rsi
        test    ecx, ecx
        jz      .end
        sub     ecx, '0'
        cmp     ecx, 9
        ja      .bad
        imul    eax, eax, 10
        add     eax, ecx
        cmp     eax, 100000
        ja      .bad
        jmp     .digit
.end:
        cmp     eax, [seats_n]
        jae     .bad
        ret
.bad:
        DIE     "Invalid slot ID"

slot_path:                              ; rdi = the request -> the path in sl_path
        SAVE    rbx
        mov     esi, V_DICT
        mov     rdx, rdi
        LSTR    rdi, ecx, "filename"
        call    text_of
        mov     [sl_name], rax
        mov     [sl_name+8], rdx
        shr     rax, 32
        jz      .bad
        cmp     eax, 255
        ja      .bad
        mov     rsi, rdx                ; a name and nothing that leads out of the folder
        mov     ecx, eax
        cmp     byte [rsi], '.'
        je      .bad
        cmp     byte [rsi+rcx-1], '.'
        je      .bad
        cmp     byte [rsi+rcx-1], ' '
        je      .bad
.check:
        movzx   eax, byte [rsi]
        inc     rsi
        cmp     eax, ' '
        jb      .bad
        lea     r8, [.never]
.never_next:
        movzx   edx, byte [r8]
        inc     r8
        test    edx, edx
        jz      .fine
        cmp     eax, edx
        je      .bad
        jmp     .never_next
.fine:
        dec     ecx
        jnz     .check
        mov     rdi, [opt_slot_path]
        call    str_len
        cmp     eax, 3800
        ja      .bad
        mov     ecx, eax
        mov     rsi, [opt_slot_path]
        lea     rdi, [sl_path]
        rep     movsb
        cmp     byte [rdi-1], '/'
        je      .name
        cmp     byte [rdi-1], '\'
        je      .name
        mov     byte [rdi], '/'
        inc     rdi
.name:
        mov     ecx, [sl_name+4]
        mov     rsi, [sl_name+8]
        rep     movsb
        mov     byte [rdi], 0
        RESTORE rbx
        ret
.bad:
        DIE     "Invalid filename"
section .rdata
slot_path.never: db '/\:*?"<>|', 127, 0
section CODE

slot_front:                             ; what every answer begins with, in a text that is begun with it
        PUT     '{"id_slot":'
        mov     edi, [sl_id]
        call    put_int
        PUT     ','
        ret
slot_name:
        PUT     '"filename":'
        mov     rsi, [sl_name]
        mov     rdx, [sl_name+8]
        jmp     json_text

slot_save:                              ; with the engine and the desk; rdi = the request
        SAVE    rbx, r12, r13, r14
        call    slot_region
        call    slot_path
        call    plat_time_us
        mov     r14, rax
        call    keep_size
        mov     r13, rax
        mov     rdi, rax
        call    plat_alloc
        mov     r12, rax
        mov     rdi, rax
        call    keep_save
        lea     rdi, [sl_path]
        mov     rsi, r12
        mov     rdx, r13
        xor     ecx, ecx
        call    save_file
        push    rax
        mov     rdi, r12
        call    plat_free
        pop     rax
        test    eax, eax
        jz      .cannot
        SB_BEGIN
        call    slot_front
        call    slot_name
        PUT     ',"n_saved":'
        mov     edi, [n_past]
        call    put_int
        PUT     ',"n_written":'
        mov     rdi, r13
        call    put_int
        PUT     ',"timings":{"save_ms":'
        call    slot_ms
        PUT     '}}'
        SB_END
        RESTORE rbx, r12, r13, r14
        ret
.cannot:
        mov     dword [rbx+CN.status], 500
        DIE     "Unable to write the file for the slot"

slot_ms:                                ; the milliseconds since r14
        call    plat_time_us
        sub     rax, r14
        cvtsi2sd xmm0, rax
        divsd   xmm0, [m_thousand]
        movq    rdi, xmm0
        jmp     put_float

slot_restore:
        SAVE    rbx, r12, r13, r14
        call    slot_region
        call    slot_path
        call    plat_time_us
        mov     r14, rax
        lea     rdi, [sl_path]
        call    plat_map_file
        test    rax, rax
        jz      .cannot
        mov     r12, rax
        mov     r13, rdx
        mov     rdi, rax
        mov     rsi, rdx
        call    keep_fits
        test    eax, eax
        jz      .wrong
        mov     rdi, r12
        call    keep_load
        mov     rdi, r12
        mov     rsi, r13
        call    plat_unmap
        SB_BEGIN
        call    slot_front
        call    slot_name
        PUT     ',"n_restored":'
        mov     edi, [n_past]
        call    put_int
        PUT     ',"n_read":'
        mov     rdi, r13
        call    put_int
        PUT     ',"timings":{"restore_ms":'
        call    slot_ms
        PUT     '}}'
        SB_END
        RESTORE rbx, r12, r13, r14
        ret
.wrong:
        mov     rdi, r12
        mov     rsi, r13
        call    plat_unmap
        DIE     "Unable to restore slot: the file was not saved by this version with this model and context"
.cannot:
        DIE     "Unable to restore slot: there is no such file"

slot_erase:
        SAVE    r12
        call    slot_region
        mov     r12d, [n_past]
        xor     edi, edi
        call    cache_rewind
        SB_BEGIN
        call    slot_front
        PUT     '"n_erased":'
        mov     edi, r12d
        call    put_int
        PUT     '}'
        SB_END
        RESTORE r12
        ret

section .rdata
        align   8, db 0
m_thousand:     dq 1000.0
section CODE

; ---- --cache-reuse ------------------------------------------------------------

; When text has gone from the front of a prompt, or from its middle, what follows is still in the cache, only further
; back.  It moves down to its new positions; the stored keys are turned back, since their positions turned them.
; Only there where nothing else remembers positions: rotary positions, no window, no state, all on the processor.

RU_MOST         equ 2048                ; numbers of a head

        NOTE    reuse_note, "--cache-reuse: the cache of this model cannot be moved, what has moved is read again", 10

section .bss
        alignb  64
ru_head         resd RU_MOST            ; the keys of a head
ru_tab          resd 2 * RU_MOST        ; cosines and sines of the way back
ru_from         resd 1
ru_to           resd 1
ru_n            resd 1
ru_said         resd 1
section CODE

cache_can_move:                         ; -> eax = 1
        xor     eax, eax
        cmp     qword [state_total], 0
        jne     .ret
        cmp     dword [vs_mrope], 0     ; positions that are counted over pictures cannot be moved
        jne     .ret
        cmp     dword [peers_n], 0      ; a worker's part of the cache cannot be moved from here
        jne     .ret
        cmp     dword [rc_whole], 0
        jne     .ret
        cmp     dword [rc_both], BOTH_NONE
        jne     .ret
        lea     r8, [layers]
        mov     ecx, [hp_layers]
.layer:
        mov     edx, [r8+LY.dev]
        or      edx, [r8+LY.away]
        or      edx, [r8+LY.sees]
        jnz     .ret
        cmp     dword [r8+LY.caches], 0
        je      .next
        mov     edx, [r8+LY.window]
        or      edx, [r8+LY.block]
        or      edx, [r8+LY.ratio]
        or      edx, [r8+LY.same]
        jnz     .ret
        mov     rdx, [r8+LY.maker]
        or      rdx, [r8+LY.rel]
        or      rdx, [r8+LY.bias]
        jnz     .ret
        cmp     dword [r8+LY.hkp], RU_MOST
        ja      .ret
        mov     rdx, [r8+LY.rope]
        test    rdx, rdx
        jz      .ret
        cmp     dword [rdx+RC.mul], 0x3F800000
        jne     .ret
        cmp     dword [rdx+RC.n], RU_MOST
        ja      .ret
.next:
        add     r8, LY_size
        dec     ecx
        jnz     .layer
        mov     eax, 1
.ret:
        ret

; edi = tokens of the prompt that are in the cache where they belong, esi = how many the cache held
; -> eax = how many of the prompt are there now.  The prompt is in tokens[], [turn_count] of them.
cache_reuse:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12d, edi               ; so far in the prompt
        mov     r13d, edi               ; and so far in the cache
        mov     r14d, esi
        mov     r15d, [choice+SMP.reuse]
        test    r15d, r15d
        jle     .done
        cmp     esi, edi
        jbe     .done
        call    cache_can_move
        test    eax, eax
        jz      .cannot
        mov     ebp, [turn_count]
        dec     ebp                     ; the last one is read in any case
.look:
        cmp     r12d, ebp
        jge     .done
        cmp     r13d, r14d
        jae     .done
        lea     r8, [tokens]
        mov     r9, [cache_ids]
        xor     ebx, ebx                ; how many are the same from here on
.match:
        lea     eax, [r12+rbx]
        cmp     eax, ebp
        jae     .matched
        mov     ecx, [r8+rax*4]
        lea     eax, [r13+rbx]
        cmp     eax, r14d
        jae     .matched
        cmp     ecx, [r9+rax*4]
        jne     .matched
        inc     ebx
        jmp     .match
.matched:
        cmp     ebx, r15d
        jl      .one
        cmp     r13d, r12d
        je      .there
        mov     edi, r13d
        mov     esi, r12d
        mov     edx, ebx
        call    cache_move
.there:
        add     r12d, ebx
        add     r13d, ebx
        jmp     .look
.one:
        inc     r13d
        jmp     .look
.cannot:
        cmp     dword [ru_said], 0
        jne     .done
        mov     dword [ru_said], 1
        call    reuse_note
.done:
        mov     [n_past], r12d
        mov     eax, r12d
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

cache_move:                             ; the edx tokens at position edi move to position esi < edi
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     [ru_from], edi
        mov     [ru_to], esi
        mov     [ru_n], edx
        mov     rax, [cache_ids]        ; (downwards, so they can overlap)
        mov     ecx, edx
        mov     edx, esi
        mov     esi, edi
        lea     rsi, [rax+rsi*4]
        lea     rdi, [rax+rdx*4]
        rep     movsd
        lea     rbx, [layers]
        mov     ebp, [hp_layers]
.layer:
        cmp     dword [rbx+LY.caches], 0
        je      .next
        mov     rdi, [rbx+LY.rope]
        mov     esi, [ru_to]
        sub     esi, [ru_from]          ; less than 0: back
        lea     rdx, [ru_tab]
        call    rope_row
        xor     r12d, r12d              ; head
.head:
        mov     eax, r12d
        imul    eax, [rbx+LY.ring]
        mov     r13d, eax               ; the first position of its ring
        xor     r14d, r14d              ; token
.cell:
        mov     eax, [ru_from]
        add     eax, r14d
        add     eax, r13d
        mov     ecx, [rbx+LY.kcell]
        imul    rax, rcx
        add     rax, [rbx+LY.kcache]
        lea     rdi, [ru_head]
        mov     ecx, [rbx+LY.hkp]
        cmp     dword [kc_exact], 0
        je      .unpack
        mov     rsi, rax
        rep     movsd
        jmp     .turn
.unpack:
        xor     edx, edx
.bf16:
        movzx   esi, word [rax+rdx*2]
        shl     esi, 16
        mov     [rdi+rdx*4], esi
        inc     edx
        cmp     edx, ecx
        jb      .bf16
.turn:
        lea     rdi, [ru_head]
        mov     r8, [rbx+LY.rope]
        lea     rsi, [ru_tab]
        call    rope_turn
        mov     eax, [ru_to]
        add     eax, r14d
        add     eax, r13d
        mov     ecx, [rbx+LY.kcell]
        imul    rax, rcx
        add     rax, [rbx+LY.kcache]
        mov     rdi, rax
        lea     rsi, [ru_head]
        mov     ecx, [rbx+LY.hkp]
        cmp     dword [kc_exact], 0
        je      .pack
        rep     movsd
        jmp     .values
.pack:
        call    [k_store_b]
.values:
        mov     ecx, [rbx+LY.vcell]
        mov     eax, [ru_from]
        add     eax, r14d
        add     eax, r13d
        imul    rax, rcx
        add     rax, [rbx+LY.vcache]
        mov     rsi, rax
        mov     eax, [ru_to]
        add     eax, r14d
        add     eax, r13d
        imul    rax, rcx
        add     rax, [rbx+LY.vcache]
        mov     rdi, rax
        rep     movsb
        inc     r14d
        cmp     r14d, [ru_n]
        jb      .cell
        inc     r12d
        cmp     r12d, [rbx+LY.kv_heads]
        jb      .head
.next:
        add     rbx, LY_size
        dec     ebp
        jnz     .layer
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
