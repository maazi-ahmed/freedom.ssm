; ======================================================================
; net.asm - a model whose layers are on several computers
;
; "freedom worker" (worker.asm) waits on another computer; this is the side of the
; program that uses it (--workers host:port,...).  Both make the same plan from the
; same model with the same settings, and each runs a range of layers: the workers
; the first ones, in the order in which they are named, this computer the last
; ones, and all that stands before and behind the layers.  In the plan a range of
; a worker is one operation (b_net).  It sends the tokens of the batch with their
; texts and positions and the state of the columns, and gets the state back: one
; round trip for each batch and worker.
;
; The caches of a worker follow those of this computer without orders of their
; own: every batch says where each of its texts stands.  A worker that is further
; on goes back (cache_rewind); one that is behind has lost the text, which is an
; error.
;
; A message is its kind, four bytes of 0, its length (8 bytes), and so many bytes:
;   worker: CHALLENGE  version, a number never used before
;   main:   HELLO      version, SHA-256 of that number and the key
;   worker: INFO       free memory, what it is
;   main:   SETUP      settings, the range, what the model file is, its head
;   worker: HAVE       whether it has the same file
;   main:   TENSOR ... the weights that it needs, if not; then LOAD
;   worker: READY      a checksum of its plan
;   main:   STEP       a batch and the state before the range
;   worker: STATE      the state behind the range
;   either: FAIL       what went wrong
; Numbers are sent as this processor has them (all that this program runs on agree).
; Nothing is encrypted.
; ======================================================================

NET_PROTO       equ 1
NET_PEERS       equ 16
NS_RAM          equ (NET_PEERS + 1) * 8 + 16
NS_FRAME        equ NS_RAM + (((NET_PEERS + 1) * 8 + 15) & ~15)
NET_PORT        equ 50052
NET_MAGIC       equ 0x4B575246          ; "FRWK"
NET_PATIENCE    equ 30                  ; seconds for the greeting
NET_WORK        equ 900                 ; and for the longest work: loading, or a large batch

NM_CHALLENGE    equ 1
NM_HELLO        equ 2
NM_INFO         equ 3
NM_SETUP        equ 4
NM_HAVE         equ 5
NM_TENSOR       equ 6
NM_LOAD         equ 7
NM_READY        equ 8
NM_STEP         equ 9
NM_STATE        equ 10
NM_FAIL         equ 11

SF_KEEP         equ 1                   ; the tokens are only remembered
SF_ALL          equ 2                   ; all columns are wanted in the end
SF_BATCH        equ 4                   ; texts side by side, see batch.asm
SF_CROPPED      equ 8                   ; only the columns that need scores are left

; The buffers that can carry something from one layer to the next
NET_CARRIED     equ (1 << B_X) | (1 << B_P) | (1 << B_C)

struc CHL                               ; CHALLENGE
  .magic        resd 1
  .proto        resd 1
  .version      resb 16
  .nonce        resb 32
endstruc

struc HE                                ; HELLO
  .magic        resd 1
  .proto        resd 1
  .version      resb 16
  .answer       resb 64
endstruc

struc INF                               ; INFO
  .free         resq 1
  .card         resq 1                  ; bytes free on the graphics processors it uses, 0 = none
  .what         resb 96                 ; ends in 0
endstruc

struc SU                                ; SETUP; behind it for every part its size and that of its head, then the heads
  .ctx          resd 1
  .batch        resd 1
  .exact        resd 1
  .all          resd 1
  .rough        resd 1                  ; --rough-gelu
  .spare        resd 1
  .first        resd 1
  .last         resd 1
  .layers       resd 1
  .parts        resd 1
  .size         resq 1
  .sum          resb 64
  .name         resb 256
  .rope         resd 9                  ; what the command line says about RoPE (flags.asm, from rp_said on)
endstruc

struc RY                                ; READY
  .sum          resq 1
endstruc

struc ST_                               ; STEP; behind it the runs, their tokens, and the state
  .flags        resd 1
  .runs         resd 1
  .pick         resd 1
  .cols         resd 1
  .first        resd 1
  .pad          resd 1
endstruc

struc RR                                ; a run of it
  .region       resd 1
  .past         resd 1
  .high         resd 1
  .n            resd 1
  .want         resd 1
  .cols         resd 1
  .skip         resd 1
  .first        resd 1
endstruc

struc SR                                ; STATE; the state follows
  .cols         resd 1
  .cropped      resd 1
endstruc

struc PR                                ; a worker, as this computer knows it
  .sock         resq 1                  ; -1 = no connection
  .free         resq 1
  .card         resq 1
  .sum          resq 1                  ; checksum of its plan
  .need         resq 1                  ; a byte for every tensor: 1 = it needs it
  .ip           resd 1
  .port         resd 1
  .first        resd 1                  ; its layers
  .last         resd 1                  ;   and the one behind them
  .in           resd 1                  ; buffers that go to it
  .out          resd 1                  ;   and come back
  .name         resb 64                 ; "host:port"
  .what         resb 96
                alignb 8
endstruc

section .bss
        alignb  8
opt_workers     resq 1                  ; --workers HOST:PORT,...
opt_key         resq 1                  ; --key, the one that workers want
net_worker      resd 1                  ; 1 = this program is a worker
peers_n         resd 1
peers           resb NET_PEERS * PR_size
net_broken      resd 1                  ; a worker has failed in this batch; net_why says how
net_why_n       resd 1
net_why         resb 512
lost_seats      resb 64                 ; replies whose texts a worker has lost
net_shares      resq 1                  ; --tensor-split, as it was said
net_shares_kept resd 1
net_images_n    resd 1                  ; a model that a worker has only in memory: its files
net_images      resb PARTS_MAX * 16     ;   address, bytes

section .mbss
        alignb  8
state_all       resq 1                  ; bytes of the states of all layers, also of those on other computers
net_msg         resq 1                  ; a STEP is made here
net_new_of      resq 1                  ; where every operation of the old plan is in the new one
net_keep_new    resq 1
net_embd_new    resq 1
net_fake        resb OP_size            ; an operation that moves nothing, see batch_crop
net_escape      resq 64                 ; for every reply of the server: where it goes when a worker is gone
net_orig        resq 1                  ; the tensors as the file has them: loading rewrites some in memory

section .rdata
        align   16, db 0
net_version:    db VERSION
        times   16 - ($ - net_version) db 0

section CODE

; ---- messages --------------------------------------------------------------

net_put:                                ; rdi = socket, rsi = data, rdx = bytes -> eax = 1: all of it is sent
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
.next:
        mov     eax, 1
        test    r13, r13
        jz      .ret
        mov     rdx, r13
        mov     eax, 1 << 24
        cmp     rdx, rax
        cmova   rdx, rax
        mov     rdi, rbx
        mov     rsi, r12
        push    rdx
        push    rdx
        call    plat_send
        pop     rdx
        pop     rdx
        test    eax, eax
        jz      .ret
        add     r12, rdx
        sub     r13, rdx
        jmp     .next
.ret:
        RESTORE rbx, r12, r13
        ret

net_get:                                ; rdi = socket, rsi = room, rdx = bytes -> eax = 1: all of them have come
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
.next:
        mov     eax, 1
        test    r13, r13
        jz      .ret
        mov     rdx, r13
        mov     eax, 1 << 24
        cmp     rdx, rax
        cmova   rdx, rax
        mov     rdi, rbx
        mov     rsi, r12
        call    plat_recv
        movsxd  rax, eax
        test    rax, rax
        jle     .fail
        add     r12, rax
        sub     r13, rax
        jmp     .next
.fail:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

net_head:                               ; rdi = socket, esi = kind, rdx = bytes that follow -> eax = 1: sent
        push    rdx
        mov     eax, esi
        push    rax
        mov     rsi, rsp
        mov     edx, 16
        call    net_put
        add     rsp, 16
        ret

net_message:                            ; rdi = socket, esi = kind, rdx = data, rcx = bytes -> eax = 1: sent
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12, rdx
        mov     r13, rcx
        mov     rdx, rcx
        call    net_head
        test    eax, eax
        jz      .ret
        mov     rdi, rbx
        mov     rsi, r12
        mov     rdx, r13
        call    net_put
.ret:
        RESTORE rbx, r12, r13
        ret

net_take:                               ; rdi = socket -> eax = kind of the next message, 0 = none; rdx = its bytes
        sub     rsp, 16
        mov     rsi, rsp
        mov     edx, 16
        call    net_get
        test    eax, eax
        jz      .none
        mov     eax, [rsp]
        mov     rdx, [rsp+8]
        add     rsp, 16
        ret
.none:
        xor     edx, edx
        add     rsp, 16
        ret

; The reason why something did not work.  rsi = text, edx = bytes
net_reason:
        mov     ecx, 500
        cmp     edx, ecx
        cmovb   ecx, edx
        mov     [net_why_n], ecx
        lea     rdi, [net_why]
        rep     movsb
        ret

%macro REASON 1+
        LSTR    rsi, edx, %1
        call    net_reason
%endmacro

; rdi = socket, rdx = bytes of the text of a FAIL message: it becomes the reason
net_take_reason:
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12, rdx
        cmp     r12, 500
        ja      .bad
        lea     rsi, [net_why]
        mov     [net_why_n], r12d
        call    net_get
        test    eax, eax
        jnz     .ret
.bad:
        REASON  "it said that something was wrong, and nothing more that could be read"
.ret:
        RESTORE rbx, r12
        ret

; ---- the workers that are named ---------------------------------------------

net_parse:                              ; --workers -> peers
        SAVE    rbx, r12, r13, r14
        mov     r12, [opt_workers]
        xor     r14d, r14d              ; how many
.next:
        cmp     byte [r12], 0
        je      .done
        cmp     byte [r12], ','
        jne     .one
        inc     r12
        jmp     .next
.one:
        cmp     r14d, NET_PEERS
        jae     .many
        imul    ebx, r14d, PR_size
        lea     rax, [peers]
        add     rbx, rax
        mov     qword [rbx+PR.sock], -1
        xor     ecx, ecx
.copy:
        mov     al, [r12]
        test    al, al
        jz      .copied
        cmp     al, ','
        je      .copied
        cmp     ecx, 63
        jae     .bad
        mov     [rbx+PR.name+rcx], al
        inc     r12
        inc     ecx
        jmp     .copy
.copied:
        mov     byte [rbx+PR.name+rcx], 0
        mov     dword [rbx+PR.port], NET_PORT
        mov     r13d, -1                ; where the port begins
        xor     edx, edx
.colon:
        cmp     edx, ecx
        jae     .split
        cmp     byte [rbx+PR.name+rdx], ':'
        cmove   r13d, edx
        inc     edx
        jmp     .colon
.split:
        cmp     r13d, -1
        je      .address
        lea     rdi, [rbx+PR.name+r13+1]
        call    parse_dec
        test    edx, edx
        jz      .bad
        cmp     byte [rdi], 0
        jne     .bad
        cmp     rax, 65535
        ja      .bad
        test    rax, rax
        jz      .bad
        mov     [rbx+PR.port], eax
        mov     byte [rbx+PR.name+r13], 0
.address:
        lea     rdi, [rbx+PR.name]
        call    address_read
        jz      .bad
        mov     [rbx+PR.ip], eax
        cmp     r13d, -1
        je      .no_port
        mov     byte [rbx+PR.name+r13], ':'
.no_port:
        inc     r14d
        jmp     .next
.done:
        test    r14d, r14d
        jz      .bad
        mov     [peers_n], r14d
        RESTORE rbx, r12, r13, r14
        ret
.many:
        DIE     "--workers: not more than 16"
.bad:
        DIE     "--workers needs addresses like 192.168.1.7:50052, with commas between them (numbers, not names)"

; The greeting.  rbx = the worker -> eax = 1: it is there; else net_why
net_connect:
        SAVE    r12, r13
        sub     rsp, HE_size + 128
        mov     edi, [rbx+PR.ip]
        mov     esi, [rbx+PR.port]
        call    plat_connect
        mov     [rbx+PR.sock], rax
        cmp     rax, -1
        je      .nobody
        mov     rdi, rax
        mov     esi, NET_PATIENCE
        call    plat_sock_time
        mov     rdi, [rbx+PR.sock]
        call    net_take
        cmp     eax, NM_CHALLENGE
        jne     .silent
        cmp     rdx, CHL_size
        jne     .strange
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, CHL_size
        call    net_get
        test    eax, eax
        jz      .silent
        call    net_same_version        ; rsp = CHALLENGE
        jnz     .version
        ; HELLO: the answer to the number
        lea     rdi, [rsp+CHL.nonce]
        lea     rsi, [rsp+CHL_size]      ; room for 64 digits
        call    net_answer
        mov     dword [rsp+HE.magic], NET_MAGIC
        mov     dword [rsp+HE.proto], NET_PROTO
        movups  xmm0, [net_version]
        movups  [rsp+HE.version], xmm0
        lea     rsi, [rsp+CHL_size]
        lea     rdi, [rsp+HE.answer]
        mov     ecx, 64
        rep     movsb
        mov     rdi, [rbx+PR.sock]
        mov     esi, NM_HELLO
        mov     rdx, rsp
        mov     ecx, HE_size
        call    net_message
        test    eax, eax
        jz      .silent
        mov     rdi, [rbx+PR.sock]
        call    net_take
        cmp     eax, NM_FAIL
        je      .refused
        cmp     eax, NM_INFO
        jne     .silent
        cmp     rdx, INF_size
        jne     .strange
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, INF_size
        call    net_get
        test    eax, eax
        jz      .silent
        mov     rax, [rsp+INF.free]
        mov     [rbx+PR.free], rax
        mov     rax, [rsp+INF.card]
        mov     [rbx+PR.card], rax
        lea     rsi, [rsp+INF.what]
        lea     rdi, [rbx+PR.what]
        mov     ecx, 95
        rep     movsb
        mov     byte [rdi], 0
        mov     rdi, [rbx+PR.sock]
        mov     esi, NET_WORK
        call    plat_sock_time
        mov     eax, 1
        jmp     .ret
.nobody:
        REASON  "nobody answers there (is the worker running? a firewall?)"
        jmp     .fail
.silent:
        REASON  "it does not greet: not a worker, or one that is busy with another program"
        jmp     .fail
.strange:
        REASON  "it says something that this program does not understand"
        jmp     .fail
.version:
        REASON  "it runs another version of this program"
        jmp     .fail
.refused:
        mov     rdi, [rbx+PR.sock]
        call    net_take_reason
.fail:
        call    net_hang
        xor     eax, eax
.ret:
        add     rsp, HE_size + 128
        RESTORE r12, r13
        ret

net_same_version:                       ; CH at [rsp+8] -> ZF set: the same program
        cmp     dword [rsp+8+CHL.magic], NET_MAGIC
        jne     .ret
        cmp     dword [rsp+8+CHL.proto], NET_PROTO
        jne     .ret
        mov     rax, [rsp+8+CHL.version]
        cmp     rax, [net_version]
        jne     .ret
        mov     rax, [rsp+8+CHL.version+8]
        cmp     rax, [net_version+8]
.ret:
        ret

net_hang:                               ; rbx = a worker: the connection ends
        mov     rdi, [rbx+PR.sock]
        cmp     rdi, -1
        je      .ret
        mov     qword [rbx+PR.sock], -1
        jmp     plat_hangup
.ret:
        ret

; rdi = the number of the worker (32 bytes), rsi = room for 64 digits: SHA-256 of the number and the key
net_answer:
        SAVE    rbx, r12, r13
        sub     rsp, SHA_size + 8
        mov     r12, rdi
        mov     r13, rsi
        mov     rdi, rsp
        call    sha_begin
        mov     rdi, rsp
        mov     rsi, r12
        mov     edx, 32
        call    sha_add
        mov     rbx, [opt_key]
        test    rbx, rbx
        jz      .end
        mov     rdi, rbx
        call    str_len
        mov     edx, eax
        mov     rdi, rsp
        mov     rsi, rbx
        call    sha_add
.end:
        mov     rdi, rsp
        mov     rsi, r13
        call    sha_end
        add     rsp, SHA_size + 8
        RESTORE rbx, r12, r13
        ret

net_close:                              ; before a model goes away
        cmp     dword [peers_n], 0
        je      .ret
        SAVE    rbx, r12
        lea     rbx, [peers]
        mov     r12d, [peers_n]
.next:
        call    net_hang
        add     rbx, PR_size
        dec     r12d
        jnz     .next
        mov     dword [peers_n], 0
        mov     dword [net_broken], 0
        RESTORE rbx, r12
.ret:
        ret

; Called when the list of tensors has been read, before anything looks at them: what goes to a worker is what the
; file holds
net_note:
        cmp     qword [opt_workers], 0
        je      .ret
        mov     rdi, [gg_ntens]
        inc     rdi
        imul    rdi, rdi, TN_size
        call    mem_alloc
        mov     [net_orig], rax
        mov     rdi, rax
        mov     rsi, [gg_tens]
        imul    rcx, [gg_ntens], TN_size / 8
        rep     movsq
.ret:
        ret

; ---- the layers: who has which ----------------------------------------------

net_layer_of:                           ; rax = address of a layer -> eax = its number
        lea     rcx, [layers]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, LY_size
        div     rcx
        ret

; May a new range begin with layer edi?  -> ZF clear: yes.  No layer behind it may use what one before it holds
net_may_cut:
        SAVE    rbx, r12, r13
        mov     r12d, edi
        mov     r13d, edi               ; the layer that is looked at
        cmp     edi, [hp_layers]
        jae     .yes
        test    edi, edi
        jz      .yes
        imul    ebx, edi, LY_size
        lea     rax, [layers]
        add     rbx, rax
        cmp     dword [rbx+LY.follows], 0
        jne     .no
.layer:
        cmp     r13d, [hp_layers]
        jae     .yes
        mov     rax, [rbx+LY.source]
        test    rax, rax
        jz      .maker
        call    net_layer_of
        cmp     eax, r12d
        jb      .no
.maker:
        mov     rax, [rbx+LY.maker]
        test    rax, rax
        jz      .next
        call    net_layer_of
        cmp     eax, r12d
        jb      .no
.next:
        add     rbx, LY_size
        inc     r13d
        jmp     .layer
.yes:
        or      eax, 1
        jmp     .ret
.no:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

; The number in the name "blk.N.rest" of a tensor.  rbx = TN -> eax = N, -1 = it belongs to no layer
net_blk:
        mov     rsi, [rbx+TN.name]
        mov     ecx, [rbx+TN.nlen]
        cmp     ecx, 6
        jb      .none
        cmp     dword [rsi], 'blk.'
        jne     .none
        add     rsi, 4
        sub     ecx, 4
        xor     eax, eax
        xor     r8d, r8d
.digit:
        movzx   edx, byte [rsi]
        sub     edx, '0'
        cmp     edx, 9
        ja      .end
        cmp     eax, 100000
        jae     .none
        imul    eax, eax, 10
        add     eax, edx
        inc     r8d
        inc     rsi
        dec     ecx
        jnz     .digit
        jmp     .none
.end:
        test    r8d, r8d
        jz      .none
        cmp     byte [rsi], '.'
        jne     .none
        ret
.none:
        mov     eax, -1
        ret

; Which number in the model file has layer ecx?  -> eax; changes rdx r8
net_phys:
        lea     rdx, [layers]
        xor     r8d, r8d
.any:
        cmp     dword [rdx+LY.phys], 0
        jne     .said                   ; layers run several times there, and say it
        add     rdx, LY_size
        inc     r8d
        cmp     r8d, [hp_layers]
        jb      .any
        mov     eax, ecx
        ret
.said:
        imul    eax, ecx, LY_size
        lea     rdx, [layers]
        mov     eax, [rdx+rax+LY.phys]
        ret

; Bytes that every layer costs: weights and what it remembers.  -> rax = them, a qword each
net_costs:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     edi, [hp_layers]
        inc     edi
        shl     edi, 3
        call    mem_alloc
        mov     r15, rax
        mov     rbx, [gg_tens]
        mov     r12, [gg_ntens]
.tensor:
        test    r12, r12
        jz      .caches
        call    net_blk
        test    eax, eax
        js      .tensor_next
        ; the first layer that this is in the file
        mov     r14d, eax
        xor     ecx, ecx
.find:
        cmp     ecx, [hp_layers]
        jae     .tensor_next
        call    net_phys
        cmp     eax, r14d
        je      .found
        inc     ecx
        jmp     .find
.found:
        mov     rax, [rbx+TN.bytes]
        add     [r15+rcx*8], rax
.tensor_next:
        add     rbx, TN_size
        dec     r12
        jmp     .tensor
.caches:
        lea     rbx, [layers]
        xor     r12d, r12d
.layer:
        mov     rax, [rbx+LY.state_bytes]
        cmp     dword [rbx+LY.caches], 0
        je      .add
        mov     ecx, [n_ctx]
        mov     edx, [rbx+LY.window]
        test    edx, edx
        jz      .whole
        add     edx, [n_batch]
        cmp     ecx, edx
        cmova   ecx, edx
.whole:
        mov     edx, [rbx+LY.kcell]
        add     edx, [rbx+LY.vcell]
        imul    rcx, rdx
        mov     edx, [rbx+LY.kv_heads]
        imul    rcx, rdx
        add     rax, rcx
.add:
        add     [r15+r12*8], rax
        add     rbx, LY_size
        inc     r12d
        cmp     r12d, [hp_layers]
        jb      .layer
        mov     rax, r15
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Gives every worker its range (PR.first, PR.last), in proportion to --tensor-split, which then names a number for
; every worker and after them those of this computer, or to the free memory.  What is left, at the end, stays here.
; When there are graphics processors, their free memory counts; what does not fit there goes by the other memory
net_split:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, NS_FRAME
        ; the shares, as doubles at [rsp]; [rsp + NET_PEERS*8+8] = their sum; [rsp+NS_RAM] = memory of the computers
        call    net_costs
        mov     r15, rax
        mov     r12d, [peers_n]
        cmp     qword [opt_shares], 0
        je      .by_memory
        mov     rbx, [opt_shares]
        xor     r13d, r13d
.number:
        mov     rdi, rbx
        call    parse_f32
        test    edx, edx
        jz      .bad_shares
        mov     rbx, rdi
        cvtss2sd xmm0, xmm0
        xorps   xmm1, xmm1
        comisd  xmm0, xmm1
        jb      .bad_shares
        movsd   [rsp+r13*8], xmm0
        cmp     byte [rbx], ','
        je      .comma
        cmp     byte [rbx], '/'
        jne     .bad_shares
.comma:
        inc     rbx
        inc     r13d
        cmp     r13d, r12d
        jb      .number
        ; the rest is for this computer: its sum here, and for its own devices if there are several
        mov     [opt_shares], rbx
        xorpd   xmm2, xmm2
        xor     r14d, r14d
.mine:
        mov     rdi, rbx
        call    parse_f32
        test    edx, edx
        jz      .bad_shares
        mov     rbx, rdi
        cvtss2sd xmm0, xmm0
        xorps   xmm1, xmm1
        comisd  xmm0, xmm1
        jb      .bad_shares
        movsd   xmm1, [rsp+r12*8]
        test    r14d, r14d
        jnz     .add_mine
        xorpd   xmm1, xmm1
.add_mine:
        addsd   xmm1, xmm0
        movsd   [rsp+r12*8], xmm1
        inc     r14d
        cmp     byte [rbx], 0
        je      .mine_done
        cmp     byte [rbx], ','
        je      .mine_next
        cmp     byte [rbx], '/'
        jne     .bad_shares
.mine_next:
        inc     rbx
        jmp     .mine
.mine_done:
        cmp     r14d, 1
        ja      .summed
        mov     qword [opt_shares], 0
        jmp     .summed
.by_memory:
        xor     r13d, r13d
        lea     rbx, [peers]
.free:
        mov     rax, [rbx+PR.free]
        shr     rax, 10
        cvtsi2sd xmm0, rax
        movsd   [rsp+NS_RAM+r13*8], xmm0
        mov     rax, [rbx+PR.card]
        shr     rax, 10
        cvtsi2sd xmm0, rax
        movsd   [rsp+r13*8], xmm0
        add     rbx, PR_size
        inc     r13d
        cmp     r13d, r12d
        jb      .free
        call    plat_free_memory
        shr     rax, 10
        cvtsi2sd xmm0, rax
        movsd   [rsp+NS_RAM+r12*8], xmm0
        call    gpu_room_now
        shr     rax, 10
        cvtsi2sd xmm0, rax
        movsd   [rsp+r12*8], xmm0
        ; the graphics processors together, the other memory, and what the layers need
        xorpd   xmm0, xmm0
        xorpd   xmm1, xmm1
        xor     r13d, r13d
.cards:
        addsd   xmm0, [rsp+r13*8]
        addsd   xmm1, [rsp+NS_RAM+r13*8]
        inc     r13d
        cmp     r13d, r12d
        jbe     .cards
        xorpd   xmm2, xmm2
        ucomisd xmm0, xmm2
        jbe     .no_cards
        xor     eax, eax
        xor     ecx, ecx
.wanted:
        add     rax, [r15+rcx*8]
        inc     ecx
        cmp     ecx, [hp_layers]
        jb      .wanted
        shr     rax, 10
        cvtsi2sd xmm2, rax
        mov     eax, 7                  ; (an eighth of a card is for other things)
        cvtsi2sd xmm3, eax
        mov     eax, 8
        cvtsi2sd xmm4, eax
        divsd   xmm3, xmm4
        mulsd   xmm0, xmm3
        subsd   xmm2, xmm0              ; what does not fit on them
        xorpd   xmm0, xmm0
        ucomisd xmm2, xmm0
        jbe     .summed
        ucomisd xmm1, xmm0
        jbe     .summed
        divsd   xmm2, xmm1
        xor     r13d, r13d
.both:
        movsd   xmm0, [rsp+r13*8]
        mulsd   xmm0, xmm3
        movsd   xmm1, [rsp+NS_RAM+r13*8]
        mulsd   xmm1, xmm2
        addsd   xmm0, xmm1
        movsd   [rsp+r13*8], xmm0
        inc     r13d
        cmp     r13d, r12d
        jbe     .both
        jmp     .summed
.no_cards:
        xor     r13d, r13d
.plain:
        mov     rax, [rsp+NS_RAM+r13*8]
        mov     [rsp+r13*8], rax
        inc     r13d
        cmp     r13d, r12d
        jbe     .plain
.summed:
        xorpd   xmm0, xmm0
        xor     r13d, r13d
.sum:
        addsd   xmm0, [rsp+r13*8]
        inc     r13d
        cmp     r13d, r12d
        jbe     .sum
        movsd   [rsp+(NET_PEERS+1)*8], xmm0
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe     .bad_shares
        ; the ranges
        xor     eax, eax                ; bytes of all layers
        xor     ecx, ecx
.total:
        add     rax, [r15+rcx*8]
        inc     ecx
        cmp     ecx, [hp_layers]
        jb      .total
        cvtsi2sd xmm7, rax
        xorpd   xmm6, xmm6              ; shares until here
        xor     r13d, r13d              ; worker
        xor     r14d, r14d              ; the first layer of its range
        lea     rbx, [peers]
.worker:
        addsd   xmm6, [rsp+r13*8]
        movsd   xmm0, xmm6
        divsd   xmm0, [rsp+(NET_PEERS+1)*8]
        mulsd   xmm0, xmm7              ; so many bytes should be before the next one
        cvtsd2si rbp, xmm0
        ; the border that comes nearest: the best one (r12) and its distance (r8 on the stack)
        xor     eax, eax                ; bytes before layer r14
        xor     ecx, ecx
.before:
        cmp     ecx, r14d
        jae     .try
        add     rax, [r15+rcx*8]
        inc     ecx
        jmp     .before
.try:
        mov     r12d, r14d
        mov     rdx, rax
        sub     rdx, rbp
        mov     rcx, rdx
        neg     rdx
        cmovs   rdx, rcx                ; its distance
        push    rdx
        push    rax
        mov     ecx, r14d
.border:
        cmp     ecx, [hp_layers]
        jae     .chosen
        mov     rax, [rsp]
        add     rax, [r15+rcx*8]
        mov     [rsp], rax
        inc     ecx
        sub     rax, rbp
        mov     rdx, rax
        neg     rax
        cmovs   rax, rdx
        cmp     rax, [rsp+8]
        jae     .border
        push    rax
        push    rcx
        mov     edi, ecx
        call    net_may_cut
        pop     rcx
        pop     rax
        jz      .border
        mov     [rsp+8], rax
        mov     r12d, ecx
        jmp     .border
.chosen:
        add     rsp, 16
        mov     [rbx+PR.first], r14d
        mov     [rbx+PR.last], r12d
        mov     r14d, r12d
        mov     r12d, [peers_n]
        add     rbx, PR_size
        inc     r13d
        cmp     r13d, r12d
        jb      .worker
        add     rsp, NS_FRAME
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad_shares:
        DIE     "--tensor-split with --workers needs a number for every worker, then one for this computer (or for each of its devices)"

; ---- the plan: what carries over, and what a worker needs -------------------

; The buffers that the operation at rsi names.  -> eax = a bit for each; changes rcx rdx r8 r9
net_refs:
        xor     eax, eax
%macro REF_OF 1
        mov     ecx, [%1]
        shr     ecx, 24
        jz      %%none
        cmp     ecx, BUFS
        jae     %%none
        bts     eax, ecx
%%none:
%endmacro
        REF_OF  rsi+OP.to
        REF_OF  rsi+OP.from
        REF_OF  rsi+OP.i
        REF_OF  rsi+OP.j
        lea     rcx, [b_mul]
        cmp     [rsi+OP.fn], rcx
        jne     .ret
        mov     r8, [rsi+OP.p]
        mov     r9d, [rsi+OP.m]
.matrix:
        test    r9d, r9d
        jz      .ret
        REF_OF  r8+8
        add     r8, 16
        dec     r9d
        jmp     .matrix
.ret:
        ret

; What goes over at the border rdi (an operation): buffers that are named on both sides of it, and always the state
; of the columns and the inputs of every layer (B_P), which layers read without naming it.  -> eax
net_mask:
        SAVE    rbx, r12
        xor     ebx, ebx                ; before
        xor     r12d, r12d              ; behind
        mov     rsi, [plan_base]
.op:
        cmp     rsi, [plan_end]
        jae     .done
        call    net_refs
        cmp     rsi, rdi
        jb      .before
        or      r12d, eax
        jmp     .next
.before:
        or      ebx, eax
.next:
        add     rsi, OP_size
        jmp     .op
.done:
        mov     eax, ebx
        and     eax, r12d
        and     eax, NET_CARRIED
        or      eax, (1 << B_X) | (1 << B_P)
        RESTORE rbx, r12
        ret

; A checksum of the operations from rdi to rsi and of the layers edx to ecx, which both sides must have alike -> rax
net_sum:
        SAVE    rbx, r12, r13
        mov     rax, 0xCBF29CE484222325
        mov     r9, 0x100000001B3
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13d, ecx
        push    rdx
%macro SUM 1
        mov     r8d, %1
        xor     rax, r8
        imul    rax, r9
%endmacro
        SUM     [n_ctx]
        SUM     [kc_exact]
.op:
        cmp     rbx, r12
        jae     .layers
        mov     ecx, OP.wait
.field:
        cmp     ecx, OP.m               ; (b_scan1 has an address in m and f, which is another one everywhere)
        je      .address
        cmp     ecx, OP.f
        jne     .take
.address:
        lea     r8, [b_scan1]
        cmp     [rbx+OP.fn], r8
        je      .skip
.take:
        SUM     [rbx+rcx]
.skip:
        add     ecx, 4
        cmp     ecx, OP_size
        jb      .field
        add     rbx, OP_size
        jmp     .op
.layers:
        pop     rbx
.layer:
        cmp     ebx, r13d
        jae     .bufs
        imul    edx, ebx, LY_size
        lea     rcx, [layers]
        add     rdx, rcx
        SUM     [rdx+LY.heads]
        SUM     [rdx+LY.kv_heads]
        SUM     [rdx+LY.hk]
        SUM     [rdx+LY.hv]
        SUM     [rdx+LY.kcell]
        SUM     [rdx+LY.vcell]
        SUM     [rdx+LY.caches]
        SUM     [rdx+LY.state_bytes]
        SUM     [rdx+LY.block]
        inc     ebx
        jmp     .layer
.bufs:
        xor     ebx, ebx
.buf:
        mov     ecx, ebx
        shl     ecx, 4
        lea     rdx, [bufs]
        cmp     ebx, B_L                ; (a worker has no scores)
        je      .buf_next
        cmp     ebx, B_X
        jne     .buf_next
        SUM     [rdx+rcx+BF.width]
.buf_next:
        inc     ebx
        cmp     ebx, BUFS
        jb      .buf
        RESTORE rbx, r12, r13
        ret

; Which tensors does the worker rbx need?  Those of its layers, those that its operations name, and small ones
; of no layer
net_needs:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbp, rbx
        mov     edi, [gg_ntens]
        add     edi, 16
        call    mem_alloc
        mov     [rbp+PR.need], rax
        mov     r15, rax
        mov     rbx, [gg_tens]
        xor     r12d, r12d              ; number
.tensor:
        cmp     r12, [gg_ntens]
        jae     .named
        call    net_blk
        test    eax, eax
        js      .shared
        ; of a layer: is it one of the range?
        mov     r13d, eax
        mov     ecx, [rbp+PR.first]
.layer:
        cmp     ecx, [rbp+PR.last]
        jae     .next
        call    net_phys
        cmp     eax, r13d
        je      .need
        inc     ecx
        jmp     .layer
.shared:
        cmp     qword [rbx+TN.bytes], 16 << 20
        ja      .next
        mov     rdi, [rbx+TN.name]
        mov     esi, [rbx+TN.nlen]
        LSTR    rdx, ecx, "token_embd.weight"
        call    str_eq
        je      .next
        mov     rdi, [rbx+TN.name]
        mov     esi, [rbx+TN.nlen]
        LSTR    rdx, ecx, "output.weight"
        call    str_eq
        je      .next
.need:
        mov     byte [r15+r12], 1
.next:
        add     rbx, TN_size
        inc     r12
        jmp     .tensor
.named:
        ; what the operations and the layers of the range point to
        mov     r12d, [rbp+PR.first]
        lea     rax, [layer_ops]
        mov     r13, [rax+r12*8]
        mov     r14d, [rbp+PR.last]
        mov     r14, [rax+r14*8]
.op:
        cmp     r13, r14
        jae     .slots
        mov     rdi, [r13+OP.p]
        call    net_points
        mov     rdi, [r13+OP.q]
        call    net_points
        lea     rax, [b_mul]
        cmp     [r13+OP.fn], rax
        jne     .op_next
        mov     rbx, [r13+OP.p]
        mov     r12d, [r13+OP.m]
.matrix:
        test    r12d, r12d
        jz      .op_next
        mov     rdi, [rbx]
        mov     rdi, [rdi+TN.data]
        call    net_points
        add     rbx, 16
        dec     r12d
        jmp     .matrix
.op_next:
        add     r13, OP_size
        jmp     .op
.slots:
        mov     r12d, [rbp+PR.first]
.of:
        cmp     r12d, [rbp+PR.last]
        jae     .done
        imul    eax, r12d, LY_size
        lea     rbx, [layers]
        add     rbx, rax
        xor     r13d, r13d
.slot:
        mov     rdi, [rbx+LY.slots+r13]
        test    rdi, rdi
        jz      .slot_next
        mov     rdi, [rdi+TN.data]
        call    net_points
.slot_next:
        add     r13d, 8
        cmp     r13d, LY_SLOTS
        jb      .slot
        inc     r12d
        jmp     .of
.done:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

net_points:                             ; rdi = an address: the tensor that it is, or whose data it is, is needed
        mov     rcx, [gg_tens]
        xor     edx, edx
.next:
        cmp     rdx, [gg_ntens]
        jae     .ret
        cmp     rdi, rcx
        je      .need
        mov     rax, rdi
        sub     rax, [rcx+TN.data]
        cmp     rax, [rcx+TN.bytes]
        jb      .need
.on:
        add     rcx, TN_size
        inc     rdx
        jmp     .next
.need:
        mov     byte [r15+rdx], 1
        jmp     .on
.ret:
        ret

; ---- the new plan of this computer ------------------------------------------

; The ranges of the workers become one operation each
net_rebuild:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rax, [plan_end]
        sub     rax, [plan_base]
        xor     edx, edx
        mov     ecx, OP_size
        div     rcx
        mov     rbp, rax                ; operations
        lea     rdi, [rax*8+64]
        call    mem_alloc
        mov     [net_new_of], rax
        imul    rdi, rbp, OP_size
        add     rdi, NET_PEERS * OP_size + 4096
        call    mem_alloc
        mov     r14, rax                ; the new plan
        mov     r13, rax                ; where it goes on
        mov     r15, [plan_base]        ; the old one
        mov     r12d, 0                 ; worker
        lea     rbx, [peers]
.op:
        call    .note
        cmp     r15, [plan_end]
        jae     .done
.peer:
        cmp     r12d, [peers_n]
        jae     .copy
        mov     eax, [rbx+PR.first]
        cmp     eax, [rbx+PR.last]
        je      .peer_next
        lea     rcx, [layer_ops]
        cmp     r15, [rcx+rax*8]
        jne     .copy
        ; its range begins here
        lea     rax, [b_net]
        mov     [r13+OP.fn], rax
        mov     [r13+OP.p], rbx
        mov     dword [r13+OP.wait], 1
        mov     eax, [rbx+PR.last]
        lea     rcx, [layer_ops]
        mov     rcx, [rcx+rax*8]        ; where it ends
        add     r15, OP_size
.skip:
        cmp     r15, rcx
        jae     .skipped
        ; inside: a layer begins at the operation, what is remembered ends behind it
        mov     rax, r15
        sub     rax, [plan_base]
        xor     edx, edx
        mov     esi, OP_size
        div     rsi
        mov     rdx, [net_new_of]
        mov     [rdx+rax*8], r13
        cmp     r15, [plan_keep]
        jne     .not_keep
        lea     rax, [r13+OP_size]
        mov     [net_keep_new], rax
.not_keep:
        cmp     r15, [plan_embd]
        jne     .not_embd
        lea     rax, [r13+OP_size]
        mov     [net_embd_new], rax
.not_embd:
        add     r15, OP_size
        jmp     .skip
.skipped:
        ; a mark at the end of the range is behind the operation
        add     r13, OP_size
        add     rbx, PR_size
        inc     r12d
        jmp     .op
.peer_next:
        add     rbx, PR_size
        inc     r12d
        jmp     .peer
.copy:
        mov     rsi, r15
        mov     rdi, r13
        mov     ecx, OP_size / 8
        rep     movsq
        mov     r13, rdi
        add     r15, OP_size
        jmp     .op
.done:
        ; layers begin where their first operation is now
        xor     ecx, ecx
        lea     r8, [layer_ops]
.layer:
        mov     rax, [r8+rcx*8]
        sub     rax, [plan_base]
        xor     edx, edx
        mov     esi, OP_size
        div     rsi
        mov     rdx, [net_new_of]
        mov     rax, [rdx+rax*8]
        mov     [r8+rcx*8], rax
        inc     ecx
        cmp     ecx, [hp_layers]
        jbe     .layer
        mov     rax, [net_keep_new]
        mov     [plan_keep], rax
        mov     rax, [net_embd_new]
        mov     [plan_embd], rax
        mov     [plan_base], r14
        mov     [plan_text], r14
        mov     [plan_end], r13
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.note:                                  ; the old operation r15 is r13 in the new plan, unless a range began before
        mov     rax, r15
        sub     rax, [plan_base]
        xor     edx, edx
        mov     ecx, OP_size
        div     rcx
        mov     rdx, [net_new_of]
        mov     [rdx+rax*8], r13
        cmp     r15, [plan_keep]
        jne     .note_keep
        mov     [net_keep_new], r13
.note_keep:
        cmp     r15, [plan_embd]
        jne     .note_ret
        mov     [net_embd_new], r13
.note_ret:
        ret

; Called by engine_init after plan_build, before the graphics processors choose: the workers get their ranges, and the
; plan is made anew
net_cut:
        cmp     dword [net_worker], 0
        jne     wk_cut
        cmp     qword [opt_workers], 0
        je      .ret
        cmp     qword [draft_frame], 0  ; the small model that guesses stays here
        jne     .ret
        SAVE    rbx, r12, r13, r14
        cmp     dword [rc_both], BOTH_NONE
        jne     .whole
        cmp     dword [rc_whole], 0
        jne     .whole
        cmp     dword [rc_diffuse], 0
        jne     .whole
        cmp     dword [opt_kv_n], 0
        jne     .overrides
        cmp     dword [lora_n], 0
        jne     .adapters
        cmp     dword [peers_n], 0
        jne     .connected
        call    net_parse
        lea     rbx, [peers]
        mov     r12d, [peers_n]
.connect:
        call    net_connect
        test    eax, eax
        jz      .failed
        add     rbx, PR_size
        dec     r12d
        jnz     .connect
.connected:
        cmp     dword [net_shares_kept], 0
        jne     .restore
        mov     rax, [opt_shares]
        mov     [net_shares], rax
        mov     dword [net_shares_kept], 1
.restore:
        mov     rax, [net_shares]
        mov     [opt_shares], rax
        call    net_split
        ; which layers are away; what goes over, what the other side must have alike, and which weights it needs
        lea     rbx, [peers]
        mov     r12d, [peers_n]
.peer:
        mov     r13d, [rbx+PR.first]
.away:
        cmp     r13d, [rbx+PR.last]
        jae     .marked
        imul    eax, r13d, LY_size
        lea     rcx, [layers]
        mov     dword [rcx+rax+LY.away], 1
        inc     r13d
        jmp     .away
.marked:
        mov     eax, [rbx+PR.first]
        cmp     eax, [rbx+PR.last]
        je      .peer_next
        lea     rcx, [layer_ops]
        mov     rdi, [rcx+rax*8]
        call    net_mask
        mov     [rbx+PR.in], eax
        mov     eax, [rbx+PR.last]
        lea     rcx, [layer_ops]
        mov     rdi, [rcx+rax*8]
        call    net_mask
        mov     [rbx+PR.out], eax
        mov     eax, [rbx+PR.first]
        lea     rcx, [layer_ops]
        mov     rdi, [rcx+rax*8]
        mov     eax, [rbx+PR.last]
        mov     rsi, [rcx+rax*8]
        mov     edx, [rbx+PR.first]
        mov     ecx, [rbx+PR.last]
        call    net_sum
        mov     [rbx+PR.sum], rax
        call    net_needs
.peer_next:
        add     rbx, PR_size
        dec     r12d
        jnz     .peer
        call    net_rebuild
        RESTORE rbx, r12, r13, r14
.ret:
        ret
.failed:
        call    fail_begin
        PRINT   "worker "
        lea     rdi, [rbx+PR.name]
        call    out_z
        PRINT   ": "
        lea     rdi, [net_why]
        mov     esi, [net_why_n]
        call    out_str
        call    net_close
        jmp     fail_end
.whole:
        DIE     "--workers works with models that write text: not with encoders, embedding or diffusion models"
.adapters:
        DIE     "--workers cannot be used with adapters (--lora) yet"
.overrides:
        DIE     "--workers cannot be used with --override-kv yet"

; ---- what the workers are told ----------------------------------------------

; The checksum by which a model file is known: sizes, heads, and pieces of all parts.  rdi = room for 64 digits
net_file_sum:
        SAVE    rbx, rbp, r12, r13, r14
        sub     rsp, SHA_size + 16
        mov     rbp, rdi
        mov     rdi, rsp
        call    sha_begin
        lea     rbx, [gg_parts]
        mov     r12d, [gg_files]
.part:
        lea     rsi, [rbx+GP.size]
        mov     rdi, rsp
        mov     edx, 8
        call    sha_add
        mov     rsi, [rbx+GP.base]
        mov     rdx, [rbx+GP.data]
        sub     rdx, rsi
        mov     rdi, rsp
        call    sha_add
        ; 16 pieces of 4096 bytes, evenly over the data
        mov     r13, [rbx+GP.base]
        add     r13, [rbx+GP.size]
        sub     r13, [rbx+GP.data]      ; bytes of data
        cmp     r13, 4096
        jb      .next
        lea     rax, [r13-4096]
        xor     edx, edx
        mov     ecx, 15
        div     rcx
        mov     r13, rax                ; between two of them
        xor     r14d, r14d
.piece:
        mov     rsi, r14
        imul    rsi, r13
        add     rsi, [rbx+GP.data]
        mov     rdi, rsp
        mov     edx, 4096
        call    sha_add
        inc     r14d
        cmp     r14d, 16
        jb      .piece
.next:
        add     rbx, GP_size
        dec     r12d
        jnz     .part
        mov     rdi, rsp
        mov     rsi, rbp
        call    sha_end
        add     rsp, SHA_size + 16
        RESTORE rbx, rbp, r12, r13, r14
        ret

; Loads the range of the worker rbx there.  -> eax = 1: it is ready; else net_why
net_load_peer:
        SAVE    rbp, r12, r13, r14, r15
        sub     rsp, 16
        ; SETUP with the list of parts
        mov     edi, SU_size + PARTS_MAX * 16
        call    plat_alloc
        mov     r15, rax
        mov     eax, [n_ctx]
        mov     [r15+SU.ctx], eax
        mov     eax, [n_batch]
        mov     [r15+SU.batch], eax
        mov     eax, [kc_exact]
        mov     [r15+SU.exact], eax
        mov     eax, [all_logits]
        mov     [r15+SU.all], eax
        mov     eax, [opt_rough]
        mov     [r15+SU.rough], eax
        lea     rsi, [rp_said]
        lea     rdi, [r15+SU.rope]
        mov     ecx, 9
        rep     movsd
        mov     eax, [rbx+PR.first]
        mov     [r15+SU.first], eax
        mov     eax, [rbx+PR.last]
        mov     [r15+SU.last], eax
        mov     eax, [hp_layers]
        mov     [r15+SU.layers], eax
        mov     eax, [gg_files]
        mov     [r15+SU.parts], eax
        mov     rax, [gg_size]
        mov     [r15+SU.size], rax
        lea     rdi, [r15+SU.sum]
        call    net_file_sum
        ; the name of the file, without its folder
        mov     rsi, [gg_path]
        mov     rdx, rsi
.name:
        mov     al, [rsi]
        inc     rsi
        test    al, al
        jz      .named
        cmp     al, '/'
        je      .folder
        cmp     al, '\'
        jne     .name
.folder:
        mov     rdx, rsi
        jmp     .name
.named:
        lea     rdi, [r15+SU.name]
        mov     ecx, 255
.copy:
        mov     al, [rdx]
        mov     [rdi], al
        test    al, al
        jz      .copied
        inc     rdi
        inc     rdx
        dec     ecx
        jnz     .copy
.copied:
        mov     r12, SU_size            ; bytes of SETUP
        lea     r13, [gg_parts]
        mov     r14d, [gg_files]
        xor     ebp, ebp                ; bytes of the heads
.part:
        mov     rax, [r13+GP.size]
        mov     [r15+r12], rax
        mov     rax, [r13+GP.data]
        sub     rax, [r13+GP.base]
        mov     [r15+r12+8], rax
        add     rbp, rax
        add     r12, 16
        add     r13, GP_size
        dec     r14d
        jnz     .part
        mov     rdi, [rbx+PR.sock]
        mov     esi, NM_SETUP
        lea     rdx, [r12+rbp]
        call    net_head
        test    eax, eax
        jz      .gone_free
        mov     rdi, [rbx+PR.sock]
        mov     rsi, r15
        mov     rdx, r12
        call    net_put
        test    eax, eax
        jz      .gone_free
        lea     r13, [gg_parts]
        mov     r14d, [gg_files]
.head:
        mov     rdi, [rbx+PR.sock]
        mov     rsi, [r13+GP.base]
        mov     rdx, [r13+GP.data]
        sub     rdx, rsi
        call    net_put
        test    eax, eax
        jz      .gone_free
        add     r13, GP_size
        dec     r14d
        jnz     .head
        mov     rdi, r15
        call    plat_free
        ; HAVE
        mov     rdi, [rbx+PR.sock]
        call    net_take
        cmp     eax, NM_FAIL
        je      .refused
        cmp     eax, NM_HAVE
        jne     .gone
        cmp     rdx, 4
        jne     .gone
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, 4
        call    net_get
        test    eax, eax
        jz      .gone
        cmp     dword [rsp], 0
        jne     .ready
        ; the weights
        mov     r12, [net_orig]
        xor     r13d, r13d
        xor     r14d, r14d              ; bytes that go over
.count:
        cmp     r13, [gg_ntens]
        jae     .counted
        mov     rax, [rbx+PR.need]
        cmp     byte [rax+r13], 0
        je      .count_next
        add     r14, [r12+TN.bytes]
.count_next:
        add     r12, TN_size
        inc     r13
        jmp     .count
.counted:
        call    log_on
        PRINT   "sending "
        mov     rdi, r14
        add     rdi, (1 << 20) - 1
        shr     rdi, 20
        call    out_dec
        PRINT   " MB of weights to "
        lea     rdi, [rbx+PR.name]
        call    out_z
        PRINT   10
        call    log_off
        mov     r12, [net_orig]
        xor     r13d, r13d
.tensor:
        cmp     r13, [gg_ntens]
        jae     .sent
        mov     rax, [rbx+PR.need]
        cmp     byte [rax+r13], 0
        je      .tensor_next
        mov     rdi, [rbx+PR.sock]
        mov     esi, NM_TENSOR
        mov     rdx, [r12+TN.bytes]
        add     rdx, 8
        call    net_head
        test    eax, eax
        jz      .gone
        mov     rax, r13                ; (the upper half is 0)
        mov     [rsp], rax
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, 8
        call    net_put
        test    eax, eax
        jz      .gone
        mov     rdi, [rbx+PR.sock]
        mov     rsi, [r12+TN.data]
        mov     rdx, [r12+TN.bytes]
        call    net_put
        test    eax, eax
        jz      .gone
.tensor_next:
        add     r12, TN_size
        inc     r13
        jmp     .tensor
.sent:
        mov     rdi, [rbx+PR.sock]
        mov     esi, NM_LOAD
        xor     edx, edx
        call    net_head
        test    eax, eax
        jz      .gone
.ready:
        mov     rdi, [rbx+PR.sock]
        call    net_take
        cmp     eax, NM_FAIL
        je      .refused
        cmp     eax, NM_READY
        jne     .gone
        cmp     rdx, RY_size
        jne     .gone
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, RY_size
        call    net_get
        test    eax, eax
        jz      .gone
        mov     rax, [rsp+RY.sum]
        cmp     rax, [rbx+PR.sum]
        jne     .differs
        mov     eax, 1
        jmp     .ret
.differs:
        REASON  "it has made another plan of the model: give it the same options as this program"
        jmp     .fail
.refused:
        mov     rdi, [rbx+PR.sock]
        call    net_take_reason
        jmp     .fail
.gone_free:
        mov     rdi, r15
        call    plat_free
.gone:
        REASON  "the connection broke while the model was loaded there"
.fail:
        call    net_hang
        xor     eax, eax
.ret:
        add     rsp, 16
        RESTORE rbp, r12, r13, r14, r15
        ret

; A line about who has what.  rbx = a worker
net_say:
        call    log_on
        PRINT   "layers "
        mov     edi, [rbx+PR.first]
        call    out_dec
        PRINT   "-"
        mov     edi, [rbx+PR.last]
        dec     edi
        call    out_dec
        PRINT   " on "
        lea     rdi, [rbx+PR.name]
        call    out_z
        PRINT   ", "
        lea     rdi, [rbx+PR.what]
        call    out_z
        PRINT   10
        jmp     log_off

; Called when all memory is there: the workers load their layers
net_setup:
        cmp     dword [net_worker], 0
        jne     .ret
        cmp     qword [draft_frame], 0
        jne     .ret
        cmp     dword [peers_n], 0
        je      .ret
        SAVE    rbx, r12, r13
        ; one message of a step is at most so large
        mov     edi, [n_batch]
        shl     edi, 2
        add     edi, ST__size + SEATS_MAX * RR_size + 64
        call    mem_alloc
        mov     [net_msg], rax
        lea     rbx, [peers]
        mov     r12d, [peers_n]
        xor     r13d, r13d              ; layers that are away
.peer:
        mov     eax, [rbx+PR.last]
        sub     eax, [rbx+PR.first]
        jz      .none
        add     r13d, eax
        call    net_load_peer
        test    eax, eax
        jz      .failed
        call    net_say
        jmp     .next
.none:
        call    log_on
        PRINT   "no layers on "
        lea     rdi, [rbx+PR.name]
        call    out_z
        PRINT   10
        call    log_off
        call    net_hang
.next:
        add     rbx, PR_size
        dec     r12d
        jnz     .peer
        call    log_on
        cmp     r13d, [hp_layers]
        jae     .none_here
        PRINT   "layers "
        mov     edi, r13d
        call    out_dec
        PRINT   "-"
        mov     edi, [hp_layers]
        dec     edi
        call    out_dec
        PRINT   " here", 10
        jmp     .told
.none_here:
        PRINT   "no layers here", 10
.told:
        call    log_off
        RESTORE rbx, r12, r13
.ret:
        ret
.failed:
        call    fail_begin
        PRINT   "worker "
        lea     rdi, [rbx+PR.name]
        call    out_z
        PRINT   ": "
        lea     rdi, [net_why]
        mov     esi, [net_why_n]
        call    out_str
        call    net_close
        jmp     fail_end

; ---- a step -----------------------------------------------------------------

; The state of the buffers edi, ecx columns of them: esi = 0: its bytes -> rax, else it goes over the socket rsi.
; edx = 0: it is sent, 1: received -> eax = 0: that did not work
net_state:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12d, edi
        mov     r13, rsi
        mov     r14d, edx
        mov     r15d, ecx
        xor     ebp, ebp                ; bytes
        lea     rbx, [bufs]
.next:
        test    r12d, r12d
        jz      .done
        bt      r12d, 0
        jnc     .skip
        mov     edx, [rbx+BF.stride]
        imul    rdx, r15
        add     rbp, rdx
        test    r13, r13
        jz      .skip
        mov     rdi, r13
        mov     rsi, [rbx+BF.ptr]
        test    r14d, r14d
        jnz     .receive
        call    net_put
        jmp     .moved
.receive:
        call    net_get
.moved:
        test    eax, eax
        jz      .ret
.skip:
        add     rbx, BF_size
        shr     r12d, 1
        jmp     .next
.done:
        mov     rax, rbp
        test    r13, r13
        jz      .ret
        mov     eax, 1
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The run of a STEP: rdi = where it is written, rax = its region -> eax = its number; rdi moves on behind
net_region_number:
        lea     rcx, [regions]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, RG_size
        div     ecx
        ret

; The message of a step, without the state: at [net_msg] -> rax = its bytes; edx = columns
net_step:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r15, [net_msg]
        xor     eax, eax
        mov     [r15+ST_.flags], eax
        mov     [r15+ST_.pad], eax
        cmp     dword [ba_active], 0
        jne     .several
        mov     dword [r15+ST_.runs], 1
        mov     eax, [d_pick]
        mov     [r15+ST_.pick], eax
        mov     eax, [d_cols]
        mov     [r15+ST_.cols], eax
        mov     eax, [d_first]
        mov     [r15+ST_.first], eax
        mov     eax, [d_all]
        or      eax, [all_logits]
        jz      .not_all
        or      dword [r15+ST_.flags], SF_ALL
.not_all:
        mov     eax, [d_cols]
        cmp     eax, [d_n]
        jae     .alone_run
        or      dword [r15+ST_.flags], SF_CROPPED
.alone_run:
        lea     rbx, [r15+ST__size]
        mov     rax, [region_now]
        test    rax, rax
        jz      .first_region
        call    net_region_number
.first_region:
        mov     [rbx+RR.region], eax
        mov     eax, [n_past]
        mov     [rbx+RR.past], eax
        mov     eax, [n_high]
        mov     [rbx+RR.high], eax
        mov     eax, [d_n]
        mov     [rbx+RR.n], eax
        mov     dword [rbx+RR.want], 1
        mov     eax, [d_cols]
        mov     [rbx+RR.cols], eax
        mov     eax, [d_first]
        mov     [rbx+RR.skip], eax
        mov     dword [rbx+RR.first], 0
        lea     rdi, [rbx+RR_size]
        mov     rsi, [d_tokens]
        mov     ecx, [d_n]
        rep     movsd
        jmp     .end
.several:
        mov     eax, [ba_n]
        mov     [r15+ST_.runs], eax
        mov     eax, [ba_cols]
        mov     [r15+ST_.cols], eax
        mov     dword [r15+ST_.pick], 0
        mov     dword [r15+ST_.first], 0
        mov     dword [r15+ST_.flags], SF_BATCH
        cmp     dword [ba_cropped], 0
        je      .whole
        or      dword [r15+ST_.flags], SF_CROPPED
.whole:
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
        lea     r14, [r15+ST__size]
.run:
        mov     r12, [rbx+RUN.region]
        mov     rax, r12
        call    net_region_number
        mov     [r14+RR.region], eax
        mov     eax, [r12+RG.past]
        mov     ecx, [r12+RG.high]
        cmp     r12, [region_now]
        cmove   eax, [n_past]
        cmove   ecx, [n_high]
        mov     [r14+RR.past], eax
        mov     [r14+RR.high], ecx
        mov     eax, [rbx+RUN.n]
        mov     [r14+RR.n], eax
        mov     eax, [rbx+RUN.want]
        mov     [r14+RR.want], eax
        mov     eax, [rbx+RUN.cols]
        mov     [r14+RR.cols], eax
        mov     eax, [rbx+RUN.skip]
        mov     [r14+RR.skip], eax
        mov     eax, [rbx+RUN.first]
        mov     [r14+RR.first], eax
        add     rbx, RUN_size
        add     r14, RR_size
        dec     ebp
        jnz     .run
        mov     rdi, r14
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
.tokens:
        mov     rsi, [rbx+RUN.tokens]
        mov     ecx, [rbx+RUN.n]
        rep     movsd
        add     rbx, RUN_size
        dec     ebp
        jnz     .tokens
.end:
        mov     rax, rdi
        sub     rax, r15
        mov     edx, [r15+ST_.cols]
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; The operation of the plan: r15 = it, r13 = where decode stops.  The layers of one worker
b_net:
        SAVE    r12, r14, r15
        sub     rsp, 16
        mov     rbx, [r15+OP.p]         ; the worker
        cmp     dword [net_broken], 0
        jne     .ret
        cmp     qword [rbx+PR.sock], -1
        jne     .there
        ; it was gone: again from the beginning
        push    r13
        push    r13
        call    net_connect
        test    eax, eax
        jz      .no_luck
        call    net_load_peer
.no_luck:
        pop     r13
        pop     r13
        test    eax, eax
        jz      .failed
.there:
        call    net_step
        mov     r12, rax                ; bytes of the message
        mov     r14d, edx               ; columns
        ; only remembered?
        cmp     r13, [plan_keep]
        jne     .wanted
        cmp     r13, [plan_end]
        je      .wanted
        lea     rax, [r15+OP_size]
        cmp     rax, r13
        jne     .wanted
        mov     rax, [net_msg]
        or      dword [rax+ST_.flags], SF_KEEP
.wanted:
        mov     edi, [rbx+PR.in]
        xor     esi, esi
        mov     ecx, r14d
        call    net_state
        lea     rdx, [rax+r12]
        mov     rdi, [rbx+PR.sock]
        mov     esi, NM_STEP
        call    net_head
        test    eax, eax
        jz      .broke
        mov     rdi, [rbx+PR.sock]
        mov     rsi, [net_msg]
        mov     rdx, r12
        call    net_put
        test    eax, eax
        jz      .broke
        mov     edi, [rbx+PR.in]
        mov     rsi, [rbx+PR.sock]
        xor     edx, edx
        mov     ecx, r14d
        call    net_state
        test    eax, eax
        jz      .broke
        ; the answer
        mov     rdi, [rbx+PR.sock]
        call    net_take
        cmp     eax, NM_FAIL
        je      .said
        cmp     eax, NM_STATE
        jne     .broke
        mov     r12, rdx                ; bytes of the answer
        cmp     r12, SR_size
        jb      .broke
        mov     rdi, [rbx+PR.sock]
        mov     rsi, rsp
        mov     edx, SR_size
        call    net_get
        test    eax, eax
        jz      .broke
        mov     rax, [net_msg]
        test    dword [rax+ST_.flags], SF_KEEP
        jz      .state
        cmp     r12, SR_size
        jne     .broke
        cmp     dword [rsp+SR.cols], 0
        jne     .broke
        jmp     .ret
.state:
        mov     eax, [rsp+SR.cols]
        cmp     eax, r14d
        ja      .broke
        test    eax, eax
        jz      .broke
        mov     r14d, eax
        mov     edi, [rbx+PR.out]
        xor     esi, esi
        mov     ecx, r14d
        call    net_state
        add     rax, SR_size
        cmp     rax, r12
        jne     .broke
        ; did it leave out the columns that need no scores?  Then the same here
        cmp     dword [ba_active], 0
        jne     .several
        cmp     r14d, [d_cols]
        je      .receive
        cmp     r14d, 1
        jne     .broke
        mov     eax, [d_pick]
        mov     [d_first], eax
        mov     dword [d_cols], 1
        jmp     .receive
.several:
        cmp     dword [rsp+SR.cropped], 0
        je      .same
        cmp     dword [ba_cropped], 0
        jne     .same
        push    r12
        lea     r12, [net_fake]
        call    batch_crop
        pop     r12
.same:
        cmp     r14d, [ba_cols]
        jne     .broke
.receive:
        mov     edi, [rbx+PR.out]
        mov     rsi, [rbx+PR.sock]
        mov     edx, 1
        mov     ecx, r14d
        call    net_state
        test    eax, eax
        jz      .broke
        jmp     .ret
.said:
        mov     rdi, [rbx+PR.sock]
        call    net_take_reason
        jmp     .failed
.broke:
        REASON  "the connection to it broke"
.failed:
        mov     dword [net_broken], 1
        ; the line says which one
        call    net_name_reason
        call    net_hang
.ret:
        add     rsp, 16
        RESTORE r12, r14, r15
        ret

net_name_reason:                        ; rbx = the worker: "HOST:PORT: " before the reason
        SAVE    r12, r13
        sub     rsp, 512
        mov     r12d, [net_why_n]
        lea     rsi, [net_why]
        mov     rdi, rsp
        mov     ecx, r12d
        rep     movsb
        lea     rdi, [rbx+PR.name]
        call    str_len
        mov     r13d, eax
        lea     rsi, [rbx+PR.name]
        lea     rdi, [net_why]
        mov     ecx, eax
        rep     movsb
        mov     ax, ': '
        stosw
        mov     eax, 500
        sub     eax, r13d
        cmp     r12d, eax
        cmova   r12d, eax
        mov     rsi, rsp
        mov     ecx, r12d
        rep     movsb
        lea     eax, [r12+r13+2]
        mov     [net_why_n], eax
        add     rsp, 512
        RESTORE r12, r13
        ret

; ---- when a worker is gone ----------------------------------------------------

net_forget:                             ; every text is forgotten: nobody knows any more what a worker holds
        SAVE    rbx, r12
        mov     r12, [region_now]
        lea     rbx, [regions]
        mov     eax, [regions_n]
.region:
        push    rax
        push    rax
        mov     rdi, rbx
        call    region_enter
        mov     dword [n_past], 0
        mov     dword [n_high], 0
        call    state_clear
        pop     rax
        pop     rax
        add     rbx, RG_size
        dec     eax
        jg      .region
        mov     rdi, r12
        call    region_enter
        RESTORE rbx, r12
        ret

net_seat:                               ; -> rax = the number of the reply that works, -1 = there is only one
        mov     rax, [seat_now]
        test    rax, rax
        jz      .alone
        lea     rcx, [seats]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, SEAT_size
        div     rcx
        ret
.alone:
        mov     rax, -1
        ret

net_fresh:                              ; a reply gets a text: what was lost before does not concern it
        call    net_seat
        test    rax, rax
        js      .ret
        lea     rcx, [lost_seats]
        mov     byte [rcx+rax], 0
.ret:
        ret

; After every batch of a reply: when a worker has failed, this ends it with an error
net_check:
        cmp     dword [peers_n], 0
        je      .ret
        cmp     dword [net_broken], 0
        jne     .broken
        call    net_seat
        test    rax, rax
        js      .ret
        lea     rcx, [lost_seats]
        cmp     byte [rcx+rax], 0
        je      .ret
        mov     byte [rcx+rax], 0
        jmp     .die
.broken:
        mov     dword [net_broken], 0
        call    net_forget
        lea     rdi, [lost_seats]
        mov     ecx, 64
        mov     al, 1
        rep     stosb
        call    net_fresh
.die:
        call    fail_begin
        PRINT   "a worker is gone, the reply ends here: "
        lea     rdi, [net_why]
        mov     esi, [net_why_n]
        call    out_str
        call    net_seat
        test    rax, rax
        js      fail_end                ; no server: the program ends
        lea     rcx, [net_escape]
        cmp     qword [rcx+rax*8], 0
        je      fail_end
        push    rax
        push    rax
        call    log_on                  ; (says it, as fail_end does)
        call    log_off
        pop     rax
        pop     rax
        lea     rcx, [net_escape]
        mov     rsp, [rcx+rax*8]
        mov     qword [rcx+rax*8], 0
        xor     ecx, ecx
        jmp     net_turn.back
.ret:
        ret

; turn_run for a reply of the server -> eax = what it says, ecx = 1; or ecx = 0: a worker is gone, err_text says it.
; (try cannot be used: what it remembers is one for all, and the replies take turns)
net_turn:
        SAVE    rbx, rbp, r12, r13, r14, r15
        call    net_seat
        test    rax, rax
        js      .plain
        lea     rcx, [net_escape]
        mov     [rcx+rax*8], rsp
.plain:
        mov     rax, [rq_text]
        mov     rdx, [rq_text+8]
        call    turn_run
        mov     ecx, 1
.back:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; ---- a model that is only in memory (a worker without the file) --------------

net_map_file:                           ; in place of plat_map_file, for gguf.asm: rdi = path -> rax, rdx
        cmp     dword [net_images_n], 0
        je      plat_map_file
        mov     eax, [gg_files]
        cmp     eax, [net_images_n]
        jae     .none
        shl     eax, 4
        lea     rcx, [net_images]
        mov     rdx, [rcx+rax+8]
        add     rdx, 4096               ; (no tensor ends so near its end that it is copied)
        mov     rax, [rcx+rax]
        ret
.none:
        xor     eax, eax
        ret

net_unmap:                              ; in place of plat_unmap, for gguf.asm: rdi, rsi
        cmp     dword [net_images_n], 0
        je      plat_unmap
        ret
