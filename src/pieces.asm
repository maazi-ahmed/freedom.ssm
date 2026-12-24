; ======================================================================
; pieces.asm - WordPiece (bert), Unigram (t5), RWKV and PLaMo tokenizers,
;              Unicode helpers and compact byte trie
; ======================================================================

TRIE_NODE_MAX   equ 0x00FFFF00          ; parent<<8 | byte must fit in 32 bits

struc PKT                               ; compact byte trie with hash-table edges
  .root         resd 256                ; child of root for each byte, 0 = none
  .edges        resq 1                  ; qword: low 32 = (parent<<8)|byte, high 32 = child
  .vals         resq 1                  ; dword per node: token id, -1 = none
  .mask         resd 1                  ; edge slots - 1 (power of 2)
  .n_nodes      resd 1                  ; next free node id (starts at 1)
  .max_nodes    resd 1                  ; capacity of .vals
  .n_edges      resd 1                  ; occupied slots in .edges
  .tmp          resd 1                  ; 1 while backed by plat_alloc
endstruc

section .mbss
        alignb  8
pk_trie         resb PKT_size           ; main token trie (WPM, UGM, RWKV)

section CODE

; ---- Unicode helpers (tables in unicode.inc) -------------------------

; edi = code point -> eax = 1 if control (Cc, Cf, Co, Cs), else 0
uni_is_ctrl:
        lea     rdx, [uni_ctrl]
        xor     eax, eax
        mov     ecx, UNI_CTRL
.next:
        cmp     edi, [rdx]
        jb      .no
        cmp     edi, [rdx+4]
        jbe     .yes
        add     rdx, 8
        dec     ecx
        jnz     .next
.no:
        ret
.yes:
        mov     eax, 1
        ret

; edi = code point -> eax = lowercase code point (U+0130 -> 'i', as in upstream)
uni_tolower:
        cmp     edi, 128
        jae     .wide
        lea     ecx, [rdi-'A']
        mov     eax, edi
        cmp     ecx, 26
        jae     .ret
        add     eax, 32
.ret:
        ret
.wide:
        lea     rdx, [uni_lower]
        xor     eax, eax
        mov     ecx, UNI_LOWER
        SAVE    rbx
.half:
        cmp     eax, ecx
        jae     .same
        lea     ebx, [rax+rcx]
        shr     ebx, 1
        mov     r8, [rdx+rbx*8]
        mov     r9d, r8d
        and     r9d, 0x3FFFF            ; start
        cmp     edi, r9d
        jb      .left
        mov     r10d, r8d
        shr     r10d, 18
        and     r10d, 0x7F              ; count
        mov     r11d, r8d
        shr     r11d, 25
        and     r11d, 1                 ; step - 1 (0 -> step 1, 1 -> step 2)
        push    rcx
        mov     ecx, r11d
        dec     r10d
        shl     r10d, cl
        add     r10d, r9d               ; last = start + (count-1)*step
        pop     rcx
        cmp     edi, r10d
        ja      .right
        mov     eax, edi
        sub     eax, r9d
        test    r11d, r11d
        jz      .hit
        test    eax, 1
        jnz     .same                   ; odd offset in a step-2 run
.hit:
        sar     r8, 26                  ; signed delta
        lea     eax, [rdi+r8]
        RESTORE rbx
        ret
.left:
        mov     ecx, ebx
        jmp     .half
.right:
        lea     eax, [rbx+1]
        jmp     .half
.same:
        mov     eax, edi
        RESTORE rbx
        ret

; edi = code point -> eax = canonical combining class (0..255)
uni_ccc_of:
        cmp     edi, 0x300
        jae     .search
        xor     eax, eax
        ret
.search:
        lea     rdx, [uni_ccc]
        xor     eax, eax
        mov     ecx, UNI_CCC
        SAVE    rbx
.half:
        cmp     eax, ecx
        jae     .zero
        lea     ebx, [rax+rcx]
        shr     ebx, 1
        mov     r8d, [rdx+rbx*4]
        mov     r9d, r8d
        and     r9d, 0x3FFFF            ; start
        cmp     edi, r9d
        jb      .left
        mov     r10d, r8d
        shr     r10d, 18
        and     r10d, 0x3F              ; count - 1
        add     r10d, r9d               ; last
        cmp     edi, r10d
        ja      .right
        mov     eax, r8d
        shr     eax, 24
        RESTORE rbx
        ret
.left:
        mov     ecx, ebx
        jmp     .half
.right:
        lea     eax, [rbx+1]
        jmp     .half
.zero:
        xor     eax, eax
        RESTORE rbx
        ret

; edi = code point, esi = 1 to skip NO_NFD entries -> eax = first, edx = second (0 = none),
; ecx = 1 if found in dec1/dec2 (Hangul not handled here), else 0
uni_dec_lookup:
        SAVE    rbx
        ; search uni_dec1
        lea     r8, [uni_dec1]
        xor     eax, eax
        mov     ecx, UNI_DEC1
.h1:
        cmp     eax, ecx
        jae     .try2
        lea     ebx, [rax+rcx]
        shr     ebx, 1
        mov     r9d, [r8+rbx*8]
        cmp     edi, r9d
        jb      .l1
        ja      .r1
        mov     eax, [r8+rbx*8+4]
        xor     edx, edx
        mov     ecx, 1
        RESTORE rbx
        ret
.l1:
        mov     ecx, ebx
        jmp     .h1
.r1:
        lea     eax, [rbx+1]
        jmp     .h1
.try2:
        lea     r8, [uni_dec2]
        xor     eax, eax
        mov     ecx, UNI_DEC2
.h2:
        cmp     eax, ecx
        jae     .none
        lea     ebx, [rax+rcx]
        shr     ebx, 1
        mov     r9, [r8+rbx*8]
        mov     r10d, r9d
        and     r10d, 0x1FFFF
        cmp     edi, r10d
        jb      .l2
        ja      .r2
        test    esi, esi
        jz      .ok2
        bt      r9, 52                  ; NO_NFD bit
        jc      .none
.ok2:
        mov     rax, r9
        shr     rax, 17
        and     eax, 0x1FFFF
        mov     rdx, r9
        shr     rdx, 34
        and     edx, 0x1FFFF
        mov     ecx, 1
        RESTORE rbx
        ret
.l2:
        mov     ecx, ebx
        jmp     .h2
.r2:
        lea     eax, [rbx+1]
        jmp     .h2
.none:
        mov     eax, edi
        xor     edx, edx
        xor     ecx, ecx
        RESTORE rbx
        ret

; edi = code point -> eax = base code point of NFD decomposition (matches upstream unicode_ranges_nfd)
uni_nfd_base:
        cmp     edi, 0xC0
        jae     .go
        mov     eax, edi
        ret
.go:
        SAVE    rbx
        mov     ebx, edi
.loop:
        lea     eax, [rbx-0xAC00]
        cmp     eax, 11172
        jae     .table
        xor     edx, edx
        mov     ecx, 588
        div     ecx
        add     eax, 0x1100
        RESTORE rbx
        ret
.table:
        mov     edi, ebx
        mov     esi, 1                  ; skip Unicode 16.0 NO_NFD entries
        call    uni_dec_lookup
        test    ecx, ecx
        jz      .done
        mov     ebx, eax
        jmp     .loop
.done:
        mov     eax, ebx
        RESTORE rbx
        ret

; ---- compact byte trie -----------------------------------------------

; rdi = TR*, esi = initial edge slots (power of 2), edx = initial node cap
trie_init:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        mov     r12d, esi
        mov     r13d, edx
        mov     rdi, rbx
        mov     ecx, PKT_size
        xor     eax, eax
        rep     stosb
        mov     dword [rbx+PKT.n_nodes], 1
        mov     dword [rbx+PKT.tmp], 1
        lea     eax, [r12d-1]
        mov     [rbx+PKT.mask], eax
        mov     [rbx+PKT.max_nodes], r13d
        mov     edi, r12d
        shl     rdi, 3
        call    plat_alloc
        mov     [rbx+PKT.edges], rax
        mov     rdi, rax
        mov     ecx, r12d
        shl     rcx, 1
        xor     eax, eax
        rep     stosd
        mov     edi, r13d
        shl     rdi, 2
        call    plat_alloc
        mov     [rbx+PKT.vals], rax
        mov     rdi, rax
        mov     ecx, r13d
        mov     eax, -1
        rep     stosd
        RESTORE rbx, r12, r13
        ret

; Hash a 32-bit edge key (parent<<8 | byte) -> eax
%macro TRIE_HASH 1
        mov     eax, %1
        xor     eax, 0x9E3779B9
        imul    eax, eax, 0x85EBCA6B
        mov     ecx, eax
        shr     ecx, 13
        xor     eax, ecx
        imul    eax, eax, 0xC2B2AE35
        mov     ecx, eax
        shr     ecx, 16
        xor     eax, ecx
%endmacro

; rdi = TR* -> doubles edge table
trie_grow_edges:
        SAVE    rbx, r12, r13, r14, r15
        mov     rbx, rdi
        mov     r12d, [rbx+PKT.mask]
        inc     r12d                    ; old cap
        mov     r13d, r12d
        add     r13d, r13d              ; new cap
        test    r13d, r13d
        jz      kv_array.bad
        mov     r14, [rbx+PKT.edges]     ; old table
        mov     edi, r13d
        shl     rdi, 3
        call    plat_alloc
        mov     r15, rax                ; new table
        mov     rdi, rax
        mov     ecx, r13d
        shl     rcx, 1
        xor     eax, eax
        rep     stosd
        dec     r13d                    ; new mask
        xor     r8d, r8d
.rehash:
        cmp     r8d, r12d
        jae     .done
        mov     rdx, [r14+r8*8]
        test    edx, edx
        jz      .next
        TRIE_HASH edx
.probe:
        and     eax, r13d
        cmp     dword [r15+rax*8], 0
        je      .put
        inc     eax
        jmp     .probe
.put:
        mov     [r15+rax*8], rdx
.next:
        inc     r8d
        jmp     .rehash
.done:
        mov     rdi, r14
        call    plat_free
        mov     [rbx+PKT.edges], r15
        mov     [rbx+PKT.mask], r13d
        RESTORE rbx, r12, r13, r14, r15
        ret

; rdi = TR* -> doubles node value array
trie_grow_nodes:
        SAVE    rbx, r12, r13, r14
        mov     rbx, rdi
        mov     r12d, [rbx+PKT.max_nodes]
        mov     r13d, r12d
        add     r13d, r13d
        cmp     r13d, TRIE_NODE_MAX
        jbe     .ok
        mov     r13d, TRIE_NODE_MAX
        cmp     r13d, r12d
        jbe     kv_array.bad
.ok:
        mov     edi, r13d
        shl     rdi, 2
        call    plat_alloc
        mov     r14, rax
        mov     rdi, rax
        mov     rsi, [rbx+PKT.vals]
        mov     ecx, r12d
        rep     movsd
        mov     ecx, r13d
        sub     ecx, r12d
        mov     eax, -1
        rep     stosd
        mov     rdi, [rbx+PKT.vals]
        call    plat_free
        mov     [rbx+PKT.vals], r14
        mov     [rbx+PKT.max_nodes], r13d
        RESTORE rbx, r12, r13, r14
        ret

; rdi = TR*, rsi = bytes, edx = len, ecx = token id
trie_insert:
        test    edx, edx
        jz      .ret_empty
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13d, edx
        mov     r14d, ecx
        xor     r15d, r15d              ; current node (0 = root)
        xor     ebp, ebp                ; byte index
.byte:
        movzx   r9d, byte [r12+rbp]
        test    r15d, r15d
        jnz     .inner
        mov     eax, [rbx+PKT.root+r9*4]
        test    eax, eax
        jnz     .adv
        call    .new_node
        mov     [rbx+PKT.root+r9*4], eax
        jmp     .adv
.inner:
        mov     r8d, r15d
        shl     r8d, 8
        or      r8d, r9d                ; edge key = (parent<<8)|byte
        TRIE_HASH r8d
        mov     r10, [rbx+PKT.edges]
        mov     r11d, [rbx+PKT.mask]
.probe:
        and     eax, r11d
        mov     rdx, [r10+rax*8]
        test    edx, edx
        jz      .miss
        cmp     edx, r8d
        jne     .pnext
        shr     rdx, 32
        mov     eax, edx
        jmp     .adv
.pnext:
        inc     eax
        jmp     .probe
.miss:
        ; grow edges if load > 62.5%
        mov     ecx, [rbx+PKT.n_edges]
        inc     ecx
        imul    ecx, ecx, 8
        lea     edx, [r11d+1]
        imul    edx, edx, 5
        cmp     ecx, edx
        jbe     .no_grow
        push    r8
        mov     rdi, rbx
        call    trie_grow_edges
        pop     r8
        TRIE_HASH r8d
        mov     r10, [rbx+PKT.edges]
        mov     r11d, [rbx+PKT.mask]
.reprobe:
        and     eax, r11d
        cmp     dword [r10+rax*8], 0
        je      .no_grow
        inc     eax
        jmp     .reprobe
.no_grow:
        push    rax
        push    r8
        call    .new_node
        pop     r8
        pop     rcx
        mov     rdx, rax
        shl     rdx, 32
        or      rdx, r8
        mov     r10, [rbx+PKT.edges]
        mov     [r10+rcx*8], rdx
        inc     dword [rbx+PKT.n_edges]
.adv:
        mov     r15d, eax
        inc     ebp
        cmp     ebp, r13d
        jb      .byte
        mov     rax, [rbx+PKT.vals]
        mov     [rax+r15*4], r14d
        RESTORE rbx, rbp, r12, r13, r14, r15
.ret_empty:
        ret
.new_node:
        mov     eax, [rbx+PKT.n_nodes]
        cmp     eax, TRIE_NODE_MAX
        jae     kv_array.bad
        cmp     eax, [rbx+PKT.max_nodes]
        jb      .have_node
        push    rax
        mov     rdi, rbx
        call    trie_grow_nodes
        pop     rax
.have_node:
        inc     dword [rbx+PKT.n_nodes]
        ret

; rdi = TR* -> moves temp plat_alloc buffers into mem_alloc and frees temp
trie_finish:
        SAVE    rbx, r12, r13
        mov     rbx, rdi
        cmp     dword [rbx+PKT.tmp], 0
        je      .ret
        mov     r12d, [rbx+PKT.mask]
        inc     r12d                    ; edge slots
        mov     edi, r12d
        shl     rdi, 3
        call    mem_alloc
        mov     r13, rax
        mov     rdi, rax
        mov     rsi, [rbx+PKT.edges]
        mov     ecx, r12d
        shl     rcx, 1
        rep     movsd
        mov     rdi, [rbx+PKT.edges]
        call    plat_free
        mov     [rbx+PKT.edges], r13

        mov     r12d, [rbx+PKT.n_nodes]
        mov     edi, r12d
        shl     rdi, 2
        call    mem_alloc
        mov     r13, rax
        mov     rdi, rax
        mov     rsi, [rbx+PKT.vals]
        mov     ecx, r12d
        rep     movsd
        mov     rdi, [rbx+PKT.vals]
        call    plat_free
        mov     [rbx+PKT.vals], r13
        mov     [rbx+PKT.max_nodes], r12d
        mov     dword [rbx+PKT.tmp], 0
.ret:
        RESTORE rbx, r12, r13
        ret

; rdi = TR*, esi = current node, edx = byte -> eax = next node (0 = none)
; Preserves rdi, rsi, rdx, r8-r11 except r8-r11 clobbered? Preserves rbx,rbp,r12-r15,rdi,rsi.
trie_step:
        and     edx, 0xFF
        test    esi, esi
        jnz     .inner
        mov     eax, [rdi+PKT.root+rdx*4]
        ret
.inner:
        mov     r8d, esi
        shl     r8d, 8
        or      r8d, edx
        TRIE_HASH r8d
        mov     r9, [rdi+PKT.edges]
        mov     r10d, [rdi+PKT.mask]
.probe:
        and     eax, r10d
        mov     r11, [r9+rax*8]
        test    r11d, r11d
        jz      .none
        cmp     r11d, r8d
        jne     .next
        shr     r11, 32
        mov     eax, r11d
        ret
.next:
        inc     eax
        jmp     .probe
.none:
        xor     eax, eax
        ret

; rdi = TR*, rsi = text, edx = len -> eax = longest match token id (-1 = none), edx = matched length
trie_longest:
        SAVE    rbx, r12, r13, r14, r15
        mov     r12, rsi
        mov     r13d, edx
        mov     r14, -1                 ; best token
        xor     r15d, r15d              ; best len
        xor     esi, esi                ; node
        xor     ebx, ebx                ; offset
.step:
        cmp     ebx, r13d
        jae     .done
        movzx   edx, byte [r12+rbx]
        call    trie_step
        test    eax, eax
        jz      .done
        mov     esi, eax
        inc     ebx
        mov     rcx, [rdi+PKT.vals]
        mov     eax, [rcx+rsi*4]
        test    eax, eax
        js      .step
        mov     r14d, eax
        mov     r15d, ebx
        jmp     .step
.done:
        mov     eax, r14d
        mov     edx, r15d
        RESTORE rbx, r12, r13, r14, r15
        ret

; ---- loading for the new vocab kinds ---------------------------------

pieces_load:
        SAVE    rbx, r12
        mov     eax, [vt_kind]
        cmp     eax, VK_WPM
        je      .wpm
        RESTORE rbx, r12
        ret
.wpm:
        ; size initial edge table from total vocab tokens
        mov     eax, [vt_n]
        mov     esi, 1024
.grow:
        add     esi, esi
        lea     ecx, [rax*4]
        cmp     esi, ecx
        jb      .grow
        cmp     esi, 1 << 22
        jbe     .cap_ok
        mov     esi, 1 << 22
.cap_ok:
        lea     rdi, [pk_trie]
        mov     edx, esi
        shr     edx, 1
        call    trie_init
        xor     ebx, ebx
.tok:
        cmp     ebx, [vt_n]
        jae     .done
        lea     rdi, [pk_trie]
        mov     rax, [vt_ptr]
        mov     rsi, [rax+rbx*8]
        mov     rax, [vt_len]
        mov     edx, [rax+rbx*4]
        mov     ecx, ebx
        call    trie_insert
        inc     ebx
        jmp     .tok
.done:
        lea     rdi, [pk_trie]
        call    trie_finish
        RESTORE rbx, r12
        ret

; ---- WordPiece (bert) encoder ----------------------------------------

; edi = code point -> eax = 1 if Chinese char (matches upstream's 0x2B920 bound)
wpm_is_chinese:
        lea     eax, [rdi-0x4E00]
        cmp     eax, 0x9FFF-0x4E00+1
        jb      .yes
        lea     eax, [rdi-0x3400]
        cmp     eax, 0x4DBF-0x3400+1
        jb      .yes
        lea     eax, [rdi-0x20000]
        cmp     eax, 0x2A6DF-0x20000+1
        jb      .yes
        lea     eax, [rdi-0x2A700]
        cmp     eax, 0x2B73F-0x2A700+1
        jb      .yes
        lea     eax, [rdi-0x2B740]
        cmp     eax, 0x2B81F-0x2B740+1
        jb      .yes
        lea     eax, [rdi-0x2B920]
        cmp     eax, 0x2CEAF-0x2B920+1
        jb      .yes
        lea     eax, [rdi-0xF900]
        cmp     eax, 0xFAFF-0xF900+1
        jb      .yes
        lea     eax, [rdi-0x2F800]
        cmp     eax, 0x2FA1F-0x2F800+1
        jb      .yes
        xor     eax, eax
        ret
.yes:
        mov     eax, 1
        ret

; WordPiece: rdi = text, esi = bytes
; Emits tokens via tok_emit.
wpm_encode:
        test    esi, esi
        jz      .empty
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        ; scratch word buffer: up to 4*len + 16 bytes (leading U+2581 + UTF-8 expansion)
        lea     rdi, [r13*4+64]
        call    plat_alloc
        mov     rbp, rax                ; word buffer (starts with U+2581 at [rbp..rbp+3])
        mov     word [rbp], 0x96E2
        mov     byte [rbp+2], 0x81
        lea     r14, [rbp+3]            ; write cursor inside current word
        lea     r15, [r12+r13]          ; end of input
        mov     rsi, r12
.char:
        cmp     rsi, r15
        jae     .eof
        mov     rdx, r15
        call    utf8_next
        mov     ebx, eax                ; code point
        cmp     dword [norm_strip], 0
        je      .no_nfd
        push    rsi
        mov     edi, ebx
        call    uni_nfd_base
        pop     rsi
        mov     ebx, eax
.no_nfd:
        ; flags of (possibly NFD-base) code point
        cmp     ebx, 128
        jae     .wide_cls
        lea     rdx, [ascii_class]
        movzx   r12d, byte [rdx+rbx]
        shl     r12d, 24
        jmp     .have_cls
.wide_cls:
        mov     edi, ebx
        call    char_class
        mov     r12d, eax
.have_cls:
        test    r12d, UC_Z << 24
        jz      .not_ws
        call    .flush_word
        jmp     .char
.not_ws:
        test    ebx, ebx
        jz      .char
        cmp     ebx, 0xFFFD
        je      .char
        push    rsi
        mov     edi, ebx
        call    uni_is_ctrl
        pop     rsi
        test    eax, eax
        jnz     .char
        cmp     dword [norm_strip], 0
        je      .keep
        test    r12d, UC_M << 24
        jnz     .char
.keep:
        mov     eax, ebx
        cmp     dword [norm_lower], 0
        je      .no_lo
        push    rsi
        mov     edi, ebx
        call    uni_tolower
        pop     rsi
.no_lo:
        ; check single-char word: punctuation, ASCII symbol (< 0x7F), or Chinese char
        mov     r13d, eax               ; output code point
        test    r12d, UC_P << 24
        jnz     .single
        cmp     ebx, 0x7F
        jae     .not_asym
        test    r12d, UC_S << 24
        jnz     .single
.not_asym:
        mov     edi, ebx
        call    wpm_is_chinese
        test    eax, eax
        jnz     .single
        ; append to current word
        mov     rdi, r14
        mov     eax, r13d
        call    utf8_put
        mov     r14, rdi
        jmp     .char
.single:
        call    .flush_word
        mov     rdi, r14
        mov     eax, r13d
        call    utf8_put
        mov     r14, rdi
        call    .flush_word
        jmp     .char
.eof:
        call    .flush_word
        mov     rdi, rbp
        call    plat_free
        RESTORE rbx, rbp, r12, r13, r14, r15
.empty:
        ret

.flush_word:
        lea     rax, [rbp+3]
        cmp     r14, rax
        je      .fw_ret
        SAVE    rbx, rsi, r12, r13, r15
        mov     r12, rbp                ; word1 = U+2581 + word
        mov     r13, r14
        sub     r13, rbp                ; total bytes of word1
        mov     ebx, [tk_cnt]           ; saved token count in case word fails
        xor     r15d, r15d              ; offset in word1
.piece:
        cmp     r15d, r13d
        jae     .fw_done
        lea     rdi, [pk_trie]
        lea     rsi, [r12+r15]
        mov     edx, r13d
        sub     edx, r15d
        call    trie_longest
        test    edx, edx
        jz      .fw_unk
        add     r15d, edx
        mov     edi, eax
        call    tok_emit
        jmp     .piece
.fw_unk:
        mov     [tk_cnt], ebx           ; discard partial tokens for this word
        mov     edi, [tok_unk]
        test    edi, edi
        js      .fw_done
        call    tok_emit
.fw_done:
        RESTORE rbx, rsi, r12, r13, r15
        lea     r14, [rbp+3]
.fw_ret:
        ret
