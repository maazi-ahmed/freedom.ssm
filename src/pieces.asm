; ======================================================================
; pieces.asm - WordPiece (bert), Unigram (t5), RWKV and PLaMo tokenizers,
;              Unicode helpers and compact byte trie
; ======================================================================

TT_UNUSED       equ 5

PK_COMP_CAP     equ 2048                ; hash table slots for NFC composition (961 entries)
PK_COMP_MASK    equ PK_COMP_CAP - 1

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
ugm_user_trie   resb PKT_size           ; user-defined token trie (UGM)
ugm_xcda        resq 1                  ; XCDA dword array in model file, or 0
ugm_repl        resq 1                  ; NUL-terminated replacement strings in model file
ugm_unk_score   resq 1                  ; double: float(min_score - 10.0f)
ugm_xcda_n      resd 1                  ; number of u32 entries in XCDA array
ugm_repl_n      resd 1                  ; bytes in replacement strings blob
ugm_has_byte_fb resd 1                  ; 1 if vocab has all 256 TT_BYTE tokens
        alignb  4
ugm_min_f       resd 1
plamo_sc        resq 1                  ; i32 array: round(score*1e4) or INVALID_SCORE
plamo_bytes     resd 256                ; token id for each <0xXX> byte token, -1 = none

PLAMO_INVALID   equ -20000000
PLAMO_UNKNOWN   equ -10000000

section .rdata
        align   8, db 0
d_neg_dbl_max   dq 0xFFEFFFFFFFFFFFFF
d_plamo_inf     dq 0x1000000000000000   ; 1LL << 60
d_plamo_scale   dq 10000.0
d_half          dq 0.5
f_ten           dd 10.0
f_flt_max       dd 0x7F7FFFFF
utf8_lens       db 1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4
utf8_fffd       db 0xEF, 0xBF, 0xBD
plamo_pfx       dd '<','|','p','l','a','m','o',':'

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

; ---- NFC normalization (for UGM normalizer.nfc) ----------------------

; Builds a 2048-slot hash table of canonical compositions from uni_dec2.
; Slot: qword = ((a<<17)|b) + 1 (0 = empty) in low 35.. -> better: 16 bytes/slot or
; pack (a:17 | b:17 | c:17 | used:1) into one qword!
; -> rax = allocated table (caller must plat_free)
uni_comp_build:
        SAVE    rbx, r12, r13, r14
        mov     rdi, PK_COMP_CAP * 8
        call    plat_alloc
        mov     r12, rax
        mov     rdi, rax
        mov     ecx, PK_COMP_CAP * 2
        xor     eax, eax
        rep     stosd
        lea     r13, [uni_dec2]
        xor     ebx, ebx
.next:
        cmp     ebx, UNI_DEC2
        jae     .done
        mov     r8, [r13+rbx*8]
        bt      r8, 51                  ; exclusion bit
        jc      .skip
        mov     r9, r8
        and     r9d, 0x1FFFF            ; c
        mov     r10, r8
        shr     r10, 17
        and     r10d, 0x1FFFF           ; a
        mov     r11, r8
        shr     r11, 34
        and     r11d, 0x1FFFF           ; b
        mov     rax, r10
        shl     rax, 17
        or      rax, r11                ; key = (a<<17)|b
        mov     ecx, 0x9E3779B9
        imul    rcx, rax
        shr     rcx, 21
        mov     rdx, r9
        shl     rdx, 34
        or      rdx, rax
        bts     rdx, 51                 ; used bit
.probe:
        and     ecx, PK_COMP_MASK
        cmp     qword [r12+rcx*8], 0
        je      .put
        inc     ecx
        jmp     .probe
.put:
        mov     [r12+rcx*8], rdx
.skip:
        inc     ebx
        jmp     .next
.done:
        mov     rax, r12
        RESTORE rbx, r12, r13, r14
        ret

; edi = first, esi = second, rdx = comp_tab -> eax = composite, 0 = none
uni_compose:
        ; Hangul L + V -> LV
        lea     eax, [rdi-0x1100]
        cmp     eax, 19
        jae     .try_lvt
        lea     ecx, [rsi-0x1161]
        cmp     ecx, 21
        jae     .try_lvt
        imul    eax, eax, 21
        add     eax, ecx
        imul    eax, eax, 28
        add     eax, 0xAC00
        ret
.try_lvt:
        ; Hangul LV + T -> LVT
        lea     eax, [rdi-0xAC00]
        cmp     eax, 11172
        jae     .table
        push    rdx
        xor     edx, edx
        mov     ecx, 28
        div     ecx
        test    edx, edx
        pop     rdx
        jnz     .table
        lea     eax, [rsi-0x11A8]
        cmp     eax, 27
        jae     .table
        lea     eax, [rdi+rsi-0x11A7]
        ret
.table:
        cmp     edi, 0x20000
        jae     .none
        cmp     esi, 0x20000
        jae     .none
        mov     r8d, edi
        shl     r8, 17
        or      r8, rsi                 ; key (34 bits)
        mov     ecx, 0x9E3779B9
        imul    rcx, r8
        shr     rcx, 21
        mov     r9, (1 << 34) - 1
.probe:
        and     ecx, PK_COMP_MASK
        mov     rax, [rdx+rcx*8]
        test    rax, rax
        jz      .none
        mov     r10, rax
        and     r10, r9
        cmp     r10, r8
        jne     .next
        shr     rax, 34
        and     eax, 0x1FFFF
        ret
.next:
        inc     ecx
        jmp     .probe
.none:
        xor     eax, eax
        ret

; NFC-normalizes UTF-8 bytes into a newly plat_alloc'd buffer.
; rdi = text, esi = bytes -> rax = normalized UTF-8 buf (caller plat_free's), edx = len
uni_nfc_utf8:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        ; max expansion of canonical decomposition is at most 4x codepoints (Hangul=3, others<=4)
        lea     r14, [r13*4+64]         ; capacity in codepoints
        mov     rdi, r14
        shl     rdi, 2
        call    plat_alloc
        mov     rbx, rax                ; decomposed codepoints (u32)
        xor     ebp, ebp                ; decomposed length
        sub     rsp, 256                ; pending stack (up to 64 codepoints)
        lea     r15, [r12+r13]          ; end of input
        mov     rsi, r12
.dec_char:
        cmp     rsi, r15
        jae     .dec_done
        mov     rdx, r15
        call    utf8_next
        ; iterative canonical decomposition using stack at rsp (r12 = pending count)
        push    rsi
        mov     [rsp+8], eax
        mov     r12d, 1
.pend:
        test    r12d, r12d
        jz      .pend_done
        dec     r12d
        mov     edi, [rsp+8+r12*4]
        ; Hangul?
        lea     eax, [rdi-0xAC00]
        cmp     eax, 11172
        jae     .not_hangul
        xor     edx, edx
        mov     ecx, 588
        div     ecx                     ; eax = L, edx = rem
        add     eax, 0x1100
        mov     r8d, eax
        mov     eax, edx
        xor     edx, edx
        mov     ecx, 28
        div     ecx                     ; eax = V, edx = T
        add     eax, 0x1161
        mov     r9d, eax
        mov     r10d, edx
        call    .ensure3
        mov     [rbx+rbp*4], r8d
        inc     ebp
        mov     [rbx+rbp*4], r9d
        inc     ebp
        test    r10d, r10d
        jz      .pend
        lea     eax, [r10+0x11A7]
        mov     [rbx+rbp*4], eax
        inc     ebp
        jmp     .pend
.not_hangul:
        mov     esi, 0                  ; include Unicode 16.0 entries for NFC
        call    uni_dec_lookup
        test    ecx, ecx
        jz      .emit_cp
        ; push second (if nonzero), then first (guarded against deep malicious stack)
        test    edx, edx
        jz      .only_first
        cmp     r12d, 60
        jae     .emit_cp
        mov     [rsp+8+r12*4], edx
        inc     r12d
.only_first:
        cmp     r12d, 60
        jae     .emit_cp
        mov     [rsp+8+r12*4], eax
        inc     r12d
        jmp     .pend
.emit_cp:
        call    .ensure3
        mov     [rbx+rbp*4], eax
        inc     ebp
        jmp     .pend
.pend_done:
        pop     rsi
        jmp     .dec_char
.ensure3:                               ; preserves rax, r8-r10
        SAVE    rax
        lea     rax, [rbp+4]
        cmp     rax, r14
        jbe     .ens_ok
        SAVE    r8, r9, r10
        mov     r9, r14
        add     r14, r14
        mov     rdi, r14
        shl     rdi, 2
        call    plat_alloc
        mov     r10, rax
        mov     rdi, rax
        mov     rsi, rbx
        mov     rcx, rbp
        rep     movsd
        mov     rdi, rbx
        call    plat_free
        mov     rbx, r10
        RESTORE r8, r9, r10
.ens_ok:
        RESTORE rax
        ret
.dec_done:
        add     rsp, 256
        ; stable-sort each combining-mark run by CCC (insertion sort)
        ; r12 = ccc array (1 byte per codepoint, only for non-empty)
        mov     edi, ebp
        inc     rdi
        call    plat_alloc
        mov     r12, rax
        xor     r13d, r13d
.ccc_fill:
        cmp     r13d, ebp
        jae     .ccc_done
        mov     edi, [rbx+r13*4]
        call    uni_ccc_of
        mov     [r12+r13], al
        inc     r13d
        jmp     .ccc_fill
.ccc_done:
        xor     r13d, r13d
.run_scan:
        cmp     r13d, ebp
        jae     .sorted
        cmp     byte [r12+r13], 0
        jne     .run_start
        inc     r13d
        jmp     .run_scan
.run_start:
        mov     r14d, r13d              ; begin
.run_end:
        inc     r13d
        cmp     r13d, ebp
        jae     .run_sort
        cmp     byte [r12+r13], 0
        jne     .run_end
.run_sort:
        ; insertion sort [r14 .. r13) by byte [r12+idx]
        lea     esi, [r14+1]
.is_outer:
        cmp     esi, r13d
        jae     .run_scan
        mov     r8d, [rbx+rsi*4]        ; key cp
        movzx   r9d, byte [r12+rsi]     ; key ccc
        mov     edi, esi
.is_inner:
        cmp     edi, r14d
        jbe     .is_place
        movzx   eax, byte [r12+rdi-1]
        cmp     eax, r9d
        jbe     .is_place
        mov     [r12+rdi], al
        mov     eax, [rbx+rdi*4-4]
        mov     [rbx+rdi*4], eax
        dec     edi
        jmp     .is_inner
.is_place:
        mov     [rbx+rdi*4], r8d
        mov     [r12+rdi], r9b
        inc     esi
        jmp     .is_outer
.sorted:
        ; canonical composition in-place into rbx[0..r15)
        call    uni_comp_build
        mov     r13, rax                ; comp_tab
        xor     r15d, r15d              ; result len
        xor     r14d, r14d              ; starter index
        xor     r8d, r8d                ; previous_class
        xor     ecx, ecx                ; i
.comp:
        cmp     ecx, ebp
        jae     .comp_done
        mov     r9d, [rbx+rcx*4]        ; cpt
        movzx   r10d, byte [r12+rcx]    ; current_class
        test    r15d, r15d
        jz      .no_comp
        test    r8d, r8d
        jz      .try_comp
        cmp     r8d, r10d
        jae     .no_comp
.try_comp:
        SAVE    rcx, r8, r9, r10
        mov     edi, [rbx+r14*4]
        mov     esi, r9d
        mov     rdx, r13
        call    uni_compose
        RESTORE rcx, r8, r9, r10
        test    eax, eax
        jz      .no_comp
        mov     [rbx+r14*4], eax
        jmp     .comp_next
.no_comp:
        test    r10d, r10d
        jnz     .push_cp
        mov     r14d, r15d
.push_cp:
        mov     [rbx+r15*4], r9d
        inc     r15d
        mov     r8d, r10d
.comp_next:
        inc     ecx
        jmp     .comp
.comp_done:
        mov     rdi, r13
        call    plat_free
        mov     rdi, r12
        call    plat_free
        ; encode rbx[0..r15) to UTF-8
        lea     rdi, [r15*4+16]
        call    plat_alloc
        mov     r12, rax
        mov     rdi, rax
        xor     ecx, ecx
.enc:
        cmp     ecx, r15d
        jae     .enc_done
        mov     eax, [rbx+rcx*4]
        push    rcx
        call    utf8_put
        pop     rcx
        inc     ecx
        jmp     .enc
.enc_done:
        mov     r13, rdi
        sub     r13, r12                ; save length across plat_free
        mov     rdi, rbx
        call    plat_free
        mov     rax, r12
        mov     rdx, r13
        RESTORE rbx, rbp, r12, r13, r14, r15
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
        cmp     eax, VK_UGM
        je      .ugm
        cmp     eax, VK_RWKV
        je      .rwkv
        cmp     eax, VK_PLAMO2
        je      .plamo
        cmp     eax, VK_PLAMO3
        je      .plamo
        RESTORE rbx, r12
        ret
.ugm:
        call    ugm_load
        RESTORE rbx, r12
        ret
.rwkv:
        call    rwkv_load
        RESTORE rbx, r12
        ret
.plamo:
        call    plamo_load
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

; ---- Unigram (t5) loader and encoder ---------------------------------

ugm_load:
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     eax, eax
        mov     [ugm_xcda], rax
        mov     [ugm_repl], rax
        mov     [ugm_xcda_n], eax
        mov     [ugm_repl_n], eax
        mov     [ugm_has_byte_fb], eax
        mov     eax, [f_flt_max]
        mov     [ugm_min_f], eax
        lea     rdi, [ugm_user_trie]
        mov     ecx, PKT_size
        xor     eax, eax
        rep     stosb

        ; requires tokenizer.ggml.scores
        cmp     qword [vt_score], 0
        je      kv_array.bad

        ; load optional precompiled_charsmap (u8 or i8 array)
        LSTR    rdi, esi, "tokenizer.ggml.precompiled_charsmap"
        call    kv_find
        test    rax, rax
        jz      .no_cm
        cmp     dword [rax+KV.type], GV_ARR
        jne     kv_array.bad
        mov     rcx, [rax+KV.val]
        mov     edx, [rcx]
        cmp     edx, GV_U8
        je      .cm_type_ok
        cmp     edx, GV_I8
        jne     kv_array.bad
.cm_type_ok:
        mov     rdx, [rcx+4]            ; total bytes
        add     rcx, 12                 ; data ptr
        cmp     rdx, 4
        jb      .bad_cm
        mov     eax, [rcx]              ; xcda_blob_size
        lea     r8, [rax+4]
        cmp     r8, rdx
        jae     .bad_cm                 ; must leave room for replacement strings
        lea     r9, [rcx+4]
        mov     [ugm_xcda], r9
        shr     eax, 2
        mov     [ugm_xcda_n], eax
        lea     r9, [rcx+r8]
        mov     [ugm_repl], r9
        sub     rdx, r8
        mov     [ugm_repl_n], edx
.no_cm:
        ; size tries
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
        lea     rdi, [ugm_user_trie]
        mov     esi, 1024
        mov     edx, 512
        call    trie_init

        xor     ebx, ebx                ; token id
        xor     ebp, ebp                ; count of TT_BYTE tokens
.tok:
        cmp     ebx, [vt_n]
        jae     .tok_done
        mov     rax, [vt_type]
        mov     r12d, [rax+rbx*4]
        cmp     r12d, TT_BYTE
        jne     .not_byte
        inc     ebp
        jmp     .tok_next
.not_byte:
        cmp     r12d, TT_NORMAL
        jne     .not_norm
        mov     rax, [vt_score]
        movss   xmm0, [rax+rbx*4]
        minss   xmm0, [ugm_min_f]
        movss   [ugm_min_f], xmm0
        jmp     .ins_main
.not_norm:
        cmp     r12d, TT_USER
        je      .ins_user
        cmp     r12d, TT_UNUSED
        jne     .tok_next
.ins_main:
        lea     rdi, [pk_trie]
        mov     rax, [vt_ptr]
        mov     rsi, [rax+rbx*8]
        mov     rax, [vt_len]
        mov     edx, [rax+rbx*4]
        mov     ecx, ebx
        call    trie_insert
        jmp     .tok_next
.ins_user:
        lea     rdi, [ugm_user_trie]
        mov     rax, [vt_ptr]
        mov     rsi, [rax+rbx*8]
        mov     rax, [vt_len]
        mov     edx, [rax+rbx*4]
        mov     ecx, ebx
        call    trie_insert
        jmp     .ins_main
.tok_next:
        inc     ebx
        jmp     .tok
.tok_done:
        lea     rdi, [pk_trie]
        call    trie_finish
        lea     rdi, [ugm_user_trie]
        call    trie_finish
        cmp     ebp, 256
        sete    al
        movzx   eax, al
        mov     [ugm_has_byte_fb], eax
        ; unknown_token_score = double(min_score - 10.0f)
        movss   xmm1, [ugm_min_f]
        subss   xmm1, [f_ten]
        cvtss2sd xmm0, xmm1
        movsd   [ugm_unk_score], xmm0
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.bad_cm:
        DIE     "the precompiled charsmap of the model file is damaged"

; edi = byte -> eax = utf8 length (1..4)
ugm_utf8_len:
        and     edi, 0xFF
        shr     edi, 4
        lea     rcx, [utf8_lens]
        movzx   eax, byte [rcx+rdi]
        ret

; XCDA helper: edi = node_index -> eax = packed u32 (bounds-checked)
ugm_xcda_get:
        cmp     edi, [ugm_xcda_n]
        jae     ugm_load.bad_cm
        mov     rax, [ugm_xcda]
        mov     eax, [rax+rdi*4]
        ret

; Normalize one prefix at rsi (up to rdx bytes remaining).
; -> rax = replacement ptr, ecx = replacement len, edx = consumed input bytes
ugm_norm_prefix:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rsi
        mov     r13d, edx
        ; 1. user-defined tokens pass unchanged
        cmp     dword [ugm_user_trie+PKT.n_nodes], 1
        jbe     .try_xcda
        lea     rdi, [ugm_user_trie]
        mov     rsi, r12
        mov     edx, r13d
        call    trie_longest
        test    edx, edx
        jz      .try_xcda
        mov     rax, r12
        mov     ecx, edx
        jmp     .ret
.try_xcda:
        cmp     dword [ugm_xcda_n], 0
        je      .try_utf8
        xor     edi, edi
        call    ugm_xcda_get            ; root packed node
        mov     ecx, eax
        shr     eax, 10
        bt      ecx, 9
        jnc     .root_ok
        shl     eax, 8
.root_ok:
        mov     ebx, eax                ; node_index = get_base(0)
        xor     r14d, r14d              ; longest_prefix_length
        xor     r15d, r15d              ; longest_prefix_offset
        xor     ebp, ebp                ; offset from r12
.xcda_loop:
        cmp     ebp, r13d
        jae     .xcda_done
        movzx   r8d, byte [r12+rbp]
        test    r8d, r8d
        jz      .xcda_done
        xor     ebx, r8d                ; node_index ^= c
        mov     edi, ebx
        call    ugm_xcda_get
        mov     r9d, eax                ; packed node
        and     eax, 0x800000FF         ; lcheck
        cmp     eax, r8d
        jne     .xcda_done
        mov     r10d, r9d
        shr     r10d, 8
        and     r10d, 1                 ; is_leaf
        mov     eax, r9d
        shr     eax, 10
        bt      r9d, 9
        jnc     .base_ok
        shl     eax, 8
.base_ok:
        xor     ebx, eax                ; node_index ^= get_base(node_index)
        test    r10d, r10d
        jz      .xcda_next
        lea     r14d, [rbp+1]
        mov     edi, ebx
        call    ugm_xcda_get
        and     eax, 0x7FFFFFFF         ; get_value(node_index)
        mov     r15d, eax
.xcda_next:
        inc     ebp
        jmp     .xcda_loop
.xcda_done:
        test    r14d, r14d
        jz      .try_utf8
        cmp     r15d, [ugm_repl_n]
        jae     ugm_load.bad_cm
        mov     rax, [ugm_repl]
        add     rax, r15
        mov     r8d, [ugm_repl_n]
        sub     r8d, r15d               ; max_len
        xor     ecx, ecx
.scan_nul:
        cmp     ecx, r8d
        jae     ugm_load.bad_cm
        cmp     byte [rax+rcx], 0
        je      .got_repl
        inc     ecx
        jmp     .scan_nul
.got_repl:
        mov     edx, r14d
        jmp     .ret
.try_utf8:
        mov     rsi, r12
        lea     rdx, [r12+r13]
        call    utf8_next
        mov     rcx, rsi
        sub     rcx, r12                ; consumed bytes
        cmp     eax, 0xFFFD
        jne     .valid_utf8
        ; distinguish literal U+FFFD (EF BF BD) from invalid UTF-8
        cmp     ecx, 3
        jne     .bad_utf8
        cmp     word [r12], 0xBFEF
        jne     .bad_utf8
        cmp     byte [r12+2], 0xBD
        jne     .bad_utf8
.valid_utf8:
        mov     rax, r12
        mov     edx, ecx
        jmp     .ret
.bad_utf8:
        lea     rax, [utf8_fffd]
        mov     ecx, 3
        mov     edx, 1
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Normalizes text for UGM into a dynamically grown plat_alloc buffer.
; rdi = text, esi = bytes -> rax = normalized buf (caller plat_free's), edx = len
ugm_normalize:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        lea     r14, [r13*3+64]         ; out capacity
        mov     rdi, r14
        call    plat_alloc
        mov     rbx, rax                ; out buf
        xor     ebp, ebp                ; out len
        xor     r15d, r15d              ; input_offset
        ; state flags in stack locals: [rsp] = is_space_prepended, [rsp+4] = processing_non_ws
        sub     rsp, 16
        mov     dword [rsp], 0
        mov     dword [rsp+4], 0
.loop:
        cmp     r15d, r13d
        jae     .after
        lea     rsi, [r12+r15]
        mov     edx, r13d
        sub     edx, r15d
        call    ugm_norm_prefix         ; rax=ptr, ecx=len, edx=consumed
        mov     r8, rax
        mov     r9d, ecx
        add     r15d, edx
        xor     r10d, r10d
.byte:
        cmp     r10d, r9d
        jae     .loop
        movzx   r11d, byte [r8+r10]
        inc     r10d
        cmp     r11d, ' '
        je      .is_space
        cmp     dword [rsp+4], 0
        jne     .put_c
        mov     dword [rsp+4], 1
        ; prepend space if (!ws_suffix && add_space && !is_space_prepended) || extra_ws
        cmp     dword [extra_ws], 0
        jne     .emit_sp
        cmp     dword [ws_suffix], 0
        jne     .put_c
        cmp     dword [add_space], 0
        je      .put_c
        cmp     dword [rsp], 0
        jne     .put_c
.emit_sp:
        call    .append_space
        mov     dword [rsp], 1
.put_c:
        call    .ensure4
        mov     [rbx+rbp], r11b
        inc     rbp
        jmp     .byte
.is_space:
        mov     dword [rsp+4], 0
        cmp     dword [extra_ws], 0
        jne     .byte
        call    .append_space
        jmp     .byte
.after:
        cmp     dword [ws_suffix], 0
        je      .done
        cmp     dword [add_space], 0
        je      .done
        call    .append_space
.done:
        add     rsp, 16
        mov     rax, rbx
        mov     edx, ebp
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.append_space:
        call    .ensure4
        cmp     dword [esc_ws], 0
        je      .raw_sp
        mov     word [rbx+rbp], 0x96E2
        mov     byte [rbx+rbp+2], 0x81
        add     rbp, 3
        ret
.raw_sp:
        mov     byte [rbx+rbp], ' '
        inc     rbp
        ret
.ensure4:                               ; preserves r8-r11
        lea     rax, [rbp+8]
        cmp     rax, r14
        jbe     .e_ok
        SAVE    r8, r9, r10, r11
        mov     r9, r14
        add     r14, r14
        mov     rdi, r14
        call    plat_alloc
        mov     r10, rax
        mov     rdi, rax
        mov     rsi, rbx
        mov     rcx, rbp
        rep     movsb
        mov     rdi, rbx
        call    plat_free
        mov     rbx, r10
        RESTORE r8, r9, r10, r11
.e_ok:
        ret

; Unigram (t5) Viterbi encoder: rdi = text, esi = bytes
; Emits tokens via tok_emit.
ugm_encode:
        test    esi, esi
        jz      .empty
        SAVE    rbx, rbp, r12, r13, r14, r15
        xor     r14, r14                ; optional NFC temp buffer
        cmp     dword [norm_nfc], 0
        je      .no_nfc
        call    uni_nfc_utf8            ; rax=buf, edx=len
        mov     r14, rax
        mov     rdi, rax
        mov     esi, edx
.no_nfc:
        call    ugm_normalize           ; rax=norm, edx=norm_len
        mov     r12, rax
        mov     r13d, edx
        test    r14, r14
        jz      .freed_nfc
        push    r12
        mov     rdi, r14
        call    plat_free
        pop     r12
.freed_nfc:
        test    r13d, r13d
        jz      .free_norm

        ; allocate DP array: (r13d + 1) * 16 bytes
        ; entry: [0]=double score_sum, [8]=i32 token_id, [12]=u32 input_offset
        lea     edi, [r13d+1]
        shl     rdi, 4
        call    plat_alloc
        mov     rbp, rax                ; dp
        movsd   xmm0, [d_neg_dbl_max]
        mov     r8d, [tok_unk]
        xor     ecx, ecx
.init_dp:
        cmp     ecx, r13d
        ja      .dp_ready
        mov     eax, ecx
        shl     rax, 4
        movsd   [rbp+rax], xmm0
        mov     [rbp+rax+8], r8d
        mov     dword [rbp+rax+12], 0
        inc     ecx
        jmp     .init_dp
.dp_ready:
        mov     qword [rbp], 0          ; dp[0].score_sum = 0.0

        ; forward Viterbi pass
        xor     ebx, ebx                ; input_offset
.viterbi:
        cmp     ebx, r13d
        jae     .backtrack
        movzx   edi, byte [r12+rbx]
        call    ugm_utf8_len
        mov     ecx, r13d
        sub     ecx, ebx
        cmp     eax, ecx
        cmova   eax, ecx
        mov     r14d, eax               ; n_utf8
        xor     r15d, r15d              ; single_codepoint_token_found
        mov     eax, ebx
        shl     rax, 4
        movsd   xmm2, [rbp+rax]         ; current_best.score_sum

        ; traverse pk_trie from normalized[ebx]
        xor     esi, esi                ; trie node
        mov     r8d, ebx                ; prefix_offset
.walk:
        cmp     r8d, r13d
        jae     .walk_done
        lea     rdi, [pk_trie]
        movzx   edx, byte [r12+r8]
        push    r8
        call    trie_step
        pop     r8
        test    eax, eax
        jz      .walk_done
        mov     esi, eax
        inc     r8d
        mov     rcx, [pk_trie+PKT.vals]
        mov     r9d, [rcx+rsi*4]        ; token_id
        test    r9d, r9d
        js      .walk
        mov     eax, r8d
        sub     eax, ebx
        cmp     eax, r14d
        jne     .not_single
        mov     r15d, 1
.not_single:
        mov     rax, [vt_type]
        cmp     dword [rax+r9*4], TT_USER
        jne     .norm_sc
        pxor    xmm0, xmm0
        jmp     .cmp_sc
.norm_sc:
        mov     rax, [vt_score]
        cvtss2sd xmm0, [rax+r9*4]
.cmp_sc:
        addsd   xmm0, xmm2
        mov     eax, r8d
        shl     rax, 4
        comisd  xmm0, [rbp+rax]
        jbe     .walk
        movsd   [rbp+rax], xmm0
        mov     [rbp+rax+8], r9d
        mov     [rbp+rax+12], ebx
        jmp     .walk
.walk_done:
        test    r15d, r15d
        jnz     .vit_next
        movsd   xmm0, xmm2
        addsd   xmm0, [ugm_unk_score]
        lea     r8d, [rbx+r14]
        mov     eax, r8d
        shl     rax, 4
        comisd  xmm0, [rbp+rax]
        jbe     .vit_next
        movsd   [rbp+rax], xmm0
        mov     ecx, [tok_unk]
        mov     [rbp+rax+8], ecx
        mov     [rbp+rax+12], ebx
.vit_next:
        add     ebx, r14d
        jmp     .viterbi

.backtrack:
        lea     edi, [r13d+1]
        shl     rdi, 2
        call    plat_alloc
        mov     r14, rax                ; reversed tokens buffer
        xor     r15d, r15d              ; count
        mov     ebx, r13d               ; span_end
        xor     r8d, r8d                ; is_prev_unknown
.bt_loop:
        mov     eax, ebx
        shl     rax, 4
        mov     r9d, [rbp+rax+8]        ; token_id
        mov     r10d, [rbp+rax+12]      ; input_offset
        xor     r11d, r11d
        cmp     r9d, [tok_unk]
        sete    r11b                    ; is_unknown
        test    r11d, r11d
        jz      .bt_not_unk
        cmp     dword [ugm_has_byte_fb], 0
        je      .bt_not_unk
        ; emit byte fallback tokens backwards
        mov     ecx, ebx
.bt_byte:
        cmp     ecx, r10d
        jbe     .bt_step
        dec     ecx
        movzx   eax, byte [r12+rcx]
        lea     rdx, [byte_tok]
        mov     eax, [rdx+rax*4]
        mov     [r14+r15*4], eax
        inc     r15d
        jmp     .bt_byte
.bt_not_unk:
        mov     eax, r8d
        and     eax, r11d
        jnz     .bt_step                ; merge consecutive unknowns
        mov     [r14+r15*4], r9d
        inc     r15d
.bt_step:
        test    r10d, r10d
        jz      .bt_emit
        mov     r8d, r11d
        mov     ebx, r10d
        jmp     .bt_loop
.bt_emit:
        test    r15d, r15d
        jz      .bt_done
        dec     r15d
        mov     edi, [r14+r15*4]
        call    tok_emit
        jmp     .bt_emit
.bt_done:
        mov     rdi, r14
        call    plat_free
        mov     rdi, rbp
        call    plat_free
.free_norm:
        mov     rdi, r12
        call    plat_free
        RESTORE rbx, rbp, r12, r13, r14, r15
.empty:
        ret

; ---- RWKV loader, unescaper and encoder ------------------------------

; Unescapes an RWKV token string (matches upstream llama_unescape_rwkv_token).
; rdi = src, esi = src_len, rdx = dst, ecx = dst_cap -> eax = out_len
rwkv_unescape:
        xor     eax, eax                ; out_len
        xor     r8d, r8d                ; escaping
        xor     r9d, r9d                ; hex_remaining
        xor     r10d, r10d              ; hex_acc
        xor     r11d, r11d              ; i
.next:
        cmp     r11d, esi
        jae     .done
        push    rcx
        movzx   ecx, byte [rdi+r11]
        inc     r11d
        test    r9d, r9d
        jz      .not_hex
        cmp     cl, 'a'
        jb      .hex_num
        sub     cl, 'a' - 10
        jmp     .hex_add
.hex_num:
        sub     cl, '0'
.hex_add:
        shl     r10d, 4
        add     r10d, ecx
        dec     r9d
        jnz     .pop_next
        mov     ecx, r10d
        xor     r10d, r10d
        jmp     .emit
.not_hex:
        test    r8d, r8d
        jz      .not_esc
        xor     r8d, r8d
        cmp     cl, 't'
        jne     .e_n
        mov     cl, 9
        jmp     .emit
.e_n:
        cmp     cl, 'n'
        jne     .e_r
        mov     cl, 10
        jmp     .emit
.e_r:
        cmp     cl, 'r'
        jne     .e_x
        mov     cl, 13
        jmp     .emit
.e_x:
        cmp     cl, 'x'
        jne     .emit
        mov     r9d, 2
        jmp     .pop_next
.not_esc:
        cmp     cl, '\'
        jne     .emit
        mov     r8d, 1
        jmp     .pop_next
.emit:
        mov     r8d, r8d
        xchg    rcx, [rsp]              ; rcx = dst_cap, [rsp] = byte
        cmp     eax, ecx
        jae     .skip_store
        mov     rcx, [rsp]
        mov     [rdx+rax], cl
        inc     eax
.skip_store:
        add     rsp, 8
        jmp     .next
.pop_next:
        pop     rcx
        jmp     .next
.done:
        ret

rwkv_load:
        SAVE    rbx, rbp, r12, r13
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
        mov     r12d, [vt_max_len]
        add     r12d, 16
        mov     edi, r12d
        call    plat_alloc
        mov     rbp, rax                ; temp unescape buffer
        xor     ebx, ebx
.tok:
        cmp     ebx, [vt_n]
        jae     .done
        mov     rax, [vt_ptr]
        mov     rdi, [rax+rbx*8]
        mov     rax, [vt_len]
        mov     esi, [rax+rbx*4]
        mov     rdx, rbp
        mov     ecx, r12d
        call    rwkv_unescape
        test    eax, eax
        jz      .next
        lea     rdi, [pk_trie]
        mov     rsi, rbp
        mov     edx, eax
        mov     ecx, ebx
        call    trie_insert
.next:
        inc     ebx
        jmp     .tok
.done:
        mov     rdi, rbp
        call    plat_free
        lea     rdi, [pk_trie]
        call    trie_finish
        RESTORE rbx, rbp, r12, r13
        ret

; RWKV greedy longest-match encoder: rdi = text, esi = bytes
rwkv_encode:
        test    esi, esi
        jz      .empty
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        xor     ebx, ebx
.loop:
        cmp     ebx, r13d
        jae     .done
        lea     rdi, [pk_trie]
        lea     rsi, [r12+rbx]
        mov     edx, r13d
        sub     edx, ebx
        call    trie_longest
        test    edx, edx
        jz      .unk
        add     ebx, edx
        mov     edi, eax
        call    tok_emit
        jmp     .loop
.unk:
        inc     ebx
        mov     edi, [tok_unk]
        test    edi, edi
        js      .loop
        call    tok_emit
        jmp     .loop
.done:
        RESTORE rbx, r12, r13
.empty:
        ret

; ---- PLaMo-2 and PLaMo-3 loader and encoder --------------------------

; edi = hex digit byte -> eax = 0..15, -1 if not hex
plamo_hex:
        lea     eax, [rdi-'0']
        cmp     eax, 10
        jb      .ret
        lea     eax, [rdi-'A']
        cmp     eax, 6
        jb      .up
        lea     eax, [rdi-'a']
        cmp     eax, 6
        jb      .up
        mov     eax, -1
        ret
.up:
        add     eax, 10
.ret:
        ret

; float in [rdi] -> eax = int32(round(double(score) * 1e4)) or PLAMO_INVALID
plamo_score_i32:
        mov     eax, [rdi]
        mov     ecx, eax
        and     ecx, 0x7F800000
        cmp     ecx, 0x7F800000         ; Inf or NaN?
        je      .invalid
        cvtss2sd xmm0, [rdi]
        mulsd   xmm0, [d_plamo_scale]
        ; round half away from zero (matches std::round)
        pxor    xmm1, xmm1
        comisd  xmm0, xmm1
        jb      .neg
        addsd   xmm0, [d_half]
        cvttsd2si eax, xmm0
        ret
.neg:
        subsd   xmm0, [d_half]
        cvttsd2si eax, xmm0
        ret
.invalid:
        mov     eax, PLAMO_INVALID
        ret

plamo_load:
        SAVE    rbx, rbp, r12, r13, r14, r15
        lea     rdi, [plamo_bytes]
        mov     ecx, 256
        mov     eax, -1
        rep     stosd
        mov     r13d, [vt_n]
        mov     edi, r13d
        shl     rdi, 2
        call    mem_alloc
        mov     [plamo_sc], rax
        mov     r14, rax                ; precomputed i32 scores

        ; size trie
        mov     esi, 1024
.grow:
        add     esi, esi
        lea     ecx, [r13*4]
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
        cmp     ebx, r13d
        jae     .done
        mov     rax, [vt_type]
        mov     ecx, [rax+rbx*4]
        mov     rax, [vt_ptr]
        mov     rsi, [rax+rbx*8]
        mov     rax, [vt_len]
        mov     edx, [rax+rbx*4]
        cmp     ecx, TT_BYTE
        jne     .normal
        ; <0xXX>
        cmp     edx, 6
        jne     .next
        cmp     byte [rsi], '<'
        jne     .next
        cmp     byte [rsi+1], '0'
        jne     .next
        cmp     byte [rsi+2], 'x'
        jne     .next
        cmp     byte [rsi+5], '>'
        jne     .next
        movzx   edi, byte [rsi+3]
        call    plamo_hex
        test    eax, eax
        js      .next
        mov     r12d, eax
        shl     r12d, 4
        movzx   edi, byte [rsi+4]
        call    plamo_hex
        test    eax, eax
        js      .next
        or      r12d, eax
        lea     rcx, [plamo_bytes]
        mov     [rcx+r12*4], ebx
        jmp     .next
.normal:
        ; precompute score
        xor     eax, eax
        mov     rdi, [vt_score]
        test    rdi, rdi
        jz      .have_sc
        lea     rdi, [rdi+rbx*4]
        push    rsi
        push    rdx
        call    plamo_score_i32
        pop     rdx
        pop     rsi
.have_sc:
        mov     [r14+rbx*4], eax
        test    edx, edx
        jz      .next
        lea     rdi, [pk_trie]
        mov     ecx, ebx
        call    trie_insert
.next:
        inc     ebx
        jmp     .tok
.done:
        lea     rdi, [pk_trie]
        call    trie_finish
        ; verify all 256 byte tokens exist
        lea     rdx, [plamo_bytes]
        xor     ecx, ecx
.chk_b:
        cmp     ecx, 256
        jae     .ok
        cmp     dword [rdx+rcx*4], 0
        jl      kv_array.bad
        inc     ecx
        jmp     .chk_b
.ok:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

; Encodes one codepoint slice for PLaMo-2/3 via backwards DP.
; rdi = u32* cpts, esi = count
plamo_encode_cpts:
        test    esi, esi
        jz      .empty
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi                ; cpts
        mov     r13d, esi               ; n
        ; encode cpts to UTF-8 and record cp_off[0..n]
        lea     rdi, [r13*4+16]
        call    plat_alloc
        mov     r14, rax                ; utf8 buf
        lea     edi, [r13d+1]
        shl     rdi, 2
        call    plat_alloc
        mov     r15, rax                ; cp_off[0..n]
        mov     rdi, r14
        xor     ecx, ecx
.enc_cp:
        cmp     ecx, r13d
        jae     .enc_done
        mov     rax, rdi
        sub     rax, r14
        mov     [r15+rcx*4], eax
        mov     eax, [r12+rcx*4]
        push    rcx
        call    utf8_put
        pop     rcx
        inc     ecx
        jmp     .enc_cp
.enc_done:
        mov     rax, rdi
        sub     rax, r14
        mov     [r15+r13*4], eax        ; total_bytes

        ; DP arrays: scores[n+1] (i64), path[n+1] (i32 len, i32 tok_id = 8 bytes)
        lea     edi, [r13d+1]
        shl     rdi, 3
        call    plat_alloc
        mov     rbx, rax                ; scores (i64)
        lea     edi, [r13d+1]
        shl     rdi, 3
        call    plat_alloc
        mov     rbp, rax                ; path: [0]=len, [4]=tok_id
        mov     rax, [d_plamo_inf]
        xor     ecx, ecx
.dp_init:
        cmp     ecx, r13d
        jae     .dp_start
        mov     [rbx+rcx*8], rax
        mov     qword [rbp+rcx*8], 0
        inc     ecx
        jmp     .dp_init
.dp_start:
        mov     qword [rbx+r13*8], 0
        mov     qword [rbp+r13*8], 0

        ; backwards DP: i = n-1 down to 0
        mov     ecx, r13d
.dp_loop:
        dec     ecx
        js      .decode
        push    rcx
        mov     r8d, [r15+rcx*4]        ; start byte offset
        mov     r9d, [r15+r13*4]        ; total bytes
        mov     r10d, ecx               ; next_cp index
        xor     esi, esi                ; trie node
        ; keep best candidate for i: best_s in r11 (init INF), best_len/best_tok on stack
        mov     r11, [d_plamo_inf]
        sub     rsp, 16
        mov     dword [rsp], 0          ; best_len
        mov     dword [rsp+4], -1       ; best_tok
.walk:
        cmp     r8d, r9d
        jae     .walk_done
        lea     rdi, [pk_trie]
        movzx   edx, byte [r14+r8]
        SAVE    r8, r9, r10, r11
        call    trie_step
        RESTORE r8, r9, r10, r11
        test    eax, eax
        jz      .walk_done
        mov     esi, eax
        inc     r8d
        ; advance r10d while cp_off[r10d] < r8d
.adv_cp:
        cmp     r10d, r13d
        jae     .adv_ok
        cmp     [r15+r10*4], r8d
        jae     .adv_ok
        inc     r10d
        jmp     .adv_cp
.adv_ok:
        cmp     [r15+r10*4], r8d
        jne     .walk                   ; not on a codepoint boundary
        mov     rax, [pk_trie+PKT.vals]
        mov     eax, [rax+rsi*4]        ; tok_id
        test    eax, eax
        js      .walk
        mov     rdx, [plamo_sc]
        movsxd  rdx, dword [rdx+rax*4]  ; score_i32
        cmp     rdx, PLAMO_INVALID
        jle     .walk
        ; s = scores[r10d] - score_i32
        mov     rdi, [rbx+r10*8]
        sub     rdi, rdx
        ; tie-break: longest piece wins (matches upstream's descending table order)
        mov     edx, r10d
        sub     edx, [rsp+16]           ; piece_length = r10d - i
        cmp     rdi, r11
        jl      .take
        jg      .walk
        cmp     edx, [rsp]
        jle     .walk
.take:
        mov     r11, rdi
        mov     [rsp], edx
        mov     [rsp+4], eax
        jmp     .walk
.walk_done:
        ; sentinel row: piece_length = 1, tok_id = -1, score = PLAMO_UNKNOWN
        mov     rcx, [rsp+16]           ; i
        mov     rdi, [rbx+rcx*8+8]      ; scores[i+1]
        sub     rdi, PLAMO_UNKNOWN      ; scores[i+1] + 10000000
        cmp     rdi, r11
        jge     .store_best
        mov     r11, rdi
        mov     dword [rsp], 1
        mov     dword [rsp+4], -1
.store_best:
        mov     [rbx+rcx*8], r11
        mov     eax, [rsp]
        mov     [rbp+rcx*8], eax
        mov     eax, [rsp+4]
        mov     [rbp+rcx*8+4], eax
        add     rsp, 16
        pop     rcx
        jmp     .dp_loop

.decode:
        xor     ecx, ecx                ; pos
.dec_loop:
        cmp     ecx, r13d
        jae     .cleanup
        mov     eax, [rbp+rcx*8+4]      ; tok_id
        test    eax, eax
        js      .dec_bytes
        push    rcx
        mov     edi, eax
        call    tok_emit
        pop     rcx
        jmp     .dec_adv
.dec_bytes:
        ; emit UTF-8 byte tokens for cpts[rcx]
        push    rcx
        sub     rsp, 8
        mov     rdi, rsp
        mov     eax, [r12+rcx*4]
        call    utf8_put
        mov     r8, rdi
        sub     r8, rsp                 ; byte count (1..4)
        xor     r9d, r9d
.emit_b:
        cmp     r9d, r8d
        jae     .emit_b_done
        movzx   eax, byte [rsp+r9]
        lea     rdx, [plamo_bytes]
        mov     edi, [rdx+rax*4]
        SAVE    r8, r9
        call    tok_emit
        RESTORE r8, r9
        inc     r9d
        jmp     .emit_b
.emit_b_done:
        add     rsp, 8
        pop     rcx
.dec_adv:
        add     ecx, [rbp+rcx*8]
        jmp     .dec_loop

.cleanup:
        mov     rdi, rbp
        call    plat_free
        mov     rdi, rbx
        call    plat_free
        mov     rdi, r15
        call    plat_free
        mov     rdi, r14
        call    plat_free
        RESTORE rbx, rbp, r12, r13, r14, r15
.empty:
        ret

; PLaMo-2 and PLaMo-3 encoder: rdi = text, esi = bytes
plamo_encode:
        test    esi, esi
        jz      .empty
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        ; decode UTF-8 into u32 cpts[0..n)
        lea     edi, [r13d+4]
        shl     rdi, 2
        call    plat_alloc
        mov     rbx, rax                ; cpts
        lea     r15, [r12+r13]
        mov     rsi, r12
        xor     ebp, ebp                ; n
.dec:
        cmp     rsi, r15
        jae     .decoded
        mov     rdx, r15
        call    utf8_next
        mov     [rbx+rbp*4], eax
        inc     ebp
        jmp     .dec
.decoded:
        cmp     dword [vt_kind], VK_PLAMO3
        je      .plamo3
        ; PLaMo-2: strip leading U+FEFF if present
        mov     rdi, rbx
        mov     esi, ebp
        test    esi, esi
        jz      .free_cpts
        cmp     dword [rdi], 0xFEFF
        jne     .p2_go
        add     rdi, 4
        dec     esi
.p2_go:
        call    plamo_encode_cpts
        jmp     .free_cpts

.plamo3:
        ; PLaMo-3 pre-segmentation
        lea     rdi, [rbp+4]
        call    plat_alloc
        mov     r12, rax                ; cut[0..n]
        mov     rdi, rax
        lea     ecx, [ebp+1]
        xor     eax, eax
        rep     stosb

        ; pass 1: <|plamo:...|>, body < 64 cpts, no '|', no 0x1C..0x1F, no whitespace
        xor     r13d, r13d              ; i
        lea     r14, [plamo_pfx]
.p1:
        lea     eax, [r13d+8]
        cmp     eax, ebp
        ja      .p1_done
        xor     ecx, ecx
.p1_cmp:
        cmp     ecx, 8
        jae     .p1_body
        lea     eax, [r13d+ecx]
        mov     eax, [rbx+rax*4]
        cmp     eax, [r14+rcx*4]
        jne     .p1_next
        inc     ecx
        jmp     .p1_cmp
.p1_body:
        lea     r15d, [r13d+8]          ; j
        lea     r8d, [r15d+64]          ; body limit
.p1_scan:
        cmp     r15d, ebp
        jae     .p1_next
        cmp     r15d, r8d
        jae     .p1_close
        mov     eax, [rbx+r15*4]
        cmp     eax, '|'
        je      .p1_close
        lea     ecx, [rax-0x1C]
        cmp     ecx, 4
        jb      .p1_close
        push    r8
        mov     edi, eax
        call    char_class
        pop     r8
        test    eax, UC_Z << 24
        jnz     .p1_close
        inc     r15d
        jmp     .p1_scan
.p1_close:
        lea     eax, [r15d+1]
        cmp     eax, ebp
        jae     .p1_next
        cmp     dword [rbx+r15*4], '|'
        jne     .p1_next
        cmp     dword [rbx+r15*4+4], '>'
        jne     .p1_next
        mov     byte [r12+r13], 1
        lea     r13d, [r15d+2]
        mov     byte [r12+r13], 1
        jmp     .p1
.p1_next:
        inc     r13d
        jmp     .p1
.p1_done:
        ; pass 2: runs of repeated chars (>= 4 except '\n') or spaces (>= 2)
        xor     r13d, r13d
.p2:
        cmp     r13d, ebp
        jae     .p2_done
        mov     eax, [rbx+r13*4]        ; c
        mov     r14d, 1                 ; run
.p2_run:
        lea     ecx, [r13d+r14d]
        cmp     ecx, ebp
        jae     .p2_chk
        cmp     [rbx+rcx*4], eax
        jne     .p2_chk
        cmp     byte [r12+rcx], 0
        jne     .p2_chk
        inc     r14d
        jmp     .p2_run
.p2_chk:
        cmp     eax, ' '
        jne     .p2_rep
        cmp     r14d, 2
        jae     .p2_cut
        jmp     .p2_adv
.p2_rep:
        cmp     eax, 10
        je      .p2_adv
        cmp     r14d, 4
        jb      .p2_adv
.p2_cut:
        mov     byte [r12+r13], 1
        lea     ecx, [r13d+r14d]
        mov     byte [r12+rcx], 1
.p2_adv:
        add     r13d, r14d
        jmp     .p2
.p2_done:
        ; split on cut[] and U+EE00 (U+EE00 itself is dropped)
        xor     r14d, r14d              ; seg_start
        xor     r15d, r15d              ; seg_end
.seg:
        cmp     r15d, ebp
        ja      .seg_done
        xor     r13d, r13d              ; is_boundary
        cmp     r15d, ebp
        je      .seg_cut
        cmp     dword [rbx+r15*4], 0xEE00
        sete    r13b
        test    r13d, r13d
        jnz     .seg_cut
        cmp     byte [r12+r15], 0
        je      .seg_next
.seg_cut:
        cmp     r14d, r15d
        jae     .seg_after
        lea     rdi, [rbx+r14*4]
        mov     esi, r15d
        sub     esi, r14d
        call    plamo_encode_cpts
.seg_after:
        lea     r14d, [r15d+r13d]
.seg_next:
        inc     r15d
        jmp     .seg
.seg_done:
        mov     rdi, r12
        call    plat_free
.free_cpts:
        mov     rdi, rbx
        call    plat_free
        RESTORE rbx, rbp, r12, r13, r14, r15
.empty:
        ret
