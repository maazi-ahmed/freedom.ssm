; ======================================================================
; attn.asm - attention: every token asks the tokens before it
;
; Keys and values of earlier tokens stay in the caches of their layer, as
; BF16 numbers (the upper half of a float).  Every head has a ring of
; positions of its own, so that what one query needs lies side by side.
; ======================================================================

section .mbss
        alignb  8
kc_dots         resq 1                  ; the kernels for it
kc_wsum         resq 1
kc_exact        resd 1
rc_softcap      resd 1                  ; scores are held below this number, 0 = they are not
rc_alibi        resd 1                  ; 1 = distance counts instead of rotating by position
rc_alibi_max    resd 1
rc_temp_scale   resd 1                  ; queries grow with the logarithm of the position, 0 = they do not
rc_temp_len     resd 1
rc_temp_first   resd 1                  ; added to the position
rc_temp_still   resd 1                  ; 1 = only in layers that do not rotate
alibi_slopes    resd 1024               ; one per head
rc_rel          resd 1                  ; floats in a row of LY.rel, a multiple of 16
kv_total        resq 1

section CODE

; The queries are scaled, and woven like the keys they meet.  p = the layer
c_query:
        AT      r12, to
        mov     r13, [r15+OP.p]
        mov     ebp, [r13+LY.heads]
.next:
        cmp     dword [rc_softcap], 0
        jne     .scaled                 ; then the scores are scaled, not the queries
        mov     rdi, r12
        movss   xmm0, [r13+LY.kq]
        mov     esi, [r13+LY.hkp]
        call    [k_scale]
.scaled:
        cmp     dword [kc_exact], 0
        jne     .woven
        mov     rdi, r12
        mov     ecx, [r13+LY.hkp]
        call    [k_weave]
.woven:
        mov     eax, [r13+LY.hkp]
        lea     r12, [r12+rax*4]
        dec     ebp
        jnz     .next
        ret

c_temp:                                 ; a *= ln(floor(position / length) + 1) * scale + 1
        mov     eax, [d_pos]
        add     eax, [d_first]
        add     eax, ebx
        add     eax, [rc_temp_first]
        cmp     dword [rc_temp_pow], 0
        jne     .power
        xor     edx, edx
        div     dword [rc_temp_len]
        inc     eax
        cvtsi2sd xmm0, eax
        call    ln_d
        cvtss2sd xmm1, [rc_temp_scale]
        mulsd   xmm0, xmm1
        addsd   xmm0, [m_one]
.grown:
        cvtsd2ss xmm0, xmm0
        AT      rdi, to
        mov     esi, [r15+OP.n]
        jmp     [k_scale]
.power:                                 ; a *= (1 + position / length) ^ scale
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, dword [rc_temp_len]
        divsd   xmm0, xmm1
        addsd   xmm0, [m_one]
        cvtss2sd xmm1, [rc_temp_scale]
        call    pow_d
        jmp     .grown

; The keys at a and the values at b go into the caches of the layer p.
c_store:
        AT      r12, to
        mov     r13, [r15+OP.p]
        mov     eax, [r13+LY.hkp]
        mov     ecx, [r13+LY.kcell]
        mov     rdi, [r13+LY.kcache]
        call    .heads
        cmp     dword [r13+LY.same], 0
        jne     .ret
        AT      r12, from
        mov     eax, [r13+LY.hvp]
        mov     ecx, [r13+LY.vcell]
        mov     rdi, [r13+LY.vcache]
.heads:                                 ; r12 = numbers, eax = per head, ecx = bytes per position, rdi = cache
        push    rax                     ; [rsp+16] floats
        push    rcx                     ; [rsp+8]
        push    rdi                     ; [rsp]
        mov     eax, [d_pos]
        add     eax, [d_first]
        add     eax, ebx
        xor     edx, edx
        div     dword [r13+LY.ring]
        mov     eax, edx
        imul    rax, [rsp+8]
        add     [rsp], rax
        mov     ebp, [r13+LY.kv_heads]
.head:
        mov     rdi, [rsp]
        mov     rsi, r12
        mov     ecx, [rsp+16]
        cmp     dword [kc_exact], 0
        je      .bf16
        rep     movsd
        jmp     .stored
.bf16:
        call    [k_store_b]
.stored:
        mov     eax, [rsp+16]
        lea     r12, [r12+rax*4]
        mov     eax, [r13+LY.ring]      ; the next head has its own ring
        imul    rax, [rsp+8]
        add     [rsp], rax
        dec     ebp
        jnz     .head
        add     rsp, 24
.ret:
        ret

b_attn:                                 ; a = result, b = queries, p = the layer, i = what c_choose left, or 0;
                                        ; j = for every query numbers for the rows of LY.rel, then for each a threshold
        lea     rdi, [job_attention]
        mov     rax, [r15+OP.p]
        mov     [run_from], r15
        mov     esi, [d_cols]
        imul    esi, [rax+LY.heads]
        jmp     pool_run

struc A                                 ; working variables of job_attention
  .scores       resq 1
  .query        resq 1
  .keys         resq 1                  ; ring of this head
  .values       resq 1
  .out          resq 1
  .rel          resq 1
  .list         resq 1                  ; the runs of cells it sees: number of the first, and how many
  .runs         resd 1
  .pos          resd 1
  .head         resd 1
  .first        resd 1                  ; the first position
  .two          resd 4                  ; the list of most layers: until the ring ends, and from its start
endstruc

job_attention:                          ; one chunk per token and head
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, A_size
        mov     r15, [run_from]
        mov     r14, [r15+OP.p]         ; the layer
        mov     eax, edi
        imul    rax, [scr_bytes]
        add     rax, [scr_base]
        mov     [rsp+A.scores], rax
.next:
        CHUNK   eax, .done
        xor     edx, edx
        div     dword [r14+LY.heads]
        mov     ebx, eax                ; token
        mov     ebp, edx                ; head
        mov     [rsp+A.head], ebp
        AT      rcx, from
        mov     eax, [r14+LY.hkp]
        imul    eax, ebp
        lea     rcx, [rcx+rax*4]
        mov     [rsp+A.query], rcx
        AT      rcx, to
        mov     eax, [r14+LY.hvp]
        imul    eax, ebp
        lea     rcx, [rcx+rax*4]
        mov     [rsp+A.out], rcx
        mov     eax, [r15+OP.j]
        call    ref_at
        mov     [rsp+A.rel], rax
        ; keys and values of the head it shares with others
        mov     eax, ebp
        mul     dword [r14+LY.kv_heads]
        div     dword [r14+LY.heads]
        imul    eax, [r14+LY.ring]
        mov     ecx, [r14+LY.kcell]
        imul    rcx, rax
        add     rcx, [r14+LY.kcache]
        mov     [rsp+A.keys], rcx
        mov     ecx, [r14+LY.vcell]
        imul    rcx, rax
        add     rcx, [r14+LY.vcache]
        mov     [rsp+A.values], rcx
        cmp     dword [r15+OP.i], 0
        jne     .chosen
        ; positions it may see: from r12d up to r13d, the last one is its own
        mov     ecx, [d_pos]
        add     ecx, [d_first]
        add     ecx, ebx
        mov     [rsp+A.pos], ecx
        xor     r12d, r12d
        cmp     dword [r14+LY.sees], 0
        jne     .whole
        lea     r13d, [rcx+1]
        cmp     dword [rc_both], BOTH_NONE
        jne     .both
        cmp     dword [vs_square], 0
        je      .window
        ; a token of a picture sees the whole picture: those that follow, too
        mov     rdi, [d_tokens]
        mov     eax, [d_first]
        add     eax, ebx
        mov     edx, [rdi+rax*4]
        cmp     edx, IMG_BASE
        jb      .window
        shr     edx, 16
.in_picture:
        inc     eax
        cmp     eax, [d_n]
        jae     .window
        mov     esi, [rdi+rax*4]
        shr     esi, 16
        cmp     esi, edx
        jne     .window
        inc     r13d
        jmp     .in_picture
.window:
        cmp     dword [r14+LY.window], 0
        je      .from
        cmp     dword [r14+LY.chunked], 0
        jne     .chunk
        mov     eax, ecx
        sub     eax, [r14+LY.window]
        inc     eax
        cmovns  r12d, eax
        jmp     .from
.chunk:
        mov     eax, ecx
        xor     edx, edx
        div     dword [r14+LY.window]
        mov     r12d, ecx
        sub     r12d, edx
        jmp     .from
.both:                                  ; it sees those that follow, too
        mov     r13d, [d_pos]
        add     r13d, [d_n]
        cmp     dword [rc_both], BOTH_WINDOW
        jne     .window
        mov     edx, [r14+LY.window]
        test    edx, edx
        jz      .from
        shr     edx, 1                  ; half of the window lies on each side
        mov     eax, ecx
        sub     eax, edx
        cmovns  r12d, eax
        lea     eax, [rcx+rdx+1]
        cmp     eax, r13d
        cmovb   r13d, eax
        jmp     .from
.whole:                                 ; all of this batch, or what the encoder has read
        mov     r13d, [d_n]
        cmp     dword [r14+LY.sees], SEES_TEXT
        je      .from
        mov     r13d, [seq_n]
        cmp     r13d, 1
        adc     r13d, 0
.from:
        mov     [rsp+A.first], r12d
        sub     r13d, r12d              ; so many
        mov     eax, r12d
        xor     edx, edx
        mov     ecx, [r14+LY.ring]
        div     ecx
        sub     ecx, edx                ; cells until the ring wraps around
        cmp     ecx, r13d
        cmova   ecx, r13d
        mov     [rsp+A.two], edx
        mov     [rsp+A.two+4], ecx
        mov     dword [rsp+A.two+8], 0
        mov     eax, r13d
        sub     eax, ecx
        mov     [rsp+A.two+12], eax
        cmp     eax, 1
        mov     eax, 2
        sbb     eax, 0
        mov     [rsp+A.runs], eax
        lea     rax, [rsp+A.two]
.listed:
        mov     [rsp+A.list], rax

        mov     rbx, rax
        mov     ebp, [rsp+A.runs]
        mov     r12, [rsp+A.scores]
.score:
        mov     rdi, [rsp+A.query]
        movsxd  rsi, dword [rbx]        ; (a cell in the cache of another layer may be before this one)
        mov     eax, [r14+LY.kcell]
        imul    rsi, rax
        add     rsi, [rsp+A.keys]
        mov     edx, [rbx+4]
        mov     rcx, r12
        lea     r12, [r12+rdx*4]
        mov     r8d, [r14+LY.hkp]
        call    [kc_dots]
        add     rbx, 8
        dec     ebp
        jnz     .score
        cmp     dword [rc_softcap], 0
        jne     .softcap
.capped:
        cmp     dword [rc_alibi], 0
        jne     .alibi
        cmp     qword [r14+LY.bias], 0
        jne     .distance
.biased:
        cmp     dword [r15+OP.j], 0
        jne     .relative
        mov     rdi, [rsp+A.scores]
        mov     esi, r13d
        mov     rax, [r14+S_SINKS+SL.w]
        test    rax, rax
        jnz     .sink
.soft:
        call    [k_softmax]

        mov     rdi, [rsp+A.out]
        mov     ecx, [r14+LY.hvp]
        xor     eax, eax
        rep     stosd
        mov     rbx, [rsp+A.list]
        mov     ebp, [rsp+A.runs]
        mov     r12, [rsp+A.scores]
.sum:
        mov     rdi, [rsp+A.out]
        movsxd  rsi, dword [rbx]
        mov     eax, [r14+LY.vcell]
        imul    rsi, rax
        add     rsi, [rsp+A.values]
        mov     edx, [rbx+4]
        mov     rcx, r12
        lea     r12, [r12+rdx*4]
        mov     r8d, [r14+LY.hvp]
        call    [kc_wsum]
        add     rbx, 8
        dec     ebp
        jnz     .sum
        cmp     dword [kc_exact], 0
        jne     .next
        mov     rdi, [rsp+A.out]
        mov     ecx, [r14+LY.hvp]
        call    [k_weave]
        jmp     .next
.done:
        add     rsp, A_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.chosen:                                ; only some positions
        mov     eax, [r15+OP.i]
        call    ref_at
        mov     ecx, [r14+LY.picks]
        test    ecx, ecx
        jz      .together
        push    rax                     ; a list for the heads that share keys
        mov     eax, ebp
        mul     dword [r14+LY.kv_heads]
        div     dword [r14+LY.heads]
        imul    ecx, eax
        pop     rax
        lea     rax, [rax+rcx*4]
.together:
        mov     ecx, [rax]
        mov     [rsp+A.runs], ecx
        mov     r13d, [rax+4]
        add     rax, 8
        jmp     .listed

.softcap:                               ; score = cap * tanh(score * scale / cap)
        mov     rdi, [rsp+A.scores]
        mov     ecx, r13d
        movss   xmm0, [rc_softcap]
        movss   xmm1, [r14+LY.kq]
        divss   xmm1, xmm0
        call    [k_tanhs]
        jmp     .capped
.alibi:                                 ; score -= slope of the head * distance
        mov     rdi, [rsp+A.scores]
        mov     eax, [rsp+A.first]
        sub     eax, [rsp+A.pos]
        cvtsi2ss xmm0, eax
        lea     rax, [alibi_slopes]
        mov     ecx, [rsp+A.head]
        movss   xmm1, [rax+rcx*4]
        mov     ecx, r13d
        call    [k_tent]
        jmp     .biased
.distance:                              ; score += the number of the head for this distance
        mov     eax, [rsp+A.head]
        imul    eax, eax, AWAYS
        mov     rsi, [r14+LY.bias]
        lea     rsi, [rsi+rax*4+AWAY*4]
        mov     rdi, [rsp+A.scores]
        mov     edx, [rsp+A.first]
        sub     edx, [rsp+A.pos]
        mov     ecx, r13d
        mov     r8d, -AWAY
        mov     r9d, AWAY
.distance_next:
        mov     eax, edx
        cmp     eax, r8d
        cmovl   eax, r8d
        cmp     eax, r9d
        cmovg   eax, r9d
        cdqe
        movss   xmm0, [rdi]
        addss   xmm0, [rsi+rax*4]
        movss   [rdi], xmm0
        add     rdi, 4
        inc     edx
        dec     ecx
        jnz     .distance_next
        jmp     .biased
.relative:                              ; what the distance is worth: a row of numbers times those of the query
        mov     ebp, [r14+LY.extent]
        cmp     ebp, r13d
        cmova   ebp, r13d               ; so many positions are not too far away
        mov     eax, r13d
        sub     eax, ebp
        mov     rbx, [rsp+A.scores]
        lea     rbx, [rbx+rax*4]
        mov     eax, [r14+LY.extent]
        sub     eax, ebp
        imul    eax, [rc_rel]
        mov     r12, [r14+LY.rel]
        lea     r12, [r12+rax*4]
.some:                                  ; 256 at a time, there is room for them behind the scores
        mov     eax, [n_ctx]
        mov     rcx, [rsp+A.scores]
        lea     rcx, [rcx+rax*4+256]
        mov     edx, 256
        cmp     edx, ebp
        cmova   edx, ebp
        mov     rsi, r12
        mov     r8d, [rc_rel]
        mov     eax, [rsp+A.head]
        imul    eax, r8d
        mov     rdi, [rsp+A.rel]
        lea     rdi, [rdi+rax*4]
        push    rcx
        push    rdx
        call    [k_dots]
        pop     rcx
        pop     rsi
        mov     eax, ecx
        imul    eax, [rc_rel]
        lea     r12, [r12+rax*4]
        sub     ebp, ecx
.add_four:                              ; (what follows the last score is written later)
        movups  xmm0, [rsi]
        movups  xmm1, [rbx]
        addps   xmm0, xmm1
        movups  [rbx], xmm0
        add     rsi, 16
        add     rbx, 16
        sub     ecx, 4
        ja      .add_four
        test    ebp, ebp
        jnz     .some
        ; the threshold: a position that holds nothing has the score 0
        mov     eax, [rc_rel]
        imul    eax, [r14+LY.heads]
        add     eax, [rsp+A.head]
        mov     rcx, [rsp+A.rel]
        xorps   xmm0, xmm0
        xorps   xmm1, xmm1
        subss   xmm0, [rcx+rax*4]
        mov     rdi, [rsp+A.scores]
        mov     ecx, r13d
        call    [k_ramp]
        mov     rdi, [rsp+A.scores]
        mov     dword [rdi+r13*4], 0
        lea     esi, [r13+1]
        jmp     .soft
.sink:                                  ; one more score, for a position that holds nothing
        mov     rax, [rax+TN.data]
        mov     ecx, [rsp+A.head]
        mov     eax, [rax+rcx*4]
        mov     [rdi+rsi*4], eax
        inc     esi
        jmp     .soft

; Slopes: powers of 2^(-max/n) for n heads, n a power of two; the heads that are
; more take every second one of those for 2n.
alibi_init:                             ; edi = heads
        SAVE    rbx, r12, r13
        sub     rsp, 16
        mov     r12d, edi
        bsr     ecx, edi
        mov     r13d, 1
        shl     r13d, cl                ; n
        lea     rbx, [alibi_slopes]
        xor     edx, edx
.next:
        mov     [rsp], edx
        lea     eax, [rdx+1]
        mov     ecx, r13d
        cmp     edx, r13d
        jb      .power
        mov     eax, edx
        sub     eax, r13d
        lea     eax, [rax*2+1]
        add     ecx, ecx
.power:                                 ; 2^(-max * eax / ecx)
        cvtsi2sd xmm0, eax
        cvtsi2sd xmm1, ecx
        divsd   xmm0, xmm1
        cvtss2sd xmm1, [rc_alibi_max]
        mulsd   xmm0, xmm1
        mulsd   xmm0, [m_ln2]
        xorpd   xmm0, [m_signbit]
        call    exp_d
        cvtsd2ss xmm0, xmm0
        mov     edx, [rsp]
        movss   [rbx+rdx*4], xmm0
        inc     edx
        cmp     edx, r12d
        jb      .next
        add     rsp, 16
        RESTORE rbx, r12, r13
        ret

; Forgets the tokens from position edi on, so that others can follow there.
; A sliding window layer has overwritten what is older than its ring; when
; something needed is gone, everything is forgotten.  -> eax = tokens kept
cache_rewind:
        mov     eax, [n_past]
        cmp     edi, eax
        jae     .ret
        mov     eax, edi
        call    state_rewind            ; recurrent layers can only go back to certain places
        mov     edi, eax
        lea     r8, [layers]
        mov     ecx, [hp_layers]
.layer:
        mov     edx, [r8+LY.window]
        test    edx, edx
        jz      .next
        ; the next token sees positions from edi - window + 1 on; the oldest
        ; one that is left is n_high - ring
        mov     r9d, [n_high]
        sub     r9d, [r8+LY.ring]
        jle     .next                   ; nothing was overwritten yet
        lea     r10d, [rdi+1]
        sub     r10d, edx
        cmp     r10d, r9d
        jge     .next
        xor     eax, eax
        jmp     .set
.next:
        add     r8, LY_size
        dec     ecx
        jnz     .layer
.set:
        mov     [n_past], eax
        test    eax, eax
        jnz     .ret
        mov     dword [n_high], 0
        call    state_clear
.ret:
        ret
