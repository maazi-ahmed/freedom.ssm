; ======================================================================
; steer.asm - models that think more or less because a vector is added to
;             what their experts say (Raon 1).  How much of it belongs to
;             a name: "low", "medium", "high" ...
; ======================================================================

section .mbss
        alignb  8
steer_names     resq 1                  ; entries of the model file, or 0
steer_alphas    resq 1
steer_first     resd 1                  ; how much of the vector, when nobody says anything,
steer_wish      resd 1                  ;   for the next reply,
steer_now       resd 1                  ;   and for the tokens in the cache
steer_off       resd 1                  ; 1 = the request wants no thoughts

section CODE

steer_settings:                         ; before the plan is built
        SAVE    rbx, r12, r13
        LSTR    rdi, esi, ".reasoning_effort.alpha"
        call    kv_arch
        mov     [steer_alphas], rax
        test    rax, rax
        jz      .ret
        LSTR    rdi, esi, ".reasoning_effort.names"
        call    kv_arch
        mov     [steer_names], rax
        test    rax, rax
        jz      .ret
        cmp     dword [rax+KV.type], GV_ARR
        jne     not_supported
        mov     rcx, [rax+KV.val]
        cmp     dword [rcx], GV_STR
        jne     not_supported
        LSTR    rdi, esi, ".reasoning_effort.default"
        call    kv_arch
        test    rax, rax
        jz      .ret
        mov     rdi, rax
        call    kv_text
        mov     rdi, rax
        mov     esi, edx
        call    steer_find
        js      not_supported
        movss   [steer_first], xmm0
        movss   [steer_wish], xmm0
        movss   [steer_now], xmm0
.ret:
        RESTORE rbx, r12, r13
        ret

steer_find:                             ; rdi, esi = name -> xmm0 = how much, eax = its number;  SF: there is no such name
        SAVE    rbx, r12, r13, r14, r15
        mov     r12, rdi
        mov     r13d, esi
        mov     rax, [steer_names]
        mov     rax, [rax+KV.val]
        mov     r14, [rax+4]            ; how many
        lea     r15, [rax+12]
        xor     ebx, ebx
.next:
        cmp     rbx, r14
        jae     .none
        mov     rcx, [r15]
        lea     rdx, [r15+8]
        lea     r15, [rdx+rcx]
        cmp     ecx, r13d
        jne     .other
        mov     rdi, r12
        mov     rsi, rdx
        repe    cmpsb
        je      .found
.other:
        inc     ebx
        jmp     .next
.found:
        mov     rdi, [steer_alphas]
        mov     esi, ebx
        xorps   xmm0, xmm0
        call    hp_layer_f
        mov     eax, ebx
        jmp     .ret
.none:
        mov     eax, -1
.ret:
        test    eax, eax
        RESTORE rbx, r12, r13, r14, r15
        ret

steer_reset:                            ; the next request may say nothing about it
        mov     eax, [steer_first]
        mov     [steer_wish], eax
        mov     dword [steer_off], 0
        ret

steer_choose:                           ; rax, rdx = "reasoning_effort" of a request, or V_UNDEF
        cmp     qword [steer_names], 0
        je      .ret
        cmp     dword [steer_off], 0
        jne     .none
        cmp     eax, V_STR
        jne     steer_reset
        mov     rdi, rdx
        mov     rsi, rax
        shr     rsi, 32
        cmp     esi, 4
        jne     .name
        cmp     dword [rdi], 'none'
        je      .none
.name:
        call    steer_find
        js      .unknown
.set:
        movss   [steer_wish], xmm0
        mov     dword [steer_off], 0
.ret:
        ret
.none:                                  ; no thoughts: what the file says about "none", or a tenth
        LSTR    rdi, esi, "none"
        call    steer_find
        js      .tenth
        xorps   xmm1, xmm1
        ucomiss xmm0, xmm1
        ja      .set
.tenth:
        movss   xmm0, [f_0p1]
        jmp     .set
.unknown:
        DIE     "this model does not know the reasoning effort of the request"

steer_ffn:                              ; the hook of a layer: feed forward, and then the vector
        push    rdx
        call    ffn_std
        pop     rsi
        HAS     S_STEER, .ret
        push    rsi
        lea     rdi, [r15+S_STEER]
        mov     esi, [hp_embd]
        call    slot_floats
        pop     rsi
        push    rax
        lea     rdi, [c_steer]
        xor     edx, edx
        mov     ecx, [hp_embd]
        xor     r8d, r8d
        xor     r9d, r9d
        call    col_op
        pop     qword [rax+OP.p]
.ret:
        ret

c_steer:                                ; a += the vector p, as much of it as the reply wants
        AT      rdi, to
        mov     rsi, [r15+OP.p]
        mov     ecx, [r15+OP.n]
        movss   xmm0, [steer_now]
        jmp     [k_axpy]
