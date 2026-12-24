; ======================================================================
; batch.asm - tokens of several texts in one batch
; ======================================================================
;
; What the model remembers of a text stands in one piece of memory, a region (RG): the first one
; is where engine.asm has put it, the others look the same.  To enter a region is to move the
; addresses in the layers there.
;
; A batch is a list of runs (RUN): tokens that follow each other in one text.  Every run has some
; of the columns.  Most of the work - matrices, norms, experts - does not care which text a
; column belongs to, and is done for all columns at once: that is why it pays.  All other
; operations are done run after run: for each of them the buffers, the tables of the positions
; and the region are moved, so that they see nothing but their own tokens and need not know
; that there are others.  What batch_shared does not name is done in this careful way.

SEATS_MAX       equ 64                  ; texts at the same time

struc RG                                ; what the model remembers of a text
  .base         resq 1
  .ids          resq 1                  ; its tokens
  .past         resd 1                  ; as n_past, n_high, steer_now, snap_*
  .high         resd 1
  .steer        resd 1
  .lora         resd LORA_MOST          ; how much of each adapter, see lora.asm
  .snap_next    resd 1
  .snap_due     resd 1
  .snap_pos     resd SNAPS_MAX
  .busy         resd 1                  ; 1 = a reply works with it
  .used         resd 1                  ; when it was used, the larger the later
                alignb 8
endstruc

struc RUN                               ; some tokens of one text
  .region       resq 1
  .tokens       resq 1
  .scores       resq 1                  ; after the batch: the scores of the first token that has them
  .n            resd 1                  ; how many tokens,
  .want         resd 1                  ;   and how many of them, the last ones, need scores
  .first        resd 1                  ; its first column now,
  .cols         resd 1                  ;   how many it has,
  .skip         resd 1                  ;   and which token the first of them is
  .place        resd 1                  ; its first column in the beginning
endstruc

OC_SHARED       equ 0                   ; an operation for all columns at once,
OC_OWN          equ 1                   ;   for the columns of one run after the other,
OC_CROP         equ 2                   ;   and b_crop

section .data
        align   8, db 0
logit_cols      dd 1                    ; so many columns can have scores
opt_seats_test  dd 0                    ; --seats-test N, with --ids

section .mbss
        alignb  8
kv_base         resq 1                  ; the first region, kv_total bytes
regions         resb SEATS_MAX * RG_size
region_now      resq 1                  ; the one whose addresses are in the layers
regions_n       resd 1
ba_n            resd 1                  ; runs of this batch,
ba_runs         resq 1                  ;   and where they are
ba_cols         resd 1                  ; columns of all runs together
ba_cropped      resd 1
ba_class        resq 1                  ; OC_* of every operation
ba_bufs         resq BUFS               ; where the buffers begin for all runs,
ba_tabs         resq ROPES_MAX          ;   the tables of the positions,
ba_sel          resq 1                  ;   the choice of experts,
ba_w            resq 1
ba_xk           resq 1                  ;   and the numbers of 8 bits
ba_xb           resq 1

section .rdata
        align   4, db 0
batch_shared:   dd      b_mul, b_moe, b_heads_mul, c_norm, c_add, c_addf, c_mul, c_copy, c_scale, c_shift, c_mulp, c_addp
                dd      c_divp, c_clamp, c_softcap, c_act, c_gate, c_heads_mul, c_heads, c_quant, c_query, c_parts
                dd      c_route, c_regroup, c_or_none, c_mix, c_clip, c_control, c_learned, c_as_long, c_streams_blend
                dd      c_small_mul, c_sparse, c_hyper, c_turn, c_turn_back, c_addw, c_heads_addw, c_streams_read
                dd      c_lora, c_lora_experts
                dd      c_streams_write, c_streams_mean, c_streams_add, c_hrm_load, c_cham_qkbias, c_cham_mask
                dd      b_net, b_take
  %ifdef VULKAN
                dd      b_gpu                   ; (it knows the runs)
  %endif
                dd      0

section CODE

; ---- regions --------------------------------------------------------------

regions_begin:                          ; after engine_init
        SAVE    rbx, r12, r13
        lea     rax, [regions]
        mov     [region_now], rax
        mov     dword [regions_n], 1
        call    lora_first
        mov     rcx, [kv_base]
        mov     [rax+RG.base], rcx
        lea     rcx, [cache_room]
        mov     [cache_ids], rcx
        mov     [rax+RG.ids], rcx
        ; what kind is every operation of?
        mov     rax, [plan_end]
        sub     rax, [plan_base]
        xor     edx, edx
        mov     ecx, OP_size
        div     rcx
        lea     rdi, [rax+1]
        call    mem_alloc
        mov     [ba_class], rax
        mov     r12, rax
        mov     rbx, [plan_base]
        lea     r13, [image_base]
.op:
        cmp     rbx, [plan_end]
        jae     .done
        mov     rcx, [rbx+OP.fn]
        sub     rcx, r13
        lea     rdx, [batch_shared]
        xor     eax, eax
.look:
        mov     r8d, [rdx]
        test    r8d, r8d
        jz      .own
        add     rdx, 4
        cmp     r8, rcx
        jne     .look
        jmp     .known
.own:
        inc     eax
        lea     rdx, [b_crop]
        cmp     rdx, [rbx+OP.fn]
        jne     .known
        inc     eax
.known:
        mov     [r12], al
        inc     r12
        add     rbx, OP_size
        jmp     .op
.done:
        RESTORE rbx, r12, r13
        ret

region_new:                             ; -> rax = one more region, empty; when there is no memory plat_alloc fails
        SAVE    rbx
        mov     eax, [regions_n]
        cmp     eax, SEATS_MAX
        jae     .many
        imul    ebx, eax, RG_size
        lea     rax, [regions]
        add     rbx, rax
        mov     eax, [n_ctx]
        lea     rdi, [rax*4+64]
        add     rdi, [kv_total]
        call    mem_alloc
        mov     [rbx+RG.base], rax
        add     rax, [kv_total]
        mov     [rbx+RG.ids], rax
        mov     edi, [regions_n]
        inc     dword [regions_n]
        call    gpu_region
        mov     rax, rbx
        call    lora_first
        mov     rax, rbx
        RESTORE rbx
        ret
.many:
        DIE     "too many texts at the same time"

region_enter:                           ; rdi = region: from now on it is the one that the layers know; rax, rdi kept
        mov     r8, [region_now]
        cmp     rdi, r8
        jne     .other
        ret
.other:
        SAVE    rax, rdi, rsi
        mov     eax, [n_past]
        mov     [r8+RG.past], eax
        mov     eax, [n_high]
        mov     [r8+RG.high], eax
        mov     eax, [steer_now]
        mov     [r8+RG.steer], eax
        mov     eax, [snap_next]
        mov     [r8+RG.snap_next], eax
        mov     eax, [snap_due]
        mov     [r8+RG.snap_due], eax
        mov     r9, rdi
        lea     rsi, [snap_pos]
        lea     rdi, [r8+RG.snap_pos]
        mov     ecx, SNAPS_MAX
        rep     movsd
        mov     [region_now], r9
        mov     eax, [r9+RG.past]
        mov     [n_past], eax
        mov     eax, [r9+RG.high]
        mov     [n_high], eax
        mov     eax, [r9+RG.steer]
        mov     [steer_now], eax
        mov     eax, [r9+RG.snap_next]
        mov     [snap_next], eax
        mov     eax, [r9+RG.snap_due]
        mov     [snap_due], eax
        lea     rsi, [r9+RG.snap_pos]
        lea     rdi, [snap_pos]
        mov     ecx, SNAPS_MAX
        rep     movsd
        mov     rax, [r9+RG.ids]
        mov     [cache_ids], rax
        mov     rax, [r9+RG.base]
        sub     rax, [r8+RG.base]       ; so far away
%macro MOVE_REGION 1
        xor     r8d, r8d
        cmp     [%1], r8
        cmovne  r8, rax
        add     [%1], r8
%endmacro
        MOVE_REGION state_base
        MOVE_REGION snap_base
        lea     rdx, [layers]
        mov     ecx, [hp_layers]
.layer:
        MOVE_REGION rdx+LY.kcache
        MOVE_REGION rdx+LY.vcache
        MOVE_REGION rdx+LY.pool
        MOVE_REGION rdx+LY.state
        add     rdx, LY_size
        dec     ecx
        jnz     .layer
        RESTORE rax, rdi, rsi
        ret

; ---- a batch of several runs ------------------------------------------------

; rdi = the runs, esi = how many: at most n_batch tokens and logit_cols scores in all of them together.  They are
; added to their texts
batch_run:
        SAVE    rbx, rbp, r12, r13, r14, r15
        cmp     esi, 1
        jne     .several
        cmp     dword [rdi+RUN.want], 1
        ja      .several
        mov     rbx, rdi
        mov     rdi, [rbx+RUN.region]
        call    region_enter
        mov     rdi, [rbx+RUN.tokens]
        mov     esi, [rbx+RUN.n]
        mov     edx, [rbx+RUN.want]     ; (DO_KEEP or DO_LOGITS)
        call    decode_alone
        mov     rax, [bufs + B_L*BF_size + BF.ptr]
        mov     [rbx+RUN.scores], rax
        jmp     .ret
.several:
        mov     [ba_runs], rdi
        mov     [ba_n], esi
        mov     dword [ba_cropped], 0
        mov     dword [ba_active], 1
        mov     dword [d_all], 0
        call    batch_home_keep
        ; the tokens, the snapshots and the angles of every run
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
        xor     r12d, r12d              ; column
        xor     r14d, r14d              ; 1 = somebody wants scores
.begin:
        mov     eax, [rbx+RUN.n]
        mov     [rbx+RUN.first], r12d
        mov     [rbx+RUN.place], r12d
        mov     [rbx+RUN.cols], eax
        mov     dword [rbx+RUN.skip], 0
        add     r12d, eax
        or      r14d, [rbx+RUN.want]
        call    batch_enter
        mov     edi, [n_past]
        shl     rdi, 2
        add     rdi, [cache_ids]
        mov     rsi, [rbx+RUN.tokens]
        mov     ecx, [rbx+RUN.n]
        rep     movsd
        call    state_save
        call    rope_prepare
        add     rbx, RUN_size
        dec     ebp
        jnz     .begin
        mov     [ba_cols], r12d
        ; operations of the same kind together
        mov     r12, [plan_base]
        mov     r15, [plan_end]
        test    r14d, r14d
        cmovz   r15, [plan_keep]
        mov     r14, [ba_class]
.kind:
        cmp     r12, r15
        jae     .calculated
        movzx   eax, byte [r14]
        mov     r13, r12
.same:
        inc     r14
        add     r13, OP_size
        cmp     r13, r15
        jae     .part
        cmp     [r14], al
        je      .same
.part:                                  ; from r12 to r13
        cmp     eax, OC_OWN
        je      .own
        ja      .crop
        call    batch_home
        push    r15
        call    plan_run
        pop     r15
        jmp     .kind
.own:
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
.run:
        cmp     dword [rbx+RUN.cols], 0
        je      .run_next
        call    batch_enter
        SAVE    rbx, rbp, r12, r15
        call    plan_run
        RESTORE rbx, rbp, r12, r15
.run_next:
        add     rbx, RUN_size
        dec     ebp
        jnz     .run
        mov     r12, r13
        jmp     .kind
.crop:
        call    batch_home
        call    batch_crop
        mov     r12, r13
        jmp     .kind
.calculated:
        call    batch_home
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
.end:
        mov     rdi, [rbx+RUN.region]
        call    region_enter
        mov     eax, [rbx+RUN.n]
        add     eax, [n_past]
        mov     [n_past], eax
        cmp     eax, [n_high]
        jbe     .not_high
        mov     [n_high], eax
.not_high:
        mov     eax, [bufs + B_L*BF_size + BF.stride]
        mov     ecx, [rbx+RUN.first]
        imul    rax, rcx
        add     rax, [bufs + B_L*BF_size + BF.ptr]
        mov     [rbx+RUN.scores], rax
        add     rbx, RUN_size
        dec     ebp
        jnz     .end
        mov     dword [ba_active], 0
.ret:
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

batch_home_keep:                        ; notes where everything is when all runs count
        lea     rsi, [bufs]
        lea     rdi, [ba_bufs]
        mov     ecx, BUFS
.buffer:
        mov     rax, [rsi+BF.ptr]
        stosq
        add     rsi, BF_size
        dec     ecx
        jnz     .buffer
        lea     rsi, [ropes]
        lea     rdi, [ba_tabs]
        mov     ecx, [ropes_n]
.table:
        dec     ecx
        js      .tables
        mov     rax, [rsi+RC.tab]
        stosq
        add     rsi, RC_size
        jmp     .table
.tables:
        mov     rax, [moe_sel]
        mov     [ba_sel], rax
        mov     rax, [moe_w]
        mov     [ba_w], rax
        mov     rax, [buf_xk]
        mov     [ba_xk], rax
        mov     rax, [buf_xb]
        mov     [ba_xb], rax
        ret

batch_move:                             ; the column edi is the first one from now on, and esi for the positions
        lea     r8, [bufs]
        lea     r9, [ba_bufs]
        mov     ecx, BUFS
.buffer:
        mov     eax, [r8+BF.stride]
        imul    rax, rdi
        add     rax, [r9]
        mov     [r8+BF.ptr], rax
        add     r8, BF_size
        add     r9, 8
        dec     ecx
        jnz     .buffer
        lea     r8, [ropes]
        lea     r9, [ba_tabs]
        mov     ecx, [ropes_n]
.table:
        dec     ecx
        js      .tables
        mov     rax, [r8+RC.stride]
        imul    rax, rsi
        add     rax, [r9]
        mov     [r8+RC.tab], rax
        add     r8, RC_size
        add     r9, 8
        jmp     .table
.tables:
        mov     eax, [moe_row]
        imul    rax, rdi
        shl     rax, 2
        mov     rcx, rax
        add     rax, [ba_sel]
        mov     [moe_sel], rax
        add     rcx, [ba_w]
        mov     [moe_w], rcx
        mov     rax, [xk_stride]
        imul    rax, rdi
        add     rax, [ba_xk]
        mov     [buf_xk], rax
        mov     rax, [xb_stride]
        imul    rax, rdi
        add     rax, [ba_xb]
        mov     [buf_xb], rax
        ret

batch_home:                             ; all columns
        xor     edi, edi
        xor     esi, esi
        call    batch_move
        mov     eax, [ba_cols]
        mov     [d_cols], eax
        mov     dword [d_first], 0
        ret

batch_enter:                            ; only those of the run rbx
        mov     edi, [rbx+RUN.first]
        mov     esi, [rbx+RUN.place]
        call    batch_move
        mov     rdi, [rbx+RUN.region]
        call    region_enter
        mov     rax, [rbx+RUN.tokens]
        mov     [d_tokens], rax
        mov     eax, [rbx+RUN.n]
        mov     [d_n], eax
        dec     eax
        mov     [d_pick], eax
        mov     eax, [n_past]
        mov     [d_pos], eax
        mov     eax, [rbx+RUN.cols]
        mov     [d_cols], eax
        mov     eax, [rbx+RUN.skip]
        mov     [d_first], eax
        ret

batch_crop:                             ; r12 = b_crop: every run keeps the columns that need scores, side by side
        SAVE    rbx, rbp, r13, r14
        cmp     dword [ba_cropped], 0
        jne     .ret
        inc     dword [ba_cropped]
        mov     rbx, [ba_runs]
        mov     ebp, [ba_n]
        xor     r13d, r13d              ; columns that are kept
.run:
        mov     eax, [rbx+RUN.cols]
        mov     ecx, [rbx+RUN.want]
        cmp     ecx, eax
        cmova   ecx, eax
        sub     eax, ecx
        mov     [rbx+RUN.skip], eax
        mov     r14d, [rbx+RUN.first]
        add     r14d, eax               ; from there
        mov     [rbx+RUN.first], r13d
        mov     [rbx+RUN.cols], ecx
.column:
        test    ecx, ecx
        jz      .next
        push    rcx
        cmp     r13d, r14d
        je      .there
        xor     edx, edx
        lea     r9, [bufs]
.buffer:
        bt      [r12+OP.i], edx
        jnc     .skip
        mov     r8d, [r9+BF.stride]
        mov     rsi, r8
        imul    rsi, r14
        add     rsi, [r9+BF.ptr]
        mov     rdi, r8
        imul    rdi, r13
        add     rdi, [r9+BF.ptr]
        mov     ecx, r8d
        shr     ecx, 2
        rep     movsd
.skip:
        add     r9, BF_size
        inc     edx
        cmp     edx, BUFS
        jb      .buffer
.there:
        pop     rcx
        inc     r13d
        inc     r14d
        dec     ecx
        jmp     .column
.next:
        add     rbx, RUN_size
        dec     ebp
        jnz     .run
        mov     [ba_cols], r13d
.ret:
        RESTORE rbx, rbp, r13, r14
        ret

; ---- a test -------------------------------------------------------------------

; --ids FILE --seats-test N: N texts are read side by side, in batches of changing sizes, and then each of them
; alone.  The scores must be the same
TEST_RUNS       equ 8
struc TS                                ; scores that are compared
  .text         resd 1
  .at           resd 1                  ; tokens before them, with their own
  .next:                                ; hp_vocab floats follow
endstruc

section .bss
        alignb  8
bt_runs         resb TEST_RUNS * RUN_size
bt_at           resd TEST_RUNS
bt_n            resd 1                  ; tokens of a text
bt_texts        resd 1
bt_list         resq 1
bt_end          resq 1
bt_step         resd 1
bt_worst        resd 1
bt_most         resd 1
                resd 1
section CODE

bt_token:                               ; esi = place, edi = text -> the address of the token
        imul    eax, edi, 13
        add     eax, esi
        xor     edx, edx
        div     dword [bt_n]
        lea     rax, [tokens]
        lea     rax, [rax+rdx*4]
        ret

batch_test:                             ; ebx = tokens in tokens[]
        mov     [bt_n], ebx
        mov     eax, [opt_seats_test]
        cmp     eax, TEST_RUNS
        jbe     .texts
        mov     eax, TEST_RUNS
.texts:
        mov     [bt_texts], eax
        mov     r12d, eax
.region:
        dec     r12d
        jz      .regions
        call    region_new
        jmp     .region
.regions:
        ; every text in a row of its own: text, tokens
        mov     eax, [bt_n]
        imul    eax, [bt_texts]
        lea     rdi, [rax*4+64]
        call    plat_alloc
        mov     r15, rax
        xor     r12d, r12d
.row:
        xor     r13d, r13d
.token:
        mov     esi, r13d
        mov     edi, r12d
        call    bt_token
        mov     ecx, [rax]
        mov     eax, r12d
        imul    eax, [bt_n]
        add     eax, r13d
        mov     [r15+rax*4], ecx
        inc     r13d
        cmp     r13d, [bt_n]
        jb      .token
        inc     r12d
        cmp     r12d, [bt_texts]
        jb      .row
        mov     eax, [hp_vocab]
        lea     rdi, [rax*4+TS_size]
        mov     eax, [bt_n]
        imul    eax, [bt_texts]
        inc     eax
        imul    rdi, rax
        call    plat_alloc
        mov     [bt_list], rax
        mov     [bt_end], rax
.step:                                  ; a batch
        inc     dword [bt_step]
        lea     rbx, [bt_runs]
        xor     r12d, r12d              ; text
        xor     r13d, r13d              ; tokens
        xor     r14d, r14d              ; runs
        xor     ebp, ebp                ; scores
.text:
        mov     eax, [bt_step]          ; from 0 to 6 tokens
        imul    eax, eax, 5
        lea     eax, [rax+r12*2]
        add     eax, r12d
        imul    eax, eax, 11
        shr     eax, 2
        xor     edx, edx
        mov     ecx, 7
        div     ecx
        lea     rcx, [bt_at]
        mov     eax, [bt_n]
        sub     eax, [rcx+r12*4]
        cmp     edx, eax
        cmova   edx, eax
        mov     eax, [n_batch]
        sub     eax, r13d
        cmp     edx, eax
        cmova   edx, eax
        test    edx, edx
        jz      .text_next
        mov     [rbx+RUN.n], edx
        mov     esi, [rcx+r12*4]
        add     [rcx+r12*4], edx
        add     r13d, edx
        mov     eax, r12d
        imul    eax, [bt_n]
        add     eax, esi
        lea     rax, [r15+rax*4]
        mov     [rbx+RUN.tokens], rax
        imul    eax, r12d, RG_size
        lea     rcx, [regions]
        add     rax, rcx
        mov     [rbx+RUN.region], rax
        mov     eax, [bt_step]          ; the scores of 0, 1 or 2 of them
        add     eax, r12d
        push    rdx
        xor     edx, edx
        mov     ecx, 3
        div     ecx
        pop     rax
        cmp     edx, eax
        cmova   edx, eax
        mov     eax, [logit_cols]
        sub     eax, ebp
        cmp     edx, eax
        cmova   edx, eax
        mov     [rbx+RUN.want], edx
        add     ebp, edx
        add     rbx, RUN_size
        inc     r14d
.text_next:
        inc     r12d
        cmp     r12d, [bt_texts]
        jb      .text
        test    r14d, r14d
        jz      .over
        lea     rdi, [bt_runs]
        mov     esi, r14d
        call    batch_run
        ; the scores are kept
        lea     rbx, [bt_runs]
.keep:
        xor     r12d, r12d
.score:
        cmp     r12d, [rbx+RUN.want]
        jae     .keep_next
        mov     rdi, [bt_end]
        mov     rax, [rbx+RUN.region]
        lea     rcx, [regions]
        sub     rax, rcx
        xor     edx, edx
        mov     ecx, RG_size
        div     ecx
        mov     [rdi+TS.text], eax
        lea     rcx, [bt_at]
        mov     ecx, [rcx+rax*4]
        sub     ecx, [rbx+RUN.want]
        lea     ecx, [rcx+r12+1]
        mov     [rdi+TS.at], ecx
        mov     esi, [bufs + B_L*BF_size + BF.stride]
        imul    rsi, r12
        add     rsi, [rbx+RUN.scores]
        add     rdi, TS_size
        mov     ecx, [hp_vocab]
        rep     movsd
        mov     [bt_end], rdi
        inc     r12d
        jmp     .score
.keep_next:
        add     rbx, RUN_size
        dec     r14d
        jnz     .keep
.over:                                  ; until all texts are read
        xor     ecx, ecx
        lea     rdx, [bt_at]
        mov     eax, [bt_n]
.all:
        cmp     [rdx+rcx*4], eax
        jb      .step
        inc     ecx
        cmp     ecx, [bt_texts]
        jb      .all

        ; and now each of them alone
        lea     rdi, [regions]
        call    region_enter
        xor     r12d, r12d
.alone:
        xor     edi, edi
        call    cache_rewind
        mov     rbx, [bt_list]
.find:
        cmp     rbx, [bt_end]
        jae     .alone_next
        cmp     [rbx+TS.text], r12d
        jne     .find_next
.read:
        mov     esi, [rbx+TS.at]
        sub     esi, [n_past]
        jz      .compare
        cmp     esi, [n_batch]
        cmova   esi, [n_batch]
        mov     eax, r12d
        imul    eax, [bt_n]
        add     eax, [n_past]
        lea     rdi, [r15+rax*4]
        mov     edx, DO_LOGITS
        call    decode_alone
        jmp     .read
.compare:
        mov     rsi, [bufs + B_L*BF_size + BF.ptr]
        lea     rdi, [rbx+TS_size]
        mov     ecx, [hp_vocab]
        movss   xmm4, [c_magnitude]
.float:
        movss   xmm0, [rsi+rcx*4-4]
        movss   xmm1, [rdi+rcx*4-4]
        ucomiss xmm0, xmm1
        je      .same
        subss   xmm1, xmm0
        andps   xmm1, xmm4
        movss   xmm2, [bt_worst]
        ucomiss xmm1, xmm2
        jb      .same                   ; (what is no number is worse than everything)
        movss   [bt_worst], xmm1
.same:
        andps   xmm0, xmm4
        maxss   xmm0, [bt_most]
        movss   [bt_most], xmm0
        dec     ecx
        jnz     .float
.find_next:
        mov     eax, [hp_vocab]
        lea     rbx, [rbx+rax*4+TS_size]
        jmp     .find
.alone_next:
        inc     r12d
        cmp     r12d, [bt_texts]
        jb      .alone
        PRINT   "largest difference "
        movss   xmm0, [bt_worst]
        mov     edi, 9
        call    out_f32
        PRINT   " of "
        movss   xmm0, [bt_most]
        mov     edi, 9
        call    out_f32
        PRINT   10
        xor     edi, edi
        jmp     plat_exit

section .rdata
        align   16, db 0
c_magnitude:    dd 0x7FFFFFFF, 0, 0, 0
section CODE
