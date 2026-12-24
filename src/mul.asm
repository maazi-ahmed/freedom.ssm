; ======================================================================
; mul.asm - matrices of weights times columns of activations, on all
;           threads.  This is where nearly all of the time goes.
; ======================================================================

%ifndef ROW_GROUP
%define ROW_GROUP 4                     ; rows that are worked on together
%endif
%ifndef SEG_K
%define SEG_K   10
%endif
%ifndef SEG_P
%define SEG_P   5                       ; the same for panels
%endif
%ifndef ROW_LINE
%define ROW_LINE 16                     ; rows whose results fill a cache line, so that no two
%endif                                  ; threads write into the same one

section .mbss
        alignb  8
xk_stride       resq 1                  ; 8-bit activations of a column: for K weights
xb_stride       resq 1                  ;                                for B and O weights
xb_dist         resq 1                  ; from the bytes of such a column to its records
buf_xk          resq 1
buf_xb          resq 1
scr_base        resq 1                  ; scratch memory of each thread
scr_bytes       resq 1
scr_desc        resq 1                  ; where in it the DS_* records begin,
scr_result      resq 1                  ;   the results of a panel,
scr_panel       resq 1                  ;   and the panel
jb_src          resq 1                  ; activations of the current multiplication
jb_stride       resq 1
jb_xk           resq 1                  ;   and their 8-bit forms
jb_xb           resq 1
jb_skip         resq 1                  ; bytes from the beginning of a tensor to the matrix in it
jb_first        resd 1                  ; first column for the next matrix
jb_cols         resd 1                  ;   and how many
mm_count        resd 1
mm_total        resd 1
mm_list         resq 1

section .text

; ---- a row of a tensor as floats (the embedding of a token) -----------

tensor_row:                             ; rdi = TN, esi = row, rdx = result, r14 = scratch memory
        SAVE    rbx, r12, r13, r15
        mov     rbx, rdi
        mov     r12, rdx
        mov     eax, esi
        imul    rax, [rbx+TN.rowb]
        add     rax, [rbx+TN.data]
        mov     r13, rax
        mov     rdi, rbx
        call    unpack_kernel
        mov     r15, rax
        mov     rdi, r13
        mov     rsi, r14
        mov     rdx, rsi
        add     rdx, [scr_desc]
        mov     r13, [rbx+TN.ne0]
        mov     ecx, r13d
        cmp     dword [rbx+TN.class], CL_K
        je      .class_k
        cmp     dword [rbx+TN.class], CL_F
        jne     .class_b
        mov     rsi, r12                ; floats need nothing else
        test    ecx, 15
        jnz     .odd
        shr     ecx, 4
        call    r15
        jmp     .ret
.odd:                                   ; what is beyond the end of the row becomes zeros
        mov     rsi, r14
        add     ecx, 15
        shr     ecx, 4
        call    r15
        mov     rsi, r14
        mov     rdi, r12
        mov     ecx, r13d
        rep     movsd
        mov     ecx, r13d
        neg     ecx
        and     ecx, 15
        xor     eax, eax
        rep     stosd
        jmp     .ret

.class_b:
        shr     ecx, 5
        call    r15
        mov     rsi, r14
        mov     rdx, rsi
        add     rdx, [scr_desc]
        xor     ecx, ecx
.next_b:
        mov     eax, ecx
        shr     eax, 5
        movsx   r8d, byte [rsi+rcx]
        cvtsi2ss xmm0, r8d
        mulss   xmm0, [rdx+rax*8]
        addss   xmm0, [rdx+rax*8+4]
        movss   [r12+rcx*4], xmm0
        inc     ecx
        cmp     ecx, r13d
        jb      .next_b
        jmp     .ret

.class_k:
        shr     ecx, 8
        call    r15
        mov     rsi, r14
        mov     rdx, rsi
        add     rdx, [scr_desc]
        xor     ecx, ecx                ; weight number
.next:
        mov     eax, ecx
        shr     eax, 4
        and     eax, 15                 ; its scale
        movsx   r8d, word [rdx+rax*2+DS_SC]
        movsx   r9d, word [rdx+rax*2+DS_OFF]
        movzx   eax, byte [rsi+rcx]
        imul    eax, r8d
        cvtsi2ss xmm0, eax
        cvtsi2ss xmm1, r9d
        mulss   xmm0, [rdx+DS_D]
        mulss   xmm1, [rdx+DS_DM]
        subss   xmm0, xmm1
        movss   [r12+rcx*4], xmm0
        inc     ecx
        test    ecx, 255
        jnz     .same
        add     rdx, DS_SIZE
.same:
        cmp     ecx, r13d
        jb      .next
.ret:
        RESTORE rbx, r12, r13, r15
        ret

%macro UNPACKER 2-3                     ; a third argument: there is a kernel for whole rows
        mov     rax, [k_unpack_%2]
  %if %0 == 3
        mov     r9, [k_dot_%2]
  %else
        xor     r9d, r9d
  %endif
        cmp     ecx, %1
        je      .ret
%endmacro
unpack_kernel:                          ; rdi = TN -> rax = the kernel for its type, r9 = for whole rows, or 0
        mov     ecx, [rdi+TN.type]
        UNPACKER T_Q4_K, q4k, 1
        UNPACKER T_Q5_K, q5k
        UNPACKER T_Q6_K, q6k
        UNPACKER T_Q3_K, q3k
        UNPACKER T_Q2_K, q2k
        UNPACKER T_Q4_0, q4_0, 1
        UNPACKER T_Q4_1, q4_1, 1
        UNPACKER T_Q5_0, q5_0, 1
        UNPACKER T_Q5_1, q5_1, 1
        UNPACKER T_Q8_0, q8_0, 1
        UNPACKER T_F16,  f16
        UNPACKER T_BF16, bf16
        mov     rax, [k_unpack_f32]
        xor     r9d, r9d
.ret:
        ret

%macro PANELS 3
        lea     r9, [k_ptile%3_4]
        mov     r10, [k_panel_%2]
        cmp     ecx, %1
        je      .ret
%endmacro
panel_kernels:                          ; rdi = TN -> r9 = its pair of kernels, r10 = the one that makes panels, or 0
        mov     ecx, [rdi+TN.type]
        PANELS  T_Q2_K, 16, 2
        PANELS  T_Q3_K, 16, 2
        PANELS  T_Q4_K, 32, 4
        PANELS  T_Q5_K, 32, 5
        PANELS  T_Q6_K, 16, 6
        PANELS  T_Q4_0, b8, 4b
        PANELS  T_Q4_1, b8, 4b
        PANELS  T_Q5_0, b16, 5b
        PANELS  T_Q5_1, b16, 5b
        xor     r10d, r10d
.ret:
        ret

section .rdata
; For every class: weights per unit (power of 2); bytes per unit of the unpacked
; weights, of their scales and of the activations; and how many units of
; ROW_GROUP rows and four columns stay in the first-level cache together, or
; of a panel and four columns.
        align   4, db 0
class_tab:
        dd      0, 0, 0, 0, 0, 0
        dd      8, 256, DS_SIZE, XB_SIZE, SEG_K, SEG_P  ; CL_K
        dd      5, 32, 8, 32, 80, SEG_P*8               ; CL_B
        dd      5, 32, 8, 32, 80, SEG_P*8               ; CL_O
        dd      4, 64, 0, 64, 40, 0                     ; CL_F
section .text

; ---- multiplications -------------------------------------------------
; mm_begin, mm_add for every matrix that takes the same activations, then a
; job that makes the activations and calls quant_col, then mm_run.

; ---- multiplications -------------------------------------------------
; mm_begin, mm_add for every matrix that takes the same activations, mm_run.

mm_begin:                               ; rdi = activations, esi = bytes between columns, edx = columns
        mov     [jb_src], rdi
        mov     [jb_stride], rsi
        mov     [jb_cols], edx
        mov     rax, [buf_xk]
        mov     [jb_xk], rax
        mov     rax, [buf_xb]
        mov     [jb_xb], rax
        xor     eax, eax
        mov     [jb_skip], rax
        mov     [jb_first], eax
        mov     [mm_count], eax
        mov     [mm_total], eax
        ret

mm_add:                                 ; rdi = matrix, rsi = results, edx = bytes between result columns
        SAVE    rbx
        mov     r8d, [mm_count]
        inc     dword [mm_count]
        imul    r8, r8, MM_size
        add     r8, [mm_list]
        mov     [r8+MM.tensor], rdi
        mov     [r8+MM.out], rsi
        mov     [r8+MM.ostride], rdx
        mov     rax, [rdi+TN.data]
        add     rax, [jb_skip]
        mov     [r8+MM.data], rax
        mov     r11d, [jb_cols]
        mov     [r8+MM.cols], r11d
        call    unpack_kernel
        mov     [r8+MM.unpack], rax
  %ifdef NO_ROWS                        ; to compare
        xor     r9d, r9d
  %endif
        mov     [r8+MM.dot], r9
        mov     ebx, [rdi+TN.class]
        lea     r9, [k_tile_k4]
        lea     eax, [rbx-1]
        shl     eax, 4
        add     r9, rax
        mov     rax, [r9]
        mov     [r8+MM.tile4], rax
        mov     rax, [r9+8]
        mov     [r8+MM.tile1], rax
        call    panel_kernels
        mov     rax, [r9]
        mov     [r8+MM.ptile4], rax
        mov     rax, [r9+8]
        mov     [r8+MM.ptile1], rax
        xor     eax, eax
  %ifndef NO_PANELS                     ; to compare
        cmp     r11d, 4
        cmovae  rax, r10                ; panels are not worth it for a few columns
  %endif
        mov     [r8+MM.panel], rax
        ; the sizes of a unit
        imul    eax, ebx, 24
        lea     rsi, [class_tab]
        add     rsi, rax
        movups  xmm0, [rsi]
        movups  [r8+MM.unit], xmm0
        mov     rax, [rsi+16]
        mov     [r8+MM.segmax], rax     ; and segpan
        mov     ecx, [rsi]
        mov     eax, 1
        shl     eax, cl
        lea     r9d, [rax-1]
        add     r9, [rdi+TN.ne0]
        shr     r9, cl                  ; rounded up: the activations are zero there
        mov     [r8+MM.units], r9d
        xor     edx, edx
        div     dword [rdi+TN.blkn]     ; blocks of the file per unit
        imul    eax, [rdi+TN.blkb]
        mov     [r8+MM.pbytes], eax
        ; the activations
        mov     rax, [jb_xk]
        mov     rcx, [xk_stride]
        cmp     ebx, CL_K
        je      .x_set
        mov     rax, [jb_xb]
        mov     rcx, [xb_stride]
        cmp     ebx, CL_F
        jne     .x_set
        mov     rax, [jb_src]
        mov     rcx, [jb_stride]
.x_set:
        mov     [r8+MM.xstride], rcx
        mov     edx, [jb_first]
        imul    rcx, rdx
        add     rax, rcx
        mov     [r8+MM.x], rax
        ; a chunk is worth about 100 KB of weights for one column
        mov     ecx, r11d
        shr     ecx, 2
        jnz     .some
        mov     ecx, 1
.some:
        imul    rcx, [rdi+TN.rowb]
        mov     eax, 98304
        xor     edx, edx
        div     rcx
        and     eax, -ROW_LINE
        cmp     eax, ROW_LINE
        jae     .not_less
        mov     eax, ROW_LINE
.not_less:
        cmp     eax, 512
        jbe     .not_more
        mov     eax, 512
.not_more:
        mov     [r8+MM.rpc], eax
        mov     ecx, eax
        add     eax, [rdi+TN.ne1]
        dec     eax
        xor     edx, edx
        div     ecx
        mov     [r8+MM.chunks], eax
        mov     edx, [mm_total]
        mov     [r8+MM.first], edx
        add     [mm_total], eax
        RESTORE rbx
        ret

mm_run:
        lea     rdi, [job_matmul]
        mov     esi, [mm_total]
        jmp     pool_run

struc F                                 ; working variables of job_matmul
  .weights      resq 1                  ; unpacked rows
  .desc         resq 1                  ;   and their records
  .r0           resd 1                  ; rows of this chunk
  .r1           resd 1
  .seg          resd 1                  ; first unit of the segment
  .nseg         resd 1                  ; units in it
  .segmax       resd 1
  .rstep        resd 1                  ; rows at a time
  .prows        resd 1                  ; rows of a panel, 0 = no panels
  .nrows        resd 1                  ; rows now
endstruc

; The arguments of a tile for row r14 of the group and the column at r15
%macro TILE_ARGS 0
        mov     eax, [rsp+F.segmax]
        imul    eax, r14d
        mov     esi, eax
        imul    esi, [rbx+MM.rbytes]
        add     rsi, [rsp+F.desc]
        imul    eax, [rbx+MM.wbytes]
        mov     rdi, [rsp+F.weights]
        add     rdi, rax
        mov     edx, [rsp+F.nseg]
        mov     rcx, r15
        imul    eax, [rsp+F.seg], 24    ; class B: a unit has 32 bytes and a record of 8
        mov     r11, [xb_dist]
        sub     r11, rax
%endmacro

job_matmul:
        SAVE    rbx, rbp, r12, r13, r14, r15
        sub     rsp, F_size
        mov     eax, edi
        imul    rax, [scr_bytes]
        add     rax, [scr_base]
        mov     [rsp+F.weights], rax
        add     rax, [scr_desc]
        mov     [rsp+F.desc], rax
.next:
        CHUNK   eax, .done
        mov     rbx, [mm_list]
.find:                                  ; which matrix it belongs to
        mov     ecx, eax
        sub     ecx, [rbx+MM.first]
        cmp     ecx, [rbx+MM.chunks]
        jb      .found
        add     rbx, MM_size
        jmp     .find
.found:
        mov     r8, [rbx+MM.tensor]
        mov     edx, [rbx+MM.rpc]
        imul    ecx, edx                ; first row
        add     edx, ecx
        mov     eax, [r8+TN.ne1]
        cmp     edx, eax
        cmova   edx, eax                ; end
        mov     [rsp+F.r0], ecx
        mov     [rsp+F.r1], edx
        mov     rbp, [rbx+MM.out]
        lea     rbp, [rbp+rcx*4]
        mov     r13d, [rbx+MM.cols]
        cmp     r13d, 4
        jae     .clear
        cmp     qword [rbx+MM.dot], 0
        jne     .straight
.clear:
        mov     rdi, rbp
        mov     ecx, [rsp+F.r1]
        sub     ecx, [rsp+F.r0]
        xor     eax, eax
        rep     stosd
        add     rbp, [rbx+MM.ostride]
        dec     r13d
        jnz     .clear

        ; A few columns: whole rows, one by one, as they lie in memory.  More of
        ; them: ROW_GROUP rows and a segment of them at a time.
        mov     eax, [rbx+MM.units]
        mov     edx, 1
        cmp     dword [rbx+MM.cols], 4
        jb      .steps
        mov     edx, ROW_GROUP
        cmp     eax, [rbx+MM.segmax]
        cmova   eax, [rbx+MM.segmax]
.steps:
        mov     [rsp+F.rstep], edx
        xor     edx, edx
        cmp     qword [rbx+MM.panel], 0
        je      .no_panels
        cmp     eax, [rbx+MM.segpan]
        cmova   eax, [rbx+MM.segpan]
        mov     edx, [panel_rows]
.no_panels:
        mov     [rsp+F.prows], edx
        mov     [rsp+F.segmax], eax
        mov     dword [rsp+F.seg], 0
.segment:
        mov     eax, [rbx+MM.units]
        sub     eax, [rsp+F.seg]
        cmp     eax, [rsp+F.segmax]
        cmova   eax, [rsp+F.segmax]
        mov     [rsp+F.nseg], eax
        mov     r12d, [rsp+F.r0]
.rows:
        mov     eax, [rsp+F.r1]
        sub     eax, r12d
        mov     edx, [rsp+F.prows]      ; as many as a panel has, or a few if there are less
        cmp     eax, edx
        jb      .few
        test    edx, edx
        jnz     .take
.few:
        mov     edx, [rsp+F.rstep]
.take:
        cmp     eax, edx
        cmova   eax, edx
        mov     [rsp+F.nrows], eax
        xor     r14d, r14d
.unpack:
        mov     r8, [rbx+MM.tensor]
        lea     edi, [r12+r14]
        imul    rdi, [r8+TN.rowb]
        mov     eax, [rsp+F.seg]
        imul    eax, [rbx+MM.pbytes]
        add     rdi, rax
        add     rdi, [rbx+MM.data]
        mov     eax, [rsp+F.segmax]
        imul    eax, r14d
        mov     edx, eax
        imul    edx, [rbx+MM.rbytes]
        add     rdx, [rsp+F.desc]
        imul    eax, [rbx+MM.wbytes]
        mov     rsi, [rsp+F.weights]
        add     rsi, rax
        mov     ecx, [rsp+F.nseg]
        call    [rbx+MM.unpack]
        inc     r14d
        cmp     r14d, [rsp+F.nrows]
        jb      .unpack
        cmp     r14d, [rsp+F.prows]
        je      .panel

        mov     r13d, [rbx+MM.cols]          ; columns left
        mov     r15d, [rsp+F.seg]
        imul    r15d, [rbx+MM.xbytes]
        add     r15, [rbx+MM.x]         ; the column at this segment
        mov     rbp, [rbx+MM.out]
        lea     rbp, [rbp+r12*4]        ; its result for row r12
.four:
        cmp     r13d, 4
        jb      .single
        xor     r14d, r14d
.four_row:
        TILE_ARGS
        mov     rax, [rbx+MM.xstride]
        lea     r8, [rcx+rax]
        lea     r9, [r8+rax]
        lea     r10, [r9+rax]
        call    [rbx+MM.tile4]
        mov     rax, [rbx+MM.ostride]
        lea     rdx, [rbp+r14*4]
        lea     rcx, [rdx+rax*2]
        pshufd  xmm1, xmm0, 1
        pshufd  xmm2, xmm0, 2
        pshufd  xmm3, xmm0, 3
        addss   xmm0, [rdx]
        addss   xmm1, [rdx+rax]
        addss   xmm2, [rcx]
        addss   xmm3, [rcx+rax]
        movss   [rdx], xmm0
        movss   [rdx+rax], xmm1
        movss   [rcx], xmm2
        movss   [rcx+rax], xmm3
        inc     r14d
        cmp     r14d, [rsp+F.nrows]
        jb      .four_row
        mov     rax, [rbx+MM.xstride]
        lea     r15, [r15+rax*4]
        mov     rax, [rbx+MM.ostride]
        lea     rbp, [rbp+rax*4]
        sub     r13d, 4
        jmp     .four
.single:
        test    r13d, r13d
        jz      .columns_done
        xor     r14d, r14d
.single_row:
        TILE_ARGS
        call    [rbx+MM.tile1]
        addss   xmm0, [rbp+r14*4]
        movss   [rbp+r14*4], xmm0
        inc     r14d
        cmp     r14d, [rsp+F.nrows]
        jb      .single_row
        add     r15, [rbx+MM.xstride]
        add     rbp, [rbx+MM.ostride]
        dec     r13d
        jmp     .single
.columns_done:
        add     r12d, [rsp+F.nrows]
        cmp     r12d, [rsp+F.r1]
        jb      .rows
        mov     eax, [rsp+F.seg]
        add     eax, [rsp+F.segmax]
        mov     [rsp+F.seg], eax
        cmp     eax, [rbx+MM.units]
        jb      .segment
        jmp     .next
.done:
        add     rsp, F_size
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

.straight:                              ; a few columns and a kernel that takes rows as they are
        mov     r12d, [rsp+F.r0]
.s_row:
        mov     r14, [rbx+MM.tensor]
        mov     rax, r12
        imul    rax, [r14+TN.rowb]
        mov     r14, [rbx+MM.data]
        add     r14, rax
        mov     r13d, [rbx+MM.cols]
        mov     r15, [rbx+MM.x]
        mov     rbp, [rbx+MM.out]
        lea     rbp, [rbp+r12*4]
.s_column:
        mov     rdi, r14
        mov     rcx, r15
        mov     edx, [rbx+MM.units]
        mov     r11, [xb_dist]
        call    [rbx+MM.dot]
        movss   [rbp], xmm0
        add     r15, [rbx+MM.xstride]
        add     rbp, [rbx+MM.ostride]
        dec     r13d
        jnz     .s_column
        inc     r12d
        cmp     r12d, [rsp+F.r1]
        jb      .s_row
        jmp     .next

.panel:                                 ; the rows woven together, times all columns
        mov     rdi, [rsp+F.weights]
        mov     rsi, [rsp+F.desc]
        mov     r14, rdi                ; r14 = the scratch memory of this thread
        mov     rdx, [scr_panel]
        add     rdx, r14
        mov     r8d, [rsp+F.segmax]
        mov     r9d, r8d
        imul    r8d, [rbx+MM.wbytes]
        imul    r9d, [rbx+MM.rbytes]
        mov     ecx, [rsp+F.nseg]
        call    [rbx+MM.panel]
        mov     r13d, [rbx+MM.cols]
        mov     r15d, [rsp+F.seg]
        imul    r15d, [rbx+MM.xbytes]
        add     r15, [rbx+MM.x]
        mov     rbp, [rbx+MM.out]
        lea     rbp, [rbp+r12*4]
.p_columns:
        mov     rdi, [scr_panel]
        add     rdi, r14
        mov     rsi, [scr_result]
        add     rsi, r14
        mov     edx, [rsp+F.nseg]
        mov     rcx, r15
        imul    eax, [rsp+F.seg], 24    ; as in TILE_ARGS
        mov     r11, [xb_dist]
        sub     r11, rax
        cmp     r13d, 4
        jb      .p_single
        mov     rax, [rbx+MM.xstride]
        lea     r8, [rcx+rax]
        lea     r9, [r8+rax]
        lea     r10, [r9+rax]
        lea     r15, [r15+rax*4]
        call    [rbx+MM.ptile4]
        mov     ecx, 4
        jmp     .p_add
.p_single:
        test    r13d, r13d
        jz      .columns_done
        add     r15, [rbx+MM.xstride]
        call    [rbx+MM.ptile1]
        mov     ecx, 1
.p_add:
        sub     r13d, ecx
        mov     rsi, [scr_result]
        add     rsi, r14
        mov     r8d, [panel_rows]
.p_column:
        movups  xmm0, [rbp]
        addps   xmm0, [rsi]
        movups  [rbp], xmm0
        cmp     r8d, 4
        je      .p_next
        movups  xmm0, [rbp+16]
        addps   xmm0, [rsi+16]
        movups  [rbp+16], xmm0
.p_next:
        lea     rsi, [rsi+r8*4]
        add     rbp, [rbx+MM.ostride]
        dec     ecx
        jnz     .p_column
        jmp     .p_columns

