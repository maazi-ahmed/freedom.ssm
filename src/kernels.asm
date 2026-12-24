; ======================================================================
; kernels.asm - the kernels for both kinds of processor, and the table of
;               the ones in use (filled by cpu_detect)
; ======================================================================

%include "simd.inc"
%include "kmacros.inc"

%ifndef ARM64
        SIMD    avx2
%include "kernels.inc"
%include "formats.inc"
%include "vectors.inc"
%include "panels.inc"
%include "rows.inc"
%include "gridrows.inc"
%endif
        SIMD    ssse3
%include "kernels.inc"
%include "formats.inc"
%include "vectors.inc"
%include "panels.inc"
%include "rows.inc"
%include "gridrows.inc"

; KERNEL_LIST macro: calls it with every name
%macro KERNEL_LIST 1
        %1      rmsnorm
        %1      addto
        %1      scale
        %1      rope
        %1      gelu_mul
        %1      softmax
        %1      sumsq
        %1      total
        %1      shifted
        %1      mulv
        %1      addv
        %1      axpy
        %1      madd3
        %1      fold
        %1      fwht
        %1      delta
        %1      scan
        %1      scan1
        %1      clamp
        %1      ramp
        %1      tent
        %1      rope2
        %1      silu
        %1      silu_mul
        %1      gelu
        %1      gelu_erf
        %1      relu
        %1      relu_mul
        %1      relu2
        %1      sigmoid
        %1      exp
        %1      softplus
        %1      tanhs
        %1      xielu
        %1      dots
        %1      wsum
        %1      store_b
        %1      weave
        %1      dots_b
        %1      wsum_b
        %1      quant_k
        %1      quant_b
        %1      unpack_q2k
        %1      unpack_q3k
        %1      unpack_q4k
        %1      unpack_q5k
        %1      unpack_q6k
        %1      unpack_q4_0
        %1      unpack_q4_1
        %1      unpack_q5_0
        %1      unpack_q5_1
        %1      unpack_q8_0
        %1      unpack_iq4_nl
        %1      unpack_iq4_xs
        %1      unpack_mxfp4
        %1      unpack_nvfp4
        %1      unpack_q1_0
        %1      unpack_q2_0
        %1      unpack_pq2_0
        %1      unpack_tq1_0
        %1      unpack_tq2_0
        %1      unpack_ptq1_0
        %1      unpack_iq2_xxs
        %1      unpack_iq2_xs
        %1      unpack_iq2_s
        %1      unpack_iq3_xxs
        %1      unpack_iq3_s
        %1      unpack_iq1_s
        %1      unpack_iq1_m
        %1      unpack_f32
        %1      unpack_f16
        %1      unpack_bf16
        %1      unpack_f8_e4m3
        %1      dot_q2k
        %1      dot_q3k
        %1      dot_q4k
        %1      dot_q5k
        %1      dot_q6k
        %1      dot_q4_0
        %1      dot_q4_1
        %1      dot_q5_0
        %1      dot_q5_1
        %1      dot_q8_0
        %1      dot_q1_0
        %1      dot_q2_0
        %1      dot_pq2_0
        %1      dot_tq2_0
        %1      dot_ptq1_0
        %1      dot_iq4_nl
        %1      dot_iq4_xs
        %1      dot_mxfp4
        %1      dot_iq2_xxs
        %1      dot_iq3_xxs
        %1      dot_iq3_s
        %1      dot_iq2_s
        %1      dot_iq2_xs
        %1      dot_iq1_s
        %1      dot_iq1_m
        %1      dot_tq1_0
        %1      tile_k4                 ; a pair for every class, in the order of CL_*
        %1      tile_k1
        %1      tile_b4
        %1      tile_b1
        %1      tile_o4
        %1      tile_o1
        %1      tile_f4
        %1      tile_f1
        %1      panel_16
        %1      panel_32
        %1      ptile2_4                ; pairs again
        %1      ptile2_1
        %1      ptile4_4
        %1      ptile4_1
        %1      ptile5_4
        %1      ptile5_1
        %1      ptile6_4
        %1      ptile6_1
        %1      ptile7_4
        %1      ptile7_1
        %1      panel_b8
        %1      panel_b16
        %1      panel_b64
        %1      ptile4b_4
        %1      ptile4b_1
        %1      ptile5b_4
        %1      ptile5b_1
        %1      ptile7b_4
        %1      ptile7b_1
%endmacro

%macro K_POINTER 1
k_%1:   resq    1
%endmacro
%macro K_ROW_AVX2 1
        dd      %1_avx2
%endmacro
%macro K_ROW_SSSE3 1
        dd      %1_ssse3
%endmacro

section .bss
        alignb  8
k_table:
        KERNEL_LIST K_POINTER
k_table_end:
K_COUNT         equ (k_table_end - k_table) / 8

section .rdata
        align   4, db 0
%ifndef ARM64
kernels_avx2:
        KERNEL_LIST K_ROW_AVX2
%endif
kernels_ssse3:
        KERNEL_LIST K_ROW_SSSE3

section CODE
