; ======================================================================
; parts.inc - the code of each file in a section of its own
;
; NASM goes over the source until every jump has found its length.  A jump
; only settles when everything before it in its section has: in one long
; section that took more than a hundred rounds and minutes.  In many short
; ones, placed one behind the other, all of them settle at the same time.
; ======================================================================

CODE_ALIGN      equ 64
%assign CODE_PARTS 112                  ; at least as many as there are files

; the sections .text1, .text2 ... behind .text; the headers go on behind CODE_LAST
%macro CODE_SECTIONS 0
  %xdefine CODE_LAST .text
  %assign CODE_N 0
  %rep CODE_PARTS
    %assign CODE_N CODE_N + 1
section .text%[CODE_N] progbits follows=CODE_LAST align=CODE_ALIGN vfollows=CODE_LAST valign=CODE_ALIGN
    %xdefine CODE_LAST .text%[CODE_N]
  %endrep
  %assign CODE_N 0
%endmacro

; includes a file; CODE is the name of its section
%macro SOURCE 1
  %assign CODE_N CODE_N + 1
  %if CODE_N >= CODE_PARTS
    %error CODE_PARTS in parts.inc is too small
  %endif
  %xdefine CODE .text%[CODE_N]
section CODE
  %include %1
%endmacro

; the last section, for what stands at the end of the code
%macro CODE_ENDS 0
  %xdefine CODE CODE_LAST
section CODE
%endmacro
