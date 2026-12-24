; ======================================================================
; elf64.inc - the program file for Linux: headers and sections by hand, so
;             that NASM alone builds the program (no linker, no library)
; ======================================================================

FILE_ALIGN      equ 0x1000              ; places in the file and in memory are the same
SECT_ALIGN      equ 0x1000

        sectalign off                   ; align inside a section leaves its placement alone

section .hdr    progbits start=0 vstart=0
section .text   progbits follows=.hdr   align=FILE_ALIGN vfollows=.hdr   valign=SECT_ALIGN
        CODE_SECTIONS
section .rdata  progbits follows=CODE_LAST align=FILE_ALIGN vfollows=CODE_LAST valign=SECT_ALIGN
section .data   progbits follows=.rdata align=FILE_ALIGN vfollows=.rdata valign=SECT_ALIGN
section .bss    nobits   vfollows=.data valign=SECT_ALIGN
section .mbss   nobits   vfollows=.bss  valign=64       ; what belongs to the model, see load.asm

section .text
text_begin:
section .rdata
rdata_begin:
section .data
data_begin:
section .bss
        alignb  64
bss_begin:
section .mbss
        alignb  64
mbss_begin:

%define UP(x, a)        (((x) + (a) - 1) / (a) * (a))
; everything behind the data that begins as zeros; the two sections may have a small gap between them
%define BSS_BYTES       ((bss_end - bss_begin) + (mbss_end - mbss_begin) + 128)

%macro SEGMENT 5                        ; type, flags (4 read, 2 write, 1 run), place, bytes in the file, bytes in memory
        dd      %1, %2
        dq      %3, %3, %3, %4, %5
        dq      SECT_ALIGN
%endmacro

section .hdr
image_base:                             ; address 0 of the image, wherever it is loaded
        db      0x7F, 'ELF', 2, 1, 1, 0 ; 64 bits, lowest byte first
        times   8 db 0
        dw      3                       ; may be loaded anywhere
%ifdef ARM64
        dw      183                     ; ARM64
%else
        dw      62                      ; x86-64
%endif
        dd      1
        dq      unix_start
        dq      segments - image_base
        dq      0
        dd      0
        dw      64, 56, (segments_end - segments) / 56
        dw      64, 0, 0                ; no table of sections
segments:
        SEGMENT 1, 5, 0, text_end, text_end
        SEGMENT 1, 4, rdata_begin, rdata_end - rdata_begin, rdata_end - rdata_begin
        SEGMENT 1, 6, data_begin, data_end - data_begin, UP(data_end - data_begin, SECT_ALIGN) + BSS_BYTES
        SEGMENT 2, 6, dynamic, dynamic_end - dynamic, dynamic_end - dynamic     ; only for the loader, see linux.asm
        SEGMENT 0x6474E551, 6, 0, 0, 0  ; nothing is run from the stack
segments_end:
hdr_end:
