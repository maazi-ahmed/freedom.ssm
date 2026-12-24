; ======================================================================
; pe64.inc - the .exe file itself: headers, sections and imports by hand,
;            so that NASM alone builds the program (no linker, no library)
; ======================================================================

FILE_ALIGN      equ 0x200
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

%define BSS_BYTES       ((bss_end - bss_begin) + (mbss_end - mbss_begin))
%define UP(x, a)        (((x) + (a) - 1) / (a) * (a))
; the code are many sections, so its size is no difference of two places in one of them: it is counted from
; its beginning, which is known (behind the headers, at SECT_ALIGN in memory and 2*FILE_ALIGN in the file)
%define CODE_IN_FILE    section..rdata.start - 2*FILE_ALIGN

section .hdr
image_base:                             ; address 0 of the image, wherever it is loaded
        db      'MZ'
        times   0x3C-($-$$) db 0
        dd      pe_header
        times   0x80-($-$$) db 0
pe_header:
        db      'PE', 0, 0
        dw      0x8664                  ; x86-64
        dw      4                       ; sections
        dd      0, 0, 0
        dw      opt_end - opt_begin
        dw      0x0022                  ; executable, large addresses
opt_begin:
        dw      0x020B                  ; PE32+
        db      2, 16
        dd      CODE_IN_FILE
        dd      UP(rdata_end - rdata_begin, FILE_ALIGN) + UP(data_end - data_begin, FILE_ALIGN)
        dd      UP(BSS_BYTES, FILE_ALIGN)
        dd      start                   ; entry point
        dd      text_begin
        dq      0x140000000
        dd      SECT_ALIGN, FILE_ALIGN
        dw      6, 0, 1, 0, 6, 0        ; OS, image and subsystem versions
        dd      0
        dd      bss_begin + UP(BSS_BYTES, SECT_ALIGN)
        dd      hdr_end - image_base
        dd      0
        dw      3                       ; console program
        dw      0x8160                  ; any address, no execution of data
        dq      0x200000, 0x20000       ; stack
        dq      0x100000, 0x1000        ; heap
        dd      0, 16
        dd      0, 0                    ; export
        dd      imports, imports_end - imports
        times   14 dd 0, 0
opt_end:
        db      '.text', 0, 0, 0
        dd      text_end - SECT_ALIGN, text_begin
        dd      CODE_IN_FILE, section..text.start
        dd      0, 0, 0, 0x60000020
        db      '.rdata', 0, 0
        dd      rdata_end - rdata_begin, rdata_begin
        dd      UP(rdata_end - rdata_begin, FILE_ALIGN), section..rdata.start
        dd      0, 0, 0, 0x40000040
        db      '.data', 0, 0, 0
        dd      data_end - data_begin, data_begin
        dd      UP(data_end - data_begin, FILE_ALIGN), section..data.start
        dd      0, 0, 0, 0xC0000040
        db      '.bss', 0, 0, 0, 0
        dd      BSS_BYTES, bss_begin
        dd      0, 0
        dd      0, 0, 0, 0xC0000080
        times   2*FILE_ALIGN-($-$$) db 0
hdr_end:

; ---- imports ---------------------------------------------------------
; DLLIMPORT id, "name.dll", Function, ...   gives imp_Function for each

%macro DLLIMPORT 3-*
  %xdefine DLL_ID %1
  %rotate 1
        align   2, db 0
dn_ %+ DLL_ID:
        db      %1, 0
  %rotate 1
        align   8, db 0
ilt_ %+ DLL_ID:
  %rep %0-2
        dq      hn_%1
    %rotate 1
  %endrep
        dq      0
  %rotate 2
iat_ %+ DLL_ID:
  %rep %0-2
imp_%1: dq      hn_%1
    %rotate 1
  %endrep
        dq      0
  %rotate 2
  %rep %0-2
    %defstr %%name %1
        align   2, db 0
hn_%1:  dw      0
        db      %%name, 0
    %rotate 1
  %endrep
%endmacro

%macro DLLDESC 1
        dd      ilt_%1, 0, 0, dn_%1, iat_%1
%endmacro

; WCALL Function [, stack arguments 5, 6, ...]
; The first four arguments are already in rcx rdx r8 r9 as Windows wants.
; Changes rax rcx rdx r8-r11 and xmm0-5, like any Windows function.
%macro WCALL 1-*
        push    rbp
        mov     rbp, rsp
        sub     rsp, 32 + (%0 / 2) * 16
        and     rsp, -16
  %assign %%i 0
  %rep %0-1
    %rotate 1
        mov     qword [rsp + 32 + %%i*8], %1
    %assign %%i %%i+1
  %endrep
  %rotate 1
        call    [imp_%1]
        mov     rsp, rbp
        pop     rbp
%endmacro
