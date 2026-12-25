; ======================================================================
; macho64.inc - the program file for macOS: headers, the table of what it
;               takes from the system library, and sections by hand, so
;               that NASM alone builds the program (no linker)
; ======================================================================

FILE_ALIGN      equ 0x4000              ; places in the file and in memory are the same up to the end of .data
SECT_ALIGN      equ 0x4000
VM_BASE         equ 0x100000000         ; the first 4 GB of the memory stay empty

        sectalign off                   ; align inside a section leaves its placement alone

section .hdr    progbits start=0 vstart=0
section .text   progbits follows=.hdr   align=CODE_ALIGN vfollows=.hdr   valign=CODE_ALIGN
        CODE_SECTIONS
section .rdata  progbits follows=CODE_LAST align=CODE_ALIGN vfollows=CODE_LAST valign=CODE_ALIGN
section .data   progbits follows=.rdata align=FILE_ALIGN vfollows=.rdata valign=SECT_ALIGN
section .bss    nobits   vfollows=.data valign=SECT_ALIGN
section .mbss   nobits   vfollows=.bss  valign=64       ; what belongs to the model, see load.asm
section .link   progbits follows=.data  align=FILE_ALIGN vfollows=.mbss valign=SECT_ALIGN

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
%define DATA_BYTES      UP(data_end - data_begin, FILE_ALIGN)
%define DATA_MEMORY     UP(DATA_BYTES + (bss_end - bss_begin) + (mbss_end - mbss_begin), SECT_ALIGN)
%define LINK_PLACE(x)   (data_begin + DATA_BYTES + (x - link_begin))    ; in the file

; ---- what the program takes from /usr/lib/libSystem.B.dylib --------------
;
; IMPORT name, "symbol", how      SYS name calls it; INT: its result is an int, LONG: 64 bits.  In both cases -1 means
;                                 that it did not work, and errno says why

%macro IMPORTS 0
        IMPORT  read, "_read", LONG
        IMPORT  write, "_write", LONG
        IMPORT  open, "_open", INT
        IMPORT  close, "_close", INT
        IMPORT  stat, "_stat$INODE64", INT
        IMPORT  fstat, "_fstat$INODE64", INT
        IMPORT  fstatat, "_fstatat$INODE64", INT
        IMPORT  statfs, "_statfs$INODE64", INT
        IMPORT  opendir, "_opendir$INODE64", LONG
        IMPORT  readdir, "_readdir$INODE64", LONG
        IMPORT  dirfd, "_dirfd", INT
        IMPORT  closedir, "_closedir", INT
        IMPORT  rename, "_rename", INT
        IMPORT  mkdir, "_mkdir", INT
        IMPORT  rmdir, "_rmdir", INT
        IMPORT  unlink, "_unlink", INT
        IMPORT  mmap, "_mmap", LONG
        IMPORT  munmap, "_munmap", INT
        IMPORT  madvise, "_madvise", INT
        IMPORT  gettime, "_clock_gettime", INT
        IMPORT  localtime, "_localtime_r", LONG
        IMPORT  nanosleep, "_nanosleep", INT
        IMPORT  sched_yield, "_sched_yield", INT
        IMPORT  sigaction, "_sigaction", INT
        IMPORT  kill, "_kill", INT
        IMPORT  exit_group, "__exit", INT
        IMPORT  sysctl, "_sysctlbyname", INT
        IMPORT  own_path, "__NSGetExecutablePath", INT
        IMPORT  realpath, "_realpath$DARWIN_EXTSN", LONG
        IMPORT  thread_new, "_pthread_create", INT
        IMPORT  thread_end, "_pthread_exit", INT
        IMPORT  attr_new, "_pthread_attr_init", INT
        IMPORT  attr_end, "_pthread_attr_destroy", INT
        IMPORT  attr_stack, "_pthread_attr_setstacksize", INT
        IMPORT  attr_alone, "_pthread_attr_setdetachstate", INT
        IMPORT  ulock_wait, "___ulock_wait", INT
        IMPORT  ulock_wake, "___ulock_wake", INT
        IMPORT  socket, "_socket", INT
        IMPORT  connect, "_connect", INT
        IMPORT  setsockopt, "_setsockopt", INT
        IMPORT  bind, "_bind", INT
        IMPORT  listen, "_listen", INT
        IMPORT  accept, "_accept", INT
        IMPORT  recvfrom, "_recvfrom", LONG
        IMPORT  sendto, "_sendto", LONG
        IMPORT  poll, "_poll", INT
        IMPORT  fcntl, "_fcntl", INT
        IMPORT  shutdown, "_shutdown", INT
        IMPORT  pipe, "_pipe", INT
        IMPORT  spawn, "_posix_spawnp", INT
        IMPORT  spawn_new, "_posix_spawnattr_init", INT
        IMPORT  spawn_flags, "_posix_spawnattr_setflags", INT
        IMPORT  spawn_end, "_posix_spawnattr_destroy", INT
        IMPORT  files_new, "_posix_spawn_file_actions_init", INT
        IMPORT  files_dup2, "_posix_spawn_file_actions_adddup2", INT
        IMPORT  files_keep, "_posix_spawn_file_actions_addinherit_np", INT
        IMPORT  files_end, "_posix_spawn_file_actions_destroy", INT
        IMPORT  wait4, "_wait4", INT
        IMPORT  errno, "___error", LONG
%endmacro

section .data                           ; the loader of the system writes the addresses here
        align   8, db 0
imports:
%macro IMPORT 3
  import_%1:    dq      0
%endmacro
        IMPORTS
imports_end:

IMPORTS_N       equ (imports_end - imports) / 8

section .link
link_begin:
binds:                                  ; orders for the loader: library 1, addresses, segment 2 from imports on
        db      0x11, 0x51, 0x72
        db      0x80 | ((imports - data_begin) & 0x7F), 0x80 | (((imports - data_begin) >> 7) & 0x7F), (imports - data_begin) >> 14
%unmacro IMPORT 3
%macro IMPORT 3
        db      0x40, %2, 0, 0x90       ; this symbol, the next place
%endmacro
        IMPORTS
        db      0
binds_end:
        align   8, db 0
symbols:                                ; the same for tools that look into the file
%unmacro IMPORT 3
%macro IMPORT 3
        dd      name_%1 - names
        db      1, 0
        dw      0x100
        dq      0
%endmacro
        IMPORTS
symbols_end:
names:
        db      ' ', 0
%unmacro IMPORT 3
%macro IMPORT 3
  name_%1:      db      %2, 0
%endmacro
        IMPORTS
        align   8, db 0
names_end:
link_end:
%unmacro IMPORT 3

; ---- the headers ---------------------------------------------------------

; SEGMENT "name", place, bytes in memory, place in the file, bytes there, may (4 run, 2 write, 1 read)
%macro SEGMENT 6
  %%begin:
        dd      0x19, 72
  %%name:
        db      %1
        times   16 - ($ - %%name) db 0
        dq      %2, %3, %4, %5
        dd      %6, %6, 0, 0
  %assign COMMANDS COMMANDS + 1
%endmacro
; ORDER number, bytes      begins another command
%macro ORDER 2
        dd      %1, %2
  %assign COMMANDS COMMANDS + 1
%endmacro
%assign COMMANDS 0

section .hdr
image_base:                             ; address 0 of the image, wherever it is loaded
        dd      0xFEEDFACF              ; 64 bits
        dd      0x01000007, 3           ; x86-64, all of them
        dd      2                       ; a program
        dd      COMMANDS_N
        dd      commands_end - commands
        dd      0x00200085              ; complete, with the loader, symbols know their library, may be loaded anywhere
        dd      0
commands:
        SEGMENT "__PAGEZERO", 0, VM_BASE, 0, 0, 0
        SEGMENT "__TEXT", VM_BASE, data_begin, 0, data_begin, 5
        SEGMENT "__DATA", VM_BASE + data_begin, DATA_MEMORY, data_begin, DATA_BYTES, 3
        SEGMENT "__LINKEDIT", VM_BASE + link_begin, UP(link_end - link_begin, SECT_ALIGN), LINK_PLACE(link_begin), link_end - link_begin, 1
        ORDER   0x80000022, 48          ; where the orders for the loader are
        dd      0, 0
        dd      LINK_PLACE(binds), binds_end - binds
        times   6 dd 0
        ORDER   2, 24
        dd      LINK_PLACE(symbols), IMPORTS_N, LINK_PLACE(names), names_end - names
        ORDER   11, 80
        times   5 dd 0
        dd      IMPORTS_N
        times   12 dd 0
        ORDER   14, 32
        dd      12
        db      "/usr/lib/dyld"
        times   32 - 12 - 13 db 0
        ORDER   0x1B, 24                ; a number for this program
        db      0x66, 0x72, 0x65, 0x65, 0x64, 0x6F, 0x4D, 0x2E, 0xB3, 0x73, 0x6D, 0x2E, 0x6D, 0x61, 0x63, 0x36
        ORDER   0x32, 24                ; for macOS 10.15 and later
        dd      1, 0x000A0F00, 0x000E0000, 0
        ORDER   0x80000028, 24
        dq      unix_start, 0
        ORDER   12, 56
        dd      24, 2, 0x05470000, 0x00010000
        db      "/usr/lib/libSystem.B.dylib"
        times   56 - 24 - 26 db 0
commands_end:
COMMANDS_N      equ COMMANDS
        times   128 db 0                ; room for the command of a signature
hdr_end:
