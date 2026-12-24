; ======================================================================
; split.asm - where words begin, for the "gpt2" kind of vocabulary
; ======================================================================
;
; Such a vocabulary joins letters to tokens only inside a word, and every
; family of models has its own idea of what a word is.  Their authors wrote the
; ideas as regular expressions; here they are tables for a small matcher:
;
;   rule          one or more patterns.  The first one cuts the text, each of
;                 the others cuts the pieces that are there already
;   pattern       alternatives, tried in this order at every character
;   alternative   items that follow each other: so and so many characters of a
;                 set - as many as there are, fewer if the rest needs them -
;                 or a function for what sets cannot say
;
; Characters that no alternative takes stay together as a piece of their own.

%include "unicode.inc"

; ---- sets of characters ----------------------------------------------

UC_N            equ 1                   ; the classes of unicode.inc: number
UC_L            equ 2                   ; letter
UC_P            equ 4                   ; punctuation
UC_M            equ 8                   ; mark: accents and vowel signs
UC_S            equ 16                  ; symbol
UC_Z            equ 32                  ; white space
UC_NOT_SMALL    equ 64                  ; a letter that is not a small one ...
UC_NOT_CAPITAL  equ 128                 ; ... or not a capital one; most scripts have neither

struc CHS
  .classes      resd 1
  .not          resd 1                  ; 1 = everything but these
  .plus         resd 1                  ; characters in addition to the classes
  .minus        resd 1                  ; characters that do not belong to it
endstruc

section .rdata

; ranges of characters: first, last, ... in ascending order, then -1
%define RANGES_END 0xFFFFFFFF
r_lines:        dd 0x0A,0x0A, 0x0D,0x0D, RANGES_END
r_lines_slash:  dd 0x0A,0x0A, 0x0D,0x0D, 0x2F,0x2F, RANGES_END
r_newline:      dd 0x0A,0x0A, RANGES_END
r_tab_newline:  dd 0x09,0x0A, RANGES_END
r_blank:        dd 0x20,0x20, RANGES_END
r_digits:       dd 0x30,0x39, RANGES_END
r_latin:        dd 0x41,0x5A, 0x61,0x7A, RANGES_END
r_ascii_marks:  dd 0x21,0x2F, 0x3A,0x40, 0x5B,0x60, 0x7B,0x7E, RANGES_END
r_joiners:      dd 0x200C,0x200D, RANGES_END
r_signs:        dd 0x24,0x24, 0x2B,0x2B, 0x3C,0x3E, 0x5E,0x5E, 0x7C,0x7C, 0x7E,0x7E, RANGES_END
r_signs_tick:   dd 0x24,0x24, 0x2B,0x2B, 0x3C,0x3E, 0x5E,0x5E, 0x60,0x60, 0x7C,0x7C, 0x7E,0x7E, RANGES_END
r_kana_han:     dd 0x3040,0x30FF, 0x4E00,0x9FA5, RANGES_END
r_hangul:       dd 0x3131,0x318E, 0xAC00,0xD7A3, RANGES_END
r_bopomofo:     dd 0x3105,0x312F, RANGES_END
r_han:          dd 0x3400,0x4DBF, 0x4E00,0x9FFF, 0xF900,0xFAFF, 0x20000,0x2A6DF
                dd 0x2A700,0x2B73F, 0x2B740,0x2B81F, 0x2B820,0x2CEAF, 0x2CEB0,0x2EBEF
                dd 0x2F800,0x2FA1F, RANGES_END
r_wide_marks:   dd 0x2014,0x2014, 0x2018,0x2019, 0x201C,0x201D, 0x2026,0x2026, 0x3001,0x303F
                dd 0xFE30,0xFE4F, 0xFF01,0xFF01, 0xFF0C,0xFF0C, 0xFF1A,0xFF1B, RANGES_END
r_han_kana:     dd 0x2F00,0x2FDF, 0x3040,0x30FF, 0x3400,0x4DBF, 0x4E00,0x9FFF, 0xF900,0xFAFF
                dd 0xFF65,0xFF9F, RANGES_END
r_thai:         dd 0x0E00,0x0E7F, RANGES_END
r_lao:          dd 0x0E80,0x0EFF, RANGES_END
r_khmer:        dd 0x1780,0x17FF, RANGES_END
r_burmese:      dd 0x1000,0x109F, 0xA9E0,0xA9FF, 0xAA60,0xAA7F, RANGES_END
r_korean:       dd 0x1100,0x11FF, 0xAC00,0xD7AF, RANGES_END
r_low_line:     dd 0x5F,0x5F, RANGES_END
r_bloom:        dd 0x21,0x21, 0x28,0x29, 0x2C,0x2C, 0x2E,0x2E, 0x3F,0x3F, 0x7C,0x7C
                dd 0x060C,0x060C, 0x06D4,0x06D4, 0x0964,0x0964, 0x2026,0x2026
                dd 0x3001,0x3002, 0xFF0C,0xFF0C, RANGES_END
r_decimal:      dd 0x0030,0x0039, 0x0660,0x0669, 0x06F0,0x06F9, 0x07C0,0x07C9, 0x0966,0x096F, 0x09E6,0x09EF
                dd 0x0A66,0x0A6F, 0x0AE6,0x0AEF, 0x0B66,0x0B6F, 0x0BE6,0x0BEF, 0x0C66,0x0C6F, 0x0CE6,0x0CEF
                dd 0x0D66,0x0D6F, 0x0DE6,0x0DEF, 0x0E50,0x0E59, 0x0ED0,0x0ED9, 0x0F20,0x0F29, 0x1040,0x1049
                dd 0x1090,0x1099, 0x17E0,0x17E9, 0x1810,0x1819, 0x1946,0x194F, 0x19D0,0x19D9, 0x1A80,0x1A89
                dd 0x1A90,0x1A99, 0x1B50,0x1B59, 0x1BB0,0x1BB9, 0x1C40,0x1C49, 0x1C50,0x1C59, 0xA620,0xA629
                dd 0xA8D0,0xA8D9, 0xA900,0xA909, 0xA9D0,0xA9D9, 0xA9F0,0xA9F9, 0xAA50,0xAA59, 0xABF0,0xABF9
                dd 0xFF10,0xFF19, 0x104A0,0x104A9, 0x10D30,0x10D39, 0x11066,0x1106F, 0x110F0,0x110F9, 0x11136,0x1113F
                dd 0x111D0,0x111D9, 0x112F0,0x112F9, 0x11450,0x11459, 0x114D0,0x114D9, 0x11650,0x11659, 0x116C0,0x116C9
                dd 0x11730,0x11739, 0x118E0,0x118E9, 0x11950,0x11959, 0x11C50,0x11C59, 0x11D50,0x11D59, 0x11DA0,0x11DA9
                dd 0x11F50,0x11F59, 0x16A60,0x16A69, 0x16AC0,0x16AC9, 0x16B50,0x16B59, 0x1D7CE,0x1D7FF, 0x1E140,0x1E149
                dd 0x1E2F0,0x1E2F9, 0x1E4F0,0x1E4F9, 0x1E950,0x1E959, 0x1FBF0,0x1FBF9, RANGES_END
r_ds_east:      dd 0x0800,0x9FA5, 0xAC00,0xD7FF, RANGES_END
r_ds_marks:     dd 0x21,0x2F, 0x3A,0x7E, 0x2018,0x201F, 0x3000,0x3002, 0xFF01,0xFF0F
                dd 0xFF1A,0xFF5E, RANGES_END
r_ds_letters:   dd 0x41,0x5A, 0x61,0x7A, 0xB5,0xB5, 0xC0,0xD6, 0xD8,0xF6, 0xF8,0x1BA
                dd 0x1BC,0x1BF, 0x1C4,0x293, 0x295,0x2AF, 0x370,0x373, 0x376,0x377
                dd 0x37B,0x37D, 0x37F,0x37F, 0x386,0x386, 0x388,0x38A, 0x38C,0x38C
                dd 0x38E,0x3A1, 0x3A3,0x3F5, 0x3F7,0x481, 0x48A,0x52F, 0x531,0x556
                dd 0x10A0,0x10C5, 0x13A0,0x13F5, 0x13F8,0x13FD, 0x1C90,0x1CBA
                dd 0x1CBD,0x1CBF, 0x1D00,0x1D2B, 0x1D6B,0x1D77, 0x1D79,0x1D9A
                dd 0x1E00,0x1F15, 0x1F18,0x1F1D, 0x1F20,0x1F45, 0x1F48,0x1F4D
                dd 0x1F50,0x1F57, 0x1F59,0x1F59, 0x1F5B,0x1F5B, 0x1F5D,0x1F5D
                dd 0x1F5F,0x1F7D, 0x1F80,0x1FB4, 0x1FB6,0x1FBC, 0x1FBE,0x1FBE
                dd 0x1FC2,0x1FC4, 0x1FC6,0x1FCC, 0x1FD0,0x1FD3, 0x1FD6,0x1FDB
                dd 0x1FE0,0x1FEC, 0x1FF2,0x1FF4, 0x1FF6,0x1FFC, 0x2102,0x2102
                dd 0x2107,0x2107, 0x210A,0x2113, 0x2115,0x2115, 0x2119,0x211D
                dd 0x2124,0x2124, 0x2126,0x2126, 0x2128,0x2128, 0x212A,0x212D
                dd 0x212F,0x2134, 0x2139,0x2139, 0x213C,0x213F, 0x2145,0x2149
                dd 0x214E,0x214E, 0x2183,0x2184, 0x2C00,0x2C7B, 0x2C7E,0x2CE4
                dd 0x2CEB,0x2CEE, 0x2CF2,0x2CF3, 0xA640,0xA66D, 0xA680,0xA69B
                dd 0xA722,0xA76F, 0xA771,0xA787, 0xA78B,0xA78E, 0xAB70,0xABBF
                dd 0xFB00,0xFB06, 0xFB13,0xFB17, 0xFF21,0xFF3A, 0xFF41,0xFF5A
                dd 0x10400,0x1044F, 0x104B0,0x104D3, 0x104D8,0x104FB, 0x10C80,0x10CB2
                dd 0x10CC0,0x10CF2, 0x118A0,0x118DF, 0x1E900,0x1E943, RANGES_END

%assign cs_count 0
%macro SET 5                            ; name, classes, 1 = all others, more, not these
%1      equ     cs_count
%assign cs_count cs_count+1
        dd      %2, %3, %4, %5
%endmacro

        align   8, db 0
cs_table:
        SET cs_letter,     UC_L,                0, 0,             0
        SET cs_number,     UC_N,                0, 0,             0
        SET cs_punct,      UC_P,                0, 0,             0
        SET cs_space,      UC_Z,                0, 0,             0
        SET cs_black,      UC_Z,                1, 0,             0     ; no white space
        SET cs_blank,      0,                   0, r_blank,       0
        SET cs_lines,      0,                   0, r_lines,       0
        SET cs_lines2,     0,                   0, r_lines_slash, 0
        SET cs_newline,    0,                   0, r_newline,     0
        SET cs_in_line,    0,                   1, r_newline,     0
        SET cs_lead,       UC_L|UC_N,           1, r_lines,       0     ; may stand before a word
        SET cs_lead2,      UC_L|UC_P|UC_S,      1, r_lines,       0
        SET cs_other,      UC_L|UC_N|UC_Z,      1, 0,             0
        SET cs_other2,     UC_L|UC_M|UC_N|UC_Z, 1, 0,             0
        SET cs_marked,     UC_L|UC_M,           0, 0,             0
        SET cs_joined,     UC_L|UC_M,           0, r_joiners,     0
        SET cs_signs,      UC_P|UC_S,           0, 0,             0
        SET cs_signs_def,  UC_P,                0, r_signs,       0
        SET cs_signs_falc, UC_P,                0, r_signs_tick,  0
        SET cs_marks,      UC_P,                0, r_ascii_marks, 0
        SET cs_ascii,      0,                   0, r_ascii_marks, 0
        SET cs_latin,      0,                   0, r_latin,       0
        SET cs_digit,      0,                   0, r_digits,      0
        SET cs_upper,      UC_NOT_SMALL|UC_M,   0, 0,             0     ; every letter but small ones
        SET cs_lower,      UC_NOT_CAPITAL|UC_M, 0, 0,             0     ; every letter but capitals
        SET cs_word,       UC_L|UC_M|UC_N,      0, r_low_line,    0
        SET cs_word_nom,   UC_L|UC_N,           0, r_low_line,    0
        SET cs_not_word_nom, UC_L|UC_N|UC_Z,    1, r_low_line,    0
        SET cs_decimal,    0,                   0, r_decimal,     0
        SET cs_han,        0,                   0, r_han,         0
        SET cs_upper_k2,   UC_NOT_SMALL|UC_M,   0, 0,             r_han
        SET cs_lower_k2,   UC_NOT_CAPITAL|UC_M, 0, 0,             r_han
        SET cs_kana_han,   0,                   0, r_kana_han,    0
        SET cs_not_cjk,    UC_L,                0, 0,             r_kana_han
        SET cs_hangul,     0,                   0, r_hangul,      0
        SET cs_bopomofo,   0,                   0, r_bopomofo,    0
        SET cs_wide,       0,                   0, r_wide_marks,  0
        SET cs_han_kana,   0,                   0, r_han_kana,    0
        SET cs_thai,       0,                   0, r_thai,        0
        SET cs_lao,        0,                   0, r_lao,         0
        SET cs_khmer,      0,                   0, r_khmer,       0
        SET cs_burmese,    0,                   0, r_burmese,     0
        SET cs_korean,     0,                   0, r_korean,      0
        SET cs_bloom,      UC_Z,                1, r_bloom,       0
        SET cs_tab,        0,                   0, r_tab_newline, 0
        SET cs_ds_word,    0,                   0, r_ds_letters,  0
        SET cs_ds_mark,    0,                   0, r_ds_marks,    0
        SET cs_ds_east,    0,                   0, r_ds_east,     0

; ---- patterns --------------------------------------------------------

struc IT                                ; an item of an alternative
  .kind         resb 1
  .arg          resb 1                  ; number of the set or of the function
  .min          resw 1
  .max          resd 1
endstruc

IT_END          equ 0                   ; all items fit
IT_SET          equ 1                   ; .min to .max characters of the set
IT_NOT          equ 2                   ; the next character is not in the set, or there is none
IT_LAST         equ 3                   ; the piece ends here
IT_FN           equ 4
IT_STOP         equ 5                   ; no more alternatives

; An alternative is written like  ALT {opt,cs_blank}, {some,cs_letter}
%macro ITEM 1-4
  %ifidn %1, opt                        ; none or one
        db      IT_SET, %2
        dw      0
        dd      1
  %elifidn %1, one
        db      IT_SET, %2
        dw      1
        dd      1
  %elifidn %1, any                      ; none or more
        db      IT_SET, %2
        dw      0
        dd      -1
  %elifidn %1, some                     ; one or more
        db      IT_SET, %2
        dw      1
        dd      -1
  %elifidn %1, times                    ; from .. to
        db      IT_SET, %2
        dw      %3
        dd      %4
  %elifidn %1, not
        db      IT_NOT, %2
        dw      0
        dd      0
  %elifidn %1, last
        db      IT_LAST, 0
        dw      0
        dd      0
  %elifidn %1, fn
        db      IT_FN, %2
        dw      0
        dd      0
  %else
        %error "unknown kind of item"
  %endif
%endmacro

%macro ALT 1-*
  %rep %0
        ITEM    %1
    %rotate 1
  %endrep
        dq      IT_END
%endmacro

%macro STOP 0
        dq      IT_STOP
%endmacro

; what most patterns end with: signs with line ends behind them, white space
%macro TAIL 1-2 cs_other                ; set that may follow the signs, set of the signs
        ALT     {opt,cs_blank}, {some,%2}, {any,%1}
        ALT     {any,cs_space}, {some,cs_lines}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
%endmacro

F_CONTRACTION   equ 0                   ; 's 't 're 've 'm 'll 'd in small or capital letters
F_SMALL_CONTR   equ 1                   ; only in small letters
F_OPT_CONTR     equ 2                   ; or nothing
F_THREES        equ 3                   ; digits in groups of three, counted from the right
F_WORDS         equ 4                   ; words with single blanks between them
F_THREES_DEC    equ 5                   ; the same without roman numbers, fractions and so on
F_THREES_END    equ 6                   ; and only when no letter, mark or number follows
F_WORDS_WEST    equ 7                   ; words with single blanks, but none of Chinese or Japanese
F_NEW_LINES     equ 8                   ; ends of lines and the line behind them
F_THREES_CUT    equ 9                   ; only the place in front of three, six, ... digits

        align   8, db 0
split_fns:      dd do_contraction, do_small_contr, do_opt_contr, do_threes, do_words, do_threes_dec
                dd do_threes_end, do_words_west, do_new_lines, do_threes_cut

        align   8, db 0
p_gpt2:
        ALT     {fn,F_SMALL_CONTR}
        ALT     {opt,cs_blank}, {some,cs_letter}
        ALT     {opt,cs_blank}, {some,cs_number}
        ALT     {opt,cs_blank}, {some,cs_other}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
        STOP
p_llama3:
        ALT     {fn,F_CONTRACTION}
p_llama3_plain:                         ; without the contractions
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {times,cs_number,1,3}
        TAIL    cs_lines
        STOP
p_llama3_long:                          ; numbers of any length
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {some,cs_number}
        TAIL    cs_lines
        STOP
p_jais2:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {times,cs_number,1,3}
        ALT     {opt,cs_blank}, {some,cs_other}, {any,cs_lines}
        ALT     {any,cs_space}, {some,cs_lines}
        ALT     {times,cs_space,512,512}, {not,cs_black}
        ALT     {times,cs_space,256,256}, {not,cs_black}
        ALT     {times,cs_space,128,128}, {not,cs_black}
        ALT     {times,cs_space,64,64}, {not,cs_black}
        ALT     {times,cs_space,32,32}, {not,cs_black}
        ALT     {times,cs_space,16,16}, {not,cs_black}
        ALT     {times,cs_space,8,8}, {not,cs_black}
        ALT     {times,cs_space,4,4}, {not,cs_black}
        ALT     {times,cs_space,1,2}, {not,cs_black}
        ALT     {one,cs_space}
        STOP
p_horizon:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_joined}
        ALT     {times,cs_number,1,3}
        TAIL    cs_lines
        STOP
p_qwen2:
        ALT     {fn,F_CONTRACTION}
p_qwen2_plain:                          ; without the contractions
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {one,cs_number}
        TAIL    cs_lines
        STOP
p_qwen35:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_marked}
        ALT     {one,cs_number}
        TAIL    cs_lines, cs_other2
        STOP
p_bailing:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {one,cs_number}
        ALT     {opt,cs_blank}, {some,cs_other}, {any,cs_lines}
        ALT     {any,cs_space}, {one,cs_lines}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
        STOP
p_seed:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {some,cs_letter}
        ALT     {one,cs_number}
        ALT     {opt,cs_blank}, {some,cs_other}
        ALT     {any,cs_space}, {some,cs_lines}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
        STOP
p_exaone:
        ALT     {fn,F_CONTRACTION}
        ALT     {opt,cs_lead}, {fn,F_WORDS}
        ALT     {one,cs_number}
        ALT     {opt,cs_blank}, {some,cs_other}, {opt,cs_lines2}
        ALT     {any,cs_space}, {one,cs_lines}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
        STOP
p_tekken:                               ; capitals, then small letters
        ALT     {opt,cs_lead}, {any,cs_upper}, {some,cs_lower}
        ALT     {opt,cs_lead}, {some,cs_upper}, {any,cs_lower}
        ALT     {one,cs_number}
        TAIL    cs_lines2
        STOP
p_tekken_3:
        ALT     {opt,cs_lead}, {any,cs_upper}, {some,cs_lower}
        ALT     {opt,cs_lead}, {some,cs_upper}, {any,cs_lower}
        ALT     {fn,F_THREES}
        TAIL    cs_lines2
        STOP
p_gpt4o:                                ; the same with contractions
        ALT     {opt,cs_lead}, {any,cs_upper}, {some,cs_lower}, {fn,F_OPT_CONTR}
        ALT     {opt,cs_lead}, {some,cs_upper}, {any,cs_lower}, {fn,F_OPT_CONTR}
        ALT     {times,cs_number,1,3}
        TAIL    cs_lines2
        STOP
p_gpt4o_1:
        ALT     {opt,cs_lead}, {any,cs_upper}, {some,cs_lower}, {fn,F_OPT_CONTR}
        ALT     {opt,cs_lead}, {some,cs_upper}, {any,cs_lower}, {fn,F_OPT_CONTR}
        ALT     {one,cs_number}
        TAIL    cs_lines2
        STOP
p_flint:
        ALT     {opt,cs_lead}, {any,cs_upper}, {some,cs_lower}, {fn,F_OPT_CONTR}
        ALT     {opt,cs_lead}, {some,cs_upper}, {any,cs_lower}, {fn,F_OPT_CONTR}
        TAIL    cs_lines, cs_signs
        STOP
p_raon:
        ALT     {opt,cs_blank}, {some,cs_kana_han}
        ALT     {opt,cs_blank}, {fn,F_WORDS_WEST}
        ALT     {fn,F_THREES}
        TAIL    cs_lines2
        STOP
p_kimi:
        ALT     {some,cs_han}
        ALT     {opt,cs_lead}, {any,cs_upper_k2}, {some,cs_lower_k2}, {fn,F_OPT_CONTR}
        ALT     {opt,cs_lead}, {some,cs_upper_k2}, {any,cs_lower_k2}, {fn,F_OPT_CONTR}
        ALT     {times,cs_number,1,3}
        TAIL    cs_lines
        STOP
p_deepseek3:
        ALT     {one,cs_ascii}, {some,cs_latin}
        ALT     {opt,cs_lead2}, {some,cs_marked}
        TAIL    cs_lines, cs_signs
        STOP
p_spark:
        ALT     {one,cs_ascii}, {some,cs_latin}
        ALT     {opt,cs_lead2}, {some,cs_marked}
        ALT     {opt,cs_blank}, {some,cs_signs}
        ALT     {one,cs_lines}
        ALT     {some,cs_space}, {not,cs_black}
        ALT     {some,cs_space}
        STOP
p_youtu:
        ALT     {some,cs_hangul}
        ALT     {some,cs_wide}
        ALT     {some,cs_bopomofo}
        ALT     {some,cs_kana_han}
        STOP
p_bloom:
        ALT     {opt,cs_blank}, {some,cs_bloom}
        STOP
p_newlines:
        ALT     {some,cs_in_line}
        ALT     {some,cs_newline}
        STOP
p_chameleon:
        ALT     {one,cs_tab}
        ALT     {times,cs_blank,4,4}
        ALT     {times,cs_blank,2,2}
        STOP
p_line_end:     ALT     {one,cs_lines}
                STOP
p_number:       ALT     {one,cs_number}
                STOP
p_numbers:      ALT     {some,cs_number}
                STOP
p_number_3:     ALT     {times,cs_number,1,3}
                STOP
p_digit_3:      ALT     {times,cs_digit,3,3}
                STOP
p_threes_dec:   ALT     {fn,F_THREES_DEC}
                STOP
p_threes_end:   ALT     {fn,F_THREES_END}
                STOP
p_threes_cut:   ALT     {fn,F_THREES_CUT}
                STOP
p_new_lines:    ALT     {fn,F_NEW_LINES}
                STOP
p_kana_han:     ALT     {some,cs_kana_han}
                STOP
p_scripts:                              ; scripts without blanks between the words, each for itself
        ALT     {some,cs_han_kana}
        ALT     {some,cs_thai}
        ALT     {some,cs_lao}
        ALT     {some,cs_khmer}
        ALT     {some,cs_burmese}
        ALT     {some,cs_korean}
        STOP
p_mark:         ALT     {one,cs_marks}
                STOP
p_signs_def:    ALT     {some,cs_signs_def}
                STOP
p_signs_falc:   ALT     {some,cs_signs_falc}
                STOP
p_coder_word:   ALT     {opt,cs_space}, {some,cs_letter}
                STOP
p_coder_mark:   ALT     {opt,cs_space}, {some,cs_punct}
                STOP
p_ds_word:      ALT     {opt,cs_space}, {some,cs_ds_word}
                STOP
p_ds_mark:      ALT     {opt,cs_space}, {some,cs_ds_mark}
                STOP
p_ds_east:      ALT     {some,cs_ds_east}
                STOP
p_blank_end:    ALT     {some,cs_space}, {last}
                STOP
p_soprano:
        ALT     {some,cs_space}
        ALT     {some,cs_word_nom}
        ALT     {some,cs_not_word_nom}
        STOP
p_zonos3:
        ALT     {times,cs_number,1,3}
        ALT     {opt,cs_blank}, {times,cs_other,2,-1}, {any,cs_lines2}
        ALT     {some,cs_blank}, {not,cs_black}
        STOP
p_whitespace:
        ALT     {some,cs_black}
        STOP

; ---- rules: the names are those of tokenizer.ggml.pre ----------------

RF_WHOLE        equ 1                   ; a word that is a token is not looked at any further
RF_BOS          equ 2                   ; texts begin with the begin token unless the file denies it
RF_RAW          equ 4                   ; tokens are plain UTF-8, a space is written U+2581
RF_NFC          equ 512                 ; letters and their accents become one character
RF_LINES        equ 8                   ; the same as RF_WHOLE for words of nothing but newlines
RF_NO_BOS       equ 16                  ; there is no begin token
RF_SEP          equ 32                  ; two texts have a separator between them
RF_MMBERT       equ 64                  ; escape spaces to U+2581, prepend_scheme=always
RF_SOPRANO      equ 128                 ; collapse ws to ' ', lowercase (0130->i+0307), unk fallback, verbatim piece
RF_WS           equ 256                 ; split on ws (drop ws), optional lowercase, plain UTF-8

struc RU
  .flags        resd 1
  .patterns     resd 6                  ; 0 = no more
  .names        resb 0                  ; each with its length in front, 0 ends them
endstruc

%macro RULE 2-7 0, 0, 0, 0, 0           ; flags, patterns
        dd      %1, %2, %3, %4, %5, %6, %7
%endmacro
%macro NAMES 1-*
  %rep %0
    %strlen name_len %1
        db      name_len, %1
    %rotate 1
  %endrep
        db      0
%endmacro

split_rules:
        RULE    0, p_signs_def, p_gpt2, p_numbers, p_digit_3
        NAMES   "default"
        RULE    RF_WHOLE|RF_BOS, p_llama3
        NAMES   "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "lfm2", \
                "jina-v5-nano"
        RULE    0, p_llama3
        NAMES   "dbrx", "smaug-bpe"
        RULE    RF_NO_BOS, p_llama3
        NAMES   "chatglm-bpe"
        RULE    RF_WHOLE|RF_NO_BOS, p_llama3
        NAMES   "glm4", "glm5"
        RULE    RF_WHOLE, p_number_3, p_llama3_long
        NAMES   "minicpm5"
        RULE    0, p_llama3_plain
        NAMES   "bilge"
        RULE    0, p_jais2
        NAMES   "jais-2"
        RULE    0, p_horizon
        NAMES   "k2-horizon"
        RULE    0, p_qwen2
        NAMES   "qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "megrez", "stablelm2", "hunyuan", \
                "solar-open", "grok-2", "domyn-edge"
        RULE    0, p_qwen2_plain
        NAMES   "ufakzeka"
        RULE    0, p_new_lines, p_qwen2
        NAMES   "laguna"
        RULE    0, p_qwen35
        NAMES   "qwen35"
        RULE    RF_WHOLE, p_qwen35
        NAMES   "qwen4"
        RULE    0, p_bailing
        NAMES   "bailingmoe", "bailingmoe2", "llada-moe"
        RULE    0, p_seed
        NAMES   "seed-coder"
        RULE    0, p_exaone
        NAMES   "exaone-moe"
        RULE    0, p_gpt2
        NAMES   "gpt-2", "phi-2", "jina-es", "jina-de", "jina-v2-es", "jina-v2-de", \
                "gigachat", "a.x-4.0", "mellum", "modern-bert", \
                "mpt", "olmo", "jais", "trillion", "granite-docling", "exaone4"
        RULE    RF_SEP, p_gpt2
        NAMES   "jina-v1-en", "jina-v2-code", "roberta-bpe"
        RULE    0, p_number, p_gpt2
        NAMES   "starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", \
                "mellum2"
        RULE    0, p_number_3, p_kana_han, p_deepseek3
        NAMES   "deepseek-v3", "hunyuan-dense", "joyai-llm", "hy_v4"
        RULE    0, p_number_3, p_kana_han, p_spark, p_number
        NAMES   "spark2_5"
        RULE    0, p_numbers, p_threes_dec, p_scripts, p_deepseek3
        NAMES   "afmoe"
        RULE    0, p_line_end, p_ds_word, p_ds_mark, p_blank_end, p_ds_east, p_number
        NAMES   "deepseek-llm"
        RULE    0, p_line_end, p_coder_word, p_coder_mark, p_ds_east, p_number
        NAMES   "deepseek-coder"
        RULE    0, p_signs_falc, p_gpt2, p_digit_3
        NAMES   "falcon"
        RULE    RF_WHOLE, p_youtu, p_gpt4o_1
        NAMES   "youtu"
        RULE    0, p_number_3, p_kana_han, p_flint
        NAMES   "flint"
        RULE    RF_NFC, p_raon
        NAMES   "raon"
        RULE    0, p_bloom
        NAMES   "poro-chat", "bloom", "gpt3-finnish"
        RULE    0, p_bloom, p_number
        NAMES   "viking"
        RULE    RF_WHOLE|RF_BOS, p_tekken
        NAMES   "tekken", "pixtral", "nemotron-3.5-embed"
        RULE    RF_WHOLE|RF_BOS, p_tekken_3
        NAMES   "tekken-num3"
        RULE    0, p_gpt4o
        NAMES   "gpt-4o", "llama4", "kanana2", "talkie", "minimax-m2"
        RULE    RF_WHOLE, p_gpt4o
        NAMES   "granite-embed-multi-97m"
        RULE    RF_WHOLE|RF_NO_BOS, p_gpt4o
        NAMES   "inkling2"
        RULE    0, p_threes_end, p_gpt4o
        NAMES   "tiny_aya", "cohere2moe"
        RULE    0, p_kimi
        NAMES   "kimi-k2"
        RULE    0, p_numbers, p_threes_cut
        NAMES   "superbpe"
        RULE    RF_BOS, p_chameleon, p_number, p_mark, p_gpt2
        NAMES   "chameleon"
rule_gemma4:
        RULE    RF_BOS|RF_RAW|RF_LINES, p_newlines
        NAMES   "gemma4", "granite-embed-multi-311m"
        RULE    RF_RAW|RF_LINES|RF_MMBERT, p_newlines
        NAMES   "mmbert"
        RULE    RF_RAW|RF_SOPRANO, p_number, p_soprano
        NAMES   "soprano"
        RULE    RF_RAW|RF_WS, p_whitespace
        NAMES   "whitespace"
        RULE    0, p_zonos3
        NAMES   "zonos3"
        RULE    RF_RAW, p_newlines
        NAMES   "sarvam-moe", "domyn-small"
        dd      -1

section .bss
        alignb  8
split_rule      resq 1                  ; the rule of this vocabulary
split_text      resq 1                  ; a dword for every character: its code, its class << 24
split_cut       resq 1                  ; a byte for every character: 1 = a piece begins here
split_end       resd 1                  ; end of the piece at hand
ascii_class     resb 128
section CODE

; ---- characters ------------------------------------------------------

char_class:                             ; edi = code -> eax = class << 24; rdi, rsi, r8-r11 kept
        lea     rdx, [uni_ranges]
        xor     eax, eax
        mov     ecx, UNI_RANGES         ; the last range that begins at or before it
        push    rbx
        push    rbp
.half:
        lea     ebx, [rcx-1]
        cmp     eax, ebx
        jae     .found
        lea     ebx, [rax+rcx]
        shr     ebx, 1
        mov     ebp, [rdx+rbx*4]
        and     ebp, 0xFFFFFF
        cmp     ebp, edi
        ja      .lower
        mov     eax, ebx
        jmp     .half
.lower:
        mov     ecx, ebx
        jmp     .half
.found:
        mov     eax, [rdx+rax*4]
        and     eax, 0xFF000000
        pop     rbp
        pop     rbx
        ret

split_init:                             ; the classes of the first 128 characters
        SAVE    rbx
        xor     ebx, ebx
.next:
        mov     edi, ebx
        call    char_class
        shr     eax, 24
        lea     rdx, [ascii_class]
        mov     [rdx+rbx], al
        inc     ebx
        cmp     ebx, 128
        jb      .next
        RESTORE rbx
        ret

; Reads one character.  rsi = text, rdx = its end -> eax = code, rsi moves on.
; A byte that is no part of a character counts as U+FFFD.
utf8_next:
        movzx   eax, byte [rsi]
        inc     rsi
        cmp     al, 0x80
        jb      .ret
        cmp     al, 0xC0
        jb      .bad
        mov     r8d, 1                  ; bytes that must follow
        mov     ecx, 0x1F
        cmp     al, 0xE0
        jb      .follow
        inc     r8d
        mov     ecx, 0x0F
        cmp     al, 0xF0
        jb      .follow
        inc     r8d
        mov     ecx, 0x07
        cmp     al, 0xF8
        jae     .bad
.follow:
        and     eax, ecx
        mov     rcx, rdx
        sub     rcx, rsi
        cmp     rcx, r8
        jb      .bad
        xor     r9d, r9d
.byte:
        movzx   ecx, byte [rsi+r9]
        mov     r10d, ecx
        and     r10d, 0xC0
        cmp     r10d, 0x80
        jne     .bad
        and     ecx, 0x3F
        shl     eax, 6
        or      eax, ecx
        inc     r9d
        cmp     r9d, r8d
        jb      .byte
        cmp     eax, 0x10FFFF
        ja      .bad
        mov     ecx, 0x80               ; written with more bytes than it needs?
        cmp     r8d, 2
        jb      .least
        mov     ecx, 0x800
        je      .least
        mov     ecx, 0x10000
.least:
        cmp     eax, ecx
        jb      .bad
        add     rsi, r8
.ret:
        ret
.bad:
        mov     eax, 0xFFFD
        ret

utf8_put:                               ; eax = code, written at rdi; rdi moves on.  Changes rax, rcx
        cmp     eax, 0x80
        jae     .two
        mov     [rdi], al
        inc     rdi
        ret
.two:
        cmp     eax, 0x800
        jae     .three
        mov     ecx, eax
        shr     ecx, 6
        or      ecx, 0xC0
        mov     [rdi], cl
        jmp     .last1
.three:
        cmp     eax, 0x10000
        jae     .four
        mov     ecx, eax
        shr     ecx, 12
        or      ecx, 0xE0
        mov     [rdi], cl
        jmp     .last2
.four:
        mov     ecx, eax
        shr     ecx, 18
        or      ecx, 0xF0
        mov     [rdi], cl
        inc     rdi
        mov     ecx, eax
        shr     ecx, 12
        and     ecx, 0x3F
        or      ecx, 0x80
        mov     [rdi], cl
.last2:
        inc     rdi
        mov     ecx, eax
        shr     ecx, 6
        and     ecx, 0x3F
        or      ecx, 0x80
        mov     [rdi], cl
.last1:
        and     eax, 0x3F
        or      eax, 0x80
        mov     [rdi+1], al
        add     rdi, 2
        ret

; ---- the matcher -----------------------------------------------------
; While it runs: rbp = split_text, r15 = image_base

in_set:                                 ; edx = character, edi = set -> ZF clear when it belongs to it
        shl     edi, 4
        lea     r8, [cs_table]
        add     r8, rdi
        mov     ecx, edx
        and     ecx, 0xFFFFFF
        shr     edx, 24
        mov     eax, [r8+CHS.minus]
        test    eax, eax
        jz      .classes
        call    .in_ranges
        je      .outside
.classes:
        test    edx, [r8+CHS.classes]
        jnz     .inside
        mov     eax, [r8+CHS.plus]
        test    eax, eax
        jz      .outside
        call    .in_ranges
        je      .inside
.outside:
        cmp     dword [r8+CHS.not], 0
        ret
.inside:
        cmp     dword [r8+CHS.not], 1
        ret
.in_ranges:                             ; eax = list, ecx = character -> ZF set when it is there
        add     rax, r15
.range:
        cmp     ecx, [rax]
        jb      .not_there
        add     rax, 8
        cmp     ecx, [rax-4]
        ja      .range
        cmp     eax, eax
.not_there:                             ; "below" means not equal
        ret

match_items:                            ; rdi = items, esi = position -> eax = end, -1 = no
        movzx   eax, byte [rdi+IT.kind]
        cmp     eax, IT_SET
        je      .set
        test    eax, eax
        jz      .all
        cmp     eax, IT_NOT
        je      .not
        cmp     eax, IT_FN
        je      .fn
        cmp     esi, [split_end]        ; IT_LAST
        jne     .no
.go_on:
        add     rdi, IT_size
        jmp     match_items
.all:
        mov     eax, esi
        ret
.no:
        mov     eax, -1
        ret
.not:
        cmp     esi, [split_end]
        jae     .go_on
        push    rdi
        movzx   edi, byte [rdi+IT.arg]
        mov     edx, [rbp+rsi*4]
        call    in_set
        pop     rdi
        jnz     .no
        jmp     .go_on
.fn:
        push    rdi
        movzx   ecx, byte [rdi+IT.arg]
        lea     rax, [split_fns]
        mov     eax, [rax+rcx*4]
        add     rax, r15
        call    rax                     ; esi = position -> eax = end, -1 = no
        pop     rdi
        mov     esi, eax
        test    eax, eax
        jns     .go_on
        ret
.set:
        SAVE    rbx, r12, r13, r14
        mov     r12, rdi
        mov     ebx, esi
        mov     r13d, [rdi+IT.max]
        xor     r14d, r14d              ; how many
.count:
        cmp     r14d, r13d
        jae     .counted
        lea     eax, [rbx+r14]
        cmp     eax, [split_end]
        jae     .counted
        mov     edx, [rbp+rax*4]
        movzx   edi, byte [r12+IT.arg]
        call    in_set
        jz      .counted
        inc     r14d
        jmp     .count
.counted:
        movzx   r13d, word [r12+IT.min]
.fewer:
        cmp     r14d, r13d
        jl      .too_few
        lea     rdi, [r12+IT_size]
        lea     esi, [rbx+r14]
        call    match_items
        test    eax, eax
        jns     .fits
        dec     r14d
        jmp     .fewer
.too_few:
        mov     eax, -1
.fits:
        RESTORE rbx, r12, r13, r14
        ret

do_opt_contr:
        call    do_contraction
        test    eax, eax
        cmovs   eax, esi
        ret
do_small_contr:
        xor     r8d, r8d
        jmp     do_contraction.look
do_contraction:                         ; esi = position -> eax = end, -1 = no; esi kept
        mov     r8d, 0x20
.look:
        mov     r9d, [split_end]
        sub     r9d, esi
        cmp     r9d, 2
        jb      .no
        mov     eax, [rbp+rsi*4]
        and     eax, 0xFFFFFF
        cmp     eax, "'"
        jne     .no
        mov     eax, [rbp+rsi*4+4]
        call    .small
        cmp     eax, 's'
        je      .one
        cmp     eax, 't'
        je      .one
        cmp     eax, 'm'
        je      .one
        cmp     eax, 'd'
        je      .one
        cmp     r9d, 3
        jb      .no
        mov     ecx, eax
        mov     eax, [rbp+rsi*4+8]
        push    rcx
        call    .small
        pop     rcx
        cmp     ecx, 'l'
        je      .second_l
        cmp     ecx, 'r'
        je      .second_e
        cmp     ecx, 'v'
        jne     .no
.second_e:
        cmp     eax, 'e'
        jne     .no
        lea     eax, [rsi+3]
        ret
.second_l:
        cmp     eax, 'l'
        jne     .no
        lea     eax, [rsi+3]
        ret
.one:
        lea     eax, [rsi+2]
        ret
.no:
        mov     eax, -1
        ret
.small:                                 ; eax = character -> as a small letter if they count the same
        and     eax, 0xFFFFFF
        lea     ecx, [rax-'A']
        cmp     ecx, 26
        jae     .small_ret
        or      eax, r8d
.small_ret:
        ret

count_decimals:                         ; esi = position -> r9d = where the digits from there on end
        mov     r9d, esi
.count:
        cmp     r9d, [split_end]
        jae     .counted
        mov     edx, [rbp+r9*4]
        mov     edi, cs_decimal
        call    in_set
        jz      .counted
        inc     r9d
        jmp     .count
.counted:
        ret
do_threes_end:
        call    count_decimals
        cmp     r9d, [split_end]
        jae     do_threes_dec.counted
        mov     edx, [rbp+r9*4]
        mov     edi, cs_word
        call    in_set
        jz      do_threes_dec.counted
        mov     eax, -1
        ret
do_threes_cut:
        call    do_threes_dec
        test    eax, eax
        js      .ret
        lea     ecx, [rsi+3]
        cmp     eax, ecx
        mov     eax, -1
        cmove   eax, esi
.ret:
        ret
do_threes_dec:
        call    count_decimals
.counted:
        mov     ecx, r9d
        jmp     do_threes.counted
do_threes:                              ; digits, so many that the rest can be divided by three
        mov     ecx, esi
.count:
        cmp     ecx, [split_end]
        jae     .counted
        test    dword [rbp+rcx*4], UC_N << 24
        jz      .counted
        inc     ecx
        jmp     .count
.counted:
        sub     ecx, esi
        jz      .none
        mov     eax, ecx
        xor     edx, edx
        mov     ecx, 3
        div     ecx
        test    edx, edx
        cmovz   edx, ecx
        lea     eax, [rsi+rdx]
        ret
.none:
        mov     eax, -1
        ret

do_words_west:
        mov     r10d, cs_not_cjk
        jmp     do_words.go
do_words:                               ; a letter, then letters, marks, and blanks with a letter behind
        mov     r10d, cs_letter
.go:
        mov     r9d, esi
        call    .letter
        jz      .none
.next:
        inc     r9d
        call    .letter
        jnz     .next
        cmp     r9d, [split_end]
        jae     .ret
        mov     edx, [rbp+r9*4]
        test    edx, UC_M << 24
        jnz     .next
        and     edx, 0xFFFFFF
        cmp     edx, ' '
        jne     .ret
        inc     r9d
        call    .letter
        jnz     .next
        dec     r9d
.ret:
        mov     eax, r9d
        ret
.none:
        mov     eax, -1
        ret
.letter:                                ; ZF clear when there is a letter at r9d
        xor     eax, eax
        cmp     r9d, [split_end]
        jae     .no_letter
        mov     edx, [rbp+r9*4]
        mov     edi, r10d
        jmp     in_set
.no_letter:
        test    eax, eax
        ret

do_new_lines:                           ; ends of lines, then all up to the next end of a line
        mov     eax, esi
        mov     ecx, [split_end]
.line_end:
        call    .at_end
        jne     .line
        mov     eax, edx
        jmp     .line_end
.line:
        cmp     eax, esi
        je      .none
.more:
        cmp     eax, ecx
        jae     .ret
        call    .at_end
        je      .ret
        inc     eax
        jmp     .more
.ret:
        ret
.none:
        mov     eax, -1
        ret
.at_end:                                ; ZF set when a line ends at eax: newline with or without return -> edx = behind it
        mov     edx, eax
        call    .is_newline
        je      .found
        cmp     edx, ecx
        jae     .not_there
        mov     r8d, [rbp+rdx*4]
        and     r8d, 0xFFFFFF
        cmp     r8d, 13
        jne     .ret
        inc     edx
        call    .is_newline
        jne     .ret
.found:
        inc     edx
        cmp     eax, eax
        ret
.is_newline:                            ; ZF set when there is one at edx
        cmp     edx, ecx
        jae     .not_there
        mov     r8d, [rbp+rdx*4]
        and     r8d, 0xFFFFFF
        cmp     r8d, 10
        ret
.not_there:
        cmp     ecx, -1
        ret

; Cuts a text into words.  rdi = text (valid UTF-8), esi = bytes -> eax = characters;
; [split_text] and [split_cut] describe them, the cut behind the last one is set
split_words:
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     rbp, [split_text]
        lea     r15, [image_base]
        lea     r12, [rdi+rsi]          ; end
        mov     rsi, rdi
        xor     ebx, ebx
.decode:
        cmp     rsi, r12
        jae     .decoded
        mov     rdx, r12
        call    utf8_next
        cmp     eax, 128
        jae     .wide
        lea     rdx, [ascii_class]
        movzx   ecx, byte [rdx+rax]
        shl     ecx, 24
        jmp     .known
.wide:
        mov     edi, eax
        call    char_class
        mov     ecx, eax
        mov     eax, edi
.known:
        or      eax, ecx
        mov     [rbp+rbx*4], eax
        inc     ebx
        jmp     .decode
.decoded:
        mov     rdi, [split_cut]
        mov     ecx, ebx
        xor     eax, eax
        rep     stosb
        mov     byte [rdi], 1
        mov     rdi, [split_cut]
        mov     byte [rdi], 1

        xor     r13d, r13d              ; pattern
.pattern:
        cmp     r13d, 6
        jae     .done
        mov     rax, [split_rule]
        mov     r12d, [rax+RU.patterns+r13*4]
        test    r12d, r12d
        jz      .done
        add     r12, r15                ; its alternatives
        xor     r14d, r14d              ; position
.piece:
        cmp     r14d, ebx
        jae     .pattern_done
        mov     rdx, [split_cut]
        mov     eax, r14d
.find_end:
        inc     eax
        cmp     byte [rdx+rax], 0
        je      .find_end
        mov     [split_end], eax
.char:
        mov     rdi, r12
.alternative:
        cmp     byte [rdi+IT.kind], IT_STOP
        je      .no_match
        push    rdi
        mov     esi, r14d
        call    match_items
        pop     rdi
        cmp     eax, r14d
        jg      .match
        je      .place
.skip:
        movzx   eax, byte [rdi+IT.kind]
        add     rdi, IT_size
        test    eax, eax                ; IT_END
        jnz     .skip
        jmp     .alternative
.match:
        mov     rdx, [split_cut]
        mov     byte [rdx+r14], 1
        mov     r14d, eax
        mov     byte [rdx+r14], 1
        jmp     .char_done
.place:                                 ; a match of no characters
        mov     rdx, [split_cut]
        mov     byte [rdx+r14], 1
.no_match:
        inc     r14d
.char_done:
        cmp     r14d, [split_end]
        jb      .char
        jmp     .piece
.pattern_done:
        inc     r13d
        jmp     .pattern
.done:
        mov     eax, ebx
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret

split_choose:                           ; rdi, esi = name of the rule -> eax = 1, 0 = nobody knows it
        SAVE    rbx, r12, r13
        mov     r12, rdi
        mov     r13d, esi
        lea     rbx, [split_rules]
.rule:
        mov     [split_rule], rbx
        cmp     dword [rbx+RU.flags], -1
        je      .unknown
        add     rbx, RU.names
.name:
        movzx   ecx, byte [rbx]
        inc     rbx
        test    ecx, ecx
        jz      .rule
        lea     rdx, [rbx]
        add     rbx, rcx
        mov     rdi, r12
        mov     esi, r13d
        call    str_eq
        jne     .name
        mov     eax, 1
        jmp     .ret
.unknown:
        lea     rax, [split_rules]      ; "default"
        mov     [split_rule], rax
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret
