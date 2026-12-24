"""Writes src/unicode.inc: the class of every Unicode character (letter, number, mark, ...).

    python tools/unicode.py

The tokenizers of most models cut a text into words by these classes.  The source is the
Unicode database that comes with Python; the result is checked in, so nobody needs Python
to build the program.
"""
import os, unicodedata

CLASS = {'N': 1, 'L': 2, 'P': 4, 'M': 8, 'S': 16}
SPACE = 32
NOT_SMALL, NOT_CAPITAL = 64, 128        # most scripts have no capitals: their letters are neither
SPACES = [*range(9, 14), 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]


def main():
    ranges, last = [], None
    for c in range(0x110000):
        category = unicodedata.category(chr(c))
        k = SPACE if c in SPACES else CLASS.get(category[0], 0)
        if category[0] == 'L': k |= (category != 'Ll') * NOT_SMALL | (category not in ('Lu', 'Lt')) * NOT_CAPITAL
        if k != last: ranges.append((c, k)); last = k
    out = ['; ======================================================================',
           '; unicode.inc - the classes of all Unicode characters, made by tools/unicode.py',
           f';               from version {unicodedata.unidata_version} of the Unicode database',
           '; ======================================================================', '',
           '; Every number is the first character of a range, and above bit 24 its class:',
           '; 1 number, 2 letter, 4 punctuation, 8 mark, 16 symbol, 32 space, 0 anything else;',
           '; for letters also 64 = not a small one, 128 = not a capital one',
           'section .rdata', '        align   4, db 0', 'uni_ranges:']
    row = []
    for c, k in ranges:
        row.append(f'0x{k << 24 | c:X}')
        if len(row) == 8: out.append('        dd      ' + ', '.join(row)); row = []
    if row: out.append('        dd      ' + ', '.join(row))
    out += [f'UNI_RANGES      equ {len(ranges)}', '']
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', 'src', 'unicode.inc'), 'w', newline='\n') as f: f.write('\n'.join(out))
    print(len(ranges), 'ranges')


main()
