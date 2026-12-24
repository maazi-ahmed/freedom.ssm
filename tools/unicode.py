"""Writes src/unicode.inc: character classes and case/normalization tables.

    python tools/unicode.py

The tokenizers of most models cut a text into words by these classes, and BERT/T5/Soprano
also need control-character flags, lowercase mapping and canonical decomposition/composition.
The source is the Unicode database that comes with Python (15.1.0), plus the small list of
Unicode 16.0 combining classes and decompositions that llama.cpp also carries so our output
matches it exactly.  The result is checked in, so nobody needs Python to build the program.
"""
import os, unicodedata

CLASS = {'N': 1, 'L': 2, 'P': 4, 'M': 8, 'S': 16}
SPACE = 32
NOT_SMALL, NOT_CAPITAL = 64, 128        # most scripts have no capitals: their letters are neither
SPACES = [*range(9, 14), 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]

# Upstream llama.cpp's unicode_map_lowercase maps U+0130 (I with dot above) to 'i',
# while Python's str.lower() expands it to two code points ('i' + U+0307).
LOWER_EXTRA = {0x0130: 0x0069}

# Unicode 16.0 entries present in upstream llama.cpp's unicode_combining_class and
# unicode_decomposition tables, missing from Python 3.12's Unicode 15.1.0 database.
# Note: upstream's unicode_ranges_nfd (used by BERT/WPM) stays on Unicode 15.1.0, so
# these 20 decompositions carry the NO_NFD bit in uni_dec2.
EXTRA_CCC = {
    0x00897: 230, 0x10D69: 230, 0x10D6A: 230, 0x10D6B: 230, 0x10D6C: 230, 0x10D6D: 230,
    0x113CE:   9, 0x113CF:   9, 0x113D0:   9, 0x1612F:   9, 0x1E5EE: 230, 0x1E5EF: 220,
}
EXTRA_DEC2 = {
    0x105C9: (0x105D2, 0x00307), 0x105E4: (0x105DA, 0x00307),
    0x11383: (0x11382, 0x113C9), 0x11385: (0x11384, 0x113BB),
    0x1138E: (0x1138B, 0x113C2), 0x11391: (0x11390, 0x113C9),
    0x113C5: (0x113C2, 0x113C2), 0x113C7: (0x113C2, 0x113B8), 0x113C8: (0x113C2, 0x113C9),
    0x16121: (0x1611E, 0x1611E), 0x16122: (0x1611E, 0x16129), 0x16123: (0x1611E, 0x1611F),
    0x16124: (0x16129, 0x1611F), 0x16125: (0x1611E, 0x16120), 0x16126: (0x16121, 0x1611F),
    0x16127: (0x16122, 0x1611F), 0x16128: (0x16121, 0x16120),
    0x16D68: (0x16D67, 0x16D67), 0x16D69: (0x16D63, 0x16D67), 0x16D6A: (0x16D69, 0x16D67),
}


def emit_table(out, name, align, kind, items, per_row):
    out.append(f'{name}:')
    row = []
    for item in items:
        row.append(item)
        if len(row) == per_row:
            out.append(f'        {kind:<7} ' + ', '.join(row))
            row = []
    if row:
        out.append(f'        {kind:<7} ' + ', '.join(row))


def main():
    # Character classes (same layout as before)
    ranges, last = [], None
    for c in range(0x110000):
        category = unicodedata.category(chr(c))
        k = SPACE if c in SPACES else CLASS.get(category[0], 0)
        if category[0] == 'L': k |= (category != 'Ll') * NOT_SMALL | (category not in ('Lu', 'Lt')) * NOT_CAPITAL
        if k != last: ranges.append((c, k)); last = k

    # Control characters: categories Cc, Cf, Co, Cs (upstream excludes Cn)
    ctrl_ranges = []
    in_ctrl, start = False, 0
    for c in range(0x110000):
        v = unicodedata.category(chr(c)) in ('Cc', 'Cf', 'Co', 'Cs')
        if v and not in_ctrl: start, in_ctrl = c, True
        elif not v and in_ctrl: ctrl_ranges.append((start, c - 1)); in_ctrl = False
    if in_ctrl: ctrl_ranges.append((start, 0x10FFFF))

    # Lowercase mapping as compact runs: (start:18 | count:7 | step_m1:1 | delta:38s)
    lower = {}
    for c in range(0x110000):
        s = chr(c).lower()
        if len(s) == 1 and ord(s) != c:
            lower[c] = ord(s)
    for k, v in LOWER_EXTRA.items():
        if unicodedata.unidata_version == '15.1.0' or k not in lower:
            lower[k] = v
    lo_items = sorted(lower.items())
    lo_runs = []
    i = 0
    while i < len(lo_items):
        a, b = lo_items[i]
        d = b - a
        if i + 1 < len(lo_items) and lo_items[i + 1][1] - lo_items[i + 1][0] == d and lo_items[i + 1][0] - a in (1, 2):
            step = lo_items[i + 1][0] - a
            n = 2
            while i + n < len(lo_items) and lo_items[i + n][1] - lo_items[i + n][0] == d and lo_items[i + n][0] - lo_items[i + n - 1][0] == step and n < 127:
                n += 1
            lo_runs.append((a, n, step, d))
            i += n
        else:
            lo_runs.append((a, 1, 1, d))
            i += 1
    lo_packed = []
    for a, n, step, d in lo_runs:
        assert 0 <= a < (1 << 18) and 1 <= n <= 127 and step in (1, 2)
        u = a | (n << 18) | ((step - 1) << 25) | ((d & ((1 << 38) - 1)) << 26)
        lo_packed.append(f'0x{u:X}')

    # Canonical combining class (CCC) as compact runs in one dword:
    # (start:18 | (count-1):6 | ccc:8)
    ccc = {}
    for c in range(0x110000):
        v = unicodedata.combining(chr(c))
        if v: ccc[c] = v
    for k, v in EXTRA_CCC.items():
        ccc.setdefault(k, v)
    ccc_items = sorted(ccc.items())
    ccc_runs = []
    i = 0
    while i < len(ccc_items):
        a, v = ccc_items[i]
        n = 1
        while i + n < len(ccc_items) and ccc_items[i + n][0] == a + n and ccc_items[i + n][1] == v and n < 64:
            n += 1
        assert 0 <= a < (1 << 18) and 1 <= n <= 64 and 1 <= v <= 255
        ccc_runs.append(f'0x{a | ((n - 1) << 18) | (v << 24):X}')
        i += n

    # Canonical decompositions split into singletons (dec1) and pairs (dec2).
    # Hangul syllables (0xAC00..0xD7A3) are handled in code.
    dec1 = []
    dec2 = []
    for c in range(0x110000):
        if 0xAC00 <= c < 0xAC00 + 11172:
            continue
        d = unicodedata.decomposition(chr(c))
        if not d or d.startswith('<'):
            continue
        parts = [int(x, 16) for x in d.split()]
        if len(parts) == 1:
            dec1.append((c, parts[0]))
        else:
            assert len(parts) == 2
            a, b = parts
            s = unicodedata.normalize('NFC', chr(a) + chr(b))
            excl = 0 if (len(s) == 1 and ord(s) == c and ccc.get(a, 0) == 0) else 1
            dec2.append((c, a, b, excl, 0))
    dec2_keys = {x[0] for x in dec2}
    for c, (a, b) in sorted(EXTRA_DEC2.items()):
        if c not in dec2_keys:
            dec2.append((c, a, b, 0, 1))
    dec1.sort()
    dec2.sort()

    dec1_items = []
    for c, a in dec1:
        assert 0 <= c < (1 << 18) and 0 <= a < (1 << 18)
        dec1_items.append(f'0x{c:X}, 0x{a:X}')
    # dec2 qword: c:17 | a:17 | b:17 | excl:1 | no_nfd:1
    dec2_items = []
    for c, a, b, excl, no_nfd in dec2:
        assert 0 <= c < (1 << 17) and 0 <= a < (1 << 17) and 0 <= b < (1 << 17)
        u = c | (a << 17) | (b << 34) | (excl << 51) | (no_nfd << 52)
        dec2_items.append(f'0x{u:X}')

    ctrl_items = [f'0x{a:X}, 0x{b:X}' for a, b in ctrl_ranges]

    out = ['; ======================================================================',
           '; unicode.inc - Unicode tables made by tools/unicode.py',
           f';               from version {unicodedata.unidata_version} of the Unicode database',
           '; ======================================================================', '',
           '; Every number is the first character of a range, and above bit 24 its class:',
           '; 1 number, 2 letter, 4 punctuation, 8 mark, 16 symbol, 32 space, 0 anything else;',
           '; for letters also 64 = not a small one, 128 = not a capital one',
           'section .rdata', '        align   4, db 0']
    emit_table(out, 'uni_ranges', 4, 'dd', [f'0x{k << 24 | c:X}' for c, k in ranges], 8)
    out.append(f'UNI_RANGES      equ {len(ranges)}')
    out.append('')
    out.append('; Control characters (Cc, Cf, Co, Cs): pairs of first, last')
    emit_table(out, 'uni_ctrl', 4, 'dd', ctrl_items, 4)
    out.append(f'UNI_CTRL        equ {len(ctrl_ranges)}')
    out.append('')
    out.append('; Lowercase runs (qword): start:18 | count:7 | step_m1:1 | signed delta:38')
    out.append('        align   8, db 0')
    emit_table(out, 'uni_lower', 8, 'dq', lo_packed, 6)
    out.append(f'UNI_LOWER       equ {len(lo_packed)}')
    out.append('')
    out.append('; Combining class runs (dword): start:18 | count_m1:6 | ccc:8')
    emit_table(out, 'uni_ccc', 4, 'dd', ccc_runs, 8)
    out.append(f'UNI_CCC         equ {len(ccc_runs)}')
    out.append('')
    out.append('; Single canonical decompositions (pairs of dwords): code, base')
    emit_table(out, 'uni_dec1', 4, 'dd', dec1_items, 4)
    out.append(f'UNI_DEC1        equ {len(dec1)}')
    out.append('')
    out.append('; Pair canonical decompositions (qword): code:17 | a:17 | b:17 | excl:1 | no_nfd:1')
    out.append('        align   8, db 0')
    emit_table(out, 'uni_dec2', 8, 'dq', dec2_items, 4)
    out.append(f'UNI_DEC2        equ {len(dec2)}')
    out.append('')

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', 'src', 'unicode.inc'), 'w', newline='\n') as f:
        f.write('\n'.join(out))
    total = len(ctrl_ranges)*8 + len(lo_packed)*8 + len(ccc_runs)*4 + len(dec1)*8 + len(dec2)*8
    print(f'{len(ranges)} ranges, {len(ctrl_ranges)} ctrl, {len(lo_packed)} lower, {len(ccc_runs)} ccc, {len(dec1)} dec1, {len(dec2)} dec2 (+{total} bytes)')


main()
