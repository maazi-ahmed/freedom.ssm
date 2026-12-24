"""Finds  [table + register]  in the sources.

The image is linked at address 0 and loaded anywhere.  [table] alone is
relative to the instruction and right; with a register added NASM can only
encode an absolute address, which would be wrong when the program runs.
"""
import pathlib, re, sys

REG = r'(?:r(?:[abcd]x|[sd]i|[sb]p|8|9|1[0-5])|e(?:[abcd]x|[sd]i|[sb]p)|r(?:8|9|1[0-5])d)'
bad = 0
for path in sorted((pathlib.Path(__file__).parent.parent / 'src').glob('*.*')):
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        code = line.split(';')[0]
        for inside in re.findall(r'\[([^\[\]]+)\]', code):
            parts = [p.strip() for p in re.split(r'[+\-]', inside)]
            regs = [p for p in parts if re.fullmatch(REG + r'(\s*\*\s*\d)?', p)]
            names = [p for p in parts if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', p)
                     and not re.fullmatch(REG, p) and not p.isupper()
                     and not re.match(r'(XB_|DS_)|.*_size$', p) and len(p) > 1]      # one letter: a counter of %rep
            if regs and names:
                print(f'{path.name}:{number}: {line.strip()}')
                bad += 1
sys.exit(1 if bad else 0)
