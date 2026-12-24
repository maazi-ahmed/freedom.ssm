"""Every step of ours for the last one of some tokens (the others go first), with the nearest step of llama.cpp and
how far away it is.  "??" = nothing is near; the first of them shows where a family of models is built wrongly.
Sums that are formed in another order have no counterpart either.

  nasm -f bin -O1 -DTRACE -I src/ src/main.asm -o bin/trace.exe
  gcc -O2 tests/dump_eval.c -I LLAMA/include -I LLAMA/ggml/include -o TOOLS/dump_eval.exe TOOLS/libllama.dll ...
  python tests/trace.py TOOLS MODEL.gguf TOKEN... [--rough-gelu]

TRACE_BIN = another folder for the program and its map (then also -DTRACE_MAP=FOLDER/trace.map).
"""
import os, re, subprocess, sys

tools, model, tokens = sys.argv[1], sys.argv[2], sys.argv[3:]
extra = [t for t in tokens if t.startswith('--')]
tokens = [t for t in tokens if not t.startswith('--')]
folder = os.environ.get('TRACE_BIN', 'bin')

ref = subprocess.run([tools + '/dump_eval.exe', model, *tokens], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
theirs = []
for line in ref.stdout.decode().splitlines():
    m = re.match(r'(.{28}.*?) (\S+)\s+\[(\d+) (\d+) (\d+)\](.*)', line)
    if m and m[6].split():
        theirs.append((m[1].strip(), m[2], [float(x) for x in m[6].split()]))

with open(model + '.id', 'w') as f: f.write(' '.join(tokens))
own = subprocess.run([os.path.abspath(folder + '/trace.exe'), '-m', model, '--ids', model + '.id', '--dump', model + '.own',
                      '--kv', 'f32', '-b', '1', '-t', '1', '-c', '256', *extra],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
names = {}
for line in open(folder + '/trace.map'):
    m = re.match(r'\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)', line)
    if m and '.' not in m[3]: names.setdefault(int(m[2], 16), m[3])
buffers = '- X T S Q W A G R E L P C H MG MD'.split()

steps = [m for m in (re.match(r'@([0-9a-f]+) (\d+) (\d+) (\d+) (\d+)((?: \S+)*)', line, re.I)
                     for line in own.stdout.decode().splitlines()) if m]
steps = steps[len(steps) - len(steps) // len(tokens):]          # the last token's
for m in steps:
    fn, buf, off, n, mm = int(m[1], 16), int(m[2]), int(m[3]), int(m[4]), int(m[5])
    words, v = m[6].split(), []
    for w in words[:6]:
        try: v.append(float(w))
        except ValueError: break
    k = min(len(v), 6, max(n, 1)) if n else 6
    best, name = 9e9, '??'
    for t in theirs if k and v else []:                         # the nearest step of theirs, and how far away it is
        if len(t[2]) >= min(k, 3):
            size = max(max(map(abs, t[2])), 1e-9)
            d = max(abs(a - b) for a, b in zip(v[:k], t[2])) / size
            if d < best: best, name = d, t[0] + ' ' + t[1]
    print(f"{names.get(fn, hex(fn)):14} {buffers[buf]}+{off:<6} n={n:<5} m={mm:<4} " + ' '.join(f'{x:.5g}' for x in v),
          words[6] if len(words) > 6 else '', '  ', f'{best:.0e} {name}' if best < 0.05 else '??')
