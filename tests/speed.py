"""Speed beside llama.cpp, measured in turns.

    python speed.py --tools FOLDER [--rounds 5] [--read 128] [--write 32] [--threads 4] MODEL.gguf ...

FOLDER holds ref_speed (tests/ref_speed.c).  Both programs read 128 tokens and write 32, one after the other
and again, and both tell the time of their typical step.  The best round counts: other programs on
the same computer only ever make a round slower.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = '.exe' if os.name == 'nt' else ''

p = argparse.ArgumentParser()
p.add_argument('models', nargs='+')
p.add_argument('--tools', required=True)
p.add_argument('--exe', default=str(HERE.parent / 'bin' / f'freedom{EXE}'))
p.add_argument('--rounds', type=int, default=5)
p.add_argument('--read', type=int, default=128)
p.add_argument('--write', type=int, default=32)
p.add_argument('--threads', type=int, default=4)
o = p.parse_args()
ref = str(Path(o.tools).resolve() / f'ref_speed{EXE}')


def measure(command):
    q = subprocess.run(command, capture_output=True, check=True)
    text = (q.stdout + q.stderr).decode('utf-8', 'replace')
    return [float(re.search(rf'per token {what}: +median ([0-9.]+) ms', text)[1]) for what in ('read', 'written')]


for model in o.models:
    commands = {
        'this program': [o.exe, 'bench', model, '--read', str(o.read), '-n', str(o.write), '-t', str(o.threads)],
        'llama.cpp': [ref, model, str(o.read), str(o.write), '64', str(o.threads), '1'],
        'llama.cpp, no repack': [ref, model, str(o.read), str(o.write), '64', str(o.threads), '0'],
    }
    got = {k: [] for k in commands}
    for _ in range(o.rounds):
        for k, c in commands.items():
            got[k].append(measure(c))
    print(f'{Path(model).name}, {o.threads} threads, tokens per second   (all rounds: milliseconds per token)')
    for k, rounds in got.items():
        read, write = (min(r[i] for r in rounds) for i in (0, 1))
        print(f'  {k:22} reading {1000 / read:7.1f}   writing {1000 / write:6.1f}   '
              + '  '.join(f'{a:.1f}/{b:.1f}' for a, b in rounds), flush=True)
