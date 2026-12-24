"""How close are the scores to those of llama.cpp, for a real model?

    python accuracy.py --tools FOLDER [--tokens 400] [--text FILE] [--work FOLDER] MODEL.gguf ...

FOLDER holds ref_logits (tests/ref_logits.c).  llama.cpp itself has two ways to multiply quantized weights
("repack" on and off) that round in a different order, so three results are compared: this program with each
of them, and them with each other.  Differences as large as the last one mean nothing.

For every token of the text: is the most likely next token the same, and how far apart are the probabilities
of all tokens (Kullback-Leibler divergence)?
"""
import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXE = '.exe' if os.name == 'nt' else ''


def logp(x):
    x = x.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def compare(a, b):                      # -> how many best tokens are the same, mean KL
    def row(i):
        x, y = logp(a[i]), logp(b[i])
        return int(x.argmax()) == int(y.argmax()), float((np.exp(y) * (y - x)).sum())
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(row, range(len(a))))
    return sum(g[0] for g in got), float(np.mean([g[1] for g in got]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('models', nargs='+')
    p.add_argument('--tools', required=True)
    p.add_argument('--exe', default=str(HERE.parent / 'bin' / f'freedom{EXE}'))
    p.add_argument('--text', default=str(HERE / 'text.txt'))
    p.add_argument('--tokens', type=int, default=400)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--work')
    o = p.parse_args()
    ref = str(Path(o.tools).resolve() / f'ref_logits{EXE}')
    for model in o.models:
        with tempfile.TemporaryDirectory(dir=o.work) as folder:
            ids = subprocess.run([o.exe, '-m', model, '--tokenize', o.text], capture_output=True, check=True).stdout.split()
            ids = ids[:o.tokens]
            f = Path(folder) / 'ids.txt'
            f.write_bytes(b' '.join(ids))
            names = {k: str(Path(folder) / k) for k in ('ours', 'plain', 'repack')}
            subprocess.run([o.exe, '-m', model, '--ids', f, '--dump', names['ours'], '-t', str(o.threads),
                            '-c', str(len(ids) + 8)], check=True, stderr=subprocess.DEVNULL)
            for k in 'plain', 'repack':
                subprocess.run([ref, model, f, names[k], '64', str(o.threads), 'f16', str(int(k == 'repack'))], check=True)
            s = {k: np.memmap(v, np.float32, 'r').reshape(len(ids), -1) for k, v in names.items()}
            print(f'{Path(model).name}: {len(ids)} tokens')
            for what, a, b in (('this program and llama.cpp', 'ours', 'plain'),
                               ('this program and llama.cpp with repack', 'ours', 'repack'),
                               ('llama.cpp and llama.cpp with repack', 'repack', 'plain')):
                same, kl = compare(s[a], s[b])
                print(f'  {what:42} best token the same {same:4} of {len(ids)}   KL {kl:.4f}', flush=True)
            del s


main()
