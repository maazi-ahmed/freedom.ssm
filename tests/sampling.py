"""The choice of the next token, compared with llama.cpp: the same scores, settings and seed must
give the same tokens.

    python tests/sampling.py --tools DIR [--cases N]

DIR holds ref_sample.exe, made from tests/ref_sample.c."""
import argparse, json, os, random, subprocess, sys, tempfile

DEFAULTS = dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, typical_p=1.0, top_n_sigma=-1.0,
                xtc_probability=0.0, xtc_threshold=0.1, dynatemp_range=0.0, dynatemp_exponent=1.0,
                repeat_last_n=64, repeat_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                dry_multiplier=0.0, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=64,
                mirostat=0, mirostat_tau=5.0, mirostat_eta=0.1, min_keep=0, seed=1)
# what is switched on, one of them or several together
KINDS = {
    'plain':      lambda r: {},
    'top_k':      lambda r: {'top_k': r.choice([0, 1, 2, 5, 100, 1500])},
    'top_p':      lambda r: {'top_p': r.choice([1.0, 0.1, 0.5, 0.8, 0.99]), 'min_p': 0.0},
    'min_p':      lambda r: {'min_p': r.choice([0.0, 0.01, 0.2, 0.5])},
    # (without top-p the candidates of llama.cpp stay in another order here: the same chances, other tokens)
    'typical':    lambda r: {'typical_p': r.choice([0.2, 0.5, 0.9]), 'top_p': r.choice([0.6, 0.95])},
    'sigma':      lambda r: {'top_n_sigma': r.choice([0.5, 1.0, 2.0, 3.0]), 'top_k': 0},
    'xtc':        lambda r: {'xtc_probability': r.choice([0.3, 0.7, 1.0]), 'xtc_threshold': r.choice([0.02, 0.05, 0.1])},
    'dynatemp':   lambda r: {'dynatemp_range': r.choice([0.3, 0.8, 1.5]), 'dynatemp_exponent': r.choice([0.5, 1.0, 2.0])},
    'penalties':  lambda r: {'repeat_penalty': r.choice([1.0, 1.1, 1.5, 0.8]), 'presence_penalty': r.choice([0.0, 0.5, -0.3]),
                             'frequency_penalty': r.choice([0.0, 0.4]), 'repeat_last_n': r.choice([0, 5, 64, 1000])},
    'dry':        lambda r: {'dry_multiplier': r.choice([0.5, 1.0, 3.0]), 'dry_base': r.choice([1.0, 1.2, 1.75]),
                             'dry_allowed_length': r.choice([0, 1, 2, 4]), 'dry_penalty_last_n': r.choice([10, 64, 500])},
    'mirostat 1': lambda r: {'mirostat': 1, 'mirostat_tau': r.choice([2.0, 5.0]), 'mirostat_eta': r.choice([0.1, 0.3])},
    'mirostat 2': lambda r: {'mirostat': 2, 'mirostat_tau': r.choice([2.0, 5.0]), 'mirostat_eta': r.choice([0.1, 0.3])},
    'min_keep':   lambda r: {'min_keep': r.choice([2, 5, 20]), 'top_p': 0.3, 'min_p': 0.3},
    'greedy':     lambda r: {'temperature': 0.0},
    'order':      lambda r: order(r),
}
# the names of --sampling-seq; those that change single scores stand in front here
LETTERS = dict(e='penalties', d='dry', s='top_n_sigma', k='top_k', y='typ_p', p='top_p', m='min_p', x='xtc', t='temperature')


def order(r):
    """Another order of the samplers, or some of them left out.  Top-k is always among them: when nothing has sorted
    the candidates, llama.cpp draws from them in the order of the vocabulary and we from the sorted ones (the same
    probabilities, another token for the same random number)."""
    front = ''.join(c for c in 'eds' if r.random() < 0.8)
    rest = r.sample('pmxt', r.choice([0, 1, 2, 4, 4, 4]))
    rest.insert(r.randrange(len(rest) + 1), 'k')
    return dict(seq=front + ''.join(rest), top_k=r.choice([1, 3, 40]), top_p=r.choice([0.5, 0.95]), min_p=r.choice([0.02, 0.2]),
                xtc_probability=r.choice([0.0, 0.5]), repeat_penalty=1.2, temperature=r.choice([0.0, 0.3, 1.0, 1.7]))


def make(count):
    """-> cases, the kind of each"""
    rnd = random.Random(5)
    cases, names = [], []
    for kind in list(KINDS) + ['mixed']:
        for _ in range(count):
            s = dict(DEFAULTS, seed=rnd.randrange(2**31), temperature=rnd.choice([0.3, 0.8, 1.0, 1.7]))
            for k in (rnd.sample([k for k in KINDS if k[:4] not in ('miro', 'gree', 'orde')], 4) if kind == 'mixed' else [kind]):
                s.update(KINDS[k](rnd))
            if s['typical_p'] < 1:
                s['top_p'] = min(s['top_p'], 0.99)
                s['top_n_sigma'] = -1.0         # llama.cpp calculates 0 * ln 0 there
            if not s['mirostat'] and s['top_k'] <= 0 and s['top_p'] >= 1:
                s['top_k'] = 40                 # something has to sort, see order()
            n = rnd.choice([50, 300, 2000, 5000])
            spread = 1.0 if kind == 'mirostat 1' else rnd.choice([1.0, 3.0, 6.0])
            scores = [rnd.gauss(0, spread) for _ in range(n)]
            few = rnd.sample(range(n), 6)       # a history that repeats itself
            history = [rnd.choice(few) if rnd.random() < 0.8 else rnd.randrange(n) for _ in range(rnd.choice([0, 3, 30, 200]))]
            for t in few:
                scores[t] = max(scores) - rnd.random() * 2
            cases.append(dict(scores=scores, history=history, settings=s, draws=30))
            names.append(kind)
            if 'seq' in s:
                s['samplers'] = [LETTERS[c] for c in s['seq']]
    return cases, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tools', required=True)
    ap.add_argument('--cases', type=int, default=40, help='of every kind')
    ap.add_argument('--exe', default='bin/freedom.exe')
    ap.add_argument('--show', type=int, default=3)
    args = ap.parse_args()
    cases, names = make(args.cases)
    with tempfile.TemporaryDirectory() as d:
        ours, theirs = os.path.join(d, 'cases.json'), os.path.join(d, 'cases.txt')
        json.dump(cases, open(ours, 'w'))
        with open(theirs, 'w') as f:
            for c in cases:
                f.write('%d %d %d ' % (len(c['scores']), len(c['history']), c['draws']))
                f.write(' '.join(str(c['settings'][k]) for k in DEFAULTS) + ' ' + c['settings'].get('seq', '-') + '\n')
                f.write(' '.join(map(str, c['scores'])) + '\n' + ' '.join(map(str, c['history'])) + '\n')
        a = subprocess.run([os.path.abspath(args.exe), '--sample-test', ours], capture_output=True, text=True)
        b = subprocess.run([os.path.join(args.tools, 'ref_sample.exe'), theirs], capture_output=True, text=True)
    if a.returncode or b.returncode:
        print('ours:', a.returncode, a.stderr[-500:], ' llama.cpp:', b.returncode, b.stderr[-300:])
        sys.exit(1)
    a, b = a.stdout.splitlines(), b.stdout.splitlines()
    good, all_, shown = {}, {}, 0
    for i, kind in enumerate(names):
        all_[kind] = all_.get(kind, 0) + 1
        same = i < len(a) and i < len(b) and a[i].split() == b[i].split()
        good[kind] = good.get(kind, 0) + same
        if not same and shown < args.show:
            shown += 1
            changed = {k: v for k, v in cases[i]['settings'].items() if v != DEFAULTS.get(k)}
            print(kind, len(cases[i]['scores']), 'scores,', len(cases[i]['history']), 'tokens before,', changed)
            print('  ours     ', a[i][:150] if i < len(a) else '-')
            print('  llama.cpp', b[i][:150] if i < len(b) else '-')
    for k in all_:
        print('%-11s %d of %d the same' % (k, good[k], all_[k]))
    sys.exit(sum(good.values()) != len(cases))


if __name__ == '__main__':
    main()
