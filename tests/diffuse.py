"""Do models that fill in blanks write the same tokens as llama.cpp's examples/diffusion?

  python tests/diffuse.py --tools DIR --exe bin/freedom.exe [--work DIR] [dream llada llada-moe rnd1]

DIR holds ref_diffuse (tests/ref_diffuse.cpp together with examples/diffusion/diffusion.cpp) and tiny (see archs.py).
Entropy (algorithm 1): llama.cpp takes the blanks with the most doubt first, although it says the opposite;
ref_diffuse has to be built with the sign turned.
"""
import argparse, concurrent.futures, os, random, subprocess, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archs

# length, steps, eps, block, algorithm, seed, temperature, top-k, top-p
RUNS = [(64, 16, 0.001, 0, 4, 1, 0.8, 40, 0.95), (64, 16, 0.001, 0, 0, 2, 0.8, 40, 0.95), (64, 16, 0.001, 0, 1, 3, 0.5, 40, 0.95),
        (64, 70, 0.1, 0, 2, 4, 1.0, 5, 1.0), (64, 16, 0.001, 0, 3, 5, 0.8, 0, 0.9), (96, 24, 0, 16, 4, 6, 0.8, 40, 0.95),
        (96, 6, 0, 32, 0, 7, 1.5, 100, 1.0), (96, 120, 0, 32, 2, 8, 0.7, 40, 0.95), (100, 1, 0.001, 0, 4, 9, 0.8, 1, 0.95)]


def one(args, arch, variant, number, run):
    path = os.path.join(args.work, f'diffuse-{arch}-{number}.gguf')
    length, steps, eps, block, algorithm, seed, temp, top_k, top_p = run
    ref = subprocess.run([args.ref, path, args.ids] + [str(x) for x in run], capture_output=True, timeout=120)
    own = subprocess.run([args.exe, '-m', path, '--ids', args.ids, '-c', str(length), '--diffusion-steps', str(steps), '--diffusion-algorithm', str(algorithm),
                          '-s', str(seed), '--temp', str(temp), '--top-k', str(top_k), '--top-p', str(top_p), '--kv', 'f32', '-t', '2'] + args.more +
                         (['--diffusion-block-length', str(block)] if block else ['--diffusion-eps', str(eps)]), capture_output=True, timeout=120)
    a, b = ref.stdout.split(), own.stdout.split()
    good = ref.returncode == own.returncode == 0 and a == b and len(a) > 0
    same = sum(x == y for x, y in zip(a, b))
    note = '' if ref.returncode == own.returncode == 0 else ' ' + (ref.stderr + own.stderr).decode(errors='replace').strip()[-200:]
    return good, f'{"ok" if good else "FAIL":4}  {arch} {variant} {run}: {same} of {len(a)} tokens the same, {len(set(b))} different ones{note}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--tools', required=True)
    p.add_argument('--ref')
    p.add_argument('--exe', default='bin/freedom.exe')
    p.add_argument('--work', default='.')
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--more', type=str.split, default=[])
    args = p.parse_args()
    end = '.exe' if os.name == 'nt' else ''
    args.ref = args.ref or os.path.join(args.tools, 'ref_diffuse' + end)
    args.exe, args.ids = os.path.abspath(args.exe), os.path.join(args.work, f'diffuse{os.getpid()}.txt')
    with open(args.ids, 'w') as f: f.write(' '.join(str(random.Random(5).randrange(127)) for _ in range(11)))
    make = types.SimpleNamespace(tiny=os.path.join(args.tools, 'tiny' + end), quantize='')
    work, bad, made = [], 0, []
    try:
        for arch in args.names or sorted(archs.DIFFUSE):
            for i, v in enumerate(archs.TESTS[arch]):
                made.append(os.path.join(args.work, f'diffuse-{arch}-{i}.gguf'))
                archs.make(make, arch, v, made[-1])
                work += [(arch, v, i, run) for run in RUNS]
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            for good, line in pool.map(lambda w: one(args, *w), work):
                bad += not good
                print(line, flush=True)
    finally:
        for path in made + [args.ids]:
            if os.path.exists(path): os.remove(path)
    print(f'{len(work)} texts, {bad} wrong')
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
