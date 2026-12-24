"""Is a difference to llama.cpp more than the noise of quantised weights?

Makes tiny quantised models (see archs.py), turns their weights back into plain floats, and
measures how far llama.cpp and this program are from the scores of those floats.

    python tests/noise.py --tools DIR --work DIR [name[:variant] ...]
"""
import argparse, concurrent.futures, os, statistics, sys
import archs


def errors(a, b, count):                # relative difference for every token
    v = len(a) // count
    out = []
    for i in range(count):
        x, y = a[i * v:i * v + v], b[i * v:i * v + v]
        out.append((sum((p - q) ** 2 for p, q in zip(x, y)) / sum(p * p for p in x)) ** 0.5)
    return out


def one(args, name, kind, number):
    arch, _, variant = name.partition(':')
    path = os.path.join(args.work, f'noise-{number}.gguf')
    plain = path + '.f32'
    try:
        archs.make(args, arch, variant + ' ' + kind, path)
        archs.run([args.quantize, '--allow-requantize', path, plain, '0', '2'])
        archs.run([args.ref, plain, args.ids, plain + '.out', '32', '1', 'f32'])
        archs.run([args.ref, path, args.ids, path + '.out', '32', '1', 'f32'])
        archs.run([args.exe, '-m', path, '--ids', args.ids, '--dump', path + '.own', '--kv', args.kv, '-b', '40', '-t', '1', '-c', '256'] + args.more)
        archs.run([args.exe, '-m', plain, '--ids', args.ids, '--dump', plain + '.own', '--kv', 'f32', '-b', '40', '-t', '1', '-c', '256'])
        truth, ref, own, ours = (archs.floats(p) for p in (plain + '.out', path + '.out', path + '.own', plain + '.own'))
        r, o, z = (errors(truth, x, args.count) for x in (ref, own, ours))
        return f'{name} {kind}', [statistics.median(r), max(r), statistics.median(o), max(o), max(z)]
    except RuntimeError as e:
        return f'{name} {kind}', str(e)[:200]
    finally:
        for f in (path, plain, plain + '.out', path + '.out', path + '.own', plain + '.own'):
            if os.path.exists(f): os.remove(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--tools', required=True)
    p.add_argument('--quantize', default='llama-quantize')
    p.add_argument('--exe', default='bin/freedom.exe')
    p.add_argument('--work', default='.')
    p.add_argument('--kinds', default='q8_0,q4_k_m')
    p.add_argument('--kv', default='f32')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--more', type=str.split, default=[])
    args = p.parse_args()
    end = '.exe' if os.name == 'nt' else ''
    args.tiny, args.ref = (os.path.join(args.tools, n + end) for n in ('tiny', 'ref_logits'))
    args.exe, args.count = os.path.abspath(args.exe), 60
    args.ids = os.path.join(args.work, f'ids{os.getpid()}.txt')
    with open(args.ids, 'w') as f: f.write(' '.join(str(i * 37 % 127) for i in range(args.count)))
    print('relative error against the same weights as floats: llama.cpp median, worst | this program median, worst | without compression')
    work = [(n, k, i * 100 + j) for i, n in enumerate(args.names) for j, k in enumerate(args.kinds.split(','))]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for label, r in pool.map(lambda w: one(args, *w), work):
            print(f'{label[:90]:90}', r if isinstance(r, str) else '{:.4f} {:.4f} | {:.4f} {:.4f} | {:.1e}'.format(*r))
    os.remove(args.ids)


if __name__ == '__main__':
    main()
