"""Every type of weights, in a small model of random blocks, compared with llama.cpp.

llama.cpp also turns the same weights into plain floats; the scores of those are the truth, and this
program may not be further away from it than llama.cpp is with the packed weights.

    python tests/weights.py --tools DIR --work DIR [type ...]
"""
import argparse, concurrent.futures, os, statistics, struct, sys

import numpy as np

import archs, models

# number, bytes and weights of a block, where its scale is, and what makes weights of about the usual size
TYPES = {
    'F16': (1, 2, 1, None, 0), 'Q4_0': (2, 18, 32, 0, 1 / 5), 'Q8_0': (8, 34, 32, 0, 1 / 74), 'Q6_K': (14, 210, 256, 208, 1 / 1400),
    'IQ2_XXS': (16, 66, 256, 0, 1 / 60), 'IQ2_XS': (17, 74, 256, 0, 1 / 60), 'IQ3_XXS': (18, 98, 256, 0, 1 / 160),
    'IQ1_S': (19, 50, 256, 0, 1 / 6), 'IQ4_NL': (20, 18, 32, 0, 1 / 60), 'IQ3_S': (21, 110, 256, 0, 1 / 150), 'IQ2_S': (22, 82, 256, 0, 1 / 60),
    'IQ4_XS': (23, 136, 256, 0, 1 / 1100), 'IQ1_M': (29, 56, 256, None, 1 / 6), 'TQ1_0': (34, 54, 256, 52, 1.2), 'TQ2_0': (35, 66, 256, 64, 0.8),
    'MXFP4': (39, 17, 32, None, 0), 'NVFP4': (40, 36, 64, None, 0), 'Q1_0': (41, 18, 128, 0, 1), 'Q2_0': (42, 18, 64, 0, 0.8),
    'F8_E4M3': (43, 1, 1, None, 0), 'PTQ1_0': (143, 28, 128, 26, 1.2)}


def matrix(rng, kind, rows, cols):
    number, size, weights, at, factor = TYPES[kind]
    usual = cols ** -0.5
    if kind == 'F16': return (rng.standard_normal((rows, cols)) * usual).astype(np.float16).tobytes()
    b = rng.integers(0, 256, (rows * cols // weights, size), dtype=np.uint8)
    d = (usual * factor * rng.uniform(0.7, 1.3, len(b))).astype(np.float16).view(np.uint16)
    if at is not None:
        b[:, at], b[:, at + 1] = d & 255, d >> 8
    if kind == 'IQ1_M':
        for i in range(4): b[:, 49 + 2 * i] = b[:, 49 + 2 * i] & 15 | (d >> 4 * i & 15) << 4
    if kind == 'MXFP4': b[:, 0] = rng.integers(119, 122, len(b))
    if kind == 'NVFP4': b[:, :4] = rng.integers(1, 20, (len(b), 4))
    if kind == 'TQ1_0':         # five digits of base 3 as ggml writes them
        t = rng.integers(0, 243, (len(b), 52))
        b[:, :52] = (t * 256 + 242) // 243
        b[:, 48:52] = (rng.integers(0, 81, (len(b), 4)) * 3 * 256 + 242) // 243
    if kind == 'PTQ1_0':
        b[:, :24] = (rng.integers(0, 243, (len(b), 24)) * 256 + 242) // 243
        b[:, 24:26] = (rng.integers(0, 81, (len(b), 2)) * 3 * 256 + 242) // 243
    if kind == 'F8_E4M3':       # 2 to the power of -4 or so, with both signs
        b = rng.integers(16, 32, (len(b), 1), dtype=np.uint8) | rng.integers(0, 2, (len(b), 1), dtype=np.uint8) << 7
    if kind == 'TQ2_0':         # 3 is not used
        b[:, :64] &= ~(b[:, :64] & b[:, :64] >> 1 & 0x55)
    return b.tobytes()


def model(kind, seed=1, embd=256, ff=512, heads=4, layers=2, vocab=300):
    rng = np.random.default_rng(seed)
    a = 'llama.'
    meta = {'general.architecture': 'llama', a + 'context_length': 512, a + 'embedding_length': embd, a + 'block_count': layers,
            a + 'feed_forward_length': ff, a + 'attention.head_count': heads, a + 'attention.head_count_kv': heads, a + 'vocab_size': vocab,
            a + 'attention.layer_norm_rms_epsilon': 1e-5, a + 'rope.dimension_count': embd // heads,
            'tokenizer.ggml.model': 'test', 'tokenizer.ggml.tokens': [f't{i}' for i in range(vocab)], 'tokenizer.ggml.scores': [0.0] * vocab}
    ones = np.ones(embd, np.float32).tobytes()
    t = [('token_embd.weight', vocab, embd), ('output_norm.weight', None, embd), ('output.weight', vocab, embd)]
    for i in range(layers):
        b = f'blk.{i}.'
        t += [(b + 'attn_norm.weight', None, embd), (b + 'ffn_norm.weight', None, embd)]
        t += [(b + n + '.weight', embd, embd) for n in ('attn_q', 'attn_k', 'attn_v', 'attn_output')]
        t += [(b + 'ffn_gate.weight', ff, embd), (b + 'ffn_up.weight', ff, embd), (b + 'ffn_down.weight', embd, ff)]
    if kind in ('NVFP4', 'F8_E4M3'):    # these have a scale beside the matrix: one number, or one for every row
        t += [(n.replace('weight', 'scale'), None, 1 if kind == 'NVFP4' else rows) for n, rows, _ in t if rows and n != 'token_embd.weight']
    head = struct.pack('<4sIQQ', b'GGUF', 3, len(t), len(meta)) + b''.join(models.text(k) + models.value(v) for k, v in meta.items())
    body = b''
    scaled = t[-1][0].endswith('scale')
    for name, rows, cols in t:
        plain = rows is None or scaled and name == 'token_embd.weight'     # rows that are looked up have no scale
        if rows and plain: data = (rng.standard_normal((rows, cols)) * cols ** -0.5).astype(np.float32).tobytes()
        else: data = matrix(rng, kind, rows, cols) if rows else rng.uniform(0.7, 1.3, cols).astype(np.float32).tobytes() if 'scale' in name else ones
        dims = (cols,) if rows is None else (cols, rows)
        head += models.text(name) + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, 0 if plain else TYPES[kind][0], len(body))
        body += data + bytes(-len(data) % 32)
    return head + bytes(-len(head) % 32) + body


def errors(a, b, count):                # relative difference for every token
    x, y = (np.array(v, np.float64).reshape(count, -1) for v in (a, b))
    return list(np.sqrt(((x - y) ** 2).sum(1) / (x ** 2).sum(1)))


def one(args, kind):
    path = os.path.join(args.work, f'type-{kind}.gguf')
    made = [path + e for e in ('', '.f32', '.f32.out', '.out', '.own', '.own1', '.own4', '.f32.own')]
    plain = made[1]
    with open(path, 'wb') as f: f.write(model(kind))
    own = [args.exe, '--ids', args.ids, '-t', '1', '-c', '256', '--kv', 'f32']
    try:
        archs.run([args.quantize, '--allow-requantize', path, plain, '0', '2'])
        archs.run([args.ref, plain, args.ids, plain + '.out', '32', '1', 'f32'])
        archs.run([args.ref, path, args.ids, path + '.out', '32', '1', 'f32'])
        for more, end in ((['-b', '40'], '.own'), (['-b', '1'], '.own1'), (['-b', '7', '-t', '3'], '.own4')):
            archs.run(own + ['-m', path, '--dump', path + end] + more)
        archs.run(own + ['-m', plain, '--dump', plain + '.own', '-b', '40'])
        truth, ref, a, b, c, ours = (archs.floats(p) for p in (plain + '.out', path + '.out', path + '.own', path + '.own1', path + '.own4', plain + '.own'))
        r, *o, z = (errors(truth, x, args.count) for x in (ref, a, b, c, ours))
        fine = max(z) < 1e-3 and all(statistics.median(x) < 1.3 * statistics.median(r) + 1e-4 and max(x) < 2 * max(r) + 1e-3 for x in o)
        return fine, f'llama.cpp {statistics.median(r):.4f} {max(r):.4f} | columns: 40 {statistics.median(o[0]):.4f} {max(o[0]):.4f}' \
                     f'  1 {statistics.median(o[1]):.4f} {max(o[1]):.4f}  7 {statistics.median(o[2]):.4f} {max(o[2]):.4f} | as floats {max(z):.0e}'
    except RuntimeError as e:
        return False, ' '.join(str(e).split())[-300:]
    finally:
        for f in made:
            if os.path.exists(f): os.remove(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('types', nargs='*')
    p.add_argument('--tools', required=True)
    p.add_argument('--quantize', default='llama-quantize')
    p.add_argument('--exe', default='bin/freedom.exe' if os.name == 'nt' else 'bin/freedom')
    p.add_argument('--work', default='.')
    p.add_argument('--jobs', type=int, default=6)
    args = p.parse_args()
    args.ref = os.path.join(args.tools, 'ref_logits' + ('.exe' if os.name == 'nt' else ''))
    args.exe, args.count = os.path.abspath(args.exe), 60
    args.ids = os.path.join(args.work, f'ids{os.getpid()}.txt')
    with open(args.ids, 'w') as f: f.write(' '.join(str(i * 37 % 299) for i in range(args.count)))
    wrong = 0
    print('relative error against the same weights as floats: median, worst')
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        names = args.types or list(TYPES)
        for name, (fine, text) in zip(names, pool.map(lambda n: one(args, n), names)):
            print(f'{"ok   " if fine else "WRONG"} {name:8} {text}')
            wrong += not fine
    os.remove(args.ids)
    print(f'{wrong} wrong' if wrong else 'all good')
    sys.exit(bool(wrong))


if __name__ == '__main__':
    main()
