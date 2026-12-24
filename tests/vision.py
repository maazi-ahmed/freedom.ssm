#!/usr/bin/env python3
"""Tiny random projector files and text models: what freedom sees in a picture, against llama.cpp.

    python tests/vision.py --exe bin/freedom.exe --ref REF_VISION --tiny TINY --work FOLDER

REF_VISION is built from tests/ref_vision.c, TINY from tests/tiny.c.  Two things are compared: the
vectors that come out of the projector, and the scores after every token of a text with the picture in it.
Both sides use the GELU of llama.cpp's table, and llama.cpp no flash attention, which keeps 16 bits.
The table knows numbers of 16 bits only: now and then one falls to the other side of a step, more often
the larger the encoder, and the scores after a picture are allowed five times what its vectors are.
"""
import argparse, importlib.util, os, random, struct, subprocess, sys, types, zlib
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('archs', os.path.join(HERE, 'archs.py'))
archs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archs)

F32, F16 = 0, 1


def png(path, w, h, rng):
    """Smooth colours with noise on them: resizing has something to do"""
    rows = b''
    for y in range(h):
        line = bytearray()
        for x in range(w):
            line += bytes(((x * 255 // max(w - 1, 1) + rng.randrange(40)) % 256,
                           (y * 255 // max(h - 1, 1) + rng.randrange(40)) % 256,
                           ((x ^ y) * 7 + rng.randrange(40)) % 256))
        rows += b'\0' + bytes(line)

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
                chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


class Weights:
    def __init__(self, rng, kind):
        self.rng, self.kind, self.list = rng, kind, []

    def add(self, name, dims, spread=0.1, middle=0.0, kind=None):
        n = 1
        for d in dims: n *= d
        kind = self.kind if kind is None else kind
        if len(dims) == 1: kind = F32
        data = [middle + self.rng.gauss(0, spread) for _ in range(n)]
        self.list.append((name, dims, kind, struct.pack(f'<{n}{"f" if kind == F32 else "e"}', *data)))


def gemma3(path, rng, text_width, v):
    """A SigLIP encoder and Gemma 3's projector: v = width, heads, ff, layers, patch, side, merge, kind, bias"""
    d, ff, patch, grid = v['width'], v['ff'], v['patch'], v['side'] // v['patch']
    w = Weights(rng, v.get('kind', F32))
    w.add('v.patch_embd.weight', [patch, patch, 3, d], 0.05)
    if v.get('bias'): w.add('v.patch_embd.bias', [d])
    w.add('v.position_embd.weight', [d, grid * grid], 0.3, kind=F32)
    for i in range(v['layers']):
        p = f'v.blk.{i}.'
        for n in ('ln1', 'ln2'):
            w.add(p + n + '.weight', [d], 0.1, 1.0)
            w.add(p + n + '.bias', [d])
        for n in ('attn_q', 'attn_k', 'attn_v', 'attn_out'):
            w.add(p + n + '.weight', [d, d], 0.15)
            w.add(p + n + '.bias', [d])
        w.add(p + 'ffn_up.weight', [d, ff], 0.1)
        w.add(p + 'ffn_up.bias', [ff])
        w.add(p + 'ffn_down.weight', [ff, d], 0.1)
        w.add(p + 'ffn_down.bias', [d])
    w.add('v.post_ln.weight', [d], 0.1, 1.0)
    w.add('v.post_ln.bias', [d])
    w.add('mm.soft_emb_norm.weight', [d], 0.1, 1.0)
    w.add('mm.input_projection.weight', [text_width, d], 0.02)
    meta = {'general.architecture': 'clip', 'clip.has_vision_encoder': True, 'clip.projector_type': 'gemma3',
            'clip.use_gelu': True, 'clip.vision.image_size': v['side'], 'clip.vision.patch_size': patch,
            'clip.vision.embedding_length': d, 'clip.vision.feed_forward_length': ff,
            'clip.vision.block_count': v['layers'], 'clip.vision.attention.head_count': v['heads'],
            'clip.vision.attention.layer_norm_epsilon': 1e-6, 'clip.vision.projection_dim': text_width,
            'clip.vision.projector.scale_factor': v['merge'],
            'clip.vision.image_mean': [0.5, 0.5, 0.5], 'clip.vision.image_std': [0.5, 0.5, 0.5]}
    archs.write_gguf(path, meta, w.list)


# projector, sizes of the picture
CASES = [
    ('gemma3', dict(width=32, heads=2, ff=64, layers=1, patch=14, side=56, merge=2), (56, 56)),
    ('gemma3', dict(width=48, heads=4, ff=100, layers=3, patch=14, side=112, merge=2, bias=True), (200, 90)),
    ('gemma3', dict(width=64, heads=4, ff=128, layers=2, patch=16, side=128, merge=4, kind=F16), (37, 301)),
    ('gemma3', dict(width=128, heads=2, ff=256, layers=2, patch=8, side=96, merge=1, kind=F16, bias=True), (128, 72)),
]


def floats(path, skip=0):
    a = array('f')
    with open(path, 'rb') as f: a.frombytes(f.read()[skip:])
    return a


def compare(name, a, b, limit):
    if len(a) != len(b): return False, f'{name}: {len(b)} numbers instead of {len(a)}'
    top = max(map(abs, a)) or 1.0
    worst = max(range(len(a)), key=lambda i: abs(a[i] - b[i]) if b[i] == b[i] else 1e30)
    d = abs(a[worst] - b[worst])
    return d <= limit * top, f'{name} {d:.2e} of {top:.2f}'


def run(command):
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    if p.returncode: raise RuntimeError(p.stdout.decode(errors='replace').strip()[-400:] or f'code {p.returncode}')
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--tiny', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--more', type=str.split, default=[])
    ap.add_argument('--limit', type=float, default=1e-4)
    ap.add_argument('only', nargs='*', help='numbers of the cases')
    a = ap.parse_args()
    a.exe = os.path.abspath(a.exe)
    os.makedirs(a.work, exist_ok=True)
    before, after = [5, 17, 3, 99], [7, 2, 61, 4, 18]
    wrong = 0
    for k, (family, v, (w, h)) in enumerate(CASES):
        if a.only and str(k) not in a.only: continue
        rng = random.Random(10 + k)
        p = lambda name: os.path.abspath(os.path.join(a.work, f'{k}-{name}'))
        label = f'{k} {family} width {v["width"]} side {v["side"]} merge {v["merge"]}'
        archs.make(types.SimpleNamespace(tiny=a.tiny), family, '', p('text.gguf'))
        width = archs.meta(family, False)['embedding_length']
        gemma3(p('mmproj.gguf'), rng, width, v)
        png(p('picture.png'), w, h, rng)
        tokens = (v['side'] // v['patch'] // v['merge']) ** 2
        for name, ids in (('before', before), ('after', after),
                          ('ids', before + [0x40010000 + i for i in range(tokens)] + after)):
            open(p(name + '.txt'), 'w').write(' '.join(map(str, ids)))
        try:
            run([a.ref, p('text.gguf'), p('mmproj.gguf'), p('picture.png'), p('before.txt'), p('after.txt'),
                 p('vec.ref'), p('scores.ref')])
            run([a.exe, '-m', p('text.gguf'), '--mmproj', p('mmproj.gguf'), '--image', p('picture.png'),
                 '--ids', p('ids.txt'), '--dump', p('scores.own'), '--vision-dump', p('vec.own'),
                 '--kv', 'f32', '-c', '1024', '--rough-gelu'] + a.more)
            ok1, said1 = compare('vectors', floats(p('vec.ref'), 8), floats(p('vec.own'), 8), a.limit)
            ok2, said2 = compare('scores', floats(p('scores.ref')), floats(p('scores.own')), 5 * a.limit)
        except RuntimeError as e:
            ok1, ok2, said1, said2 = False, False, str(e), ''
        wrong += not (ok1 and ok2)
        print(f'{label:52} {"ok " if ok1 and ok2 else "FAIL"} {said1}; {said2}', flush=True)
    print(f'{wrong} wrong')
    sys.exit(bool(wrong))


if __name__ == '__main__':
    main()
