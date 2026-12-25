#!/usr/bin/env python3
"""Tiny random projector files and text models: what freedom sees in a picture, against llama.cpp.

    python tests/vision.py --exe bin/freedom.exe --ref REF_VISION --tiny TINY --work FOLDER

REF_VISION is built from tests/ref_vision.c, TINY from tests/tiny.c.  Two things are compared: the
vectors that come out of the projector, and the scores after every token of a text with the picture in it.
Both sides use the GELU of llama.cpp's table, and llama.cpp no flash attention, which keeps 16 bits.
The table knows numbers of 16 bits only: now and then one falls to the other side of a step, more often
the larger the encoder, and the scores after a picture are allowed five times what its vectors are.
"""
import argparse, importlib.util, math, os, random, struct, subprocess, sys, types, zlib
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


def qwen(path, rng, text_width, v):
    """A Qwen2-VL or Qwen2.5-VL encoder: v = width, heads, ff, layers, patch; pattern = with windows (2.5)"""
    d, ff, patch, new = v['width'], v['ff'], v['patch'], 'pattern' in v
    w = Weights(rng, v.get('kind', F32))
    for name in ('v.patch_embd.weight', 'v.patch_embd.weight.1'):
        w.add(name, [patch, patch, 3, d], 0.03)

    def linear(name, a, b, spread):
        w.add(name + '.weight', [a, b], spread)
        w.add(name + '.bias', [b])

    def norm(name):
        w.add(name + '.weight', [d], 0.1, 1.0)
        if not new: w.add(name + '.bias', [d])

    if v.get('pre'): norm('v.pre_ln')
    for i in range(v['layers']):
        p = f'v.blk.{i}.'
        norm(p + 'ln1')
        norm(p + 'ln2')
        if v.get('joined'):
            linear(p + 'attn_qkv', d, 3 * d, 0.15)
        else:
            for n in ('attn_q', 'attn_k', 'attn_v'): linear(p + n, d, d, 0.15)
        linear(p + 'attn_out', d, d, 0.15)
        up, down = ('ffn_down', 'ffn_up') if v.get('swapped') else ('ffn_up', 'ffn_down')
        linear(p + up, d, ff, 0.1)
        linear(p + down, ff, d, 0.1)
        if new: linear(p + 'ffn_gate', d, ff, 0.1)
    norm('v.post_ln')
    linear('mm.0', 4 * d, v['hidden'], 0.05)
    linear('mm.2', v['hidden'], text_width, 0.03)
    meta = {'general.architecture': 'clip', 'clip.has_vision_encoder': True,
            'clip.projector_type': 'qwen2.5vl_merger' if new else 'qwen2vl_merger',
            'clip.vision.image_size': 560, 'clip.vision.patch_size': patch,
            'clip.vision.embedding_length': d, 'clip.vision.feed_forward_length': ff,
            'clip.vision.block_count': v['layers'], 'clip.vision.attention.head_count': v['heads'],
            'clip.vision.attention.layer_norm_epsilon': 1e-6, 'clip.vision.projection_dim': text_width,
            'clip.vision.image_mean': [0.48145466, 0.4578275, 0.40821073],
            'clip.vision.image_std': [0.26862954, 0.26130258, 0.27577711]}
    if new:
        meta['clip.use_silu'] = True
        meta['clip.vision.n_wa_pattern'] = v['pattern']
    elif v.get('gelu'):
        meta['clip.use_gelu'] = True
    for key in ('image_min_pixels', 'image_max_pixels'):
        if key in v: meta['clip.vision.' + key] = v[key]
    archs.write_gguf(path, meta, w.list)


def qwen3(path, rng, text_width, v):
    """A Qwen3-VL encoder (with learned position embeddings and optional deepstack branches)"""
    d, ff, patch, pos_side = v['width'], v['ff'], v['patch'], v['pos_side']
    deep = v.get('deep', ())
    w = Weights(rng, v.get('kind', F32))
    for name in ('v.patch_embd.weight', 'v.patch_embd.weight.1'):
        w.add(name, [patch, patch, 3, d], 0.03)
    w.add('v.patch_embd.bias', [d])
    w.add('v.position_embd.weight', [d, pos_side * pos_side], 0.2, kind=F32)

    def linear(name, a, b, spread):
        w.add(name + '.weight', [a, b], spread)
        w.add(name + '.bias', [b])

    def norm(name, width=d):
        w.add(name + '.weight', [width], 0.1, 1.0)
        w.add(name + '.bias', [width])

    if v.get('pre'): norm('v.pre_ln')
    for i in range(v['layers']):
        p = f'v.blk.{i}.'
        norm(p + 'ln1')
        norm(p + 'ln2')
        linear(p + 'attn_qkv', d, 3 * d, 0.15)
        linear(p + 'attn_out', d, d, 0.15)
        linear(p + 'ffn_up', d, ff, 0.1)
        linear(p + 'ffn_down', ff, d, 0.1)
        if i in deep:
            ds_hid = v.get('ds_hidden', 4 * d)
            norm(f'v.deepstack.{i}.norm', 4 * d)
            linear(f'v.deepstack.{i}.fc1', 4 * d, ds_hid, 0.05)
            linear(f'v.deepstack.{i}.fc2', ds_hid, text_width, 0.03)
    norm('v.post_ln')
    linear('mm.0', 4 * d, v['hidden'], 0.05)
    linear('mm.2', v['hidden'], text_width, 0.03)
    meta = {'general.architecture': 'clip', 'clip.has_vision_encoder': True,
            'clip.projector_type': 'qwen3vl_merger',
            'clip.vision.image_size': 560, 'clip.vision.patch_size': patch,
            'clip.vision.embedding_length': d, 'clip.vision.feed_forward_length': ff,
            'clip.vision.block_count': v['layers'], 'clip.vision.attention.head_count': v['heads'],
            'clip.vision.attention.layer_norm_epsilon': 1e-6, 'clip.vision.projection_dim': text_width,
            'clip.vision.image_mean': [0.5, 0.5, 0.5], 'clip.vision.image_std': [0.5, 0.5, 0.5]}
    if v.get('gelu'): meta['clip.use_gelu'] = True
    for key in ('image_min_pixels', 'image_max_pixels'):
        if key in v: meta['clip.vision.' + key] = v[key]
    archs.write_gguf(path, meta, w.list)


def vectors(family, v, w, h):
    """how many a picture of w x h gets"""
    if family == 'gemma3': return (v['side'] // v['patch'] // v['merge']) ** 2
    f = 2 * v['patch']
    low, high = v.get('image_min_pixels', 8 * f * f), v.get('image_max_pixels', 4096 * f * f)
    high = min(high, 2116 * f * f)
    low = min(low, high)
    wb, hb = max(f, round(w / f) * f), max(f, round(h / f) * f)
    if wb * hb > high:
        beta = math.sqrt(w * h / high)
        wb, hb = max(f, math.floor(w / beta / f) * f), max(f, math.floor(h / beta / f) * f)
    elif wb * hb < low:
        beta = math.sqrt(low / (w * h))
        wb, hb = math.ceil(w * beta / f) * f, math.ceil(h * beta / f) * f
    return (wb // f) * (hb // f)


# projector, sizes of the picture
CASES = [
    ('gemma3', dict(width=32, heads=2, ff=64, layers=1, patch=14, side=56, merge=2), (56, 56)),
    ('gemma3', dict(width=48, heads=4, ff=100, layers=3, patch=14, side=112, merge=2, bias=True), (200, 90)),
    ('gemma3', dict(width=64, heads=4, ff=128, layers=2, patch=16, side=128, merge=4, kind=F16), (37, 301)),
    ('gemma3', dict(width=128, heads=2, ff=256, layers=2, patch=8, side=96, merge=1, kind=F16, bias=True), (128, 72)),
    ('qwen2', dict(width=32, heads=2, ff=64, hidden=64, layers=1, patch=14), (112, 56)),
    ('qwen2', dict(width=64, heads=4, ff=128, hidden=96, layers=3, patch=14, pre=True), (90, 201)),
    ('qwen2', dict(width=48, heads=4, ff=96, hidden=64, layers=2, patch=14, kind=F16, gelu=True, swapped=True), (30, 40)),
    ('qwen25', dict(width=32, heads=2, ff=64, hidden=64, layers=2, patch=14, pattern=2), (112, 112)),
    ('qwen25', dict(width=64, heads=4, ff=100, hidden=96, layers=4, patch=14, pattern=2), (300, 170)),
    ('qwen25', dict(width=48, heads=2, ff=96, hidden=64, layers=3, patch=14, pattern=8, kind=F16,
                    image_max_pixels=40 * 28 * 28), (333, 500)),
    ('qwen25', dict(width=32, heads=4, ff=64, hidden=32, layers=2, patch=16, pattern=2,
                    image_min_pixels=60 * 32 * 32), (64, 45)),
    ('qwen3', dict(width=32, heads=2, ff=64, hidden=64, layers=4, patch=16, pos_side=6,
                   deep=(1, 3), text='qwen3vl', text_layers=3, sect='[12,10,10,0]'), (160, 96)),
    ('qwen3', dict(width=48, heads=3, ff=96, hidden=64, ds_hidden=80, layers=4, patch=16, pos_side=4,
                   deep=(0, 2, 3), kind=F16, gelu=True, pre=True, text='qwen3vl', text_layers=4, sect='[24,20,20,0]'), (64, 64)),
    ('qwen3', dict(width=32, heads=4, ff=64, hidden=64, layers=3, patch=16, pos_side=5,
                   deep=(0, 2), text='qwen3vlmoe', text_layers=3, sect='[12,10,10,0]'), (128, 96)),
    ('qwen3', dict(width=32, heads=2, ff=64, hidden=64, layers=2, patch=16, pos_side=6,
                   deep=(), gelu=True, text='qwen35', text_layers=4, sect='[11,11,10,0]'), (96, 128)),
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
    ap.add_argument('--limit', type=float, default=2.5e-4)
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
        text = v.get('text', 'gemma3' if family == 'gemma3' else 'qwen2vl')
        first = 0x40010000
        label = f'{k} {family} width {v["width"]} layers {v["layers"]} picture {w}x{h}'
        if text == 'gemma3':
            variant = ''
        elif text == 'qwen2vl':
            variant = '-output.bias'
        else:
            parts = [f'rope.dimension_sections={v["sect"]}', 'rope.freq_base=5000000.0',
                     f'block_count={v["text_layers"]}']
            if v.get('deep'): parts.append(f'n_deepstack_layers={len(v["deep"])}')
            variant = ' '.join(parts)
        archs.make(types.SimpleNamespace(tiny=a.tiny), text, variant, p('text.gguf'))
        width = archs.meta(text, False)['embedding_length']
        ({'gemma3': gemma3, 'qwen3': qwen3}.get(family, qwen))(p('mmproj.gguf'), rng, width, v)
        png(p('picture.png'), w, h, rng)
        tokens = vectors(family, v, w, h)
        for name, ids in (('before', before), ('after', after),
                          ('ids', before + [first + i for i in range(tokens)] + after)):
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
        print(f'{label:52} {tokens:4} vectors {"ok " if ok1 and ok2 else "FAIL"} {said1}; {said2}', flush=True)
    print(f'{wrong} wrong')
    sys.exit(bool(wrong))


if __name__ == '__main__':
    main()
