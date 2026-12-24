"""Checks the picture readers and the resizing of freedom.ssm.

    python tests/images.py [--exe bin/freedom.exe] [--ref ref_image] [--work DIR] [--fuzz N]

The pictures are made here: PNG of every colour type and depth, interlaced and not, BMP of
every kind, JPEG with every way of sampling.  `freedom --picture-test` reads them, and the
pixels must be those that llama.cpp's decoder (Wuffs; tests/ref_image.c, given with --ref)
gets.  The resizing is compared with Pillow's.  Damaged files must end in a message.
"""
import argparse, io, os, random, struct, subprocess, sys, zlib

import numpy as np
from PIL import Image


# ---- PNG ---------------------------------------------------------------------------

def chunk(name, data):
    return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else b if pb <= pc else c


def filtered(rows, step, rng):
    out, above = bytearray(), bytes(len(rows[0]))
    for row in rows:
        kind = rng.randrange(5)
        out.append(kind)
        for i, x in enumerate(row):
            a = row[i - step] if i >= step else 0
            b = above[i]
            c = above[i - step] if i >= step else 0
            out.append((x - [0, a, b, (a + b) // 2, paeth(a, b, c)][kind]) & 255)
        above = row
    return bytes(out)


def packed(samples, depth):
    """samples of one row -> its bytes"""
    if depth == 16: return b''.join(struct.pack('>H', int(s)) for s in samples)
    if depth == 8: return bytes(int(s) for s in samples)
    out = bytearray((len(samples) * depth + 7) // 8)
    for i, s in enumerate(samples):
        out[i * depth // 8] |= int(s) << (8 - depth - i * depth % 8)
    return bytes(out)


def png(w, h, ctype, depth, rng, inter=False, trns=False, palette=None, level=6, strategy=0, pieces=1, smooth=False):
    n = CHANNELS[ctype]
    top = (1 << depth) - 1
    if smooth:
        yy, xx = np.mgrid[0:h, 0:w]
        pic = np.stack([((xx * (k + 1) + yy) // 3) % (top + 1) for k in range(n)], axis=2)
    else:
        pic = np.array([rng.randint(0, top) for _ in range(w * h * n)]).reshape(h, w, n)
    step = max(1, n * depth // 8)
    data = bytearray()
    for x0, y0, dx, dy in (ADAM7 if inter else [(0, 0, 1, 1)]):
        part = pic[y0::dy, x0::dx]
        if part.shape[0] == 0 or part.shape[1] == 0: continue
        data += filtered([packed(r.reshape(-1), depth) for r in part], step, rng)
    out = [b'\x89PNG\r\n\x1a\n', chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, depth, ctype, 0, 0, inter))]
    if ctype == 3 or palette:
        count = palette or (1 << depth)
        out.append(chunk(b'PLTE', bytes(rng.randrange(256) for _ in range(count * 3))))
    if trns:
        if ctype == 0: out.append(chunk(b'tRNS', struct.pack('>H', int(pic[0, 0, 0]))))
        if ctype == 2: out.append(chunk(b'tRNS', struct.pack('>HHH', *(int(v) for v in pic[0, 0]))))
        if ctype == 3: out.append(chunk(b'tRNS', bytes(rng.randrange(256) for _ in range(1 << min(depth, 4)))))
    c = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    z = c.compress(bytes(data)) + c.flush()
    cut = [0] + sorted(rng.randrange(len(z)) for _ in range(pieces - 1)) + [len(z)]
    out += [chunk(b'IDAT', z[a:b]) for a, b in zip(cut, cut[1:])]
    out.append(chunk(b'IEND', b''))
    return b''.join(out)


def pngs(rng):
    depths = {0: [1, 2, 4, 8, 16], 2: [8, 16], 3: [1, 2, 4, 8], 4: [8, 16], 6: [8, 16]}
    for ctype, ds in depths.items():
        for depth in ds:
            for inter in (False, True):
                w, h = rng.randint(1, 40), rng.randint(1, 30)
                yield f'png_{ctype}_{depth}_{int(inter)}', png(w, h, ctype, depth, rng, inter)
                yield f'png_{ctype}_{depth}_{int(inter)}t', png(rng.randint(2, 20), rng.randint(2, 20), ctype, depth,
                                                                rng, inter, trns=ctype in (0, 2, 3))
    for k, (w, h) in enumerate([(1, 1), (5, 1), (1, 9), (7, 7), (8, 8), (9, 9), (300, 200)]):
        yield f'png_size{k}', png(w, h, 2, 8, rng, inter=k % 2 == 1, smooth=True)
    yield 'png_stored', png(200, 150, 2, 8, rng, level=0)
    yield 'png_fixed', png(100, 90, 2, 8, rng, strategy=zlib.Z_FIXED, smooth=True)
    yield 'png_dynamic', png(400, 300, 6, 8, rng, level=9, smooth=True)
    yield 'png_pieces', png(90, 70, 2, 8, rng, pieces=9)
    yield 'png_short_palette', png(30, 20, 3, 8, rng, palette=7)
    yield 'png_run', png(500, 500, 0, 8, rng, level=9, strategy=zlib.Z_RLE, smooth=True)


# ---- BMP ---------------------------------------------------------------------------

def bmp(w, h, bpp, rng, comp=0, header=40, top_down=False, masks=None, used=0, gap=0, pixels=None):
    stride = (w * bpp + 31) // 32 * 4
    if pixels is None:
        pixels = bytes(rng.randrange(256) for _ in range(stride * h))
    if header == 12:
        info = struct.pack('<IHHHH', 12, w, h, 1, bpp)
    else:
        info = struct.pack('<IiiHHIIiiII', header, w, -h if top_down else h, 1, bpp, comp, len(pixels), 2835, 2835,
                           used, 0)
        extra = b''
        if header > 40:
            extra = struct.pack('<IIII', *((masks or [0xff0000, 0xff00, 0xff]) + [0])[:4])[:header - 40]
            extra += bytes(header - 40 - len(extra))
        info += extra
    after = struct.pack('<III', *masks) if comp == 3 and header == 40 else b''
    pal = b''
    if bpp <= 8:
        count = used or (1 << bpp)
        pal = b''.join(bytes(rng.randrange(256) for _ in range(3 if header == 12 else 4)) for _ in range(count))
    at = 14 + len(info) + len(after) + len(pal) + gap
    return b'BM' + struct.pack('<IHHI', at + len(pixels), 0, 0, at) + info + after + pal + bytes(gap) + pixels


def runs(w, h, bits, rng, wild):
    """Run-length pixels; wild: runs, jumps and lines may go past the edges, which is sometimes refused"""
    out = bytearray()
    past = 3 if wild else 0
    y = 0
    while y < h + (2 if wild else 0):
        x = 0
        while x < w + past:
            room = 9 if wild else w - x
            what = rng.randrange(10)
            if what < 5:
                n = rng.randint(1, 9 if wild else max(1, min(9, room)))
                if wild or n <= room: out += bytes([n, rng.randrange(256)]); x += n
            elif what < 8:
                if room < 3: break
                n = rng.randint(3, min(9, room))
                data = bytes(rng.randrange(256) for _ in range(n if bits == 8 else (n + 3) // 4 * 2))
                out += bytes([0, n]) + data + bytes(len(data) & 1); x += n
            elif what == 8:
                dx, dy = rng.randrange(4), int(rng.randrange(8) == 0)
                if not wild:
                    dx, dy = min(dx, w - x), dy if y + 1 < h else 0
                    # a jump downwards leaves the rest of the line unwritten, and llama.cpp's buffer holds
                    # whatever was in memory there: nothing to compare with
                    if dy and x + dx < w: out += bytes([w - x, 7]); x, dx = w, 0
                out += bytes([0, 2, dx, dy]); x += dx; y += dy
            else:
                break
        y += 1
        out += bytes([0, 0]) if wild or y < h else b''
    return bytes(out + bytes([0, 1]))


def bmps(rng):
    for bpp in (1, 4, 8, 16, 24, 32):
        for header in (12, 40, 108, 124):
            if header == 12 and bpp in (16, 32): continue
            w, h = rng.randint(1, 37), rng.randint(1, 23)
            yield f'bmp_{bpp}_{header}', bmp(w, h, bpp, rng, header=header)
        yield f'bmp_{bpp}_top', bmp(rng.randint(1, 37), rng.randint(1, 23), bpp, rng, top_down=True)
    for k, m in enumerate([(0xf800, 0x7e0, 0x1f), (0x7c00, 0x3e0, 0x1f), (0xf00, 0xf0, 0xf), (0x8000, 0x7c0, 0x3f)]):
        for header in (40, 108):
            yield f'bmp_565_{k}_{header}', bmp(17, 11, 16, rng, comp=3, masks=list(m), header=header)
    for k, m in enumerate([(0xff0000, 0xff00, 0xff), (0xff, 0xff00, 0xff0000), (0x3ff00000, 0xffc00, 0x3ff),
                           (0xff000000, 0xff0000, 0xff00)]):
        for header in (40, 124):
            yield f'bmp_bits_{k}_{header}', bmp(13, 9, 32, rng, comp=3, masks=list(m), header=header)
    yield 'bmp_used', bmp(31, 7, 8, rng, used=20)
    yield 'bmp_gap', bmp(9, 9, 24, rng, gap=13)
    for bits, comp in ((8, 1), (4, 2)):
        for k in range(8):
            w, h = rng.randint(1, 40), rng.randint(1, 20)
            yield f'bmp_rle{bits}_{k}', bmp(w, h, bits, rng, comp=comp, pixels=runs(w, h, bits, rng, False))
        for k in range(40):
            w, h = rng.randint(1, 12), rng.randint(1, 8)
            yield f'bmp_wild{bits}_{k}', bmp(w, h, bits, rng, comp=comp, pixels=runs(w, h, bits, rng, True))


# ---- JPEG --------------------------------------------------------------------------

ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
          7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
          39, 46, 53, 60, 61, 54, 47, 55, 62, 63]
COSINES = np.array([[(np.sqrt(.125) if u == 0 else .5) * np.cos((2 * x + 1) * u * np.pi / 16) for x in range(8)]
                    for u in range(8)])


class Bits:
    def __init__(self): self.out, self.acc, self.n = bytearray(), 0, 0

    def put(self, v, n):
        self.acc = self.acc << n | v
        self.n += n
        while self.n >= 8:
            b = self.acc >> (self.n - 8) & 255
            self.out.append(b)
            if b == 255: self.out.append(0)
            self.n -= 8
        self.acc &= (1 << self.n) - 1

    def flush(self):
        if self.n: self.put((1 << (8 - self.n)) - 1, 8 - self.n)


# codes of the same length for all values that can come: 4 bits for the sizes of means, 8 or 9 for the rest
DC_VALUES = list(range(12))
AC_VALUES = [0x00, 0xF0] + [r << 4 | s for r in range(16) for s in range(1, 11)]


def table(cls, number, values):
    counts = [0] * 16
    length = 4 if len(values) <= 15 else 9
    counts[length - 1] = len(values)
    return bytes([cls << 4 | number]) + bytes(counts) + bytes(values), {v: (i, length) for i, v in enumerate(values)}


def size_of(v): return int(abs(v)).bit_length()


def segment(marker, data): return bytes([0xFF, marker]) + struct.pack('>H', len(data) + 2) + data


def jpeg(w, h, factors, rng, ids=None, extra=b'', restart=0, separate=False, quality=2, smooth=True):
    """A baseline JPEG with any sampling factors; the parts are random smooth pictures"""
    n = len(factors)
    ids = ids or list(range(1, n + 1))
    hmax, vmax = max(f[0] for f in factors), max(f[1] for f in factors)
    if n == 1: factors, hmax, vmax = [(1, 1)], 1, 1
    mcux, mcuy = (w + 8 * hmax - 1) // (8 * hmax), (h + 8 * vmax - 1) // (8 * vmax)
    q = [min(255, 1 + quality * (i // 8 + i % 8)) for i in range(64)]
    parts = []
    for c, (fh, fv) in enumerate(factors):
        ph, pw = mcuy * fv * 8, mcux * fh * 8
        yy, xx = np.mgrid[0:ph, 0:pw]
        a, b = rng.uniform(.05, .9), rng.uniform(.05, .9)
        pic = 128 + 90 * np.sin(xx * a + c) * np.cos(yy * b) + (0 if smooth else 1) * np.array(
            [rng.uniform(-60, 60) for _ in range(ph * pw)]).reshape(ph, pw)
        pic = np.clip(np.round(pic), 0, 255) - 128
        blocks = pic.reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3)
        coef = np.round((COSINES @ blocks @ COSINES.T).reshape(ph // 8, pw // 8, 64) / np.array(q)).astype(int)
        parts.append(np.clip(coef, -1023, 1023))
    dc_bytes, dc = table(0, 0, DC_VALUES)
    ac_bytes, ac = table(1, 0, AC_VALUES)

    def block(bits, coef, pred, c):
        d = int(coef[0]) - pred[c]
        pred[c] = int(coef[0])
        s = size_of(d)
        bits.put(*dc[s])
        if s: bits.put(d if d > 0 else d + (1 << s) - 1, s)
        run = 0
        for k in range(1, 64):
            v = int(coef[ZIGZAG[k]])
            if v == 0: run += 1; continue
            while run > 15: bits.put(*ac[0xF0]); run -= 16
            s = size_of(v)
            bits.put(*ac[run << 4 | s])
            bits.put(v if v > 0 else v + (1 << s) - 1, s)
            run = 0
        if run: bits.put(*ac[0])

    def scan(members):
        bits, pred, out, count, marker = Bits(), [0] * n, bytearray(), 0, 0
        if len(members) == 1:
            c = members[0]
            fh, fv = factors[c]
            bw, bh = ((w * fh + hmax - 1) // hmax + 7) // 8, ((h * fv + vmax - 1) // vmax + 7) // 8
            units = [[(c, y, x)] for y in range(bh) for x in range(bw)]
        else:
            units = [[(c, my * factors[c][1] + v, mx * factors[c][0] + u) for c in members
                      for v in range(factors[c][1]) for u in range(factors[c][0])]
                     for my in range(mcuy) for mx in range(mcux)]
        for unit in units:
            if restart and count == restart:
                bits.flush()
                bits.out += bytes([0xFF, 0xD0 + marker])
                marker, count, pred = (marker + 1) & 7, 0, [0] * n
            for c, y, x in unit: block(bits, parts[c][y, x], pred, c)
            count += 1
        bits.flush()
        head = bytes([len(members)]) + b''.join(bytes([ids[c], 0]) for c in members) + bytes([0, 63, 0])
        return segment(0xDA, head) + bytes(bits.out)

    out = b'\xff\xd8' + extra + segment(0xDB, bytes([0]) + bytes(q[ZIGZAG[i]] for i in range(64)))
    frame = struct.pack('>BHHB', 8, h, w, n)
    frame += b''.join(bytes([ids[c], factors[c][0] << 4 | factors[c][1], 0]) for c in range(n))
    out += segment(0xC0, frame) + segment(0xC4, dc_bytes + ac_bytes)
    if restart: out += segment(0xDD, struct.pack('>H', restart))
    for members in ([[c] for c in range(n)] if separate else [list(range(n))]):
        out += scan(members)
    return out + b'\xff\xd9'


def adobe(transform): return segment(0xEE, b'Adobe' + struct.pack('>HHHB', 100, 0, 0, transform))


JFIF = segment(0xE0, b'JFIF\0\x01\x01\0\0\x01\0\x01\0\0')


def jpegs(rng):
    ways = {'444': [(1, 1)] * 3, '422': [(2, 1), (1, 1), (1, 1)], '420': [(2, 2), (1, 1), (1, 1)],
            '440': [(1, 2), (1, 1), (1, 1)], '411': [(4, 1), (1, 1), (1, 1)], '410': [(4, 2), (1, 1), (1, 1)],
            '311': [(3, 1), (1, 1), (1, 1)], '414': [(1, 4), (1, 1), (1, 1)], 'odd': [(2, 2), (2, 1), (1, 2)],
            '422b': [(2, 2), (1, 2), (1, 2)], '44': [(4, 4), (2, 2), (1, 1)], 'high': [(1, 1), (2, 2), (2, 2)]}
    for name, f in ways.items():
        for w, h in ((17, 13), (64, 48), (1, 1), (2, 2), (3, 5), (9, 16), (rng.randint(1, 70), rng.randint(1, 70))):
            sep = sum(a * b for a, b in f) > 10                 # too many blocks for one scan
            yield f'jpg_{name}_{w}x{h}', jpeg(w, h, f, rng, separate=sep, smooth=rng.random() < .5)
    yield 'jpg_toomany', jpeg(40, 30, [(4, 4), (1, 1), (1, 1)], rng)           # refused by both
    yield 'jpg_gray', jpeg(35, 27, [(1, 1)], rng)
    yield 'jpg_gray22', jpeg(35, 27, [(2, 2)], rng)
    yield 'jpg_restart', jpeg(100, 60, ways['420'], rng, restart=3)
    yield 'jpg_restart1', jpeg(50, 40, ways['444'], rng, restart=1, smooth=False)
    yield 'jpg_separate', jpeg(53, 31, ways['420'], rng, separate=True)
    yield 'jpg_separate_r', jpeg(53, 31, ways['422'], rng, separate=True, restart=5)
    yield 'jpg_rgb', jpeg(30, 20, ways['444'], rng, ids=[82, 71, 66])
    yield 'jpg_rgb_jfif', jpeg(30, 20, ways['444'], rng, ids=[82, 71, 66], extra=JFIF)
    yield 'jpg_rgb_adobe', jpeg(30, 20, ways['420'], rng, extra=adobe(0))
    yield 'jpg_ycc_adobe', jpeg(30, 20, ways['420'], rng, extra=adobe(1))
    four = [(1, 1)] * 4
    yield 'jpg_cmyk', jpeg(30, 20, four, rng)
    yield 'jpg_cmyk_adobe', jpeg(30, 20, four, rng, extra=adobe(0))
    yield 'jpg_ycck', jpeg(30, 20, [(2, 2), (1, 1), (1, 1), (2, 2)], rng, extra=adobe(2))
    for k in range(60):
        w, h = rng.randint(1, 90), rng.randint(1, 90)
        a = np.array([rng.randrange(256) for _ in range(12 * 12 * 3)], np.uint8).reshape(12, 12, 3)
        pic = Image.fromarray(a).resize((w, h), Image.BICUBIC)
        if k % 7 == 3: pic = pic.convert('L')
        if k % 11 == 5: pic = pic.convert('CMYK')
        how = dict(quality=rng.choice([5, 50, 75, 90, 100]), progressive=bool(k & 1), optimize=k % 3 == 0)
        if pic.mode == 'RGB': how['subsampling'] = k % 3
        if k % 5 == 0: how['restart_marker_blocks'] = rng.randint(1, 9)
        f = io.BytesIO()
        pic.save(f, 'JPEG', **how)
        yield f'jpg_pil{k}', f.getvalue()


# ---- running ------------------------------------------------------------------------

def results(path):
    if not os.path.exists(path): return (0, 0, b'')         # the reference writes nothing for a file it refuses
    d = open(path, 'rb').read()
    w, h = struct.unpack_from('<II', d)
    return (w, h, d[8:])


def run(cmd, work, lines, name):
    open(os.path.join(work, name), 'w', newline='\n').write(''.join(l + '\n' for l in lines))
    p = subprocess.run(cmd + [name], cwd=work, capture_output=True, timeout=600)
    if p.returncode: sys.exit(f'{cmd[0]} ended with {p.returncode}: {p.stderr[-400:]!r}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default='bin/freedom.exe')
    ap.add_argument('--ref')
    ap.add_argument('--work', default='picture_test')
    ap.add_argument('--fuzz', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    ref = a.ref and os.path.abspath(a.ref)
    os.makedirs(a.work, exist_ok=True)
    rng = random.Random(a.seed)
    bad = 0

    def put(name, data):
        open(os.path.join(a.work, name), 'wb').write(data)

    # ---- decoding
    pictures = list(pngs(rng)) + list(bmps(rng)) + list(jpegs(rng))
    for name, data in pictures: put(name, data)
    for old in os.listdir(a.work):
        if old.endswith(('.ours', '.ref')): os.remove(os.path.join(a.work, old))
    run([exe, '--picture-test'], a.work, [f'{n} {n}.ours' for n, _ in pictures], 'list')
    if ref: run([ref, '-l'], a.work, [f'{n} {n}.ref' for n, _ in pictures], 'list_ref')
    for name, data in pictures:
        w, h, pix = results(os.path.join(a.work, name + '.ours'))
        if ref:
            want = results(os.path.join(a.work, name + '.ref'))
        else:
            im = Image.open(io.BytesIO(data)).convert('RGB')
            want = (im.width, im.height, im.tobytes())
        if name.startswith('bmp_wild') and (w, h) == want[:2] and w:
            # only pixels that were set can be compared (see runs)
            ours = np.frombuffer(pix, np.uint8).reshape(-1, 3)
            theirs = np.frombuffer(want[2], np.uint8).reshape(-1, 3)
            want = (w, h, np.where(ours.any(1, keepdims=True), theirs, ours).tobytes())
        if (w, h, pix) != want and not (w == 0 and want[0] == 0):
            bad += 1
            if w != want[0] or h != want[1]:
                print(f'{name}: {w}x{h} {pix[:80]!r}, expected {want[0]}x{want[1]}')
            else:
                x = np.frombuffer(pix, np.uint8).astype(int) - np.frombuffer(want[2], np.uint8)
                print(f'{name}: {w}x{h}, {np.count_nonzero(x)} bytes differ, by up to {np.abs(x).max()}, '
                      f'first at {np.nonzero(x)[0][0]}')
        elif w == 0 and not name.startswith(('bmp_wild', 'jpg_toomany')):
            bad += 1
            print(f'{name}: refused by both: {pix!r}')
    print(f'{len(pictures)} pictures, {bad} differ' + ('' if ref else ' (against Pillow: no --ref)'))

    # ---- resizing and padding
    sizes, lines = [], []
    for k in range(120):
        w, h = rng.randint(1, 200), rng.randint(1, 200)
        tw, th = rng.randint(1, 300), rng.randint(1, 300)
        if k % 8 == 0: tw = w
        if k % 8 == 1: th = h
        if k % 8 == 2: tw, th = w, h
        kind, pad = k % 2, k // 2 % 3
        colour = rng.randrange(1 << 24)
        put(f'r{k}', png(w, h, 2, 8, rng, smooth=k % 4 < 2))
        sizes.append((w, h, tw, th, kind, pad, colour))
        lines.append(f'r{k} r{k}.ours {tw} {th} {kind} {pad} {colour}')
    run([exe, '--picture-test'], a.work, lines, 'list_resize')
    wrong = 0
    for k, (w, h, tw, th, kind, pad, colour) in enumerate(sizes):
        im = Image.open(os.path.join(a.work, f'r{k}')).convert('RGB')
        how = Image.BICUBIC if kind else Image.BILINEAR
        if pad == 0 or (w, h) == (tw, th):
            want = im.resize((tw, th), how)
        else:
            f = np.float32
            scale = min(f(tw) / f(w), f(th) / f(h))
            fw, fh = f(w) * scale, f(h) * scale
            if pad == 1: nw, nh = int(np.ceil(fw)), int(np.ceil(fh))
            else: nw, nh = int(np.floor(fw + f(.5))), int(np.floor(fh + f(.5)))
            nw, nh = min(nw, tw), min(nh, th)
            want = Image.new('RGB', (tw, th), (colour & 255, colour >> 8 & 255, colour >> 16))
            if nw > 0 and nh > 0:
                at = ((tw - nw) // 2, (th - nh) // 2) if pad == 1 else ((tw - nw + 1) // 2, (th - nh + 1) // 2)
                want.paste(im.resize((nw, nh), how), at)
        got = results(os.path.join(a.work, f'r{k}.ours'))
        if got != (tw, th, want.tobytes()):
            wrong += 1
            if wrong < 6: print(f'resize {w}x{h} -> {tw}x{th}, filter {kind}, padding {pad}: differs ({got[:2]})')
    print(f'{len(sizes)} resizes, {wrong} differ')
    bad += wrong

    # ---- damaged files: a message or a picture, never a crash
    lines, names = [], []
    short = [d for _, d in pictures if len(d) < 6000]
    for k in range(a.fuzz):
        d = bytearray(rng.choice(short))
        what = rng.randrange(4)
        if what == 0:
            d = d[:rng.randrange(1, len(d))]
        elif what == 1:
            for _ in range(rng.randint(1, 6)): d[rng.randrange(len(d))] = rng.randrange(256)
        elif what == 2:
            at = rng.randrange(min(len(d), 80))
            d[at:at + 4] = rng.choice([b'\xff\xff\xff\xff', b'\0\0\0\0', b'\x7f\xff\xff\xff', b'\0\0\x80\0',
                                       struct.pack('<I', rng.randrange(1, 1 << 16))])
        else:
            i, j = sorted((rng.randrange(len(d)), rng.randrange(len(d))))
            d[i:i] = d[i:j][:400]
        put(f'f{k}', bytes(d))
        lines.append(f'f{k} f{k}.ours')
    refused = 0
    for at in range(0, len(lines), 250):
        run([exe, '--picture-test'], a.work, lines[at:at + 250], 'list_fuzz')
    for k in range(a.fuzz):
        w, h, pix = results(os.path.join(a.work, f'f{k}.ours'))
        if w == 0: refused += 1
        elif len(pix) != 3 * w * h:
            bad += 1
            print(f'f{k}: {w}x{h} with {len(pix)} bytes')
    print(f'{a.fuzz} damaged files: {refused} refused, {a.fuzz - refused} read')
    if ref:
        # how far the two agree on damaged files: told, not judged (both may treat them as they like)
        for at in range(0, len(lines), 250):
            run([ref, '-l'], a.work, [l.replace('.ours', '.ref') for l in lines[at:at + 250]], 'list_fuzz_ref')
        count = {}
        for k in range(a.fuzz):
            x, y = (results(os.path.join(a.work, f'f{k}.{e}')) for e in ('ours', 'ref'))
            what = ('both refuse' if not x[0] and not y[0] else 'only we read it' if not y[0] else
                    'only Wuffs reads it' if not x[0] else 'same pixels' if x == y else 'other pixels')
            count.setdefault(what, []).append(k)
        print('against Wuffs: ' + ', '.join(f'{len(v)} {n}' for n, v in sorted(count.items())))
        for n in ('only we read it', 'only Wuffs reads it', 'other pixels'):
            if n in count: print(f'  {n}: f' + ' f'.join(map(str, count[n][:12])))
    print('all good' if not bad else f'{bad} WRONG')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
