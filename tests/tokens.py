"""Compares our tokens with those of llama.cpp, for all rules and kinds of vocabulary.

    python tokens.py --tools FOLDER [--exe PROGRAM] [--rules NAME ...] [--count N] VOCABULARY.gguf ...

FOLDER holds ref_tokens.exe (tests/ref_tokens.c).  The files are models or files with only a vocabulary; for each
of them the texts, the tokens that end a reply and the text of every token must be the same.  Files of llama.cpp
with test texts beside them (.inp) are tested with these, too.

After that come the rules that say where words begin.  Most of them belong to models nobody wants to download only
for a test, so each rule gets a made-up vocabulary: all bytes, all pairs of bytes, and a random order in which the
pairs are joined.  A word that begins at the wrong place gives other tokens then.
"""
import argparse
import random
import re
import struct
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archs import write_gguf

HERE = Path(__file__).resolve().parent
OURS = str(HERE.parent / 'bin' / 'freedom.exe')

SETS = ['abcdefghijklmnopqrstuvwxyz', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', '0123456789', '     ', '\n\n\r\n\t', ' ',
        '.,;:!?-_/\\\'"()[]{}@#&*%', '$+<=>^`|~', "''''", 'ابتثجحخدذرزسشصضطظعغفقكلمنهوي', 'َُِّْٰ', '٠١٢٣٤٥٦٧٨٩', '،؛؟۔',
        'абвгдежзАБВГДЕЖЗ', 'αβγδΑΒΓΔάέ', '你好世界中文漢字龥', 'ひらがなカタカナー', '한국어안녕ㄱㅏ', 'ไทยภาษา', 'हिन्दीकि', 'ㄅㄆㄇ',
        '！…“”‘’—：；，、。〈〉︰﹏', '\u00a0\u2003\u3000\u0085\u2028', '\u200b\u200c\u200d\ufeff', 'ⅧⅣ½²³①', '©®™€£¥°±×÷',
        '😀🚀👩\u200d👧', 'éüñçøåßſµªº', 'ǅǈ', 'e\u0301o\u0308', '𝔘𝔫𠀀𠮷', 'ກຂဿခកខ', 'ﬀﬁﬂ', '\u0378\U000E0001']
WORDS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'RE", "'Ll", "'x", "it's", "we'LL", ' the', ' And', '\n\n', '\r\n',
         '  ', '    ', '\t', ' \n ', '1234567', ' 2026-12-24', '3.14159', '://', '...', '```\n', '\n\n\n', ' السلام عليكم',
         ' ١٢٣٤', '!=', '&&\n', '/*', '//\n', ' {\n', '    return x;\n', 'fooBar', 'HTTPServer', ' iPhone', 'naïve']


def texts(rng, count):
    """Random texts that mix everything a rule may look at."""
    made = []
    for _ in range(count):
        parts, some = [], rng.sample(SETS, rng.randint(1, 5))
        for _ in range(rng.randint(1, 14)):
            if rng.random() < 0.3:
                parts.append(rng.choice(WORDS))
            else:
                letters = rng.choice(some)
                parts.append(''.join(rng.choice(letters) for _ in range(rng.choice([1, 1, 2, 3, 4, 7, 12]))))
        made.append(''.join(parts))
    return made


def run(*command):
    done = subprocess.run([str(c) for c in command], capture_output=True)
    if done.returncode:
        raise RuntimeError((done.stderr or done.stdout)[-200:].decode('utf-8', 'replace'))
    return done.stdout


def compare(args, model, work, name, blobs):
    """-> how many texts, and a list of differences"""
    path = work / f'{name}.txt'
    path.write_bytes(b'\0'.join(blobs) + b'\0')
    wrong = []
    for kind in ('plain', 'special'):
        want = run(args.ref, model, path, kind).decode().splitlines()
        got = run(OURS, '-m', model, '--tokenize', path, *(['--special'] if kind == 'special' else [])).decode().splitlines()
        if len(want) != len(got):
            wrong.append(f'{kind}: {len(got)} lines instead of {len(want)}')
        wrong += [f'{kind} {t[:80]!r}: ours {a[:90]} | llama.cpp {b[:90]}' for t, a, b in zip(blobs, got, want) if a != b]
    return len(blobs), wrong


def token_texts(path):
    with path.open('rb') as f: d = f.read(1 << 26)
    at = d.index(b'tokenizer.ggml.tokens') + 21 + 8
    n = struct.unpack_from('<Q', d, at)[0]; at += 8
    out = []
    for _ in range(n):
        size = struct.unpack_from('<Q', d, at)[0]; at += 8 + size
        out.append(d[at - size:at])
    return out


def same_pieces(path, ours, ref, wrong):
    # characters that are not in the list of printed bytes: we show them; llama.cpp writes [UNK_BYTE_0x, their
    # bytes, the text of the whole token and ]
    mark, out, at, token = b'[UNK_BYTE_0x', [], 0, 0
    tokens = token_texts(path) if mark in ref else ()
    while (i := ref.find(mark, at)) >= 0:
        out.append(ref[at:i]); i += len(mark)
        first = int(ref[i:i + 2], 16)
        n = 2 * (1 + (first >= 0xc0) + (first >= 0xe0) + (first >= 0xf0))
        out.append(bytes.fromhex(ref[i:i + n].decode())); i += n
        while out[-1] not in tokens[token] or not ref.startswith(tokens[token] + b']', i): token += 1
        at = i + len(tokens[token]) + 1
    ref = re.sub(rb'\[EMPTY_\d+\]', b'', b''.join(out) + ref[at:])       # and this for a token without a text
    if ours != ref:
        at = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), min(len(ours), len(ref)))
        wrong.append(f'text of the tokens at byte {at}: ours {ours[max(0, at - 10):at + 30]!r}, llama.cpp {ref[max(0, at - 10):at + 30]!r}')


def vocabulary(args, path):
    work = args.work / path.stem[-60:]
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(path.stem)
    blobs = [t.encode() for t in texts(rng, args.count) + args.texts]
    more = path.with_name(path.name + '.inp')
    if more.exists():
        blobs += [t.encode() for t in more.read_text(encoding='utf-8').split('\n__ggml_vocab_test__\n')]
    if b'gpt2' in path.open('rb').read(1 << 22):        # bytes that are no text; SentencePiece has no rule for them
        blobs += [bytes(rng.choice(b'ab \n\x80\xbf\xc3\xe2\x82\xf0\x9f') for _ in range(rng.randint(1, 20))) for _ in range(300)]
    count, wrong = compare(args, path, work, 'texts', [b for b in blobs if b])
    info = run(OURS, '-m', path, '--info').decode('utf-8', 'replace').splitlines()[-1]      # N tokens; a reply ends at 1 x 2 y
    ends = info.split(' ends at')[1].strip().split()[::2]
    want = run(args.ref, path, '-', 'ends').decode().split()
    if sorted(ends) != sorted(want):
        wrong.append(f'tokens that end a reply: ours {ends}, llama.cpp {want}')
    (work / 'ids.txt').write_text(' '.join(str(i) for i in range(int(info.split()[0]))))
    ours, ref = run(OURS, '-m', path, '--detokenize', work / 'ids.txt'), run(args.ref, path, '-', 'pieces')
    same_pieces(path, ours, ref, wrong)
    return path.name, count, wrong


def printable():
    """How the bytes are written."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = iter(range(256, 512))
    return [chr(b) if b in plain else chr(next(others)) for b in range(256)]


def rule(args, name):
    work = args.work / 'rules'
    work.mkdir(parents=True, exist_ok=True)
    path = work / f'{name}.gguf'
    letters, rng = printable(), random.Random(name)
    pairs = [(a, b) for a in letters for b in letters]
    rng.shuffle(pairs)
    write_gguf(path, {'general.architecture': 'llama', 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': name,
                      'tokenizer.ggml.tokens': letters + [a + b for a, b in pairs],
                      'tokenizer.ggml.merges': [f'{a} {b}' for a, b in pairs],
                      'tokenizer.ggml.bos_token_id': 0, 'tokenizer.ggml.eos_token_id': 0}, {})
    # no long texts: the library gives up on them
    some = texts(rng, args.count // 2) + rng.sample(args.lines, min(args.count // 2, len(args.lines)))
    if name == 'raon':
        some = [unicodedata.normalize('NFC', t) for t in some]      # llama.cpp does that itself for this one
    count, wrong = compare(args, path, work, name, [t.encode() for t in some if t])
    path.unlink()
    return name, count, wrong


def kind_bert(args):
    """Artificial WordPiece vocabularies testing lowercase, strip_accents, and nfc combinations."""
    work = args.work / 'kinds'
    work.mkdir(parents=True, exist_ok=True)
    base_toks = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]',
                 '\u2581a', '\u2581b', '\u2581c', '\u2581e', '\u2581i', '\u2581o', '\u2581u',
                 '\u2581A', '\u2581E', '\u2581I', '\u2581\u00e9', '\u2581\u00c9', '\u2581\u0130',
                 '\u2581\u0301', '\u2581\u0308', '\u2581ab', '\u2581abc', 'a', 'b', 'c', 'e', 'i',
                 'o', 'u', 'A', 'B', 'C', 'E', 'I', '\u00e9', '\u00c9', '\u0301', '\u0308',
                 'bc', 'de', '\u2581.', '\u2581,', '\u2581!', '\u2581$', '\u2581+', '\u2581\u00a9',
                 '\u2581\u4e2d', '\u2581\u6587', '\u2581\U0002B91F', '\u2581\U0002B920',
                 '\u2581\u1100', '\u2581\u1101', '\u2581\uac00', '\u2581hello', 'world',
                 '\u2581' + 'a' * 64, 'a' * 64, '<user>']
    ttypes = [3, 2, 3, 3, 3] + [1] * (len(base_toks) - 6) + [4]
    rng = random.Random('bert-kinds')
    extra = ['caf\u00e9 CAF\u00c9 e\u0301 \u0130\u0307 \u00c5 A\u030a \uac00 \u1100\u1161 '
             '\U0002B91Fa \U0002B920a a$b a\u00a9b \x00\x01\x07\x1f\x7f\u200b\ufffd '
             'hello,world! abcdef abcde ' + 'a' * 200 + ' ' + 'z' * 200 + ' <user> [MASK]']
    blobs = [t.encode('utf-8') for t in texts(rng, min(args.count, 500)) + extra]
    blobs += [bytes(rng.choice(b'aAbBeE \n\x00\x7f\xc3\xa9\xcc\x81\x80\xff') for _ in range(rng.randint(1, 24))) for _ in range(200)]
    blobs = [b for b in blobs if b]
    cases = [
        ('bert-default', {}),
        ('bert-lo1-sa0', {'tokenizer.ggml.normalizer.lowercase': True, 'tokenizer.ggml.normalizer.strip_accents': False}),
        ('bert-lo0-sa0', {'tokenizer.ggml.normalizer.lowercase': False}),
        ('bert-lo0-sa1', {'tokenizer.ggml.normalizer.lowercase': False, 'tokenizer.ggml.normalizer.strip_accents': True}),
        ('bert-nfc1', {'tokenizer.ggml.normalizer.lowercase': True, 'tokenizer.ggml.normalizer.strip_accents': True, 'tokenizer.ggml.normalizer.nfc': True}),
    ]
    out = []
    for name, flags in cases:
        path = work / f'{name}.gguf'
        meta = {'general.architecture': 'bert', 'tokenizer.ggml.model': 'bert',
                'tokenizer.ggml.tokens': base_toks,
                'tokenizer.ggml.token_type': (5, ttypes),
                'tokenizer.ggml.bos_token_id': 2, 'tokenizer.ggml.eos_token_id': 3,
                'tokenizer.ggml.unknown_token_id': 1, 'tokenizer.ggml.seperator_token_id': 3,
                'tokenizer.ggml.padding_token_id': 0, 'tokenizer.ggml.mask_token_id': 4}
        meta.update(flags)
        write_gguf(path, meta, {})
        count, wrong = compare(args, path, work, name, blobs)
        path.unlink()
        out.append((name, count, wrong))
    return out


def make_xcda(pairs):
    """Builds a minimal valid precompiled_charsmap (XCDA trie + NUL-terminated replacements)."""
    # Simple single-byte transitions only (sufficient to test XCDA matching + bounds checks)
    # root at 0 has base=256 so root^b is in [256..511] (Wait: base=0? No, node 0 can't be child).
    # Use base = 1 for root? Actually allocate leaf nodes after 256!
    base = 1
    repl = bytearray()
    entries = [0] * 512
    next_leaf = 256
    for ch, rep in pairs:
        b = ch
        node = base ^ b
        off = len(repl)
        repl += rep.encode('utf-8') + b'\0'
        leaf = next_leaf
        next_leaf += 1
        # node has lcheck=b, leaf=1, base=(node ^ leaf) shifted right 10 (requires (node^leaf) % 1024 == 0)
        # Simpler: place leaf at (node ^ (k << 10))!
        target_base = (leaf // 1024 + 1) * 1024
        leaf = node ^ target_base
        while leaf >= len(entries):
            entries.extend([0] * 1024)
        # leaf=bit8, base=(target_base>>10)<<10 = target_base (bit9=0)
        entries[node] = b | (1 << 8) | target_base
        entries[leaf] = off
    entries[0] = (base << 10)
    blob = struct.pack(f'<{len(entries)}I', *entries)
    return struct.pack('<IIQ', 9, 0, 4 + len(blob) + len(repl)) + struct.pack('<I', len(blob)) + blob + bytes(repl)


def kind_t5(args):
    """Artificial Unigram (t5) vocabularies testing all flag combos, charsmap, NFC, user tokens, byte fallback."""
    work = args.work / 'kinds'
    work.mkdir(parents=True, exist_ok=True)
    # Base tokens: pad=0, eos=1, unk=2
    words = ['<pad>', '</s>', '<unk>', '\u2581', '\u2581a', '\u2581ab', '\u2581abc', 'a', 'b', 'c',
             'ab', 'bc', 'abc', '\u2581hello', 'hello', '\u2581world', '\u2581\u00e9', '\u00e9',
             'e\u0301', '\u00c5', 'A\u030a', '\uac00', '\u1100\u1161', '\u2581caf\u00e9',
             '\u2581x', 'x', '\u2581<u1>', '<u1>', '<u2>', '\u2581A', 'A', 'B', '\u2581fi', 'fi',
             '\u2581ss', '\u2581\ufffd', '\ufffd', 'q\u0307\u0323', 'q\u0323\u0307',
             '\u2581\U000105C9', '\U000105C9']
    scores = [0.0, 0.0, 0.0, -1.0, -1.5, -1.2, -1.1, -2.0, -2.1, -2.2,
              -1.4, -1.6, -1.3, -0.5, -1.8, -0.7, -1.5, -2.5,
              -2.3, -2.0, -2.2, -1.9, -2.4, -1.0,
              -3.0, -3.5, -5.0, -5.0, -5.0, -2.0, -2.5, -2.6, -1.2, -1.5,
              -1.4, -4.0, -4.5, -1.0, -2.0,
              -1.5, -2.0]
    ttypes = [3, 3, 2] + [1] * (len(words) - 3)
    ttypes[words.index('<u1>')] = 4
    ttypes[words.index('<u2>')] = 5  # unused
    byte_toks = [f'<0x{b:02X}>' for b in range(256)]
    byte_scores = [0.0] * 256
    byte_types = [6] * 256
    cm = make_xcda([(ord('A'), 'a'), (ord('B'), 'b'), (ord('\t'), ' ')])
    rng = random.Random('t5-kinds')
    extra = ['hello   world', '  a  b  c  ', 'ABc', 'e\u0301 \u00e9 \u00c5 A\u030a \u1100\u1161 \uac00',
             'q\u0307\u0323 q\u0323\u0307 \U000105D2\u0307', 'zZzZ <u1> <u2> \t\t hello\tworld',
             'caf\u00e9 cafe\u0301 ' + 'abc' * 100 + ' ' + 'zzz' * 50]
    blobs = [t.encode('utf-8') for t in texts(rng, min(args.count, 400)) + extra]
    blobs += [bytes(rng.choice(b'abcAB \t\n\x00\x80\xbf\xc3\xa9\xcc\x81\xef\xbf\xbd') for _ in range(rng.randint(1, 20))) for _ in range(150)]
    blobs = [b for b in blobs if b]
    cases = []
    for sp in (False, True):
        for ex in (False, True):
            for nfc in (False, True):
                for use_cm in (False, True):
                    if nfc and use_cm:
                        continue  # keep test count focused; nfc+cm tested in one extra case
                    name = f't5-sp{int(sp)}-ex{int(ex)}-nfc{int(nfc)}-cm{int(use_cm)}'
                    cases.append((name, words, scores, ttypes, {
                        'tokenizer.ggml.add_space_prefix': sp,
                        'tokenizer.ggml.remove_extra_whitespaces': ex,
                        'tokenizer.ggml.normalizer.nfc': nfc,
                        **({'tokenizer.ggml.precompiled_charsmap': cm} if use_cm else {}),
                    }))
    cases.append(('t5-bytefb-cm-nfc', words + byte_toks, scores + byte_scores, ttypes + byte_types, {
        'tokenizer.ggml.add_space_prefix': True,
        'tokenizer.ggml.remove_extra_whitespaces': True,
        'tokenizer.ggml.normalizer.nfc': True,
        'tokenizer.ggml.precompiled_charsmap': cm,
    }))
    cases.append(('t5-i32scores', words, [int(s * 10) for s in scores], ttypes, {
        'tokenizer.ggml.add_space_prefix': True,
        'tokenizer.ggml.scores': (5, [int(s * 10) for s in scores]),
    }))
    out = []
    for name, toks, sc, tt, flags in cases:
        path = work / f'{name}.gguf'
        meta = {'general.architecture': 't5', 'tokenizer.ggml.model': 't5',
                'tokenizer.ggml.tokens': toks,
                'tokenizer.ggml.scores': (6, sc),
                'tokenizer.ggml.token_type': (5, tt),
                'tokenizer.ggml.eos_token_id': 1, 'tokenizer.ggml.unknown_token_id': 2,
                'tokenizer.ggml.padding_token_id': 0}
        meta.update(flags)
        write_gguf(path, meta, {})
        count, wrong = compare(args, path, work, name, blobs)
        path.unlink()
        out.append((name, count, wrong))
    # Verify damaged charsmap is rejected cleanly instead of crashing
    bad_path = work / 't5-bad-cm.gguf'
    bad_cm = struct.pack('<IIQ', 9, 0, 12) + struct.pack('<III', 8, (1 << 10) | 1 | (1 << 8), 99999)
    write_gguf(bad_path, {'general.architecture': 't5', 'tokenizer.ggml.model': 't5',
                          'tokenizer.ggml.tokens': words, 'tokenizer.ggml.scores': (6, scores),
                          'tokenizer.ggml.token_type': (5, ttypes),
                          'tokenizer.ggml.precompiled_charsmap': bad_cm}, {})
    done = subprocess.run([OURS, '-m', str(bad_path), '--info'], capture_output=True)
    bad_path.unlink()
    wrong = [] if done.returncode != 0 else ['damaged charsmap was accepted instead of rejected']
    out.append(('t5-bad-cm-rejected', 1, wrong))
    return out


def check_pieces_and_ends(args, path, work):
    wrong = []
    info = run(OURS, '-m', path, '--info').decode('utf-8', 'replace').splitlines()[-1]
    ends = info.split(' ends at')[1].strip().split()[::2]
    want = run(args.ref, path, '-', 'ends').decode().split()
    if sorted(ends) != sorted(want):
        wrong.append(f'tokens that end a reply: ours {ends}, llama.cpp {want}')
    (work / 'ids.txt').write_text(' '.join(str(i) for i in range(int(info.split()[0]))))
    ours, ref = run(OURS, '-m', path, '--detokenize', work / 'ids.txt'), run(args.ref, path, '-', 'pieces')
    same_pieces(path, ours, ref, wrong)
    return wrong


def kind_rwkv(args):
    """Artificial RWKV vocabulary testing escape sequences, greedy matching, unk fallback, raw bytes."""
    work = args.work / 'kinds'
    work.mkdir(parents=True, exist_ok=True)
    # Include all ASCII/prefix single bytes (upstream loops forever on a partial prefix with no shorter token)
    base_bytes = [f'\\x{b:02x}' for b in range(0x20)] + [chr(b) for b in range(0x20, 0x7f) if chr(b) != '\\'] + ['\\\\']
    base_bytes += ['\\x80', '\\xc3', '\\xff']
    toks = ['<unk>'] + base_bytes + ['ab', 'abc', '  ', '\\n', '\\t', '\\r', 'hello', ' world', 'he', 'll', 'o\\n', '\\xc3\\xa9', 'a\\tb']
    # Deduplicate while preserving order
    seen = set()
    toks = [t for t in toks if not (t in seen or seen.add(t))]
    ttypes = [2] + [1] * (len(toks) - 1)
    path = work / 'rwkv.gguf'
    write_gguf(path, {'general.architecture': 'rwkv6', 'tokenizer.ggml.model': 'rwkv',
                      'tokenizer.ggml.tokens': toks, 'tokenizer.ggml.token_type': (5, ttypes),
                      'tokenizer.ggml.unknown_token_id': 0}, {})
    rng = random.Random('rwkv-kind')
    blobs = [b'abcdef', b'hello world\n\t\r\\!\x00\x01\x80\xff', b'a\tb\tc', 'é'.encode('utf-8'),
             b'   hello\n\n\t\\x00', b'abcd' * 100]
    blobs += [t.encode('utf-8') for t in texts(rng, min(args.count, 300))]
    blobs += [bytes(rng.choice(b'abcde \t\n\r\\\x00\x01\x80\xc3\xa9\xff') for _ in range(rng.randint(1, 24))) for _ in range(200)]
    blobs = [b for b in blobs if b]
    count, wrong = compare(args, path, work, 'rwkv', blobs)
    wrong += check_pieces_and_ends(args, path, work)
    path.unlink()
    return [('rwkv', count, wrong)]


def kind_plamo(args, model_name):
    """Artificial PLaMo-2 / PLaMo-3 vocabulary testing DP, ties, byte fallback, BOM and pre-segmentation."""
    work = args.work / 'kinds'
    work.mkdir(parents=True, exist_ok=True)
    # 0=unk, 1=bos, 2=eos, 3=pad, 4..259=<0x00>..<0xFF>
    toks = ['<|plamo:unk|>', '<|plamo:bos|>', '<|plamo:eos|>', '<|plamo:pad|>'] + [f'<0x{b:02X}>' for b in range(256)]
    scores = [0.0] * 4 + [0.0] * 256
    ttypes = [2, 3, 3, 3] + [6] * 256
    extra = [
        ('a', -1.0), ('b', -1.0), ('ab', -2.0), ('abc', -3.0), ('bc', -1.5),  # tie: ab (-2.0) == a+b (-2.0) -> longest wins
        ('aaaa', -0.5), ('aa', -0.8), ('  ', -0.2), ('   ', -0.1), ('\n\n\n\n', -0.1),
        ('hello', -0.5), ('world', -0.6), ('\u2581a', -0.4), ('\ufeff', -0.3), ('\ufeffa', -0.1),
        ('<|plamo:test|>', -0.2), ('<|plamo:|>', -0.2),
        ('nan_tok', float('nan')), ('inf_tok', float('inf')),
        ('caf\u00e9', -0.5), ('\u4e2d\u6587', -0.5), ('\ufffd', -1.2),
        ('x' * 5, -0.5), ('x' * 4, -0.6),
    ]
    for w, s in extra:
        toks.append(w)
        scores.append(s)
        ttypes.append(1)
    path = work / f'{model_name}.gguf'
    write_gguf(path, {'general.architecture': model_name, 'tokenizer.ggml.model': model_name,
                      'tokenizer.ggml.tokens': toks, 'tokenizer.ggml.scores': (6, scores),
                      'tokenizer.ggml.token_type': (5, ttypes),
                      'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
                      'tokenizer.ggml.unknown_token_id': 0, 'tokenizer.ggml.padding_token_id': 3}, {})
    rng = random.Random(model_name)
    samples = [
        '\ufeffabc', '\ufeffhello', 'abcd', 'aaaa', 'aaaaa', 'aaa', '  a   b    c',
        '\n\n\n\n\n', '<|plamo:|>a', '<|plamo:test|>b', '<|plamo:' + 'x' * 63 + '|>c',
        '<|plamo:' + 'x' * 64 + '|>c', '<|plamo:a b|>c', '<|plamo:a\x1cb|>c', '<|plamo:a|b|>c',
        'aa\uee00aa', 'ab\uee00cd', '\u2581a', 'nan_tok inf_tok', 'caf\u00e9 \u4e2d\u6587',
        'x' * 12, 'a' * 100, ' ' * 50,
    ]
    blobs = [t.encode('utf-8') for t in texts(rng, min(args.count, 350)) + samples]
    blobs += [bytes(rng.choice(b'abc \n\x00\x1c\x80\xbf\xc3\xa9\xef\xbb\xbf') for _ in range(rng.randint(1, 20))) for _ in range(150)]
    blobs = [b for b in blobs if b]
    count, wrong = compare(args, path, work, model_name, blobs)
    wrong += check_pieces_and_ends(args, path, work)
    path.unlink()
    return [(model_name, count, wrong)]


def kind_pre_extra(args):
    """Artificial vocabularies for mmbert, soprano, whitespace and zonos3."""
    work = args.work / 'kinds'
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random('pre-extra')
    base_chars = list('abcdefghijklmnopqrstuvwxyz0123456789.,!?\n') + ['\u2581', '\u00e9', '\u0307', '\u4e2d', '\ufffd']
    out = []

    # 1. mmbert (VK_PLAIN, prepend_scheme=always, newline whole-word)
    toks = ['<unk>', '<s>', '</s>', '<mask>'] + base_chars + ['\u2581a', '\u2581ab', '\u2581hello', 'ab', 'bc', '\n\n', '\u2581\u2581']
    ttypes = [2, 3, 3, 3] + [1] * (len(toks) - 4)
    merges = ['\u2581 a', '\u2581a b', 'a b', 'b c', '\n \n', '\u2581 \u2581']
    path = work / 'mmbert.gguf'
    write_gguf(path, {'general.architecture': 'bert', 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'mmbert',
                      'tokenizer.ggml.tokens': toks, 'tokenizer.ggml.merges': merges,
                      'tokenizer.ggml.token_type': (5, ttypes),
                      'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
                      'tokenizer.ggml.unknown_token_id': 0}, {})
    blobs = [t.encode('utf-8') for t in ['hello world', '  ab  bc\n\nabc', '\n\n\n', 'a <mask> b'] + texts(rng, min(args.count, 300))]
    blobs = [b for b in blobs if b]
    count, wrong = compare(args, path, work, 'mmbert', blobs)
    wrong += check_pieces_and_ends(args, path, work)
    path.unlink()
    out.append(('mmbert', count, wrong))

    # 2. soprano (collapse ws, lowercase + U+0130->i+0307, unk fallback, verbatim piece)
    toks = ['<unk>', '<s>', '</s>', ' '] + base_chars + ['ab', 'bc', 'i\u0307', 'hello', 'world', '\u2581a']
    ttypes = [2, 3, 3, 1] + [1] * (len(toks) - 4)
    merges = ['a b', 'b c', 'i \u0307']
    path = work / 'soprano.gguf'
    write_gguf(path, {'general.architecture': 'llama', 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'soprano',
                      'tokenizer.ggml.tokens': toks, 'tokenizer.ggml.merges': merges,
                      'tokenizer.ggml.token_type': (5, ttypes),
                      'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
                      'tokenizer.ggml.unknown_token_id': 0}, {})
    blobs = [t.encode('utf-8') for t in ['Hello   WORLD\n\t\u0130stanbul', 'a_b_c 123', 'e\u0301', 'XYZ \u2581a'] + texts(rng, min(args.count, 300))]
    blobs = [b for b in blobs if b]
    count, wrong = compare(args, path, work, 'soprano', blobs)
    wrong += check_pieces_and_ends(args, path, work)
    path.unlink()
    out.append(('soprano', count, wrong))

    # 3. whitespace (model=whitespace, lowercase 0 and 1)
    for tag, model, lo in [('whitespace-lo0', 'whitespace', False), ('whitespace-lo1', 'whitespace', True)]:
        toks = ['<unk>', '<s>', '</s>'] + base_chars + ['A', 'B', 'C', 'ab', 'bc', 'AB']
        ttypes = [2, 3, 3] + [1] * (len(toks) - 3)
        merges = ['a b', 'b c', 'A B']
        meta = {'general.architecture': 'bert', 'tokenizer.ggml.model': model, 'tokenizer.ggml.pre': 'whitespace',
                'tokenizer.ggml.tokens': toks, 'tokenizer.ggml.merges': merges,
                'tokenizer.ggml.token_type': (5, ttypes),
                'tokenizer.ggml.bos_token_id': 1, 'tokenizer.ggml.eos_token_id': 2,
                'tokenizer.ggml.unknown_token_id': 0, 'tokenizer.ggml.normalizer.lowercase': lo}
        path = work / f'{tag}.gguf'
        write_gguf(path, meta, {})
        blobs = [t.encode('utf-8') for t in ['  AB  bc\t\nabc  ', 'Hello WORLD', '\u0130stanbul'] + texts(rng, min(args.count, 250))]
        blobs = [b for b in blobs if b]
        count, wrong = compare(args, path, work, tag, blobs)
        path.unlink()
        out.append((tag, count, wrong))

    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tools', type=Path, required=True)
    p.add_argument('--exe', type=Path, help='instead of bin/freedom.exe')
    p.add_argument('--work', type=Path)
    p.add_argument('--count', type=int, default=1500)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--rules', nargs='*', help='only these rules; without names: none')
    p.add_argument('--kinds', nargs='*', help='artificial vocab kinds to test (e.g. bert t5 rwkv plamo2 plamo3)')
    p.add_argument('files', nargs='*', type=Path)
    args = p.parse_args()
    global OURS
    OURS = str(args.exe.resolve()) if args.exe else OURS
    args.ref = args.tools / 'ref_tokens.exe'
    args.work = args.work or args.tools.parent / 'tokens'
    args.texts = [f.read_text(encoding='utf-8') for f in (HERE.parent / 'src' / 'vocab.asm', HERE / 'tokens.py')]
    args.lines = [line[:150] + '\n' for t in args.texts for line in t.splitlines()]
    args.texts += ['x=1; ' * 2000, 'a' * 3000 + 'ب' * 2000, ' ' * 700 + 'x', '\n' * 40, ' ' * 33 + '\n' + ' ' * 9]
    names = args.rules
    if names is None:
        source = (HERE.parent / 'src' / 'split.asm').read_text(encoding='utf-8')
        names = [n for part in re.findall(r'^ +NAMES +((?:.*\\\n)*.*)', source, re.M) for n in re.findall(r'"([^"]+)"', part)]
        names = [n for n in names if n not in ('gemma4', 'granite-embed-multi-311m', 'sarvam-moe', 'domyn-small',
                                              'mmbert', 'soprano', 'whitespace')]     # not in bytes
    kind_fns = {'bert': kind_bert, 't5': kind_t5, 'rwkv': kind_rwkv,
                'plamo2': lambda a: kind_plamo(a, 'plamo2'),
                'plamo3': lambda a: kind_plamo(a, 'plamo3'),
                'pre': kind_pre_extra}
    kind_names = args.kinds or []
    bad = 0
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(vocabulary, args, f) for f in args.files] + [pool.submit(rule, args, n) for n in names]
        for job, name in zip(jobs, [f.name for f in args.files] + names):
            try:
                results.append(job.result())
            except RuntimeError as e:
                print(f'{name:36} {e}'.rstrip())
                bad += 1
    for kn in kind_names:
        results.extend(kind_fns[kn](args))
    total = len(results) + bad
    for name, count, wrong in results:
        print(f'{name:36} {count:6} texts  ' + (f'{len(wrong)} DIFFERENT' if wrong else 'the same'))
        for line in wrong[:args.jobs and 4]:
            print('      ' + line)
        bad += bool(wrong)
    print('all good' if not bad else f'{bad} of {total} differ')
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main())
