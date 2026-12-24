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
    ends = info.split(' ends at ')[1].split()[::2]
    want = run(args.ref, path, '-', 'ends').decode().split()
    if sorted(ends) != sorted(want):
        wrong.append(f'tokens that end a reply: ours {ends}, llama.cpp {want}')
    (work / 'ids.txt').write_text(' '.join(str(i) for i in range(int(info.split()[0]))))
    ours, ref = run(OURS, '-m', path, '--detokenize', work / 'ids.txt'), run(args.ref, path, '-', 'pieces')
    # characters that are not in the list of printed bytes: we show them, llama.cpp writes this
    ref = re.sub(rb'\[UNK_BYTE_0x((?:[0-9a-f]{2})+)([^\[]*?)\]', lambda m: bytes.fromhex(m[1].decode()), ref)
    if ours != ref:
        at = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), min(len(ours), len(ref)))
        wrong.append(f'text of the tokens at byte {at}: ours {ours[at - 10:at + 30]!r}, llama.cpp {ref[at - 10:at + 30]!r}')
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
        names = [n for n in names if n not in ('gemma4', 'granite-embed-multi-311m', 'sarvam-moe', 'domyn-small')]     # not in bytes
    kind_fns = {'bert': kind_bert}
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
