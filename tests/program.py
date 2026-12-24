"""Checks the program in the terminal: options, a conversation, Ctrl+C and damaged model files.

    python program.py [PROGRAM] [damaged files to try] [number of the first] [-v]

Everything is done with a small random model (models.py), so no download is needed.
"""
import collections
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import models

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == 'nt'
numbers = [int(a) for a in sys.argv[1:] if a.isdigit()]
PROGRAM = Path(next((a for a in sys.argv[1:] if os.path.isfile(a)),
                    HERE.parent / 'bin' / ('freedom.exe' if WINDOWS else 'freedom'))).resolve()
TRIES = numbers[0] if numbers else 300
FIRST = numbers[1] if len(numbers) > 1 else 0
WORK = Path(tempfile.mkdtemp(prefix='freedom-test-'))
MODEL = WORK / 'a.gguf'
NO_WINDOW = {'creationflags': 0x08000000} if WINDOWS else {}
failed = 0


def check(name, good, more=''):
    global failed
    failed += not good
    if not good or '-v' in sys.argv:
        print(('ok    ' if good else 'FAIL  ') + name + ('' if good else f'   {str(more)[:900]}'), flush=True)


def run(*args, text=None):
    p = subprocess.run([str(PROGRAM), *map(str, args)], input=text, capture_output=True, timeout=60, **NO_WINDOW)
    return p.returncode, p.stdout, p.stderr.decode('utf-8', 'replace')


def options():
    code, out, err = run('--help')
    check('--help', code == 0 and b'freedom serve' in out + err.encode(), (code, out, err))
    code, out, err = run('--version')
    check('--version', code == 0 and b'freedom.ssm' in out + err.encode(), (code, out, err))
    for name, args, words in [
            ('unknown option', ['-m', MODEL, '--nothing'], '--nothing'),
            ('option without value', ['-m'], '-m'),
            ('no number', ['-m', MODEL, '-n', 'five'], '-n'),
            ('missing model', ['-m', 'no such file.gguf', '-p', 'x'], 'error:'),
            ('not a model', ['-m', __file__, '-p', 'x'], 'error:'),
            ('a folder as model', ['-m', WORK, '-p', 'x'], 'error:'),
            ('text longer than the context', ['-m', MODEL, '-c', '64', '-p', 'w300 ' * 100], 'context')]:
        code, out, err = run(*args)
        check(name, code == 1 and words in err, (code, err[-300:]))
    a = [run('-m', MODEL, '-p', 'w300 \u0645\u0631\u062d\u0628\u0627', '-n', 12, '--temp', 0, '-t', t, '-b', 5)[1] for t in (1, 4, 8)]
    check('the number of threads changes nothing', a[0] == a[1] == a[2] and len(a[0]) > 5, a)
    b = [run('-m', MODEL, '-p', 'w300', '-n', 30, '--temp', 1.5, '--top-k', 0, '--seed', s)[1] for s in (5, 5, 6)]
    check('--seed', b[0] == b[1] != b[2], b)
    code, out, err = run('-m', MODEL, '--raw', '-p', 'w300 w301', '-n', 4)
    check('--raw', code == 0 and out.strip() and '4 written' in err, (code, out, err))
    code, out, err = run('-m', MODEL, '-c', 64, '-p', 'w300', '-n', -1, '--raw', '--ignore-eos')
    check('a full context', code == 0 and 'context is full' in err, (code, err[-300:]))
    # Threads that come too late for a job must not harm the next one: many short jobs, the same bits.
    ids = WORK / 'ids.txt'
    ids.write_text(' '.join(map(str, [1, *range(270, 350)])))

    def scores(threads, batch, n):
        dump = WORK / f'scores{n}'
        code = run('-m', MODEL, '--ids', ids, '--dump', dump, '-t', threads, '-b', batch)[0]
        data = dump.read_bytes()
        dump.unlink()
        return code, data
    for batch in 1, 7:
        one = scores(1, batch, 'x')
        rest = [scores(t, batch, 'x') for t in (2, 3, 4, 8, 16) * 3]
        check(f'the same bits with 2 to 16 threads, batch {batch}', one[0] == 0 and len(one[1]) == 81 * 700 * 4
              and all(r == one for r in rest), (one[0], len(one[1]), [r == one for r in rest]))


def parts():                            # a model in several files
    names = [WORK / f'many-0000{i}-of-00003.gguf' for i in (1, 2, 3)]
    for path, data in zip(names, models.model(3, parts=3)):
        path.write_bytes(data)

    def reply(path):
        code, out, err = run('-m', path, '-p', 'w300 w301', '-n', 12, '--temp', 0)
        return (code, out) if code == 0 else (code, err)
    whole, first, last = reply(MODEL), reply(names[0]), reply(names[2])
    check('a model in three files', whole[0] == 0 and first == whole, (whole, first))
    check('a file that is not the first', last == whole, last)
    other = WORK / 'other.gguf'
    names[0].rename(other)
    code, err = reply(other)
    check('parts need their names', code == 1 and 'usual name' in err, (code, err))
    other.rename(names[0])
    names[1].write_bytes(names[2].read_bytes())
    code, err = reply(names[0])
    check('the wrong part', code == 1 and 'belongs to another model' in err and 'many-00002-of-00003.gguf' in err, (code, err))
    names[1].unlink()
    code, err = reply(names[0])
    check('a part is missing', code == 1 and 'cannot open' in err and 'many-00002-of-00003.gguf' in err, (code, err))


def written(err):                       # tokens written, all replies together
    return sum(map(int, re.findall(r'(\d+) written', err)))


def press_ctrl_c(p):
    if not WINDOWS:
        return p.send_signal(signal.SIGINT)
    # from a helper, because it takes over the console of that program
    subprocess.run([sys.executable, '-c', f'''
import ctypes
k = ctypes.windll.kernel32
k.FreeConsole(); assert k.AttachConsole({p.pid}); k.SetConsoleCtrlHandler(None, True)
assert k.GenerateConsoleCtrlEvent(0, 0)
import time; time.sleep(0.1)'''], check=True, **NO_WINDOW)


def talking():
    code, out, err = run('-m', MODEL, '-n', 6, text='w300 \u0645\u0631\u062d\u0628\u0627\n   \n/new\r\nw301\n/exit\nnever read\n'.encode())
    check('a conversation', code == 0 and err.count('tokens read') == 2, (code, err))
    code, out, err = run('-m', MODEL, '-n', 6, text=b'w300')
    check('end of the input', code == 0 and err.count('tokens read') == 1, (code, err))
    code, out, err = run('-m', MODEL, '-n', 2, text=b'w300 ' * 20000 + b'\nw301\n')
    check('a very long line', code == 0 and err.count('tokens read') == 1 and 'context' in err, (code, err[-300:]))
    slow = WORK / 'slow.gguf'
    slow.write_bytes(models.model(4, embd=384, ff=1024, layers=3))
    long = ['-m', slow, '-c', 2048, '-n', 1900, '-t', 1, '--temp', 0, '--ignore-eos']
    code, out, err = run(*long, text=b'w300\n')
    whole = written(err)
    if WINDOWS:                         # programs inherit "ignore Ctrl+C", some shells set it
        import ctypes
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    p = subprocess.Popen([str(PROGRAM), *map(str, long)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, **NO_WINDOW)
    try:
        for word in b'w300\n', b'w301\n':       # the conversation goes on after the first Ctrl+C
            p.stdin.write(word)
            p.stdin.flush()
            p.stdout.read(12)
            press_ctrl_c(p)
        time.sleep(0.3)
        check('Ctrl+C stops the reply, not the program', p.poll() is None, p.poll())
        press_ctrl_c(p)                 # nothing is being written now
        try:
            code = p.wait(3)
        except subprocess.TimeoutExpired:
            code = 'still running'
            p.kill()
        err = p.stderr.read().decode('utf-8', 'replace')
        check('Ctrl+C at the prompt ends the program', code != 'still running', code)
        check('both replies ended early', err.count('tokens read') == 2 and written(err) < whole * 0.7, (whole, err[-400:]))
    finally:
        p.kill()


def damaged():
    data = MODEL.read_bytes()
    head = data.index(b'output_norm.weight') + 40 * 20         # numbers, names and the list of tensors
    ask = ['-p', 'w300 w301', '-n', 2, '-c', 256, '-t', 1]
    code, out, err = run('-m', MODEL, *ask)
    check('the undamaged file answers', code == 0 and '2 written' in err, (code, err))

    def attempt(n):
        r = random.Random(n)
        if n % 10 == 0:
            broken = data[:r.randrange(len(data) if n % 20 else head)]
        else:
            broken = bytearray(data)
            for _ in range(r.choice([1, 1, 2, 5])):
                # half of them in the numbers at the front, where a change means something
                at = r.randrange(len(data) if n % 10 == 5 else head if n % 2 else 900)
                size = r.choice([1, 1, 4, 8])
                broken[at:at + size] = r.choice([r.randbytes(size), b'\xff' * size, b'\0' * size, b'\x7f' * size])
        f = WORK / f'damaged{n}.gguf'
        f.write_bytes(broken)
        try:
            code, out, err = run('-m', f, *ask)
        except subprocess.TimeoutExpired:
            code, err = 'hangs', ''
        f.unlink()
        if code in (0, 1):
            return None, (err.strip().splitlines() or ['nothing said'])[-1] if code else 'usable'
        return f'{n}: {code} {err[-260:]!r}', None
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(attempt, range(FIRST, FIRST + TRIES)))
    bad = [r[0] for r in results if r[0]]
    said = collections.Counter(re.sub(r'\d+', 'N', r[1]) for r in results if not r[0])
    if '-v' in sys.argv:
        for words, times in said.most_common():
            print(f'{times:10} {words[:150]}')
    check(f'{TRIES} damaged files, no crash', not bad, f'{len(bad)} crashed\n' + '\n'.join(bad[:8]))
    check('some still usable, some refused for different reasons', said['usable'] > TRIES // 10 and len(said) > 4, said)


MODEL.write_bytes(models.model(3))
try:
    options()
    parts()
    talking()
    if TRIES:
        damaged()
finally:
    shutil.rmtree(WORK, ignore_errors=True)
print('all good' if not failed else f'{failed} checks failed')
sys.exit(bool(failed))
