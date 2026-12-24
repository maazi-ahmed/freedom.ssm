"""Checks one model on several computers, all of them played by this one: workers on
127.0.0.1 and main programs that use them, with small random models.  No download.

    python workers.py [PROGRAM] [-v]
"""
import http.client
import json
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from array import array
from pathlib import Path

import models

HERE = Path(__file__).resolve().parent
EXE = '.exe' if os.name == 'nt' else ''
PROGRAM = Path(next((a for a in sys.argv[1:] if os.path.isfile(a)), HERE.parent / 'bin' / f'freedom{EXE}')).resolve()
WORK = Path(tempfile.mkdtemp(prefix='freedom-test-'))
# (nothing of the computer's own settings, and no downloads)
ENV = {**os.environ, 'FREEDOM_CACHE': str(WORK / 'cache'), 'LOCALAPPDATA': str(WORK / 'cache'),
       'XDG_CACHE_HOME': str(WORK / 'cache'), 'HOME': str(WORK), 'USERPROFILE': str(WORK)}
failed = 0


def check(name, good, more=''):
    global failed
    failed += not good
    if not good or '-v' in sys.argv:
        print(('ok    ' if good else 'FAIL  ') + name + ('' if good else f'   {str(more)[-600:]}'), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Program:
    """A worker or a server: started, waited for until it says so, its output kept."""

    def __init__(self, ready, *args):
        self.p = subprocess.Popen([str(PROGRAM), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV)
        self.log = b''
        for line in self.p.stdout:
            self.log += line
            if ready in line:
                break
        threading.Thread(target=self.read_log, daemon=True).start()

    def read_log(self):
        for line in self.p.stdout:
            self.log += line

    def alive(self):
        return self.p.poll() is None

    def stop(self):
        self.p.kill()
        self.p.wait()


class Worker(Program):
    def __init__(self, *args, port=None):
        self.port = port or free_port()
        self.address = f'127.0.0.1:{self.port}'
        super().__init__(b'waiting for a main program', 'worker', '--port', self.port, '-t', 1, *args)


def run(*args):
    p = subprocess.run([str(PROGRAM), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV, timeout=120)
    return p.returncode, p.stdout.decode('utf-8', 'replace'), p.stderr.decode('utf-8', 'replace')


def scores(model, *more, batch=40):
    """-> the scores after every one of some tokens, and what was said"""
    out = WORK / 'scores'
    out.unlink(missing_ok=True)
    code, _, err = run('-m', model, '--ids', IDS, '--dump', out, '--kv', 'f32', '-c', 256, '-b', batch, '-t', 1, *more)
    a = array('f')
    if code == 0 and out.exists():
        a.frombytes(out.read_bytes())
    return a, err


def same(a, b):
    return len(a) == len(b) and len(a) > 0 and max(abs(x - y) for x, y in zip(a, b)) <= 1e-4 * max(map(abs, a))


def different(a, b):
    return 'no scores' if not b else f'{len(b)} scores, largest difference {max(abs(x - y) for x, y in zip(a, b))}'


def together(model, workers):
    code, out, err = run('-m', model, '--ids', IDS, '--seats-test', 4, '--kv', 'f32', '-c', 256, '-b', 16, '-t', 1, '--workers', workers)
    m = re.search(r'largest difference (\S+) of (\S+)', out + err)
    check('several texts in one batch, and each alone', code == 0 and m and float(m[1]) <= 1e-4 * float(m[2]), (code, out, err))


def calculations():
    started = [Worker(), Worker(), Worker('-m', MODEL)]
    a, b, own = (w.address for w in started)
    try:
        alone, err = scores(MODEL)
        check('alone', len(alone) == 60 * models.WORDS, err)
        for name, more, batch in (('one worker', ['--workers', a], 40), ('two workers, one token at a time', ['--workers', f'{a},{b}'], 1),
                                  ('three workers', ['--rpc', f'{a},{b},{own}'], 16), ('a worker with a file of its own', ['--workers', own], 40),
                                  ('parts as said', ['--workers', f'{a},{b}', '-ts', '3,1,2'], 40)):
            got, err = scores(MODEL, *more, batch=batch)
            check(name, same(alone, got), (different(alone, got), err))
            check(name + ': who has what is said', 'layers' in err and '127.0.0.1:' in err, err)
        check('the worker took its own file', b'from the file here' in started[2].log, started[2].log)
        check('the weights were sent', b'from the main program' in started[0].log, started[0].log)
        together(MODEL, f'{a},{b}')
        turned, err = scores(MODEL, '--rope-freq-scale', '0.5')
        got, err = scores(MODEL, '--rope-freq-scale', '0.5', '--workers', a)
        check('RoPE as the command line says, on the worker too', same(turned, got) and not same(alone, got), (different(turned, got), err))
        code, out, err = run('-m', MODEL, '-p', 'w300', '-n', 2, '--workers', a, '--override-kv', 'llama.rope.freq_base=float:500')
        check('--override-kv is refused', code == 1 and 'override-kv' in err, (code, err))
        # rubbish: the worker says no and waits for the next one
        r = random.Random(1)
        for data in (b'', b'GET / HTTP/1.1\r\n\r\n', r.randbytes(4096), struct.pack('<IIQ', 2, 0, 1 << 62),
                     struct.pack('<IIQ', 4, 0, 64) + r.randbytes(64), b'\xff' * 100000):
            try:
                with socket.create_connection(('127.0.0.1', started[0].port), timeout=10) as c:
                    c.sendall(data)
                    c.shutdown(socket.SHUT_WR)
                    while c.recv(65536):
                        pass
            except OSError:
                pass
        got, err = scores(MODEL, '--workers', a)
        check('alive after rubbish', started[0].alive() and same(alone, got), (different(alone, got), err, started[0].log))
    finally:
        for w in started:
            w.stop()
    code, out, err = run('-m', MODEL, '-p', 'w300', '-n', 2, '--workers', a)
    check('nobody there is an error', code == 1 and 'nobody answers' in err, (code, err))


def keys():
    w = Worker('--key', 'open sesame')
    try:
        for name, more in (('without', []), ('with a wrong', ['--key', 'open says me'])):
            code, out, err = run('-m', MODEL, '-p', 'w300', '-n', 2, '--workers', w.address, *more)
            check(f'{name} key: refused', code == 1 and 'key' in err, (code, err))
        code, out, err = run('-m', MODEL, '-p', 'w300', '-n', 2, '-c', 256, '--workers', w.address, '--key', 'open sesame')
        check('with the key', code == 0 and '2 written' in err, (code, err, w.log))
    finally:
        w.stop()


def ask(port, content, tokens=12):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    body = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': tokens, 'temperature': 0}
    try:
        c.request('POST', '/v1/chat/completions', json.dumps(body))
        r = c.getresponse()
        d = r.read().decode('utf-8', 'replace')
        return (r.status, json.loads(d)['choices'][0]['message']['content']) if r.status == 200 else (r.status, d)
    finally:
        c.close()


def server():
    def start(*more):
        port = free_port()
        return Program(b'is ready', 'serve', MODEL, '--port', port, '--no-open', '-c', 1024, '-t', 1, '--kv', 'f32', *more), port

    questions = ['w300 w301 w302', 'w400 ' * 40, 'w500', 'w300 w301 w303']
    s, port = start('-np', 1)
    try:
        expected = [ask(port, q) for q in questions]
    finally:
        s.stop()
    check('the server alone', all(x[0] == 200 for x in expected), expected)
    workers = [Worker(), Worker()]
    s, port = start('-np', 4, '--workers', ','.join(w.address for w in workers))
    try:
        got = [None] * len(questions)

        def one(i):
            got[i] = ask(port, questions[i])
        threads = [threading.Thread(target=one, args=(i,)) for i in range(len(questions))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
        check('the server with workers, several requests', got == expected, (got, expected, s.log))
        check('again, from the caches', [ask(port, q) for q in questions] == expected, s.log)
        workers[1].stop()
        status, said = ask(port, 'w600 w601')
        check('a worker is gone: an error', status >= 500 and 'worker' in said, (status, said))
        check('the server goes on', s.alive(), s.log)
        status, said = ask(port, 'w600 w601')
        check('still gone: an error', status >= 500 and 'worker' in said, (status, said))
        workers[1] = Worker(port=workers[1].port)
        check('the worker is back', [ask(port, q) for q in questions] == expected, (s.log, workers[1].log))
        check('the other worker never left', workers[0].alive(), workers[0].log)
    finally:
        s.stop()
        for w in workers:
            w.stop()


def cache_orders():
    """what the server does to its caches: the oldest tokens left out, and text that has moved"""
    def answers(*more):
        port = free_port()
        s = Program(b'is ready', 'serve', MODEL, '--port', port, '--no-open', '-t', 1, '--kv', 'f32', *more)
        try:
            long = ask(port, 'w300 w301 w302', 150)
            text = ' '.join(f'w{300 + i}' for i in range(30))
            return [long, ask(port, text), ask(port, 'w700 ' + text)], s.log
        finally:
            s.stop()

    w = Worker()
    try:
        for name, more in (('a full context is shifted', ['-c', 128, '--context-shift']), ('--cache-reuse', ['-c', 1024, '--cache-reuse', 4])):
            alone, _ = answers(*(x for x in more if x not in ('--cache-reuse', 4)))
            got, log = answers(*more, '--workers', w.address)
            check(f'{name}, with a worker', got == alone and all(x[0] == 200 for x in got), (got, alone, log, w.log))
    finally:
        w.stop()


# 104 is no multiple of 16: the program stores such matrices in its own way, and must send them as they are
MODEL = WORK / 'model.gguf'
MODEL.write_bytes(models.model(5, embd=104, ff=200, heads=4, layers=6))
IDS = WORK / 'ids'
IDS.write_text(' '.join(str(random.Random(i).randrange(264, models.WORDS)) for i in range(60)))
try:
    for part in (calculations, keys, server, cache_orders):
        part()
finally:
    shutil.rmtree(WORK, ignore_errors=True)
print(f'workers: {failed} failed' if failed else 'workers: all good')
sys.exit(1 if failed else 0)
