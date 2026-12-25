"""Checks downloads, the server and its interface with small random models.  Hugging Face is
played by this script, so nothing of it uses the internet.

    python server.py [PROGRAM]
"""
import hashlib
import csv
import http.client
import http.server
import json
import math
import os
import re
import random
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

import models

HERE = Path(__file__).resolve().parent
EXE = '.exe' if os.name == 'nt' else ''
PROGRAM = Path(next((a for a in sys.argv[1:] if os.path.isfile(a)), HERE.parent / 'bin' / f'freedom{EXE}')).resolve()
WORK = Path(tempfile.mkdtemp(prefix='freedom-test-'))
failed = 0


def check(name, good, more=''):
    global failed
    failed += not good
    if not good or '-v' in sys.argv:
        print(('ok    ' if good else 'FAIL  ') + name + ('' if good else f'   {str(more)[:600]}'), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


# ---- Hugging Face, as far as it is needed ----------------------------------

class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    repos = {}          # 'user/repo': {'file': bytes}
    wrong = set()       # files whose checksum is told wrong
    cut = {}            # file: how many bytes the next answers have before the connection breaks
    no_range = set()    # files that are always sent from the beginning
    slow = {}           # file: seconds between two pieces
    seen = []           # (path, Range, Authorization)

    def log_message(self, *a):
        pass

    def reply(self, status, body=b'', **more):
        self.send_response(status)
        for k, v in more.items():
            self.send_header(k.replace('_', '-'), v)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(url.path)
        self.seen.append((path, self.headers.get('Range'), self.headers.get('Authorization')))
        if path == '/api/models':
            q = urllib.parse.parse_qs(url.query).get('search', [''])[0].lower()
            found = [{'id': r, 'downloads': 1000 + len(r), 'likes': 5, 'gated': 'manual' if 'gated' in r else False,
                      'gguf': {'total': 1500000000, 'architecture': 'strange' if 'odd' in r else 'llama'}}
                     for r in self.repos if q in r.lower()]
            return self.reply(200, json.dumps(found).encode())
        m = re.fullmatch('/api/models/([^/]+/[^/]+)/tree/main', path)
        if m:
            files = self.repos.get(m[1])
            if files is None:
                return self.reply(401, b'{"error":"Repository not found"}')
            tree = [{'type': 'directory', 'oid': 'x', 'size': 0, 'path': 'sub'}]
            tree += [{'type': 'file', 'oid': 'y', 'size': len(b), 'path': f,
                      'lfs': {'oid': hashlib.sha256(b + (b'?' if f in self.wrong else b'')).hexdigest(), 'size': len(b)}}
                     for f, b in files.items()]
            return self.reply(200, json.dumps(tree).encode())
        m = re.fullmatch('/([^/]+/[^/]+)/resolve/main/(.+)', path)
        if m and m[2] in self.repos.get(m[1], {}):
            if 'gated' in m[1]:
                return self.reply(403)
            return self.reply(302, Location=f'http://127.0.0.1:{store.server_port}/store/{m[1]}/{m[2]}?key=a%20b')
        m = re.fullmatch('/store/([^/]+/[^/]+)/(.+)', path)
        if m and m[2] in self.repos.get(m[1], {}) and url.query == 'key=a%20b':
            data, name = self.repos[m[1]][m[2]], m[2]
            at = re.fullmatch(r'bytes=(\d+)-', self.headers.get('Range') or '')
            at = int(at[1]) if at and name not in self.no_range else 0
            if at and at >= len(data):
                return self.reply(416)
            self.send_response(206 if at else 200)
            self.send_header('Content-Length', str(len(data) - at))
            self.end_headers()
            data = data[at:]
            cuts = self.cut.get(name)
            if cuts:
                self.wfile.write(data[:cuts.pop(0)])
                self.close_connection = True
                return
            step = 65536 if name not in self.slow else 4096
            for i in range(0, len(data), step):
                self.wfile.write(data[i:i + step])
                if name in self.slow:
                    self.wfile.flush()
                    time.sleep(self.slow[name])
            return
        self.reply(404)


class Quiet(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):                  # without the search for the name of this computer: that takes long on a Mac
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        pass


hub, store = Quiet(('127.0.0.1', 0), Hub), Quiet(('127.0.0.1', 0), Hub)
for h in (hub, store):
    threading.Thread(target=h.serve_forever, daemon=True).start()
HUB = f'http://127.0.0.1:{hub.server_port}'


def environment(folder):
    e = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN',)}
    e.update(HF_ENDPOINT=HUB, FREEDOM_MODELS=str(folder), no_proxy='*')
    return e


def run(folder, *args, stdin=None, timeout=60):
    p = subprocess.run([str(PROGRAM), *map(str, args)], capture_output=True, input=stdin, timeout=timeout,
                       env=environment(folder))
    return p.returncode, p.stdout.decode('utf-8', 'replace').replace('\r\n', '\n'), p.stderr.decode('utf-8', 'replace')


# ---- downloads in the terminal ------------------------------------------------

def downloads():
    folder = WORK / 'pull'
    rng = __import__('random').Random(3)
    # every way in which the last block of the checksum can be filled
    sizes = [1, 3, 55, 56, 57, 63, 64, 65, 111, 119, 120, 128, 1000, 65535, 65536, 200003]
    data = {n: rng.randbytes(n) for n in sizes}
    for n in sizes:
        Hub.repos[f'sums/s{n}'] = {f's{n}.Q8_0.gguf': data[n]}

    def pull(n):
        code, out, err = run(folder, 'pull', f'sums/s{n}')
        file = folder / 'sums' / f's{n}' / f's{n}.Q8_0.gguf'
        check(f'download of {n} bytes', code == 0 and file.read_bytes() == data[n] and out == f'Ready: sums/s{n}:Q8_0\n',
              (code, out, err))
    side_by_side(pull, sizes)

    one, two, big = rng.randbytes(5000), rng.randbytes(6000), rng.randbytes(1500000)
    Hub.repos['me/many'] = {'many-Q4_K_M.gguf': one, 'many-Q8_0.gguf': two, 'mmproj-many-f16.gguf': b'x', 'README.md': b'hello',
                            'sub/many-f16-00001-of-00003.gguf': b'1' * 70, 'sub/many-f16-00002-of-00003.gguf': b'2' * 80,
                            'sub/many-f16-00003-of-00003.gguf': b'3' * 90}
    Hub.repos['me/broken'] = {'broken-Q4_0.gguf': one}
    Hub.repos['me/cut'] = {'cut-Q4_0.gguf': big}
    Hub.repos['me/again'] = {'again-Q4_0.gguf': big}
    Hub.repos['me/whole'] = {'whole-Q4_0.gguf': big}
    Hub.repos['me/none'] = {'README.md': b'hello'}
    Hub.repos['me/gated'] = {'g-Q4_0.gguf': one}
    Hub.repos['me/odd'] = {'odd-Q4_0.gguf': one}
    Hub.repos['other/many-more'] = {'model.gguf': two}
    Hub.wrong.add('broken-Q4_0.gguf')
    Hub.cut['cut-Q4_0.gguf'] = [700000, 0, 300000]
    Hub.no_range.add('whole-Q4_0.gguf')

    code, out, err = run(folder, 'pull', 'me/many')
    check('the usual quant', code == 0 and (folder / 'me/many/many-Q4_K_M.gguf').read_bytes() == one, (code, out, err))
    code, out, err = run(folder, 'pull', 'me/many:q8_0')
    check('a certain quant', code == 0 and (folder / 'me/many/many-Q8_0.gguf').read_bytes() == two, (code, out, err))
    code, out, err = run(folder, 'pull', 'me/many:F16')
    check('all parts of a model', code == 0 and [f.stat().st_size for f in sorted((folder / 'me/many').glob('*of*'))] == [70, 80, 90],
          (code, out, err))
    seen = len(Hub.seen)
    code, out, err = run(folder, 'pull', 'me/many')
    check('what is here is not fetched again', code == 0 and len(Hub.seen) == seen, Hub.seen[seen:])
    code, out, err = run(folder, 'pull', '-hf', 'other/many-more', '-hff', 'model.gguf')
    check('a certain file', code == 0 and (folder / 'other/many-more/model.gguf').read_bytes() == two, (code, out, err))
    code, out, err = run(folder, 'list')
    check('list', code == 0 and [l.split('  ')[0] for l in out.splitlines()][:3] == ['me/many:F16', 'me/many:Q4_K_M', 'me/many:Q8_0']
          and 'other/many-more:model' in out, (code, out, err))
    code, out, err = run(folder, 'pull', 'me/broken')
    left = [f.name for f in (folder / 'me/broken').glob('*')] if (folder / 'me/broken').exists() else []
    check('a wrong checksum is noticed', code == 1 and 'checksum' in err and not left, (code, out, err, left))
    code, out, err = run(folder, 'pull', 'me/cut')
    ranges = [r for p, r, a in Hub.seen if p.startswith('/store/me/cut')]
    check('a broken connection goes on', code == 0 and (folder / 'me/cut/cut-Q4_0.gguf').read_bytes() == big
          and ranges == [None, 'bytes=700000-', 'bytes=700000-', 'bytes=1000000-'], (code, out, err, ranges))
    for name in ('again', 'whole'):
        (folder / 'me' / name).mkdir()
        (folder / 'me' / name / f'{name}-Q4_0.gguf.part').write_bytes(big[:1234567])
        code, out, err = run(folder, 'pull', f'me/{name}')
        ranges = [r for p, r, a in Hub.seen if p.startswith('/store/me/' + name)]
        check('goes on after an earlier try' + (', the server cannot' if name == 'whole' else ''),
              code == 0 and (folder / f'me/{name}/{name}-Q4_0.gguf').read_bytes() == big and ranges == ['bytes=1234567-'],
              (code, out, err, ranges))
    for args, words in {('me/nothing',): 'no such model', ('me/none',): 'no GGUF files', ('me/many:Q3_K_S',): 'Q4_K_M',
                        ('me/gated',): 'restricted', ('me/many/x',): 'no model file', ('no-name',): 'no model file',
                        ('me/broken', '--offline'): '--offline'}.items():
        code, out, err = run(folder, 'pull', *args)
        check('refused: ' + ' '.join(args), code == 1 and words in err, (code, out, err))
    run(folder, 'pull', 'me/odd', '-hft', 'hf_secret')
    keys = {(p.split('/')[1], a) for p, r, a in Hub.seen if 'me/odd' in p}
    check('the key goes to Hugging Face only', keys == {('api', 'Bearer hf_secret'), ('me', 'Bearer hf_secret'), ('store', None)}, keys)
    code, out, err = run(folder, 'search', 'ME/')
    lines = out.splitlines()
    check('search', code == 0 and len([l for l in lines if l.startswith('me/')]) == 8 and '1.5 G weights' in out
          and any(l.startswith('me/odd') and 'not supported' in l for l in lines)
          and any(l.startswith('me/gated') and 'restricted' in l for l in lines), (code, out, err))
    code, out, err = run(folder, 'rm', 'me/many:F16')
    check('rm', code == 0 and not list((folder / 'me/many').glob('*of*')) and (folder / 'me/many/many-Q8_0.gguf').exists(), (code, out, err))
    code, out, err = run(folder, 'rm', 'me/cut')
    check('rm takes empty folders away', code == 0 and not (folder / 'me/cut').exists() and (folder / 'me').exists(), (code, out, err))
    code, out, err = run(folder, 'rm', 'me/cut')
    check('rm of nothing', code == 1, (code, out, err))
    code, out, err = run(folder, '--version')
    check('version', code == 0 and out.startswith('freedom.ssm '), (code, out, err))
    code, out, err = run(folder, '--no-such-option')
    check('unknown option', code == 1 and '--no-such-option' in err, (code, out, err))


def side_by_side(work, items, at_once=6):
    items = list(items)

    def go():
        while items:
            try:
                item = items.pop()
            except IndexError:
                return
            try:
                work(item)
            except Exception as e:
                check(f'{work.__name__} {item}', False, repr(e))
    threads = [threading.Thread(target=go) for _ in range(at_once)]
    [t.start() for t in threads]
    [t.join() for t in threads]


# ---- in the terminal ----------------------------------------------------------

def terminal():
    folder = WORK / 'files'
    folder.mkdir()
    (folder / 'a.gguf').write_bytes(models.model(1))
    (folder / 'b.gguf').write_bytes(models.model(2))
    (folder / 'question.txt').write_bytes('w300 é 你好\nw301'.encode())
    base = '-n', 12, '--temp', 0
    code, first, err = run(folder, 'run', 'a', '-p', 'w300', *base)
    check('a reply', code == 0 and len(first) > 12 and '12 written' in err, (code, first, err))
    for args in (['-m', folder / 'a.gguf'], ['run', 'A.gguf'], [folder / 'a.gguf']):
        code, out, err = run(folder, *args, '-p', 'w300', *base)
        check(f'the same with {args}', code == 0 and out == first, (code, out, err))
    code, out, err = run(folder, 'run', 'b', '-p', 'w300', *base)
    check('another model says something else', code == 0 and out != first, (code, out, err))
    code, out, err = run(folder, 'run', 'a', *base, stdin=b'w300\n/new\nw300\nw301\n/exit\n')
    check('a conversation', code == 0 and out.startswith(first) and out[len(first):].startswith(first) and len(out) > 2 * len(first),
          (code, out, first, err))
    code, out, err = run(folder, 'run', 'a', '-f', folder / 'question.txt', *base)
    code2, out2, err2 = run(folder, 'run', 'a', '-p', 'w300 é 你好\nw301', *base)
    check('a question from a file', code == 0 and out == out2, (code, out, err, out2, err2))
    word = re.findall('w[0-9]+', first)[3]
    code, out, err = run(folder, 'run', 'a', '-p', 'w300', *base, '-r', word)
    check('a text that ends the reply', code == 0 and out == first[:first.index(word)] + '\n', (code, out, first, word))
    code, out, err = run(folder, 'run', *base, stdin=b'2\nw300\n/exit\n')
    check('the menu', code == 0 and '1  a  ' in err and '2  b  ' in err and 'Models to download' in err and 'random 2' in err, (code, out, err))
    # forms of the reply
    form = '{"type":"object","properties":{"a":{"type":"integer","minimum":1,"maximum":9},"b":{"enum":["x","y"]}},"required":["a","b"]}'
    (folder / 'form.json').write_text(form)
    (folder / 'form.gbnf').write_text('# yes or no\nroot ::= "yes" | "no"\n')
    plain = '-n', 400, '--reasoning-budget', 0
    for args in (['-j', form], ['-jf', folder / 'form.json']):
        code, out, err = run(folder, 'run', 'a', '-p', 'w300', *plain, *args)
        check(f'a schema: {args[0]}', code == 0 and re.fullmatch(r'\{\s*"a"\s*:\s*[1-9]\s*,\s*"b"\s*:\s*"[xy]"\s*\}\n', out), (code, out, err))
    for args in (['--grammar', 'root ::= "yes" | "no"'], ['--grammar-file', folder / 'form.gbnf']):
        code, out, err = run(folder, 'run', 'a', '-p', 'w300', *plain, *args)
        check(f'a grammar: {args[0]}', code == 0 and out in ('yes\n', 'no\n'), (code, out, err))
    code, out, err = run(folder, 'run', 'a', '-p', 'w300', *plain, '--grammar', 'root ::= "yes" |')
    check('an empty alternative', code == 0 and out in ('yes\n', '\n'), (code, out, err))
    code, out, err = run(folder, 'run', 'a', '-p', 'w300', *plain, '--grammar', 'root ::= "yes" | ("no"')
    check('no grammar', code == 1 and 'error: the grammar has an error in line 1' in err, (code, out, err))

    # a template that refuses instructions gets them with the first question
    (folder / 'strict.gguf').write_bytes(models.model(1, more={'tokenizer.chat_template':
        "{% if messages[0].role == 'system' %}{{ raise_exception('no system role') }}{% endif %}" + models.TEMPLATE}))
    code, out, err = run(folder, 'run', 'strict', '-sys', 'w301', '-p', 'w300', *base)
    code2, out2, err2 = run(folder, 'run', 'strict', '-p', 'w301\nw300', *base)
    check('instructions for a template without them', code == 0 and out == out2, (code, out, err, out2, err2))
    (folder / 'strict.gguf').unlink()

    # the date in a template: it is the one here, wherever this is
    (folder / 'date.jinja').write_text("{{ strftime_now('%d %m %Y %H:%M %A') }}")
    (folder / 'date.json').write_text('[{"messages":[]}]')
    before = os.environ.get('TZ')
    for zone in [None] if os.name == 'nt' else [None, 'UTC', 'America/St_Johns', 'Asia/Kathmandu', 'Pacific/Kiritimati']:
        if zone:
            os.environ['TZ'] = zone
            time.tzset()
        now = lambda: time.strftime('%d %m %Y %H:%M %A')
        times = [now()]
        code, out, err = run(folder, '--render', folder / 'date.json', '--chat-template-file', folder / 'date.jinja')
        times.append(now())
        check(f'the date, time zone {zone}', code == 0 and out.rstrip('\0') in times, (code, out, err, times))
    if os.name != 'nt':
        os.environ.pop('TZ')
        if before:
            os.environ['TZ'] = before
        time.tzset()

    code, out, err = run(folder, 'bench', 'a', '-p', '16,64', '-n', 8, '-t', '1,2', '-r', 2)
    rows = [[c.strip() for c in line.split('|')[1:-1]] for line in out.splitlines() if line.startswith('|')]
    check('bench: a table', code == 0 and len(rows) == 8 and rows[0][7] == 'test' and len({len(x) for x in rows}) == 1
          and [(x[5], x[7]) for x in rows[2:]] == [('1', 'pp16'), ('1', 'pp64'), ('1', 'tg8'), ('2', 'pp16'), ('2', 'pp64'), ('2', 'tg8')]
          and all(float(x[8].split()[0]) > 0 for x in rows[2:]) and 'build: freedom' in out, (code, out, err))
    code, out, err = run(folder, 'bench', 'a', '-p', 32, '-n', 4, '-b', '8,32', '-r', 1, '-o', 'json')
    got = json.loads(out) if code == 0 else []
    check('bench: json', [(x['n_batch'], x['n_prompt'], x['n_gen']) for x in got] == [(8, 32, 0), (8, 0, 4), (32, 32, 0), (32, 0, 4)]
          and all(x['avg_ts'] > 0 and x['avg_ns'] > 0 for x in got), (code, out, err))
    code, out, err = run(folder, 'bench', 'a', '-p', 32, '-n', 0, '-r', 3, '--output', 'csv')
    lines = list(csv.reader(out.splitlines()))
    check('bench: csv', code == 0 and len(lines) == 2 and len(lines[0]) == len(lines[1]) and lines[1][lines[0].index('n_prompt')] == '32'
          and float(lines[1][lines[0].index('stddev_ts')]) >= 0, (code, out, err))
    code, out, err = run(folder, 'bench', 'a', '-p', '8,9000', '-n', 0, '-r', 1, '-o', 'jsonl', '-c', 64)
    check('bench: jsonl, and a test that does not fit', code == 0 and len(out.splitlines()) == 1 and json.loads(out)['n_prompt'] == 8
          and 'does not fit' in err, (code, out, err))
    for args in (('-p', '8,x'), ('-r', 0), ('-o', 'xml')):
        code, out, err = run(folder, 'bench', 'a', *args)
        check(f'bench: {args[0]} {args[1]} is refused', code == 1 and err.startswith('error'), (code, out, err))
    code, out, err = run(folder, 'run', 'a', '-p', 'w300', '-n', '4,5')
    check('several values only for bench', code == 1 and 'only for freedom bench' in err, (code, out, err))
    code, out, err = run(folder, 'run', 'a', '-p', 'w300 ' * 3000, *base)
    check('longer than the context', code == 1 and 'context' in err, (code, out, err))
    for name, data in {'empty': b'', 'text': b'hello', 'cut': models.model(1)[:9000], 'cut2': models.model(1)[:-5000]}.items():
        (folder / 'bad.gguf').write_bytes(data)
        code, out, err = run(folder, 'run', 'bad', '-p', 'x', *base)
        check('no model: ' + name, code == 1 and err.startswith('error'), (code, out, err))
    (folder / 'bad.gguf').unlink()


# ---- the server ---------------------------------------------------------------

class Server:
    def __init__(self, folder, *args):
        self.port = free_port()
        if '--gpu' in sys.argv:             # every server with all layers on the graphics processor
            args = (*args, '-ngl', 99)
        self.p = subprocess.Popen([str(PROGRAM), 'serve', '--port', str(self.port), '--no-open', *map(str, args)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment(folder))
        self.log = b''
        for line in self.p.stdout:
            self.log += line
            if b'is ready' in line:
                break
        threading.Thread(target=self.read_log, daemon=True).start()

    def read_log(self):
        for line in self.p.stdout:
            self.log += line

    def ask(self, method, path, body=None, headers={}):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        c.request(method, path, body.encode() if isinstance(body, str) else body, headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    def get(self, path, **headers):
        return json.loads(self.ask('GET', path, headers=headers)[2])

    def post(self, path, **body):
        s, h, d = self.ask('POST', path, body)
        return s, json.loads(d)

    def chat(self, messages, **more):
        return self.post('/v1/chat/completions', messages=messages, **more)

    def events(self, path, **body):
        s, h, d = self.ask('POST', path, {**body, 'stream': True})
        assert s == 200 and h['Content-Type'] == 'text/event-stream', (s, h, d)
        out = d.decode().split('\n\n')
        assert out.pop() == '' and all(e.startswith('data: ') for e in out), d
        done = out[-1] == 'data: [DONE]'
        return [json.loads(e[6:]) for e in (out[:-1] if done else out)], done

    def raw(self, data, *pieces, wait=0.0, stay=True):
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as c:
            for piece in (data, *pieces):
                c.sendall(piece)
                time.sleep(wait)
            got = b''
            if not stay:
                return got
            while True:
                try:
                    piece = c.recv(65536)
                except ConnectionError:
                    break
                if not piece:
                    break
                got += piece
            return got

    def end(self):
        good = self.p.poll() is None
        self.p.kill()
        self.p.wait()
        return good


def interface():
    folder = WORK / 'files'
    s = Server(folder, 'a', '-c', 512, '--alias', 'the model')
    user = [{'role': 'user', 'content': 'w300 w301 مرحبا "q" \\ \n 😀 end'}]
    try:
        status, h, d = s.ask('GET', '/')
        check('page', status == 200 and b'</html>' in d and int(h['Content-Length']) == len(d), (status, h))
        check('page is the same in the program', d == (HERE.parent / 'src' / 'chat.html').read_bytes())
        check('head only', s.raw(b'HEAD / HTTP/1.1\r\nHost: localhost\r\n\r\n').endswith(b'\r\n\r\n'))
        check('health', s.get('/health') == {'status': 'ok'} and s.get('/v1/health') == {'status': 'ok'})
        m = s.get('/v1/models')
        check('models', m['object'] == 'list' and [x['id'] for x in m['data']] == ['the model', 'b']
              and m['data'][0]['meta']['n_embd'] == 64 and m['data'][0]['status'] == {'value': 'loaded'}
              and m['data'][1]['status'] == {'value': 'unloaded'}, m)
        p = s.get('/props')
        check('props', p['default_generation_settings']['n_ctx'] == 512 and p['chat_template'] == models.TEMPLATE
              and p['bos_token'] == '<s>' and p['model_alias'] == 'the model', p)
        check('slots', s.get('/slots')[0]['is_processing'] is False)
        check('no pictures without --mmproj', s.get('/props')['modalities']['vision'] is False and s.get('/hub/state')['model']['vision'] is False
              and s.get('/v1/models')['data'][0]['architecture']['input_modalities'] == ['text'] and b'id="attach"' in s.ask('GET', '/')[2])
        check('unknown address', s.ask('GET', '/etc/passwd')[0] == 404)
        check('unknown method', s.ask('GET', '/v1/chat/completions')[0] == 405)

        def foreign(headers):
            c = http.client.HTTPConnection('127.0.0.1', s.port, timeout=60)
            body = json.dumps({'messages': [{'role': 'user', 'content': 'w300'}], 'max_tokens': 1})
            c.putrequest('POST', '/v1/chat/completions', skip_host='Host' in headers)
            for k, v in {**headers, 'Content-Length': len(body)}.items():
                c.putheader(k, v)
            c.endheaders(body.encode())
            r = c.getresponse()
            r.read()
            return r.status
        check('page of another site', foreign({'Origin': 'http://example.com'}) == 403)
        check('somebody who hides', foreign({'Origin': 'null'}) == 403)
        check('own page', foreign({'Origin': f'http://127.0.0.1:{s.port}'}) == 200)
        check('page of another program here', foreign({'Origin': 'http://localhost:3000'}) == 200)
        check('other host name', foreign({'Host': 'example.com:8137'}) == 403)
        check('host name that begins like ours', foreign({'Host': 'localhost.example.com'}) == 403)
        check('localhost', foreign({'Host': f'localhost:{s.port}'}) == 200)
        o = s.raw(b'OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\n'
                  b'Access-Control-Request-Headers: content-type\r\n\r\n')
        check('question before a request', b' 204 ' in o and b'Access-Control-Allow-Origin: http://localhost:3000\r\n' in o
              and b'Access-Control-Allow-Headers: content-type\r\n' in o, o)

        for name, body in {'no JSON': 'hello', 'cut JSON': '{"messages":[{"role":"user","content":"a', 'empty': '',
                           'no messages': '{"stream":false}', 'messages no list': '{"messages":5}', 'empty list': '{"messages":[]}',
                           'bad escape': '{"messages":[{"role":"user","content":"\\q"}]}', 'list': '[1]',
                           'no role': '{"messages":[{"content":"a"}]}', 'picture': '{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}',
                           'no replies': '{"messages":[{"role":"user","content":"a"}],"n":0}', 'too many': '{"messages":[{"role":"user","content":"a"}],"n":5000}',
                           'deep': '{"a":' + '[' * 100000}.items():
            status, h, d = s.ask('POST', '/v1/chat/completions', body)
            check('bad request: ' + name, status == 400 and json.loads(d)['error']['type'] == 'invalid_request_error', (status, d[:200]))

        status, a = s.chat(user, max_tokens=12, temperature=0)
        text = a['choices'][0]['message']['content']
        check('whole answer', status == 200 and a['usage']['completion_tokens'] == 12 and a['object'] == 'chat.completion'
              and a['choices'][0]['finish_reason'] == 'length' and a['model'] == 'the model' and text, a)
        e, done = s.events('/v1/chat/completions', messages=user, max_tokens=12, temperature=0)
        streamed = ''.join(x['choices'][0]['delta'].get('content') or '' for x in e)
        check('stream gives the same', done and streamed == text and e[-1]['choices'][0]['finish_reason'] == 'length'
              and e[0]['choices'][0]['delta'] == {'role': 'assistant', 'content': None} and len({x['id'] for x in e}) == 1, (text, e))
        check('same question again reads one token', e[-1]['timings']['prompt_n'] == 1, e[-1])
        e, done = s.events('/v1/chat/completions', messages=user, max_tokens=3, stream_options={'include_usage': True},
                           return_progress=True, timings_per_token=True)
        check('usage at the end', e[-1]['choices'] == [] and e[-1]['usage']['completion_tokens'] == 3
              and 'timings' not in e[-2] and 'timings' in e[-3], e[-3:])
        check('progress', any('prompt_progress' in x for x in e), e[:3])

        s.chat(user, max_tokens=12, temperature=0)
        more = user + [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'w310'}]
        status, t = s.chat(more, max_tokens=5, temperature=0)
        check('second turn keeps the first', t['timings']['cache_n'] >= a['usage']['total_tokens'] - 1, (t['timings'], a['usage']))
        status, u = s.chat(more, max_tokens=5, temperature=0, cache_prompt=False)
        check('the cache changes nothing', u['choices'] == t['choices'] and u['timings']['cache_n'] == 0, (u, t))

        # the same characters written as escapes, and content as a list of parts
        ask = {'messages': user, 'max_tokens': 5, 'temperature': 0}
        x, y = (json.loads(s.ask('POST', '/v1/chat/completions', json.dumps(ask, ensure_ascii=f))[2]) for f in (True, False))
        check('escaped characters', x['usage'] == y['usage'] and x['choices'] == y['choices'], (x, y))
        parts = [{'role': 'user', 'content': [{'type': 'text', 'text': 'w300'}, {'text': 'w301', 'type': 'text'}]}]
        z, w = s.chat(parts, max_tokens=5, temperature=0)[1], s.chat([{'role': 'user', 'content': 'w300\nw301'}], max_tokens=5, temperature=0)[1]
        check('content in parts', z['choices'] == w['choices'], (z, w))
        lone = json.loads(s.ask('POST', '/v1/chat/completions', '{"messages":[{"role":"user","content":"\\ud83d x \\ude00"}],"max_tokens":2}')[2])
        check('half a surrogate pair', 'choices' in lone, lone)
        for t, want in {r'\ud83d x \ude00': '\ufffd x \ufffd', r'\ud83d\u0041\ud83d\ude00\/\"\\\b\f\n\r\t': '\ufffdA\U0001f600/"\\\b\f\n\r\t',
                        r'\ud83d\ud83d\ude00': '\ufffd\U0001f600'}.items():
            got = json.loads(s.ask('POST', '/apply-template', '{"messages":[{"role":"user","content":"' + t + '"}]}')[2])
            check('escapes ' + t, got.get('prompt', '').startswith('<|im_start|>user\n' + want + '<|im_end|>'), got)
        one, two = (s.chat(user, max_tokens=20, temperature=1.5, top_k=0, seed=7)[1]['choices'] for _ in range(2))
        check('a seed repeats the answer', one == two, (one, two))
        words = re.findall('w[0-9]+', text)
        status, b = s.chat(user, max_tokens=12, temperature=0, stop=['nothing', words[3]])
        check('stop', b['choices'][0]['message']['content'] == text[:text.index(words[3])] and b['choices'][0]['finish_reason'] == 'stop', (text, b))
        status, b = s.chat(user, max_tokens=12, temperature=0, stop=words[2])
        check('stop as a text', b['choices'][0]['message']['content'] == text[:text.index(words[2])], (text, b))

        # a text goes on
        status, b = s.post('/v1/completions', prompt='w300 w301', max_tokens=6, temperature=0)
        ids = s.post('/tokenize', content='w300 w301', add_special=True)[1]['tokens']
        status, c = s.post('/v1/completions', prompt=ids, max_tokens=6, temperature=0)
        check('text', b['object'] == 'text_completion' and b['choices'][0]['text'] and b['choices'][0]['text'] == c['choices'][0]['text'], (b, c))
        check('its tokens', b['usage']['prompt_tokens'] == len(ids), (b, ids))
        status, c = s.post('/completion', prompt='w300 w301', n_predict=6, temperature=0)
        check('text in the form of llama.cpp', c['content'] == b['choices'][0]['text'] and c['stop_type'] == 'limit' and c['tokens_predicted'] == 6
              and c['generation_settings']['temperature'] == 0 and c['prompt'] == 'w300 w301', c)
        e, done = s.events('/completion', prompt='w300 w301', n_predict=6, temperature=0)
        check('the same as a stream', not done and ''.join(x['content'] for x in e) == c['content'] and e[-1]['stop'] and not e[0]['stop'], e)
        e, done = s.events('/v1/completions', prompt='w300 w301', max_tokens=6, temperature=0)
        check('text as a stream', done and ''.join(x['choices'][0]['text'] for x in e) == c['content'], e)

        # a certain form: this model only babbles, but it can write nothing else (and it would think for a long time)
        brief = {'chat_template_kwargs': {'enable_thinking': False}}
        form = {'type': 'object', 'required': ['a', 'b', 'c'], 'properties': {
            'a': {'type': 'integer', 'minimum': 1, 'maximum': 9}, 'b': {'enum': ['x', 'y "z"']}, 'c': {'type': 'boolean'}}}

        def fits(t):
            v = json.loads(t)
            return list(v) == ['a', 'b', 'c'] and v['a'] in range(1, 10) and v['b'] in ('x', 'y "z"') and type(v['c']) is bool
        d = s.post('/apply-template', messages=user + [{'role': 'tool', 'content': [{'type': 'text', 'text': 'w9'}, {'type': 'tool_reference', 'name': 'now'}]}])[1]
        check('a template that does not know names of tools', '<|im_start|>tool\nw9\nnow<|im_end|>' in d['prompt'], d)
        for more in ({'response_format': {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': form}}}, {'json_schema': form}):
            status, d = s.chat(user, max_tokens=500, **more, **brief)
            check(f'a schema: {list(more)}', status == 200 and d['choices'][0]['finish_reason'] == 'stop' and fits(d['choices'][0]['message']['content']), d)
        d = s.chat(user, max_tokens=60, response_format={'type': 'json_object'}, **brief)[1]
        check('some object', d['choices'][0]['message']['content'].startswith('{'), d)
        d = s.post('/completion', prompt='w300', n_predict=60, grammar='root ::= ("yes" | "no" "!"{2,3}) end\nend ::= [.?]')[1]
        check('a grammar', re.fullmatch(r'(yes|no!!!?)[.?]', d['content']) and d['stop_type'] == 'eos', d)
        for more in ({'grammar': 'root ::= "a'}, {'grammar': 'root ::= b'}, {'json_schema': {'type': 'text'}}, {'response_format': {'type': 'xml'}},
                     {'json_schema': form, 'grammar': 'root ::= "a"'}):
            status, d = s.chat(user, max_tokens=2, **more)
            check(f'no form: {more}', status == 400 and d['error']['type'] == 'invalid_request_error', (status, d))
        check('a plain form', s.chat(user, max_tokens=2, response_format={'type': 'text'}, grammar='', logprobs=False)[0] == 200)

        # the reply goes on with the last message
        q = [{'role': 'user', 'content': 'w300'}]
        say = lambda messages, **more: s.chat(messages, temperature=0, **{**brief, **more})[1]['choices'][0]['message']
        begun = lambda t, **more: q + [{'role': 'assistant', 'content': t, **more}]
        prompt = lambda m, **more: s.post('/apply-template', messages=m, **{**brief, **more})[1]['prompt']
        first = say(q, max_tokens=5)['content']
        rest = say(begun(first), max_tokens=7)['content']
        text = s.post('/completion', prompt=prompt(begun(first)), n_predict=7, temperature=0)[1]['content']
        check('a message goes on', rest and rest == text, (first, rest, text))
        check('with its beginning', say(begun(first), max_tokens=7, echo=True)['content'] == first + rest)
        e, done = s.events('/v1/chat/completions', messages=begun(first), max_tokens=7, temperature=0, **brief)
        check('and as a stream', done and ''.join(x['choices'][0]['delta'].get('content') or '' for x in e) == rest, e)
        check('its prompt', prompt(begun(first)) == prompt(q) + first and prompt(begun('It <|im_end|> is')).endswith('It <|im_end|> is') and prompt(begun('a', reasoning_content='b')).endswith('a')
              and prompt(q, add_generation_prompt=False) == prompt(q)[:len(prompt(q, add_generation_prompt=False))] != prompt(q), prompt(begun('a')))
        m = say(begun('', reasoning_content='w301'), max_tokens=4, chat_template_kwargs={'enable_thinking': True})
        check('thoughts go on', m['reasoning_content'] and not m['content'], m)
        m = say(begun('{"a": 3, "b"'), max_tokens=300, json_schema=form)
        check('a form that has begun', fits('{"a": 3, "b"' + m['content']) and json.loads('{"a": 3, "b"' + m['content'])['a'] == 3, m)
        for messages, more in ((begun('a') + begun('b')[1:], {}), (q, {'continue_final_message': True}), (begun('a'), {'continue_final_message': 'b'}),
                               (begun('a'), {'continue_final_message': True, 'add_generation_prompt': True}), (begun('a'), {'json_schema': form}),
                               (begun('a', tool_calls=[{'id': '1', 'type': 'function', 'function': {'name': 'now', 'arguments': '{}'}}]), {})):
            status, d = s.chat(messages, max_tokens=2, **more)
            check(f'does not go on: {messages} {more}', status == 400 and d['error']['type'] == 'invalid_request_error', (status, d))

        # calls of tools; the template of this model knows nothing of them
        tools = [{'type': 'function', 'function': {'name': 'now'}}, {'type': 'function', 'function': {'name': 'set', 'parameters': form}}]
        for more in ({'tool_choice': 'required'}, {'tool_choice': 'required', 'parallel_tool_calls': False},
                     {'tool_choice': {'type': 'function', 'function': {'name': 'set'}}, 'parallel_tool_calls': False}):
            status, d = s.chat(user, max_tokens=1500, tools=tools, **more, **brief)
            m = d['choices'][0]['message'] if status == 200 else {}
            calls = [c['function'] for c in m.get('tool_calls', [])]
            check(f'tools: {more}', calls and d['choices'][0]['finish_reason'] == 'tool_calls' and not m['content']
                  and all(json.loads(c['arguments']) == {} if c['name'] == 'now' else fits(c['arguments']) for c in calls)
                  and ('parallel_tool_calls' not in more or len(calls) == 1) and (more['tool_choice'] == 'required' or calls[0]['name'] == 'set'), d)
        full = s.chat(user, max_tokens=400, tools=tools, tool_choice='required', seed=3, **brief)[1]
        for n in range(1, min(full['usage']['completion_tokens'], 80)):     # cut off anywhere: no part of a call becomes text
            d = s.chat(user, max_tokens=n, tools=tools, tool_choice='required', seed=3, **brief)[1]['choices'][0]
            check('a call that was cut off', not d['message']['content'].strip() and d['finish_reason'] == 'length', d)
        e, done = s.events('/v1/chat/completions', messages=user, max_tokens=1500, tools=tools, tool_choice='required', **brief)
        calls = [c for x in e for c in x['choices'][0]['delta'].get('tool_calls', [])]
        check('tools in a stream', done and calls and [c['index'] for c in calls] == list(range(len(calls))) and all(c['function']['name'] in ('now', 'set')
              and c['id'] for c in calls) and e[-1]['choices'][0]['finish_reason'] == 'tool_calls', e)
        status, d = s.chat(user + [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'type': 'function', 'function': {'name': 'now', 'arguments': '{}'}}]},
                                   {'role': 'tool', 'tool_call_id': '1', 'content': 'noon'}], max_tokens=5, tools=tools, tool_choice='none')
        check('the result of a tool', status == 200 and 'tool_calls' not in d['choices'][0]['message'], d)
        for more in ({'tools': 5}, {'tools': tools, 'tool_choice': {'type': 'function', 'function': {'name': 'x'}}}):
            check(f'no tools: {more}', s.chat(user, max_tokens=2, **more)[0] == 400)

        # how likely the tokens were
        d = s.post('/completion', prompt='w300 w301', n_predict=6, temperature=0, n_probs=700)[1]
        rows = d['completion_probabilities']
        check('n_probs', ''.join(x['token'] for x in rows) == d['content'] and len(rows) == 6 and all(
            len(x['top_logprobs']) == 700 and abs(sum(math.exp(y['logprob']) for y in x['top_logprobs']) - 1) < 1e-4
            and x['id'] == x['top_logprobs'][0]['id'] and x['logprob'] == x['top_logprobs'][0]['logprob'] <= 0
            and bytes(x['bytes']).decode() == x['token'] for x in rows), rows[0])
        d = s.post('/completion', prompt='w300 w301', n_predict=6, n_probs=5, post_sampling_probs=True, top_k=3, min_p=0, top_p=1, temperature=5)[1]
        check('after sampling', all(len(x['top_probs']) == 3 and abs(sum(y['prob'] for y in x['top_probs']) - 1) < 1e-5
              and x['prob'] in [y['prob'] for y in x['top_probs']] for x in d['completion_probabilities']), d['completion_probabilities'][0])
        c = s.chat(user, max_tokens=8, temperature=0, logprobs=True, top_logprobs=2)[1]['choices'][0]
        check('logprobs', ''.join(x['token'] for x in c['logprobs']['content']) == c['message']['content']
              and all(len(x['top_logprobs']) == 2 for x in c['logprobs']['content']), c)
        e, done = s.events('/v1/chat/completions', messages=user, max_tokens=8, temperature=0, logprobs=True, top_logprobs=2)
        check('logprobs in a stream', [y for x in e for y in (x['choices'][0].get('logprobs') or {'content': []})['content']] == c['logprobs']['content']
              and all('logprobs' in x['choices'][0] for x in e if x['choices'][0]['delta'].get('content')), e)
        status, d = s.chat(user, max_tokens=2, top_logprobs=2)
        check('top_logprobs alone', status == 400 and 'requires logprobs' in d['error']['message'], d)
        check('no logprobs', 'logprobs' not in s.chat(user, max_tokens=2)[1]['choices'][0])

        for body in ({}, {'prompt': []}, {'prompt': [99999]}, {'prompt': [[1], [99999]]}, {'prompt': [{}]}):
            check(f'no prompt: {body}', s.post('/v1/completions', **body)[0] == 400)
        t = s.post('/tokenize', content='w300<|im_end|>é', with_pieces=True)[1]['tokens']
        check('tokenize', '<|im_end|>' in [x['piece'] for x in t] and [195] in [x['piece'] for x in t], t)
        t = s.post('/tokenize', content='w300<|im_end|>é', parse_special=False)[1]['tokens']
        check('tokens back', s.post('/detokenize', tokens=t)[1]['content'].strip() == 'w300<|im_end|>é', t)
        t = s.post('/apply-template', messages=[{'role': 'user', 'content': 'a<|im_end|>b'}])[1]
        check('template', t == {'prompt': '<|im_start|>user\na<|im_end|>b<|im_end|>\n<|im_start|>assistant\n'}, t)
        t = s.post('/apply-template', messages=[{'role': 'user', 'content': 'a'}], chat_template_kwargs={'enable_thinking': False})[1]
        check('no thoughts', t['prompt'].endswith('<think></think>'), t)
        n = s.post('/v1/chat/completions/input_tokens', messages=user)[1]['input_tokens']
        check('count of tokens', n + 1 == a['usage']['prompt_tokens'], (n, a['usage']))

        status, d = s.chat([{'role': 'user', 'content': 'w300 ' * 3000}], max_tokens=2)
        check('too long for the context', status == 400 and d['error']['type'] == 'exceed_context_size_error' and d['error']['n_ctx'] == 512, d)
        status, a = s.chat([{'role': 'user', 'content': 'w300 ' * 60}], ignore_eos=True)
        check('ends when the context is full', a['usage']['total_tokens'] >= 511 and a['choices'][0]['finish_reason'] == 'length', a['usage'])

        # hanging up in the middle of an answer frees the model
        c = socket.create_connection(('127.0.0.1', s.port))
        body = json.dumps({'messages': user, 'stream': True, 'max_tokens': 400, 'ignore_eos': True}).encode()
        c.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
        c.recv(200)
        c.close()
        t = time.time()
        status, d = s.chat(user, max_tokens=1)
        check('after a hang-up', status == 200 and time.time() - t < 5)

        # silent connections do not keep others waiting, and several requests wait their turn
        idle = [socket.create_connection(('127.0.0.1', s.port)) for _ in range(20)]
        answers = {}

        def one_of(n):
            if n % 3 == 2:              # others look at the tokenizer meanwhile
                answers[n] = [s.post('/tokenize', content='w300 é ' * 50)[1] for _ in range(20)]
            else:
                answers[n] = s.chat([{'role': 'user', 'content': f'w{300 + n}'}], max_tokens=20, temperature=0)[1]['choices']
        side_by_side(one_of, range(24), 24)
        good = True
        for n in range(24):
            if n % 3 == 2:
                good &= all(x == answers[2][0] for x in answers[n])
            else:
                good &= answers[n] == s.chat([{'role': 'user', 'content': f'w{300 + n}'}], max_tokens=20, temperature=0)[1]['choices']
        check('many at the same time', good, answers)
        [c.close() for c in idle]

        # requests in unusual forms
        raw = b'GET /health HTTP/1.1\r\nhOsT:   localhost:1\r\n\r\n'
        got = s.raw(*[raw[i:i + 3] for i in range(0, len(raw), 3)], wait=0.005)
        check('request in pieces', got.endswith(b'{"status":"ok"}'), got)
        body = json.dumps({'content': 'w300 w301'}).encode()
        want = s.ask('POST', '/tokenize', body)[2]
        chunks = b'5\r\n' + body[:5] + b'\r\n1;name=x\r\n' + body[5:6] + b'\r\n%X\r\n' % len(body[6:]) + body[6:] + b'\r\n0\r\nTrailer: 1\r\n\r\n'
        head = b'POST /tokenize HTTP/1.1\r\nHost: localhost\r\n'
        got = s.raw(head + b'Transfer-Encoding: chunked\r\n\r\n', chunks)
        check('body in chunks', got.endswith(want), got)
        got = s.raw(head + b'Content-Length: %d\r\nExpect: 100-continue\r\n\r\n' % len(body), body, wait=0.1)
        check('asks before it sends', got.startswith(b'HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK') and got.endswith(want), got)
        got = s.raw(head + b'Content-Length: 99999999999\r\n\r\n')
        check('too large', b' 413 ' in got, got)
        got = s.raw(b'GET / HTTP/1.1\r\nHost: localhost\r\nX: ' + b'a' * 70000)
        check('head too large', b' 431 ' in got or not got, got[:100])
        for junk in (b'\0' * 100 + b'\r\n\r\n', b'\r\n\r\n', b'GET\r\n\r\n', b'\xff\xfe \r\n\r\n'):
            s.raw(junk)
        check('still alive', s.get('/health') == {'status': 'ok'})
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def apis():
    """The interface of Anthropic and the newer one of OpenAI: the same replies as with /v1/chat/completions in another form."""
    template = ("{% if tools %}{{ '<|im_start|>tools ' + tools | tojson + '<|im_end|>\n' }}{% endif %}{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' }}"
                "{% if m.reasoning_content %}{{ '<think>' + m.reasoning_content + '</think>' }}{% endif %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content or [] %}"
                "{{ p.text if p.type == 'text' else '[' + p.name + ']' if p.type == 'tool_reference' }}{% endfor %}{% endif %}{% for c in m.tool_calls or [] %}"
                "{{ '<tool_call>\n' + {'name': c.function.name, 'arguments': c.function.arguments} | tojson + '\n</tool_call>' }}{% endfor %}{{ '<|im_end|>\n' }}{% endfor %}"
                "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>' + ('</think>' if enable_thinking is defined and not enable_thinking else '') }}{% endif %}")
    (WORK / 'files').mkdir(exist_ok=True)
    (WORK / 'files' / 'thinks.gguf').write_bytes(models.model(1, more={'tokenizer.chat_template': template}))
    s = Server(WORK / 'files', 'thinks', '-c', 2048, '--alias', 'the model')
    ask = lambda path, **body: s.post(path, **{'temperature': 0, 'max_tokens' if 'messages' in path else 'max_output_tokens': 12, **body})
    chat = lambda messages, **more: s.chat(messages, **{'temperature': 0, 'max_tokens': 12, **more})[1]['choices'][0]
    tokens = lambda path, **body: s.post(path, **body)[1].get('input_tokens')

    def stream(path, **body):               # the events of a stream: the name in front is the one in the data
        status, h, d = s.ask('POST', path, {'temperature': 0, 'max_tokens' if 'messages' in path else 'max_output_tokens': 12, **body, 'stream': True})
        assert status == 200 and h['Content-Type'] == 'text/event-stream', (status, d)
        out = []
        for e in d.decode().split('\n\n')[:-1]:
            name, data = e.split('\n')
            data = json.loads(data.removeprefix('data: '))
            assert name == 'event: ' + data['type'], e
            out.append(data)
        return out

    def blocks(events):                     # what the events of /v1/messages add up to; every block ends before the next one begins
        assert events[0]['type'] == 'message_start' and events[-1] == {'type': 'message_stop'} and events[-2]['type'] == 'message_delta', events
        assert events[0]['message']['content'] == [] and events[0]['message']['role'] == 'assistant', events[0]
        out, at = [], None
        for e in events[1:-2]:
            if e['type'] == 'content_block_start':
                assert at is None and e['index'] == len(out), e
                at = e['index']
                out.append({**e['content_block']})
                if out[at]['type'] == 'tool_use':
                    assert out[at]['input'] == {}, e
                    out[at]['input'] = ''
                continue
            assert e['index'] == at, e
            if e['type'] == 'content_block_stop':
                if out[at]['type'] == 'tool_use':
                    out[at]['input'] = json.loads(out[at]['input'])
                at = None
                continue
            assert e['type'] == 'content_block_delta', e
            d = e['delta']
            key = {'text_delta': 'text', 'thinking_delta': 'thinking', 'signature_delta': 'signature', 'input_json_delta': 'partial_json'}[d['type']]
            out[at]['input' if key == 'partial_json' else key] += d[key]
        assert at is None, events
        return out

    def items(events):                      # the same for /v1/responses: what the pieces add up to is what the last event says
        assert [e['sequence_number'] for e in events] == list(range(len(events))), events
        assert [e['type'] for e in events[:2]] == ['response.created', 'response.in_progress'], events
        end = events[-1]['response']
        assert events[-1]['type'] == 'response.' + end['status'] and events[0]['response']['id'] == end['id'], events[-1]
        out, at = [], None
        for e in events[2:-1]:
            kind = e['type']
            if kind == 'response.in_progress':
                continue
            assert e['output_index'] == len(out) - (at is not None), e
            if kind == 'response.output_item.added':
                assert at is None and e['item']['status'] == 'in_progress', e
                at = e['item']
                out.append('')
                continue
            if kind == 'response.output_item.done':
                i = e['item']
                assert i['id'] == at['id'] and i['type'] == at['type'] and i == end['output'][len(out) - 1], e
                assert out[-1] == (i['arguments'] if i['type'] == 'function_call' else i['content'][0]['text']), (out, e)
                at = None
                continue
            assert e['item_id'] == at['id'], e
            if kind.endswith('.delta'):
                out[-1] += e['delta']
            elif kind.endswith('.done') and kind != 'response.content_part.done':
                assert out[-1] == e.get('text', e.get('arguments')), e
        assert at is None and len(out) == len(end['output']), events
        return end

    user = [{'role': 'user', 'content': 'w300 w301 مرحبا "q" \\ \n 😀 end'}]
    system = [{'role': 'system', 'content': 'w302 w303'}]
    off = {'thinking': {'type': 'disabled'}}
    brief = {'chat_template_kwargs': {'enable_thinking': False}}
    none = {'reasoning': {'effort': 'none'}}
    form = {'type': 'object', 'required': ['a', 'b'], 'properties': {'a': {'type': 'integer', 'minimum': 1, 'maximum': 9}, 'b': {'enum': ['x', 'y "z"']}}}
    fits = lambda v: list(v) == ['a', 'b'] and v['a'] in range(1, 10) and v['b'] in ('x', 'y "z"')
    try:
        # ---- /v1/messages
        want = s.chat(system + user, max_tokens=12, temperature=0, **brief)[1]
        text = want['choices'][0]['message']['content']
        status, d = ask('/v1/messages', model='any', system='w302 w303', messages=user, **off)
        check('a message', status == 200 and d['content'] == [{'type': 'text', 'text': text}] and d['type'] == 'message' and d['role'] == 'assistant'
              and d['stop_reason'] == 'max_tokens' and d['stop_sequence'] is None and d['id'].startswith('msg_') and d['model'] == 'any'
              and d['usage']['output_tokens'] == 12 and 'timings' in d
              and d['usage']['input_tokens'] + d['usage']['cache_read_input_tokens'] == want['usage']['prompt_tokens'], (want, d))
        e = stream('/v1/messages', system=[{'type': 'text', 'text': 'w302 '}, {'type': 'text', 'text': 'w303', 'cache_control': {'type': 'ephemeral'}}],
                   messages=[{'role': 'user', 'content': [{'type': 'text', 'text': user[0]['content']}]}], **off)
        check('as a stream', blocks(e) == [{'type': 'text', 'text': text}] and e[-2]['delta'] == {'stop_reason': 'max_tokens', 'stop_sequence': None}
              and e[-2]['usage']['output_tokens'] == 12 and 'timings' in e[-2], e)
        budget = {'thinking': {'type': 'enabled', 'budget_tokens': 5}}
        want = chat(user, max_tokens=20, thinking_budget_tokens=5)['message']
        d = ask('/v1/messages', messages=user, max_tokens=20, **budget)[1]
        whole = [{'type': 'thinking', 'signature': '', 'thinking': want['reasoning_content']}, {'type': 'text', 'text': want['content']}]
        check('thoughts', d['content'] == whole and want['content'], (want, d))
        check('thoughts in a stream', blocks(stream('/v1/messages', messages=user, max_tokens=20, **budget)) == whole)

        words = re.findall('w[0-9]+', text)
        d = ask('/v1/messages', system='w302 w303', messages=user, stop_sequences=['nothing', words[3]], **off)[1]
        check('stop sequence', d['content'][0]['text'] == text[:text.index(words[3])] and (d['stop_reason'], d['stop_sequence']) == ('stop_sequence', words[3]), d)
        d = ask('/v1/messages', messages=user, extra_params={'grammar': 'root ::= "okay"'}, **off)[1]
        check('extra parameters', d['content'][0]['text'] == 'okay' and d['stop_reason'] == 'end_turn', d)
        for more in ({'output_config': {'format': {'type': 'json_schema', 'schema': form}}}, {'output_format': {'type': 'json_schema', 'schema': form}}):
            d = ask('/v1/messages', messages=user, max_tokens=300, **more, **off)[1]
            check(f'a schema: {list(more)}', d['stop_reason'] == 'end_turn' and fits(json.loads(d['content'][0]['text'])), d)
        d = ask('/v1/messages', messages=user + [{'role': 'assistant', 'content': [{'type': 'text', 'text': 'It is'}]}], **off)[1]
        check('the reply goes on', d['content'][0]['text'] == chat(user + [{'role': 'assistant', 'content': 'It is'}], **brief)['message']['content'], d)

        # tools
        mine = [{'name': 'now', 'description': 'd', 'input_schema': {'type': 'object', 'properties': {}}}, {'name': 'set', 'input_schema': form}]
        tools = [{'type': 'function', 'function': {'name': 'now', 'description': 'd', 'parameters': {'type': 'object', 'properties': {}}}},
                 {'type': 'function', 'function': {'name': 'set', 'description': '', 'parameters': form}}]
        for choice in ({'type': 'any'}, {'type': 'tool', 'name': 'set'}, {'type': 'any', 'disable_parallel_tool_use': True}):
            d = ask('/v1/messages', messages=user, max_tokens=1500, tools=mine, tool_choice=choice, **off)[1]
            for got in (d['content'], blocks(stream('/v1/messages', messages=user, max_tokens=1500, tools=mine, tool_choice=choice, **off))):
                check(f'tools: {choice}', got and all(b['type'] == 'tool_use' and b['id'] and (fits(b['input']) if b['name'] == 'set' else b['input'] == {}) for b in got)
                      and (choice['type'] == 'any' or got[0]['name'] == 'set') and (len(choice) == 1 or 'name' in choice or len(got) == 1), got)
            check('its reason', d['stop_reason'] == 'tool_use', d)
        call = {'id': 'c1', 'type': 'function', 'function': {'name': 'set', 'arguments': '{"a":1,"b":"x"}'}}
        talk = user + [{'role': 'assistant', 'content': 'w304', 'reasoning_content': 'w305', 'tool_calls': [call]}, {'role': 'tool', 'tool_call_id': 'c1', 'content': 'noon'},
                       {'role': 'user', 'content': 'w306'}]
        same = user + [{'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'w305', 'signature': 'x'}, {'type': 'text', 'text': 'w304'},
                                                         {'type': 'tool_use', 'id': 'c1', 'name': 'set', 'input': {'a': 1, 'b': 'x'}}]},
                       {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'c1', 'content': [{'type': 'text', 'text': 'no'}, {'type': 'text', 'text': 'on'}]},
                                                    {'type': 'text', 'text': 'w306'}]}]
        n = tokens('/v1/chat/completions/input_tokens', messages=talk, tools=tools)
        check('results of tools', n and tokens('/v1/messages/count_tokens', messages=same, tools=mine) == n, n)
        check('the reply to them', ask('/v1/messages', messages=same, tools=mine, tool_choice={'type': 'none'}, **off)[1]['content'][0]['text']
              == chat(talk, tools=tools, tool_choice='none', **brief)['message']['content'])
        refs = [{'type': 'text', 'text': 'w9'}, {'type': 'tool_reference', 'name': 'now'}, {'type': 'tool_reference', 'name': 'set'}]
        there = lambda c: user + [{'role': 'assistant', 'content': '', 'tool_calls': [call]}, {'role': 'tool', 'tool_call_id': 'c1', 'content': c}]
        d = s.post('/apply-template', messages=there(refs))[1]
        check('names of tools', '<|im_start|>tool\nw9[now][set]<|im_end|>' in d['prompt'], d)
        n = tokens('/v1/chat/completions/input_tokens', messages=there(refs), tools=tools)
        same = [{**r, 'tool_name': r['name']} if 'name' in r else r for r in refs]
        check('names of tools in a message', n and n == tokens('/v1/messages/count_tokens', tools=mine, messages=user + [
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'c1', 'name': 'set', 'input': {'a': 1, 'b': 'x'}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'c1', 'content': same}]}]), n)
        head = 'x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli; cch=%s;' + ' w307' * 20
        a, b = (ask('/v1/messages', system=[{'type': 'text', 'text': head % x}], messages=user, **off)[1] for x in ('a5145', '0b2c3'))
        check('a header that changes', a['content'] == b['content'] and b['usage']['input_tokens'] == 1, (a, b))

        found = [{'type': 'document', 'title': 'w1', 'source': {'type': 'text', 'media_type': 'text/plain', 'data': 'w2'}}, {'type': 'server_tool_use', 'id': 'x', 'name': 'y', 'input': {}},
                 {'type': 'search_result', 'title': 'w3', 'source': 'w4', 'content': [{'type': 'text', 'text': 'w5 '}, {'type': 'text', 'text': 'w6'}]}]
        n = tokens('/v1/chat/completions/input_tokens', messages=[{'role': 'user', 'content': 'w1\nw2\nw3\nw4\nw5 w6'}])
        check('found texts', n and tokens('/v1/messages/count_tokens', messages=[{'role': 'user', 'content': found}]) == n, n)

        for body, words in (({}, "'messages' is required"), ({'messages': []}, "'messages' is missing"), ({'messages': [5]}, 'must be a list of objects'),
                            ({'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {}}]}]}, 'a part with a picture needs'),
                            ({'messages': user, 'tools': mine, 'tool_choice': {'type': 'tool', 'name': 'x'}}, 'none of the tools'),
                            ({'messages': [{'role': 'user', 'content': 'w300 ' * 3000}]}, 'prompt is too long: ')):
            status, d = ask('/v1/messages', **body)
            check(f'wrong: {words}', status == 400 and d['type'] == 'error' and d['error']['type'] == 'invalid_request_error' and words in d['error']['message'], (status, d))

        # ---- /v1/responses
        status, d = ask('/v1/responses', model='any', instructions='w302 w303', input=user[0]['content'], **none)
        check('a response', status == 200 and d['object'] == 'response' and d['status'] == 'incomplete' and d['incomplete_details'] == {'reason': 'max_output_tokens'}
              and d['completed_at'] is None and [(i['type'], i['status'], i['content'][0]['text']) for i in d['output']] == [('message', 'incomplete', text)]
              and d['output'][0]['id'].startswith('msg_') and d['usage']['output_tokens'] == 12 and d['model'] == 'any'
              and d['usage']['total_tokens'] == d['usage']['input_tokens'] + 12, d)
        for path in ('/v1/responses', '/responses'):
            d = items(stream(path, input=system + [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': user[0]['content']}]}], **none))
            check('as a stream: ' + path, d['output'][0]['content'][0]['text'] == text, d)
        okay = {'extra_params': {'grammar': 'root ::= "okay"'}, 'input': 'w300', **none}
        for d in (ask('/v1/responses', **okay)[1], items(stream('/v1/responses', **okay))):
            check('a complete one', d['status'] == 'completed' and d['completed_at'] and d['incomplete_details'] is None and d['output'][0]['status'] == 'completed'
                  and d['output'][0]['content'][0]['text'] == 'okay' and 0 < d['usage']['output_tokens'] < 12, d)
        d = items(stream('/v1/responses', input='w300', max_output_tokens=4000, extra_params={'ignore_eos': True}, **none))
        check('the context is full', d['incomplete_details'] == {'reason': 'context_limit'}, d['incomplete_details'])
        more = {'input': user, 'max_output_tokens': 20, 'thinking_budget_tokens': 5}
        for d in (ask('/v1/responses', **more)[1], items(stream('/v1/responses', **more))):
            check('thoughts in a response', [(i['type'], i['status'], i['content'][0]['text']) for i in d['output']] == [
                ('reasoning', 'completed', want['reasoning_content']), ('message', 'incomplete', want['content'])]
                and 0 < d['usage']['output_tokens_details']['reasoning_tokens'] < 20, (want, d))
        d = ask('/v1/responses', input=user, max_output_tokens=3)[1]
        check('only thoughts', [(i['type'], i['status']) for i in d['output']] == [('reasoning', 'incomplete')] and d['usage']['output_tokens_details']['reasoning_tokens'] == 3, d)
        d = ask('/v1/responses', input='w300', max_output_tokens=300, text={'format': {'type': 'json_schema', 'name': 'x', 'schema': form}}, **none)[1]
        check('a schema in a response', fits(json.loads(d['output'][0]['content'][0]['text'])), d)
        c = chat(user, logprobs=True, top_logprobs=2, **brief)['logprobs']['content']
        e = stream('/v1/responses', input=user, include=['message.output_text.logprobs'], top_logprobs=2, **none)
        check('logprobs of a response', [x for y in e if y['type'] == 'response.output_text.delta' for x in y['logprobs']] == c, e)
        e = stream('/v1/responses', input='w300 ' * 300, max_output_tokens=2, return_progress=True, timings_per_token=True, **none)
        items(e)
        check('progress and times', any(x['prompt_progress']['processed'] <= x['prompt_progress']['total'] for x in e if 'prompt_progress' in x)
              and all('timings' in x for x in e if x['type'].endswith('.delta')) and 'timings' in e[-1], e)

        mine = [{'type': 'function', **t['function'], 'strict': True} for t in tools]
        for choice in ('required', {'type': 'function', 'name': 'set'}, {'type': 'allowed_tools', 'mode': 'required', 'tools': [{'type': 'function', 'name': 'set'}]}):
            more = {'input': user, 'max_output_tokens': 1500, 'tools': mine + [{'type': 'web_search'}], 'tool_choice': choice, **none}
            for d in (ask('/v1/responses', **more)[1], items(stream('/v1/responses', **more))):
                check(f'tools of a response: {choice}', d['status'] == 'completed' and d['output'] and all(i['type'] == 'function_call' and i['status'] == 'completed'
                      and i['id'] == 'fc_' + i['call_id'] and (fits(json.loads(i['arguments'])) if i['name'] == 'set' else i['arguments'] == '{}') for i in d['output'])
                      and (choice == 'required' or d['output'][0]['name'] == 'set'), d)
        talk = user + [{'role': 'assistant', 'content': 'w304', 'reasoning_content': 'w305', 'tool_calls': [call, {**call, 'id': 'c2'}]},
                       {'role': 'tool', 'tool_call_id': 'c1', 'content': 'noon'}, {'role': 'tool', 'tool_call_id': 'c2', 'content': 'night'}, {'role': 'user', 'content': 'w306'}]
        i = {'type': 'function_call', 'call_id': 'c1', 'id': 'fc_c1', 'name': 'set', 'arguments': '{"a":1,"b":"x"}', 'status': 'completed'}
        same = user + [{'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'content': [{'type': 'reasoning_text', 'text': 'w305'}]},
                       {'type': 'message', 'role': 'assistant', 'id': 'msg_1', 'status': 'completed', 'content': [{'type': 'output_text', 'text': 'w304', 'annotations': []}]},
                       i, {**i, 'call_id': 'c2'}, {'type': 'function_call_output', 'call_id': 'c1', 'output': 'noon'},
                       {'type': 'function_call_output', 'call_id': 'c2', 'output': [{'type': 'input_text', 'text': 'night'}]}, {'role': 'user', 'content': 'w306'}]
        n = tokens('/v1/chat/completions/input_tokens', messages=talk, tools=tools)
        check('a long conversation', n and tokens('/v1/responses/input_tokens', input=same, tools=mine) == tokens('/responses/input_tokens', input=same, tools=mine) == n, n)
        check('the response to it', ask('/v1/responses', input=same, tools=mine, tool_choice='none', **none)[1]['output'][0]['content'][0]['text']
              == chat(talk, tools=tools, tool_choice='none', **brief)['message']['content'])
        for body, words in (({}, "'input' is required"), ({'input': 5}, "'input' is required"), ({'input': [{'type': 'x'}]}, 'cannot use an item'),
                            ({'input': 'a', 'previous_response_id': 'resp_1'}, 'previous_response_id'), ({'input': 'a', 'tools': 5}, "'tools' must be"),
                            ({'input': [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'x'}]}]}, 'reads no pictures'),
                            ({'input': [{'role': 'user', 'content': [{'type': 'input_file'}]}]}, 'input_file'), ({'input': 'a', 'text': 'b'}, "'text' must be"),
                            ({'input': 'a', 'text': {'format': {'type': 'xml'}}}, 'text.format.type'), ({'input': 'w300 ' * 3000}, 'more than the context')):
            status, d = ask('/v1/responses', **body)
            check(f'wrong: {words}', status == 400 and words in d['error']['message'], (status, d))

        # somebody counts tokens while replies are made that go on with a message
        begun = [{'messages': [{'role': 'user', 'content': f'w{300 + n}'}, {'role': 'assistant', 'content': f'w{400 + n} w{500 + n}'}], 'echo': True, 'max_tokens': 8,
                  'temperature': 0, **brief} for n in range(12)]
        alone = [s.post('/v1/chat/completions', **b)[1]['choices'] for b in begun]
        others = [{}] * 36

        def both(n):
            if n % 3:
                others[n] = s.post('/v1/messages/count_tokens', messages=[{'role': 'user', 'content': 'w310'}, {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'w311 ' * n}]}],
                                   tools=[{'name': 'x'}], tool_choice={'type': 'any'})[0]
            else:
                others[n] = s.post('/v1/chat/completions', **begun[n // 3])[1]['choices']
        side_by_side(both, range(36), 12)
        wrong = [(n, others[n], n % 3 or alone[n // 3]) for n in range(36) if others[n] != (200 if n % 3 else alone[n // 3])]
        check('counting disturbs nobody', not wrong, wrong)
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def vectors():
    """Texts as vectors, and documents judged for a question."""
    import base64
    import numpy as np
    folder = WORK / 'vectors'
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(5)
    row = lambda n: rng.standard_normal((n, 64)).astype(np.float32)
    sizes = (10.0 ** rng.uniform(-37, 37, 64)).astype(np.float32)
    (folder / 'last.gguf').write_bytes(models.model(7, more={'llama.pooling_type': 3}))
    (folder / 'sizes.gguf').write_bytes(models.model(7, tensors={'output_norm.weight': sizes}))
    (folder / 'judge.gguf').write_bytes(models.model(8, more={'llama.pooling_type': 4}, tensors={'cls.output.weight': row(1)}))
    (folder / 'past.gguf').write_bytes(models.model(9, more={'llama.pooling_type': 1}))
    (folder / 'both.gguf').write_bytes(models.model(9, more={'llama.pooling_type': 1, 'llama.attention.causal': False}))
    (folder / 'form.gguf').write_bytes(models.model(8, tensors={'cls.weight': row(64) / 8, 'cls.output.weight': row(1)}, more={
        'llama.pooling_type': 4, 'tokenizer.chat_template.rerank': '<|im_start|>{query} {{document} {document}<|im_end|> {query'}))
    out = lambda answer: [np.array(d['embedding'], np.float32) for d in answer['data']]
    texts = ['w300 w301', 'مرحبا 😀', 'w5 ' * 90, 'x']

    s = Server(folder, 'last', '-c', 512, '--alias', 'the model')
    ask = lambda **body: s.post('/v1/embeddings', **body)
    refused = lambda path, status, words, **body: (lambda r: check(f'refused: {words}', r[0] == status and words in r[1]['error']['message'], r))(s.post(path, **body))
    try:
        chat = s.chat([{'role': 'user', 'content': 'w300'}], temperature=0, max_tokens=8)[1]['choices']
        code, a = ask(input=texts, model='anything')
        first = out(a) if code == 200 else a
        check('a vector for every text', code == 200 and [d['index'] for d in a['data']] == [0, 1, 2, 3] and [len(v) for v in first] == [64] * 4
              and a['object'] == 'list' and a['model'] == 'anything' and all(d['object'] == 'embedding' for d in a['data']), a)
        check('they have the length 1', all(abs(float(np.dot(v, v)) - 1) < 1e-6 for v in first), first)
        numbers = [s.post('/tokenize', content=t, add_special=True)[1]['tokens'] for t in texts]
        check('tokens are counted', a['usage'] == {'prompt_tokens': sum(map(len, numbers)), 'total_tokens': sum(map(len, numbers))} and numbers[0][0] == 1, (a['usage'], numbers[0]))
        same = lambda x, y: len(x) == len(y) and all(np.array_equal(p, q) for p, q in zip(x, y))
        check('one text', same(out(ask(input=texts[2])[1]), first[2:3]))
        check('tokens instead of texts', same(out(ask(input=numbers)[1]), first) and same(out(ask(input=numbers[1])[1]), first[1:2]))
        check('tokens and texts', same(out(ask(input=[[1, 'w300 w301'], {'prompt_string': 'x'}, {'content': [{'type': 'text', 'text': 'w300'}, {'type': 'text', 'text': ' w301'}]}])[1]),
                                       [first[0], first[3], first[0]]))
        b = ask(input=texts, encoding_format='base64')[1]['data']
        check('base64', same([np.frombuffer(base64.b64decode(d['embedding'], validate=True), '<f4') for d in b], first) and b[0]['encoding_format'] == 'base64', b[0])
        a = s.post('/embedding', content=texts[0])[1]
        check('the form of llama.cpp', [d['index'] for d in a] == [0] and same([np.array(a[0]['embedding'][0], np.float32)], first[:1]) and len(a[0]['embedding']) == 1, a)
        a = s.post('/embeddings', input=texts)[1]
        check('... for several texts', same([np.array(d['embedding'][0], np.float32) for d in a], first), a)
        raw = out(ask(input=texts, embd_normalize=-1)[1])
        for p, size in ((1, lambda v: np.abs(v).sum()), (2, lambda v: np.sqrt((v * v).sum())), (3, lambda v: (np.abs(v) ** 3).sum() ** (1 / 3)), (0, lambda v: np.abs(v).max() / 32760)):
            got = out(ask(input=texts, embd_normalize=p)[1])
            check(f'embd_normalize {p}', all(np.allclose(g, (v := r.astype(np.float64)) / size(v), rtol=1e-6) for g, r in zip(got, raw)), got[0][:4])
        check('and then the conversation', s.chat([{'role': 'user', 'content': 'w300'}], temperature=0, max_tokens=8)[1]['choices'] == chat)
        got = []
        side_by_side(lambda i: got.append(same(out(ask(input=texts[i % 4])[1]), first[i % 4:i % 4 + 1]) if i % 3 else
                     s.chat([{'role': 'user', 'content': 'w300'}], temperature=0, max_tokens=8)[1]['choices'] == chat), range(24))
        check('many at the same time', len(got) == 24 and all(got), got)
        refused('/v1/embeddings', 400, "'input' is missing", model='x')
        refused('/v1/embeddings', 400, 'empty list', input=[])
        refused('/v1/embeddings', 400, 'has to be a text', input={'text': 'x'})
        refused('/v1/embeddings', 400, 'has to be a text', input=['x', 1.5])
        refused('/v1/embeddings', 400, 'does not know', input=[1, 5000])
        refused('/v1/embeddings', 400, 'either float or base64', input='x', encoding_format='hex')
        refused('/v1/embeddings', 400, 'more than the context of 512', input=['x', 'w300 ' * 600])
        refused('/v1/rerank', 501, 'does not judge documents', query='x', documents=['y'])
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    s = Server(folder, 'sizes', '-c', 512, '--pooling', 'mean', '--embd-normalize', -1)
    try:
        many = [f'w{i} w{i * 7 % 400}' for i in range(270, 330)]
        text = s.ask('POST', '/v1/embeddings', {'input': many})[2].decode()
        rows = [r.split(',') for r in re.findall(r'"embedding":\[([^]]*)\]', text)]
        exact = [np.frombuffer(base64.b64decode(d['embedding']), '<f4') for d in ask(input=many, encoding_format='base64')[1]['data']]
        check('numbers of every size', len(rows) == 60 and all(np.float32(t) == x for r, e in zip(rows, exact) for t, x in zip(r, e)),
              [(t, x) for r, e in zip(rows, exact) for t, x in zip(r, e) if np.float32(t) != x][:5])
        digits = lambda t: len(re.sub(r'e.*|[-.]', '', t).strip('0'))
        longer = [(t, x) for r, e in zip(rows, exact) for t, x in zip(r, e) if x and digits(t) > digits(np.format_float_scientific(x))]
        check('and no more digits than it takes', len(longer) < 5, longer[:5])
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    s = Server(folder, 'sizes', '-c', 512)
    try:
        refused('/v1/embeddings', 400, 'start with --pooling', input='x')
        a = s.post('/embedding', content='w300 w301 w302')[1][0]['embedding']
        one = s.post('/embedding', content='w300 w301')[1][0]['embedding']
        n = len(s.post('/tokenize', content='w300 w301', add_special=True)[1]['tokens'])
        check('a vector for every token', len(one) == n < len(a) and a[:n] == one and len(a[0]) == 64, (len(a), len(one), n))
        body = json.dumps({'content': ['w300 ' * 200] * 400})
        s.raw(f'POST /embedding HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n{body}'.encode(), wait=0.5, stay=False)
        t = time.time()
        check('nobody waits for it any more', s.post('/embedding', content='w300 w301')[1][0]['embedding'] == one and time.time() - t < 2, time.time() - t)
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    s = Server(folder, 'both')              # every token sees those that follow, too
    try:
        long = [*texts, 'w5 w6 ' * 400]
        code, a = ask(input=long)
        both = out(a) if code == 200 else a
        vectors_of = lambda model, *more: [np.array(l.split(), np.float32) for l in run(folder, 'embed', model, '--embd-separator', '##', '-p', '##'.join(long), *more)[1].splitlines()]
        check('tokens that see those that follow', code == 200 and same(vectors_of('both'), both), a)
        past = vectors_of('past')
        check('... gives other vectors', len(past) == 5 and not any(np.allclose(p, q, atol=1e-3) for p, q in zip(past, both)), (past[0][:4], both[0][:4]))
        check('--attention', same(vectors_of('past', '--attention', 'non-causal'), both) and same(vectors_of('both', '--attention', 'causal'), past))
        refused('/v1/chat/completions', 501, 'does not write', messages=[{'role': 'user', 'content': 'x'}])
        refused('/completion', 501, 'does not write', prompt='x')
        refused('/v1/messages', 501, 'does not write', max_tokens=5, messages=[{'role': 'user', 'content': 'x'}])
        refused('/v1/embeddings', 400, 'more than the context of 2048', input='w5 ' * 3000)
        check('and still makes vectors', same(out(ask(input=long)[1]), both))
    finally:
        check('the program did not end', s.end(), s.log[-900:])
    for args, words in ((('run', 'both', '-p', 'x'), 'does not write'), (('bench', 'both'), 'does not write'), (('embed', 'past', '-p', 'x', '--attention', 'sideways'), 'causal or non-causal')):
        code, _, err = run(folder, *args)
        check(f'refused: {words}', code == 1 and words in err, err)

    documents = ['w300 w301', 'w302', 'مرحبا', 'w303 ' * 100]
    line = lambda model, d: float(run(folder, 'embed', model, '-p', f'w400\t{d}')[1])
    for model in ('judge', 'form'):
        s = Server(folder, model, '-c', 512)
        try:
            code, a = s.post('/v1/rerank', query='w400', documents=documents, model='x')
            scores = [r['relevance_score'] for r in a['results']]
            check('every document gets a score', code == 200 and sorted(r['index'] for r in a['results']) == [0, 1, 2, 3] and scores == sorted(scores, reverse=True)
                  and len(set(scores)) == 4 and a['object'] == 'list' and a['model'] == 'x' and a['usage']['total_tokens'] == a['usage']['prompt_tokens'] > 100, a)
            check('the same on the command line', all(line(model, documents[r['index']]) == r['relevance_score'] for r in a['results']), a['results'])
            check('the best ones', s.post('/rerank', query={'text': 'w400'}, documents=[{'text': d} for d in documents], top_n=2)[1]['results'] == a['results'][:2]
                  and s.post('/reranking', query='w400', documents=documents, top_n=0)[1]['results'] == [] and s.post('/v1/reranking', query='w400', documents=documents, top_n=9)[1]['results'] == a['results'])
            tei = [{'index': r['index'], 'score': r['relevance_score']} for r in a['results']]
            check('the other form', s.post('/rerank', query='w400', texts=documents)[1] == tei and
                  s.post('/rerank', query='w400', texts=[{'text': [d[:4], d[4:]]} for d in documents], return_text=True)[1] == [{**t, 'text': documents[t['index']]} for t in tei])
            refused('/v1/rerank', 400, "'query' is missing", documents=['x'])
            refused('/v1/rerank', 400, "'documents' is missing", query='x')
            refused('/v1/rerank', 400, "'documents' is missing", query='x', documents=[])
            refused('/v1/rerank', 400, 'have to be texts', query='x', documents=['x', 5])
            refused('/v1/rerank', 400, '0 or more', query='x', documents=['x'], top_n=-1)
            refused('/v1/rerank', 501, 'pictures', query='x', documents=[{'image': 'data:'}])
            refused('/v1/embeddings', 400, 'use /v1/rerank', input='x')
        finally:
            check('the program did not end', s.end(), s.log[-900:])

    numbers = lambda t: [np.array(l.split(), np.float32) for l in t.splitlines()]
    lines = '\n'.join([*texts, '', 'x'])
    (folder / 'lines.txt').write_text(lines, encoding='utf-8', newline='\n')
    got = run(folder, 'embed', 'last', '-f', folder / 'lines.txt')
    check('command line', got[0] == 0 and same(numbers(got[1]), first + first[3:]) and '5 texts' in got[2], got[1:][-1])
    check('... from the input', same(numbers(run(folder, 'embed', 'last', stdin=lines.encode())[1]), first + first[3:]))
    a = json.loads(run(folder, 'embed', 'last', '--embd-output-format', 'json', '--embd-separator', '##', '-p', '##'.join(texts))[1])
    check('... as JSON', same(out(a), first) and [d['index'] for d in a['data']] == [0, 1, 2, 3], a)
    a = json.loads(run(folder, 'embed', 'last', '--embd-output-format', 'array', '--pooling', 'mean', '--embd-normalize', 0, '-p', texts[0])[1])
    check('... as a list', len(a) == 1 and abs(max(map(abs, a[0])) - 32760) < 0.01, a)
    for args, words in ((('last', '-p', 'x', '--pooling', 'best'), '--pooling is one of'), (('last', '-p', 'x', '--embd-output-format', 'xml'), 'is one of these'),
                        (('judge', '-p', 'one text only'), 'a tab between them'), (('last', '-p', 'w300 ' * 600, '-c', 512), 'longer than the context')):
        code, _, err = run(folder, 'embed', *args)
        check(f'refused: {words}', code == 1 and words in err, err)


def extras():
    """What programs that watch the server, editors and people with several conversations need."""
    folder = WORK / 'extras'
    folder.mkdir()
    fim = {f'tokenizer.ggml.fim_{k}_token_id': 400 + i for i, k in enumerate(('pre', 'suf', 'mid', 'rep', 'sep'))}
    (folder / 'code.gguf').write_bytes(models.model(3, more=fim))
    (folder / 'few.gguf').write_bytes(models.model(3, more={k: v for k, v in fim.items() if not k.endswith(('rep_token_id', 'sep_token_id'))}))
    (folder / 'none.gguf').write_bytes(models.model(3))
    s = Server(folder, 'code', '-c', 512, '--props')
    try:
        # numbers for Prometheus
        def numbers():
            status, h, d = s.ask('GET', '/metrics')
            check('metrics', status == 200 and h['Content-Type'].startswith('text/plain; version=0.0.4'), (status, h))
            lines = d.decode().splitlines()
            check('every line of the metrics', all(re.fullmatch(r'# (HELP|TYPE) [a-z]+:[a-z0-9_]+ .+|[a-z]+:[a-z0-9_]+(\{[^{}]*\})? [0-9.e+-]+', x) for x in lines), lines)
            return {re.sub(r'\{model_name="code"\}|model_name="code",', '', x).rsplit(' ', 1)[0]: float(x.rsplit(' ', 1)[1]) for x in lines if x[0] != '#'}
        before = numbers()
        check('nothing yet', before['llamacpp:prompt_tokens_total'] == before['vllm:time_to_first_token_seconds_count'] == 0, before)
        u = s.chat([{'role': 'user', 'content': 'w300 w301'}], max_tokens=9, ignore_eos=True)[1]['usage']
        s.events('/completion', prompt='w300 w301 w302', n_predict=4, ignore_eos=True)
        after = numbers()
        check('what was counted', after['llamacpp:tokens_predicted_total'] == after['vllm:generation_tokens_total'] == 13
              and after['llamacpp:prompt_tokens_total'] + after['llamacpp:prompt_tokens_cached_total'] == u['prompt_tokens'] + 7
              and after['llamacpp:requests_processing'] == 0 and after['llamacpp:predicted_tokens_seconds'] > 0
              and after['vllm:time_to_first_token_seconds_count'] == after['vllm:e2e_request_latency_seconds_count'] == 2
              and after['vllm:inter_token_latency_seconds_bucket{le="+Inf"}'] == 11 and after['vllm:request_success_total{finished_reason="length"}'] == 2,
              (after, u))
        check('properties cannot be changed yet', s.post('/props') == (200, {'success': True}) and s.get('/props')['endpoint_props'] is True)

        # what stands between two texts
        ids = lambda t: s.post('/tokenize', content=t)[1]['tokens']
        ask = {'n_predict': 6, 'temperature': 0}
        text = lambda prompt: s.post('/completion', prompt=prompt, **ask)[1]['content']
        extra = [{'filename': 'x.c', 'text': 'w310 w311'}, {'text': 'w312'}]
        head = [403, *ids('myproject\n'), 404, *ids('x.c\n'), *ids('w310 w311'), 404, *ids('tmp\n'), *ids('w312'), 404, *ids('filename\n')]
        want = [*head, 1, 400, *ids('w300 w301'), *ids('w305'), 401, *ids('w302'), 402]
        d = s.post('/infill', input_prefix='w300 w301', input_suffix='w302', input_extra=extra, prompt='w305', **ask)[1]
        check('infill', d['content'] == text(want) and d['tokens_evaluated'] == len(want), (d, want))
        e, _ = s.events('/infill', input_prefix='w300 w301', input_suffix='w302', input_extra=extra, prompt='w305', **ask)
        check('infill as a stream', ''.join(x['content'] for x in e) == d['content'], e)
        for body in ({'input_suffix': ''}, {'input_prefix': ''}, {'input_prefix': '', 'input_suffix': '', 'prompt': 5},
                     {'input_prefix': '', 'input_suffix': '', 'input_extra': [{'filename': 'x'}]}, {'input_prefix': '', 'input_suffix': '', 'input_extra': 5}):
            status, d = s.post('/infill', **body)
            check(f'no infill: {body}', status == 400 and d['error']['type'] == 'invalid_request_error', (status, d))
        d = s.post('/infill', model='few', input_prefix='w300 w301', input_suffix='w302', input_extra=extra[:1], **ask)[1]
        want = [*ids('\n\n--- snippet ---\n\n'), *ids('w310 w311'), 1, 400, *ids('w300 w301'), 401, *ids('w302'), 402]
        check('infill without marks for files', d['content'] == text(want), (d, want))
        status, d = s.post('/infill', model='none', input_prefix='a', input_suffix='b')
        check('a model that cannot do it', status == 501 and 'prefix token is missing' in d['error']['message'], (status, d))
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def taking_turns():
    """Conversations that take turns, and what is put aside for that."""
    folder = WORK / 'turns'
    folder.mkdir()
    (folder / 'one.gguf').write_bytes(models.model(3))
    (folder / 'two.gguf').write_bytes(models.model(4))
    saved = folder / 'saved'
    saved.mkdir()
    talk = lambda n: [{'role': 'user', 'content': ' '.join(f'w{300 + (n * 37 + i * (n + 3)) % 390}' for i in range(90))}]
    few = {'max_tokens': 8, 'temperature': 0, 'ignore_eos': True}
    s = Server(folder, 'one', '-c', 512, '-np', 1, '--slot-save-path', saved)
    act = lambda what, body=None, slot=0: (lambda r: (r[0], json.loads(r[2])))(s.ask('POST', f'/slots/{slot}?action={what}', body or {}))
    try:
        first = [s.chat(talk(n), **few)[1] for n in range(6)]
        check('new conversations are read', all(x['timings']['cache_n'] < 20 for x in first), [x['timings'] for x in first])
        again = [s.chat(talk(n), **few)[1] for n in (3, 0, 5, 1, 4, 2)]
        check('conversations that take turns are not read again', all(x['timings']['prompt_n'] == 1 for x in again), [x['timings'] for x in again])
        check('... and get the same answers', [x['choices'] for x in again] == [first[n]['choices'] for n in (3, 0, 5, 1, 4, 2)], (first, again))
        more = [talk(n) + [{'role': 'assistant', 'content': first[n]['choices'][0]['message']['content']}, {'role': 'user', 'content': 'w555'}] for n in range(6)]
        longer = [s.chat(m, **few)[1] for m in more]
        check('they go on', all(x['timings']['cache_n'] >= f['usage']['total_tokens'] - 1 for x, f in zip(longer, first)), [x['timings'] for x in longer])

        # files
        status, d = act('save', {'filename': 'talk.bin'})
        check('save', status == 200 and d['id_slot'] == 0 and d['filename'] == 'talk.bin' and d['n_saved'] == longer[5]['usage']['total_tokens']
              and d['n_written'] == (saved / 'talk.bin').stat().st_size and d['timings']['save_ms'] >= 0, (d, longer[5]))
        n = d['n_saved']
        check('erase', act('erase') == (200, {'id_slot': 0, 'n_erased': n}) and s.get('/slots')[0]['n_prompt_tokens_cache'] == 0, (n, act('erase'), s.get('/slots')))
        status, d = act('restore', {'filename': 'talk.bin'})
        check('restore', status == 200 and d['n_restored'] == n and d['n_read'] == (saved / 'talk.bin').stat().st_size, d)
        x = s.chat(more[5], **few)[1]
        check('what was restored is right', x['choices'] == longer[5]['choices'] and x['timings']['prompt_n'] == 1, (x, longer[5]))
        good = (saved / 'talk.bin').read_bytes()
        for name, data in {'empty': b'', 'cut': good[:-64], 'long': good + bytes(64), 'no image': bytes(5000), 'half a head': good[:50],
                           'too many tokens': good[:32] + struct.pack('<I', 5000) + good[36:], 'none': good[:32] + bytes(4) + good[36:],
                           'high': good[:36] + b'\xff\xff\xff\xff' + good[40:], 'snapshots': good[:44] + b'\xff\xff\xff\x0f' + good[48:],
                           'another shape': good[:16] + b'12345678' + good[24:], 'unknown token': good[:192] + b'\xff' * 4 + good[196:]}.items():
            (saved / 'bad.bin').write_bytes(data)
            status, d = act('restore', {'filename': 'bad.bin'})
            check(f'a file that is wrong: {name}', status == 400 and d['error']['type'] == 'invalid_request_error', (status, d))
        for name in ('../talk.bin', 'a/b', 'a\\b', '', '.', '..', '.x', 'c:x', 'x' * 256, 'a\nb', 'a.', 5, None):
            for what in ('save', 'restore'):
                status, d = act(what, {'filename': name})
                check(f'a name that is wrong: {name}', status == 400, (status, d))
        check('a file that is not there', act('restore', {'filename': 'nothing'})[0] == 400)
        check('no such slot', act('erase', slot=7)[0] == 400 and act('erase', slot='x')[0] == 400 and act('erase', slot='')[0] == 400 and act('dance')[0] == 400)
        x = s.chat(more[5], **few)[1]
        check('wrong files change nothing', x['choices'] == longer[5]['choices'] and x['timings']['prompt_n'] == 1, (x, longer[5]))
        check('another model', s.chat(talk(0), model='two', **few)[0] == 200)
        status, d = act('restore', {'filename': 'talk.bin'})
        check('the file of another model', status == 400, (status, d))
    finally:
        check('the program did not end', s.end(), s.log[-900:])
    s = Server(folder, 'one', '-c', 512, '-np', 1, '--no-slots', '--cache-ram', 0)
    try:
        first = [s.chat(talk(n), **few)[1] for n in (0, 1, 0)]
        check('without room nothing is put aside', first[2]['timings']['cache_n'] < 20 and first[2]['choices'] == first[0]['choices'], first)
        check('no slots', s.ask('GET', '/slots')[0] == 501 and s.ask('POST', '/slots/0?action=erase', '{}')[0] == 501)
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def together():
    """Several replies at the same time: nobody may notice anything of the others."""
    folder = WORK / 'together'
    folder.mkdir()
    (folder / 'one.gguf').write_bytes(models.model(3))
    (folder / 'two.gguf').write_bytes(models.model(4))
    big = models.model(5, embd=512, ff=1536, heads=8, layers=4, context=4096)
    (folder / 'big.gguf').write_bytes(big)

    def words(n, seed):
        return ' '.join(f'w{300 + (seed * 37 + i * (seed % 7 + 3)) % 390}' for i in range(n))
    asks = [('/v1/chat/completions', {'messages': [{'role': 'user', 'content': words(5 + n * 23 % 90, n)}], 'max_tokens': 10 + n * 7 % 40, 'temperature': 0,
             'ignore_eos': True}) for n in range(10)]
    asks += [('/completion', {'prompt': words(30 + n, n), 'n_predict': 25, 'temperature': 1.3, 'top_k': 0, 'seed': n, 'n_probs': 3, 'ignore_eos': True}) for n in range(5)]
    brief = {'chat_template_kwargs': {'enable_thinking': False}, 'max_tokens': 60}
    asks += [('/v1/chat/completions', {'messages': [{'role': 'user', 'content': words(9, n)}], 'seed': n, 'temperature': 1.0, **brief, 'response_format': {'type': 'json_schema',
              'json_schema': {'schema': {'type': 'object', 'required': ['a', 'b'], 'properties': {'a': {'enum': [f'x{n}', f'yy{n}']}, 'b': {'type': 'integer', 'minimum': n, 'maximum': n + 3}}}}}})
             for n in range(4)]
    asks += [('/v1/chat/completions', {'messages': [{'role': 'user', 'content': words(12, 3)}], 'max_tokens': 30, 'temperature': 0, 'stop': [f'w{k}' for k in range(330, 600, 7)]})]
    asks += [('/v1/messages', {'messages': [{'role': 'user', 'content': words(14, 5)}], 'max_tokens': 20, 'temperature': 0}),
             ('/v1/responses', {'input': words(17, 6), 'max_output_tokens': 20, 'temperature': 0})]

    def heart(path, d):                     # what must be the same
        if path == '/completion':
            return d['content'], [(p['id'], [t['id'] for t in p['top_logprobs']]) for p in d['completion_probabilities']]
        if path == '/v1/messages':
            return d['content'], d['usage']['output_tokens']
        if path == '/v1/responses':
            return [[c['text'] for c in o.get('content') or o.get('summary')] for o in d['output']]
        return d['choices'], d['usage']['completion_tokens']
    s = Server(folder, 'one', '-c', 2048, '-np', 1)
    try:
        alone = [heart(p, s.post(p, **b)[1]) for p, b in asks]
    finally:
        check('the program did not end', s.end(), s.log[-900:])
    # without -np: four, and more with a graphics processor, where many cost little more than one
    for args, seats in (((), 16),) if '--gpu' in sys.argv else ((('-ngl', 0), 4), ((), 4)):
        s = Server(folder, 'one', '-c', 2048, *args)
        try:
            n = s.get('/props')['total_slots']
            check(f'as many seats as suit the machine {args}', n == seats, n)
        finally:
            check('the program did not end', s.end(), s.log[-900:])
    s = Server(folder, 'one', '-c', 8192, '-np', 4)
    try:
        check('every slot has a part of the context', [(x['id'], x['n_ctx'], x['is_processing']) for x in s.get('/slots')] == [(n, 2048, False) for n in range(4)]
              and s.get('/props')['total_slots'] == 4, s.get('/slots'))
        for turn in range(3):
            order = [(n * 7 + turn * 5) % len(asks) for n in range(len(asks))]
            got = {}

            def one(k):
                p, b = asks[order[k]]
                if k % 3 == turn and p == '/completion':
                    e, _ = s.events(p, **b)
                    got[order[k]] = (''.join(x['content'] for x in e), [(q['id'], [t['id'] for t in q['top_logprobs']]) for x in e for q in x.get('completion_probabilities', [])])
                else:
                    got[order[k]] = heart(p, s.post(p, **b)[1])
            side_by_side(one, range(len(asks)), 8)
            for n in range(len(asks)):
                check(f'reply {n} is the same with others beside it, turn {turn}', got.get(n) == alone[n], (got.get(n), alone[n]))
        m = s.ask('GET', '/metrics')[2].decode()
        found = re.search(r"^llamacpp:n_busy_slots_per_decode(?:\{.*\})? (\S+)", m, re.M)
        busy = float(found[1]) if found else m
        check('they were calculated together', found and busy > 1.5, busy)

        # other work in between: embeddings, slots, another model, counting
        def mixed(k):
            if k % 9 == 4:
                check('erase', s.ask('POST', '/slots/2?action=erase', '{}')[0] == 501)
            elif k % 9 == 6:
                got = heart(*(lambda q: (q[0], s.post(q[0], **q[1], model='two')[1]))(asks[2]))
                check('another model answers', got[0][0]['message']['content'] and got != alone[2], got)
            elif k % 9 == 8:
                check('count', s.post('/v1/chat/completions/input_tokens', messages=asks[1][1]['messages'])[1]['input_tokens'] > 20)
                check('vectors', s.post('/v1/embeddings', input='w300 w301', model='one')[0] in (200, 400, 501))
            else:
                n = k % len(asks)
                p, b = asks[n]
                got = heart(p, s.post(p, **b, model='one')[1])
                check(f'reply {n} between other work', got == alone[n], (got, alone[n]))
        side_by_side(mixed, range(60), 10)
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    # a long prompt does not stop the others, and neither does somebody who does not read
    s = Server(folder, 'big', '-c', 16384, '-np', 4)
    try:
        s.post('/completion', prompt='w300', n_predict=2)
        times = []

        def writer():
            c = http.client.HTTPConnection('127.0.0.1', s.port, timeout=60)
            c.request('POST', '/completion', json.dumps({'prompt': 'w300 w301', 'n_predict': 150, 'ignore_eos': True, 'stream': True}))
            r = c.getresponse()
            while r.readline():
                times.append(time.time())
        t = threading.Thread(target=writer)
        t.start()
        while len(times) < 5:
            time.sleep(0.01)
        begin = time.time()
        got = s.post('/completion', prompt=words(1300, 1), n_predict=1)[1]
        end = time.time()
        t.join()
        during = [x for x in times if begin < x < end]
        check('a long prompt does not stop the others', len(during) > 20 or max(b - a for a, b in zip(times, times[1:])) < (end - begin) / 4,
              (len(during), end - begin, str(got)[-600:]))
        lazy = socket.create_connection(('127.0.0.1', s.port))
        lazy.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        body = json.dumps({'prompt': 'w300 w305', 'n_predict': 3500, 'ignore_eos': True, 'stream': True, 'n_probs': 50}).encode()
        lazy.sendall(b'POST /completion HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
        time.sleep(0.5)
        begin = time.time()
        for n in range(4):
            check('somebody who does not read does not stop the others', len(s.post('/completion', prompt=f'w31{n}', n_predict=20, ignore_eos=True)[1]['content']) > 9)
        check('... nor for long', time.time() - begin < 8, time.time() - begin)
        lazy.close()
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def choices():
    """Several replies to a request, lists of prompts, the prompt in the answer, and how likely its tokens are."""
    folder = WORK / 'choices'
    folder.mkdir()
    (folder / 'one.gguf').write_bytes(models.model(3))
    import numpy as np
    long = ' '.join(f'w{300 + i * 7 % 390}' for i in range(150))
    texts = ['w300 w301 w302', 'w410', long, 'w500 w300']
    for args in (('-np', 4), ('-np', 1), ('-np', 4, '--cache-ram', 0)):
        s = Server(folder, 'one', '-c', 4096, *args)
        try:
            def text(prompt, path='/v1/completions', **more):
                return s.post(path, **{'prompt': prompt, 'max_tokens': 12, 'temperature': 0, 'ignore_eos': True, **more})[1]
            one = [text(t) for t in texts]
            words = [a['choices'][0]['text'] for a in one]
            a = text(texts)
            check('several prompts', [c['text'] for c in a['choices']] == words and [c['index'] for c in a['choices']] == [0, 1, 2, 3], (a, words))
            check('... their tokens are counted together', a['usage']['prompt_tokens'] == sum(x['usage']['prompt_tokens'] for x in one)
                  and a['usage']['completion_tokens'] == 48 and a['usage']['total_tokens'] == a['usage']['prompt_tokens'] + 48, a['usage'])
            ids = [s.post('/tokenize', content=t, add_special=True)[1]['tokens'] for t in texts]
            check('... as tokens', [c['text'] for c in text(ids)['choices']] == words and text(ids[0])['choices'][0]['text'] == words[0])
            check('... mixed', [c['text'] for c in text([texts[0], ids[1], {'prompt_string': texts[3]}])['choices']] == [words[0], words[1], words[3]])
            a = text(texts, '/completion')
            check('... in the form of llama.cpp', [(x['index'], x['content'], x['prompt']) for x in a] == [(n, w, t) for n, (w, t) in enumerate(zip(words, texts))], a)
            check('a list with one text', text(texts[:1], '/completion')['content'] == words[0] and text(texts[:1])['choices'][0]['text'] == words[0])

            a = text(texts[:2], n=3, temperature=1.0, seed=7, max_tokens=20)
            each = [text(texts[k // 3], temperature=1.0, seed=7 + k % 3, max_tokens=20)['choices'][0]['text'] for k in range(6)]
            check('n for every prompt', [c['text'] for c in a['choices']] == each and len(set(each)) == 6 and [c['index'] for c in a['choices']] == list(range(6)), (a, each))
            chat = {'messages': [{'role': 'user', 'content': long}], 'max_tokens': 20, 'temperature': 1.0, 'ignore_eos': True, 'seed': 3}
            a = s.post('/v1/chat/completions', n=5, **chat)[1]
            each = [s.post('/v1/chat/completions', **{**chat, 'seed': 3 + k})[1] for k in range(5)]
            check('n for a conversation', [c['message'] for c in a['choices']] == [x['choices'][0]['message'] for x in each]
                  and a['usage']['prompt_tokens'] == each[0]['usage']['prompt_tokens'] and a['usage']['completion_tokens'] == 100, (a, each))

            e, done = s.events('/v1/chat/completions', n=5, stream_options={'include_usage': True}, **chat)
            got = [''.join(x['choices'][0]['delta'].get('content') or '' for x in e if x['choices'] and x['choices'][0]['index'] == k) for k in range(5)]
            check('the same as a stream', done and got == [x['choices'][0]['message']['content'] for x in each] and len({x['id'] for x in e}) == 1, (got, e[:3]))
            check('... with the sums at its end', e[-1]['choices'] == [] and {k: e[-1]['usage'][k] for k in ('prompt_tokens', 'completion_tokens')} == {
                  k: a['usage'][k] for k in ('prompt_tokens', 'completion_tokens')} and sum('usage' in x for x in e) == 1, e[-2:])
            e, done = s.events('/completion', prompt=texts, n_predict=12, temperature=0, ignore_eos=True)
            check('several prompts as a stream', [''.join(x['content'] for x in e if x['index'] == k) for k in range(4)] == words and sum(x['stop'] for x in e) == 4, e[-3:])

            a = text(texts[0], n=2, best_of=6, temperature=1.5, seed=1)
            each = [text(texts[0], temperature=1.5, seed=1 + k, logprobs=0 + 1)['choices'][0] for k in range(6)]
            each.sort(key=lambda c: -np.mean([t['logprob'] for t in c['logprobs']['content']]))
            check('the best of six', [c['text'] for c in a['choices']] == [c['text'] for c in each[:2]] and a['choices'][0]['logprobs'] is None
                  and [c['index'] for c in a['choices']] == [0, 1] and a['usage']['completion_tokens'] == 72, (a, each))

            a = text(texts[0], echo=True)
            check('the prompt in the answer', a['choices'][0]['text'] == texts[0] + words[0], a)
            e, done = s.events('/v1/completions', prompt=texts[:2], echo=True, max_tokens=12, temperature=0, ignore_eos=True)
            check('... in a stream', [''.join(x['choices'][0]['text'] for x in e if x['choices'][0]['index'] == k) for k in (0, 1)] == [t + w for t, w in zip(texts[:2], words)], e[:3])
            a = text(long, echo=True, logprobs=2, max_tokens=0)
            l = a['choices'][0]['logprobs']
            check('how likely the prompt is', a['usage']['completion_tokens'] == 0 and len(l['tokens']) == len(ids[2]) == len(l['token_logprobs']) == len(l['top_logprobs']) == len(l['text_offset'])
                  and l['token_logprobs'][0] is None and l['top_logprobs'][0] is None and all(x < 0 and len(t) <= 2 and x <= max(t.values()) + 1e-6 for x, t in zip(l['token_logprobs'][1:], l['top_logprobs'][1:])), a)
            check('... the places of its tokens', ''.join(l['tokens']).strip() == long and l['text_offset'] == [len(''.join(l['tokens'][:k])) for k in range(len(l['tokens']))], l['text_offset'][:9])
            for k in (1, 2, 5, 149):            # the same numbers as when it is asked after every token
                p = text(ids[2][:k], logprobs=400)['choices'][0]['logprobs']['content'][0]['top_logprobs']
                want = next((x['logprob'] for x in p if x['id'] == ids[2][k]), None)
                check(f'... as after {k} tokens', want is None or abs(want - l['token_logprobs'][k]) < 2e-3, (want, l['token_logprobs'][k]))
            a = text(texts[:2], n=2, echo=True, logprobs=1, max_tokens=3)
            check('... for several', len(a['choices']) == 4 and all(c['logprobs']['token_logprobs'][0] is None and c['logprobs']['tokens'][-3:] and
                  len(c['logprobs']['tokens']) == len(ids[k // 2]) + 3 for k, c in enumerate(a['choices'])), a)

            for more, what in (({'n': 3, 'best_of': 2}, 'less than n'), ({'best_of': 2, 'stream': True}, 'no stream'), ({'n': 0}, 'whole numbers'), ({'n': 'x'}, 'whole numbers'),
                               ({'n': 600, 'prompt': ['a', 'b']}, 'at most 1024'), ({'prompt': [texts[0], {'x': 1}]}, "'prompt' is missing"), ({'prompt': []}, "'prompt' is missing"),
                               ({'prompt': ['a', [100000000]]}, 'does not know')):
                status, a = s.post('/v1/completions', **{'prompt': 'w300', 'max_tokens': 2, **more})
                check(f'refused: {what}', status == 400 and what in a['error']['message'], (status, a))
            a = text([texts[0]] * 40, max_tokens=5)
            check('many prompts', len(a['choices']) == 40 and len({c['text'] for c in a['choices']}) == 1, a)
            # somebody goes away in the middle
            c = socket.create_connection(('127.0.0.1', s.port))
            body = json.dumps({'prompt': texts, 'n': 8, 'max_tokens': 3000, 'ignore_eos': True, 'stream': True}).encode()
            c.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
            c.recv(2000)
            c.close()
            t = time.time()
            check('after a hang-up', text(texts[0])['choices'][0]['text'] == words[0] and time.time() - t < 6, time.time() - t)
        finally:
            check('the program did not end', s.end(), s.log[-900:])


def tapes():
    """Streams that go on without their reader, orders for a reply that is being written, news about models."""
    folder = WORK / 'tapes'
    folder.mkdir()
    (folder / 'one.gguf').write_bytes(models.model(3))
    (folder / 'two.gguf').write_bytes(models.model(4))
    template = ("{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}"
                "{{ '<|im_start|>assistant\n<think>' + ('</think>' if enable_thinking is defined and not enable_thinking else '') }}")
    (folder / 'thinks.gguf').write_bytes(models.model(1, more={'tokenizer.chat_template': template}))
    s = Server(folder, 'one', '-c', 16384, '-np', 4)

    def begin(path, body, name=None, wait=1):       # a stream, up to its first lines
        c = http.client.HTTPConnection('127.0.0.1', s.port, timeout=60)
        c.request('POST', path, json.dumps({**body, 'stream': True}), {'X-Conversation-ID': name} if name else {})
        r = c.getresponse()
        return c, r, b''.join(r.readline() for _ in range(wait))

    def lookup(*names):
        return s.post('/v1/streams/lookup', conversation_ids=list(names))[1]
    try:
        # the same bytes for the reader, for one who comes later, and for one who comes meanwhile
        body = {'messages': [{'role': 'user', 'content': 'w300 w301'}], 'max_tokens': 400, 'temperature': 0, 'ignore_eos': True}
        c, r, first = begin('/v1/chat/completions', body, 'talk 1::one', 3)
        late = s.ask('GET', '/v1/stream?conv_id=talk+1::one')
        all_of_it = first + r.read()
        check('a second reader', late[0] == 200 and late[1]['Content-Type'] == 'text/event-stream' and late[2] == all_of_it and all_of_it.endswith(b'data: [DONE]\n\n'), (late[2][-300:], all_of_it[-300:]))
        check('... from a place on', s.ask('GET', '/v1/stream?conv_id=talk%201::one&from=1000')[2] == all_of_it[1000:])
        a = lookup('talk 1', 'nobody', 'talk')
        check('lookup', len(a) == 1 and a[0]['conversation_id'] == 'talk 1::one' and a[0]['is_done'] and a[0]['total_bytes'] == len(all_of_it) and a[0]['completed_at'] >= a[0]['started_at'] > 1.7e9, a)
        # the reader goes away, the reply goes on
        for path, more in (('/v1/chat/completions', {}), ('/v1/completions', {'prompt': ['w300', 'w301 w302'], 'n': 2}), ('/v1/messages', {})):
            c, r, first = begin(path, {**body, **more}, 'talk 2')
            c.sock and c.sock.close()
            r.close()
            c.close()
            rest = s.ask('GET', '/v1/stream?conv_id=talk+2')
            check(f'it goes on without a reader: {path}', rest[0] == 200 and rest[2].startswith(first) and rest[2].count(b'data: ') > 300
                  and (b'message_stop' in rest[2] if 'messages' in path else rest[2].endswith(b'data: [DONE]\n\n')), (first, rest[2][-300:]))
        # nobody wants it any more
        c, r, first = begin('/v1/chat/completions', {**body, 'max_tokens': 14000}, 'talk 3')
        check('it is being written', lookup('talk 3')[0]['is_done'] is False)
        c.close(), r.close()
        check('the end', s.ask('DELETE', '/v1/stream?conv_id=talk+3')[0] == 204 and lookup('talk 3') == [])
        t = time.time()
        while any(x['is_processing'] for x in s.get('/slots')) and time.time() < t + 5:
            time.sleep(0.02)
        check('... is one for the reply too', time.time() - t < 2, time.time() - t)
        c, r, first = begin('/v1/chat/completions', {**body, 'max_tokens': 14000}, 'talk 4')
        c2, r2, first2 = begin('/v1/chat/completions', {**body, 'max_tokens': 9}, 'talk 4')
        check('a new reply ends the one before', len(r.read()) < 14000 * 100 and len(lookup('talk 4')) == 1)
        r2.read()
        for path, status, what in (('/v1/stream', 400, 'Missing conversation id'), ('/v1/stream?conv_id=nobody', 404, 'not found or expired'),
                                   ('/v1/stream?conv_id=talk+4&from=x', 400, "Invalid 'from'")):
            a = s.ask('GET', path)
            check(f'refused: {what}', a[0] == status and what in json.loads(a[2])['error']['message'], a)
        check('lookup without names', lookup() == [] and s.post('/v1/streams/lookup')[1] == [])
        for n in range(40):                 # more than are kept
            begin('/completion', {'prompt': 'w300', 'n_predict': 1}, f'many {n}')[1].read()
        check('the last ones are kept', len(lookup(*(f'many {n}' for n in range(40)))) == 32 and lookup('many 39') and not lookup('many 0'))

        # the thoughts end when somebody says so
        long = {**body, 'model': 'thinks'}
        for allowed in (True, False):
            # long enough that it is still being written when the order arrives, also on a busy computer
            c, r, first = begin('/v1/chat/completions', {**long, 'reasoning_control': allowed, 'max_tokens': 14000}, wait=9)
            name = json.loads(first.split(b'\n\n')[0][6:])['id']
            a = s.post('/v1/chat/completions/control', id=name, action='reasoning_end')[1]
            check('an order for a reply', a == {'success': True} if allowed else a == {'success': False, 'message': 'reasoning control not enabled for this completion'}, a)
            e = [json.loads(x[6:]) for x in (first + r.read()).split(b'\n\n') if x.startswith(b'data: {')]
            thoughts, answer = (sum(bool(x['choices'][0]['delta'].get(k)) for x in e) for k in ('reasoning_content', 'content'))
            check('... is followed', answer > 100 and thoughts < 12000 if allowed else thoughts > 200 and not answer, (thoughts, answer))
        a = s.post('/v1/chat/completions/control', id=name, action='reasoning_end')[1]
        check('... is too late', a == {'success': False, 'message': 'no active completion for this id'}, a)
        for more, what in (({}, 'missing completion id'), ({'id': 'x', 'action': 'dance'}, 'unknown control action')):
            status, a = s.post('/v1/chat/completions/control', **more)
            check(f'refused: {what}', status == 400 and a['error']['message'] == what, a)

        # the numbers of the tokens
        ask = {'prompt': 'w300', 'n_predict': 9, 'temperature': 0, 'ignore_eos': True}
        s.post('/models/load', model='one')
        a = s.post('/completion', return_tokens=True, **ask)[1]
        check('return_tokens', len(a['tokens']) == 9 and s.post('/detokenize', tokens=a['tokens'])[1]['content'].strip() == a['content'].strip() and s.post('/completion', **ask)[1]['tokens'] == [], a)
        check('... in a stream', [t for x in s.events('/completion', **ask)[0] for t in x['tokens']] == a['tokens'])

        # news about models
        c = http.client.HTTPConnection('127.0.0.1', s.port, timeout=20)
        c.request('GET', '/models/sse')
        r = c.getresponse()

        def event():
            line = r.readline()
            r.readline()
            return json.loads(line[6:])
        check('the model at the beginning', event() == {'model': 'one', 'event': 'model_status', 'data': {'status': 'loaded'}})
        s.post('/completion', **ask, model='two')
        got = [event()]
        while got[-1] != {'model': 'two', 'event': 'model_status', 'data': {'status': 'loaded'}} and len(got) < 5:
            got.append(event())
        check('another model', got[0] == {'model': 'one', 'event': 'model_status', 'data': {'status': 'unloaded'}} and len(got) < 5, got)
        s.ask('DELETE', '/models?model=one')
        check('one less', event() == {'model': '*', 'event': 'models_reload', 'data': {}})
        c.close()
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def options():
    """The options of llama.cpp: what is real does what it says, the rest does no harm."""
    folder = WORK / 'options'
    folder.mkdir()
    (folder / 'a.gguf').write_bytes(models.model(1))
    base = '-n', 20, '--temp', 0, '--ignore-eos'
    talk = lambda *more, text='w300 w301': run(folder, 'run', 'a', '-p', text, *base, *more)
    code, plain, err = talk()
    check('a reply', code == 0 and len(plain) > 20, (code, plain, err))

    # nothing changes
    code, out, err = talk('--flash-attn', 'on', '--numa', 'distribute', '--prio', 2, '-tb', 4, '--poll', 0, '--mlock', '--no-mmap',
                          '--log-colors', 'off', '--log-prefix', '--no-log-timestamps', '--fit', 'off', '-ctk', 'f16', '-ctv', 'bf16', '-v', '--context-shift')
    check('options that change nothing here', code == 0 and out == plain, (code, out, plain, err))
    for args, note in ((('-ctk', 'q8_0'), 'the cache has no type q8_0'), (('--grp-attn-n', 4), 'is not there'),
                       (('--split-mode', 'row'), 'only --split-mode layer')):
        code, out, err = talk(*args)
        check(f'one line about {args[0]}', code == 0 and out == plain and err.count(note) == 1, (code, out, err))
    for wrong, right in (('--tempp', '--temp'), ('--contxt-shift', '--context-shift'), ('--logit-bais', '--logit-bias')):
        code, out, err = talk(wrong, 1)
        check(f'{wrong} is not known', code == 1 and f'Did you mean {right}?' in err, (code, out, err))
    code, out, err = talk('--qqqqqqqqqq')
    check('nothing is like that', code == 1 and 'Did you mean' not in err, (code, out, err))

    # samplers
    for args in (('--samplers', 'top_k;top_p;temperature'), ('--sampling-seq', 'kpt')):
        code, out, err = talk(*args)
        check(f'greedy with {args[0]}', code == 0 and out == plain, (code, out, plain, err))
    hot = '--temp', 3, '--seed', 7
    by = lambda *a: talk(*hot, *a)[1]
    check('the letters say the same as the names', by('--sampling-seq', 'kmt') == by('--samplers', 'top_k;min_p;temperature'))
    check('top-k 1 in the chain is greedy', by('--sampling-seq', 'kt', '--top-k', 1) == plain, (by('--sampling-seq', 'kt', '--top-k', 1), plain))
    check('without top-k in the chain it has no effect', by('--sampling-seq', 't', '--top-k', 1) != plain)
    code, out, err = talk('--samplers', 'top_k;nothing;temperature')
    check('a sampler that is not there', code == 0 and out == plain and 'there is no sampler' in err, (code, out, err))

    # --keep and --context-shift: a reply that is longer than the context
    long = '-n', 300, '--temp', 0, '--ignore-eos', '-c', 128
    code, out, err = run(folder, 'run', 'a', '-p', 'w300 w301', *long)
    code2, out2, err2 = run(folder, 'run', 'a', '-p', 'w300 w301', *long, '--context-shift')
    words = lambda t: len(re.findall('w[0-9]+', t))
    check('a full context ends the reply', code == 0 and words(out) < 130, (code, words(out), err))
    check('--context-shift goes on', code2 == 0 and out2.startswith(out[:-1]) and '300 written' in err2, (code2, words(out2), err2))
    code3, out3, err3 = run(folder, 'run', 'a', '-p', 'w300 w301', *long, '--context-shift', '--keep', -1)
    check('--keep -1 keeps all', code3 == 0 and out3 == out, (code3, words(out3), err3))
    code3, out3, err3 = run(folder, 'run', 'a', '-p', 'w300 w301', *long, '--context-shift', '--keep', 40)
    check('--keep 40', code3 == 0 and '300 written' in err3 and out3 != out2, (code3, words(out3), err3))

    # --override-kv and RoPE
    code, out, err = talk('--override-kv', 'llama.rope.freq_base=float:500')
    check('--override-kv changes the model', code == 0 and out != plain, (code, out, err))
    code2, out2, err2 = talk('--rope-freq-base', 500)
    check('--rope-freq-base is the same', code2 == 0 and out2 == out, (out2, out, err2))
    a, b = talk('--rope-scale', 4)[1], talk('--rope-freq-scale', 0.25)[1]
    check('--rope-scale N is --rope-freq-scale 1/N', a == b != plain, (a, b))
    check('--rope-scaling linear without a factor', talk('--rope-scaling', 'linear')[1] == plain)
    code, out, err = talk('--override-kv', 'llama.rope.freq_base')
    check('--override-kv without a value', code == 1 and '--override-kv needs' in err, (code, out, err))

    # the log
    log = folder / 'log.txt'
    code, out, err = talk('--log-file', log)
    check('--log-file', code == 0 and out == plain and '20 written' in err and '20 written' in log.read_text(), (out, err))
    code, out, err = talk('--log-disable')
    check('--log-disable', code == 0 and out == plain and err == '', (out, err))
    code, out, err = run(folder, 'run', 'nothing-here', '-p', 'x', '--log-disable')
    check('an error is still said', code == 1 and err != '', (code, out, err))

    # the server
    (folder / 'keys').write_text('# comment\none\ntwo\n\n')
    s = Server(folder, 'a', '-c', 128, '-np', 1, '--api-key-file', folder / 'keys', '--context-shift',
               '--cors-origins', 'http://a.example,http://b.example', '--cors-methods', 'GET,POST', '--cors-headers', 'X-Mine',
               '--cors-credentials')
    key = {'Authorization': 'Bearer two'}
    ask = lambda body, headers=key: s.ask('POST', '/completion', body, headers)
    try:
        check('--api-key-file', ask({'prompt': 'w300', 'n_predict': 2}, {})[0] == 401
              and ask({'prompt': 'w300', 'n_predict': 2}, {'Authorization': 'Bearer # comment'})[0] == 401
              and ask({'prompt': 'w300', 'n_predict': 2}, {'Authorization': 'Bearer one'})[0] == 200
              and ask({'prompt': 'w300', 'n_predict': 2})[0] == 200)
        status, h, d = ask({'prompt': 'w300', 'n_predict': 2}, {**key, 'Origin': 'http://b.example'})
        check('--cors-origins: listed', status == 200 and h.get('Access-Control-Allow-Origin') == 'http://b.example'
              and h.get('Access-Control-Allow-Credentials') == 'true', (status, h))
        check('--cors-origins: not listed', ask({'prompt': 'w300'}, {**key, 'Origin': 'http://c.example'})[0] == 403)
        o = s.raw(b'OPTIONS /completion HTTP/1.1\r\nHost: localhost\r\nOrigin: http://a.example\r\n'
                  b'Access-Control-Request-Headers: content-type\r\n\r\n')
        check('--cors-methods and --cors-headers', b'Access-Control-Allow-Methods: GET,POST\r\n' in o
              and b'Access-Control-Allow-Headers: X-Mine\r\n' in o, o)
        body = {'prompt': 'w300 w301', 'n_predict': 300, 'temperature': 0, 'ignore_eos': True}
        d = json.loads(ask(body)[2])
        check('a reply longer than the context, from the server', d.get('tokens_predicted') == 300, str(d)[:400])

        short = dict(body, n_predict=20)
        first = json.loads(ask(short)[2])['content']
        words = json.loads(s.ask('POST', '/tokenize', {'content': first}, key)[2])['tokens']
        banned = words[2]
        piece = json.loads(s.ask('POST', '/detokenize', {'tokens': [banned]}, key)[2])['content'].strip()
        for form in ([[banned, False]], {str(banned): -1000}):
            other = json.loads(ask(dict(short, logit_bias=form))[2])['content']
            check(f'logit_bias of a request as a {type(form).__name__}', other != first and piece not in re.findall('w[0-9]+', other), (first, piece, other))
        check('... for that request only', json.loads(ask(short)[2])['content'] == first)
        named = json.loads(ask(dict(short, temperature=3, seed=7, top_k=1, samplers=['top_k', 'temperature']))[2])['content']
        check('samplers of a request', named == first, (named, first))
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    code, out, err = talk('--logit-bias', f'{banned}-inf')
    check('--logit-bias', code == 0 and piece not in re.findall('w[0-9]+', out), (banned, piece, out, plain))
    s = Server(folder, 'a', '-c', 512, '--logit-bias', f'{banned}-inf')
    try:
        short = {'prompt': 'w300 w301', 'n_predict': 20, 'temperature': 0, 'ignore_eos': True}
        check('--logit-bias in the server', piece not in re.findall('w[0-9]+', s.post('/completion', **short)[1]['content']))
        check('a request can take it away', s.post('/completion', **short, logit_bias=[])[1]['content'] == first)
        status, d = s.post('/completion', **dict(short, temperature=1, seed=3, dynatemp_range=0.5, top_p=1, top_n_sigma=1))
        check('a dynamic temperature with tokens banned', status == 200 and len(set(re.findall('w[0-9]+', d['content']))) > 1
              and piece not in re.findall('w[0-9]+', d['content']), d.get('content'))
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def moved():
    """--cache-reuse: text has gone from the front of a prompt, or from its middle; what follows moves down in the
    cache and is not read again.  With one layer the reply is the same as when all of it is read; with more layers it
    is only near (the later layers have seen the text that is gone), as with llama.cpp."""
    folder = WORK / 'moved'
    folder.mkdir()
    (folder / 'a.gguf').write_bytes(models.model(1, layers=1))
    words = [f'w{300 + i * 7 % 390}' for i in range(120)]
    asks = [words, words[9:], words[9:40] + words[47:], words[9:40] + words[47:] + words[:12], words[60:]]
    for kv, seats in (('f32', 1), ('bf16', 1), ('f32', 4)):
        replies, counts = {}, {}
        for reuse in (0, 8):
            s = Server(folder, 'a', '-c', 2048, '-np', seats, '--kv', kv, '--cache-reuse', reuse)
            try:
                got = [s.post('/completion', prompt=' '.join(p), n_predict=16, temperature=0, ignore_eos=True)[1] for p in asks]
                replies[reuse] = [x['content'] for x in got]
                counts[reuse] = [x['timings']['cache_n'] for x in got]
            finally:
                check('the program did not end', s.end(), s.log[-900:])
        if '--gpu' in sys.argv:         # a cache on a graphics processor is not moved, all is read again
            check(f'... with a graphics processor ({kv}, {seats})', replies[8] == replies[0], (replies, counts))
            continue
        if seats > 1:                   # which seat takes a request is not ours to say
            check('... also with several seats', replies[8] == replies[0], (replies, counts))
            continue
        check(f'moved text is not read again ({kv})', counts[0][1] < 3 and counts[8][1] > 100 and counts[8][2] > 100
              and counts[8][4] > 40, counts)
        if kv == 'f32':
            check('... and the replies are the same', replies[8] == replies[0], (replies, counts))
        else:
            check('... and the replies are nearly the same', sum(a == b for a, b in zip(replies[8], replies[0])) >= 4, replies)
    s = Server(folder, 'a', '-c', 2048, '-np', 1, '--cache-reuse', 500)
    try:
        s.post('/completion', prompt=' '.join(words), n_predict=1)
        d = s.post('/completion', prompt=' '.join(words[9:]), n_predict=1)[1]
        check('pieces that are too short are read again', d['timings']['cache_n'] < 3, d['timings'])
        d = s.post('/completion', prompt=' '.join(words[18:]), n_predict=1, n_cache_reuse=20)[1]
        check('a request says its own length', '--gpu' in sys.argv or d['timings']['cache_n'] > 90, d['timings'])
    finally:
        check('the program did not end', s.end(), s.log[-900:])


class Other(http.server.BaseHTTPRequestHandler):
    """A server as vLLM or llama-server answers: the reply in chunks, the numbers of tokens at its end."""
    protocol_version = 'HTTP/1.1'
    seen = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}' if self.path == '/health' else b'{"data":[{"id":"the/other model","max_model_len":4096}]}'
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Other.seen.append(asked)
        if asked['max_tokens'] == 3:
            body = b'{"error":"I do not write three"}'
            self.send_response(400)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

        def send(data):
            data = data.encode()
            for part in (data[:7], data[7:]):               # a line that comes in two chunks
                if part:
                    self.wfile.write(b'%x\r\n%s\r\n' % (len(part), part))
        time.sleep(0.05)
        for i in range(5):
            send('data: {"choices":[{"text":"x"}]}\n\n')
            self.wfile.flush()
            time.sleep(0.02)
        send('data: {"choices":[],"usage":{"prompt_tokens":%d,"completion_tokens":9}}\n\n' % len(asked['prompt']))
        send('data: [DONE]\n\n')
        self.wfile.write(b'0\r\n\r\n')


def load():
    """freedom bench --serve: the server under many requests, ours in the same program or one that runs."""
    folder = WORK / 'load'
    folder.mkdir()
    (folder / 'a.gguf').write_bytes(models.model(1))

    def bench(*args):
        code, out, err = run(folder, 'bench', *args, '-o', 'jsonl', timeout=200)
        return code, [json.loads(x) for x in out.splitlines() if x.startswith('{')], out + err

    def right(rows, clients, requests, written):
        return ([x['clients'] for x in rows] == clients and all(x['failed'] == 0 and x['requests'] == n
                and abs(x['output_tokens_per_s'] * x['seconds'] - n * written) < 1 + n * written * 0.02 + x['output_tokens_per_s'] * 0.0006 and x['requests_per_s'] > 0
                and 0 < x['ttft_ms_p50'] <= x['ttft_ms_p99'] and x['itl_ms_p50'] <= x['itl_ms_p99']
                for x, n in zip(rows, requests)))

    code, rows, all_ = bench('a', '--serve', 'own', '--clients', '1,3,12', '-p', 20, '-n', 8, '-c', 2048)
    check('bench --serve own', code == 0 and right(rows, [1, 3, 12], [8, 8, 24], 8), (code, rows, all_[-900:]))
    s = Server(folder, 'a', '-c', 2048, '--api-key', 'secret,other')
    try:
        url = f'http://localhost:{s.port}'
        code, rows, all_ = bench('--serve', url, '--api-key', 'secret', '--clients', 2, '-p', 30, '-n', 6, '--requests', 5)
        check('bench --serve URL, with a key', code == 0 and right(rows, [2], [5], 6), (code, rows, all_[-900:]))
        code, rows, all_ = bench('--serve', url, '--clients', 2, '-p', 30, '-n', 6)
        check('... without the key', code == 1 and 'refuses' in all_ and not rows, (code, rows, all_[-900:]))
    finally:
        check('the program did not end', s.end(), s.log[-900:])

    other = Quiet(('127.0.0.1', 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        url = f'http://127.0.0.1:{other.server_port}/'
        code, rows, all_ = bench('--serve', url, '--clients', '1,4', '-p', 10, '-n', 9)
        check('bench --serve, a reply in chunks', code == 0 and right(rows, [1, 4], [8, 8], 9) and rows[0]['model'] == 'the/other model'
              and 15 < rows[0]['itl_ms_p50'] < 200 and rows[0]['ttft_ms_p50'] > 40, (code, rows, all_[-900:]))
        asked = Other.seen[-1]
        check('... what it was asked', asked['model'] == 'the/other model' and len(asked['prompt']) == 10 and asked['ignore_eos'] is True
              and len({tuple(x['prompt']) for x in Other.seen[-8:]}) == 8, asked)
        code, rows, all_ = bench('--serve', url, '--clients', 1, '-p', 4, '-n', 3)
        check('... and what it refuses is said', code == 1 and 'I do not write three' in all_, (code, rows, all_[-900:]))
    finally:
        other.shutdown()
    for args in (('--serve', 'http://example.com:80'), ('--serve', 'own')):
        code, out, err = run(folder, 'bench', *args)
        check(f'bench {args[1]} without what it needs', code == 1 and err.startswith('error'), (code, out, err))


COUNTS = ('timings', 'id_slot', 'tokens_cached', 'created', 'id', 'generation_settings', 'prompt_tokens_details')


def heart(a):
    if isinstance(a, dict):
        return {k: heart(v) for k, v in a.items() if k not in COUNTS}
    return [heart(x) for x in a] if isinstance(a, list) else a


def same(a, b):                             # the last digits depend on how many tokens are calculated together
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-2
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def differ(a, b):
    if not isinstance(a, dict):
        return a
    return {k: [(i, x, y) for i, (x, y) in enumerate(zip(a.get(k), b.get(k))) if x != y][:2] if isinstance(a.get(k), (list, str)) and isinstance(b.get(k), (list, str))
            and len(a[k]) == len(b[k]) else (a.get(k), b.get(k)) for k in {*a, *b} if a.get(k) != b.get(k)}


def adapters():
    """LoRA: a reply is that of a model whose weights have the changes in them; every request says how much of each adapter it wants."""
    folder = WORK / 'adapters'
    folder.mkdir()
    size = {'layers': 3}
    mixes = {'none': (0, 0), 'one': (1, 0), 'two': (0, 1), 'both': (1, 0.5), 'against': (-0.7, 2)}
    (folder / 'plain.gguf').write_bytes(models.model(3, **size))
    (folder / 'small.gguf').write_bytes(models.model(4))
    (folder / 'first.lora').write_bytes(models.adapter(21, **size))
    (folder / 'second.lora').write_bytes(models.adapter(22, drop=['output.weight.lora_a', 'output.weight.lora_b'], **size))
    loras = [str(folder / 'first.lora'), str(folder / 'second.lora')]
    text = ' '.join(f'w{300 + i % 13}' for i in range(40))
    think = {'chat_template_kwargs': {'enable_thinking': False}}
    asks = [('/completion', {'prompt': text, 'n_predict': 40, 'temperature': 0, 'ignore_eos': True, 'n_probs': 2}),
            ('/completion', {'prompt': text[:77], 'n_predict': 30, 'temperature': 0.7, 'seed': 3, 'ignore_eos': True}),
            ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 20, 'temperature': 0, 'n': 2, **think})]
    want, vectors = {}, {}
    for name, (a, b) in mixes.items():
        (folder / 'mixed.gguf').write_bytes(models.model(3, changed=[(21, a), (22, b)], without={22: 'output.weight'}, **size))
        s = Server(folder, 'mixed', '-c', 1024, '-np', 1, '--kv', 'f32', '--alias', 'plain')
        try:
            want[name] = [heart(s.post(p, **x)[1]) for p, x in asks]
            vectors[name] = s.post('/embeddings', content=text)[1]
        finally:
            s.end()
    check('they change something', len({json.dumps(x[0]['content']) for x in want.values()}) == len(mixes), [x[0]['content'][:60] for x in want.values()])

    def lora(name):
        return [{'id': i, 'scale': x} for i, x in enumerate(mixes[name]) if x]
    for more in ([], ['-md', 'small', '--draft-max', 4], ['--spec-type', 'ngram-cache', '-b', 20]):
        s = Server(folder, 'plain', '-c', 4096, '-np', 4, '--kv', 'f32', '--lora', loras[0], '--lora-scaled', loras[1] + ':0.5', '--slot-save-path', folder, *more)
        try:
            check('the list', [(x['id'], x['path'], x['scale'], x['task_name'], x['prompt_prefix']) for x in s.get('/lora-adapters')]
                  == [(0, loras[0], 1, 'task 21', ''), (1, loras[1], 0.5, 'task 22', '')], s.get('/lora-adapters'))
            work = [(name, k) for _ in range(2) for name in mixes for k in range(len(asks))]
            random.Random(5).shuffle(work)

            def one(item):
                name, k = item
                p, x = asks[k]
                a = heart(s.post(p, **x, **({} if name == 'both' else {'lora': lora(name)}))[1])
                check(f'adapters {name} {k}', same(a, want[name][k]), differ(a, want[name][k]))
            side_by_side(one, work)
            a = s.post(asks[0][0], **asks[0][1], lora=lora('against'))[1]
            check('settings of the reply', [(x['id'], round(x['scale'], 3)) for x in a['generation_settings']['lora']] == [(0, -0.7), (1, 2)], a['generation_settings'])
            check('vectors', same(s.post('/embeddings', content=text)[1], vectors['both']))
            for body in ([{'id': 5, 'scale': 1}], [{'id': -1, 'scale': 1}], [{'id': 0}], [{'scale': 1}], [3], [{'id': 0, 'scale': 'x'}], {'id': 0, 'scale': 1}):
                status, _, d = s.ask('POST', '/lora-adapters', body)
                check(f'bad list {body}', status == 400 and json.loads(d)['error'], d)
                check(f'bad list {body} in a request', s.post('/completion', prompt='w300', n_predict=1, lora=body)[0] == 400)
            check('nothing has changed', [x['scale'] for x in s.get('/lora-adapters')] == [1, 0.5])
            status, _, d = s.ask('POST', '/lora-adapters', lora('two'))
            check('others for all', status == 200 and json.loads(d) == {'success': True} and [x['scale'] for x in s.get('/lora-adapters')] == [0, 1], d)
            a = heart(s.post(asks[0][0], **asks[0][1])[1])
            check('they count at once', same(a, want['two'][0]), differ(a, want['two'][0]))
            check('for vectors too', same(s.post('/embeddings', content=text)[1], vectors['two']))
            # a file with a conversation knows with which adapters it was read
            slot = s.post(asks[0][0], **asks[0][1], lora=lora('one'))[1]['id_slot']
            check('saved', s.post(f'/slots/{slot}?action=save', filename='x.bin')[0] == 200)
            for name in ('none', 'one'):
                s.post(f'/slots/{slot}?action=erase')
                check('restored', s.post(f'/slots/{slot}?action=restore', filename='x.bin')[0] == 200)
                a = s.post(asks[0][0], **asks[0][1], lora=lora(name), id_slot=slot)[1]
                check(f'after it: {name}', same(heart(a), want[name][0]) and (a['timings']['cache_n'] > 50 or name == 'none'), a['timings'])
            # another model, for which the adapters are not made
            a = s.post('/completion', prompt='w300', n_predict=5, model='small', lora=lora('one'))
            check('another model', a[0] == 200 and b'without adapters' in bytes(s.log), a)
            a = heart(s.post(asks[0][0], **asks[0][1], model='plain', lora=lora('one'))[1])
            check('and back', same(a, want['one'][0]), differ(a, want['one'][0]))
        finally:
            check('the program did not end', s.end(), s.log[-900:])
    s = Server(folder, 'plain', '-c', 1024, '-np', 1, '--kv', 'f32', '--lora', ','.join(loras), '--lora-init-without-apply')
    try:
        a = heart(s.post(asks[0][0], **asks[0][1])[1])
        check('they wait', same(a, want['none'][0]) and [x['scale'] for x in s.get('/lora-adapters')] == [0, 0], a)
    finally:
        s.end()
    told = run(folder, 'run', 'mixed', '-p', text, '-n', 30, '--temp', 0)       # (the last of the mixes)
    for args in (['--lora-scaled', f'{loras[0]}:-0.7,{loras[1]}:2'], ['--lora-scaled', f'{loras[0]}:-0.7', '--lora-scaled', f'{loras[1]}:2.0']):
        code, got, err = run(folder, 'run', 'plain', '-p', text, '-n', 30, '--temp', 0, *args)
        check('in the terminal', code == 0 and got == told[1] and got.strip(), (got, told[1], err))
    good = models.adapter(21, **size)
    strange = models.np.zeros((4, 4), models.np.float32)
    for name, data, words in (('no file', None, ''), ('empty', b'', ''), ('cut', good[:3000], ''), ('cut2', good[:-900], ''), ('a model', models.model(1), 'no LoRA adapter'),
                              ('other kind', models.adapter(21, {'general.architecture': 'gemma'}, **size), 'another kind of model'),
                              ('other type', models.adapter(21, {'adapter.type': 'vera'}, **size), 'no LoRA adapter'),
                              ('from words', models.adapter(21, {'adapter.alora.invocation_tokens': [5, 6]}, **size), 'aLoRA'),
                              ('nothing', models.gguf({'general.type': 'adapter', 'adapter.type': 'lora', 'general.architecture': 'llama'}, {}), 'nothing in this adapter'),
                              ('no b', models.adapter(21, drop=['blk.1.attn_q.weight.lora_b'], **size), 'half of a pair'),
                              ('no a', models.adapter(21, drop=['blk.1.attn_q.weight.lora_a'], **size), 'half of a pair'),
                              ('more layers', models.adapter(21, layers=4), 'does not have'), ('other size', models.adapter(21, embd=32, layers=3), 'another size'),
                              ('other rank', models.adapter(21, extra={'blk.1.attn_q.weight.lora_a': strange}, **size), 'cannot be'),
                              ('unknown', models.adapter(21, extra={'blk.1.attn_q.weight': strange}, **size), 'not known'),
                              ('for a norm', models.adapter(21, extra={'blk.1.attn_norm.weight.lora_a': strange, 'blk.1.attn_norm.weight.lora_b': strange}, **size), 'another size')):
        if data is not None:
            (folder / 'bad.lora').write_bytes(data)
        code, _, err = run(folder, 'run', 'plain', '-p', 'w300', '-n', 2, '--lora', folder / ('bad.lora' if data is not None else 'nowhere.lora'))
        check('refused: ' + name, code == 1 and 'error' in err and words in err, (code, err))
    check('refused: no number', 'FILE:NUMBER' in run(folder, 'run', 'plain', '-p', 'w300', '-n', 2, '--lora-scaled', loras[0] + ':x')[2])


def memory(p):
    """Bytes of memory that the program has for itself."""
    if os.name != 'nt':
        for line in open(f'/proc/{p.pid}/status') if os.path.exists(f'/proc/{p.pid}/status') else []:
            if line.startswith('VmData:'):
                return int(line.split()[1]) * 1024
        return 0
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(str(i), ctypes.c_size_t) for i in range(9)]
    c = Counters(cb=ctypes.sizeof(Counters))
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(p._handle)), ctypes.byref(c), c.cb)
    return getattr(c, '8')              # PrivateUsage


def stress():
    """Many clients, some of them rude: broken and huge requests, random values, clients that leave or do not read.
    The program goes on, its answers stay the same and its memory does not grow."""
    folder = WORK / 'stress'
    folder.mkdir()
    (folder / 'a.gguf').write_bytes(models.model(1))
    s = Server(folder, 'a', '-c', 8192, '-np', 4, '--cache-ram', 8, '--kv', 'f32')
    ask = {'prompt': 'w300 w301 w302', 'n_predict': 12, 'temperature': 0, 'ignore_eos': True}
    head = b'POST /completion HTTP/1.1\r\nHost: localhost\r\n'

    def send(data, wait=True):
        with socket.create_connection(('127.0.0.1', s.port), timeout=30) as c:
            got = b''
            try:
                c.sendall(data)
                if not wait:
                    return got
                c.shutdown(socket.SHUT_WR)
                while piece := c.recv(65536):
                    got += piece
            except (ConnectionError, BrokenPipeError):
                pass
            return got

    def body(text, length=None):
        text = text if isinstance(text, bytes) else text.encode()
        return head + b'Content-Length: %d\r\n\r\n' % (len(text) if length is None else length) + text

    def value(rng, deep=0):
        kind = rng.randrange(12 if deep < 3 else 9)
        if kind < 9:
            return [None, True, False, rng.randrange(-3, 40), -2 ** 63, 2 ** 31, 1e308, rng.choice(['', 'w300', '\0', 'é' * 40, '{{', '<|im_end|>', 'root ::= "a"*', 'x' * 3000]), -0.5][kind]
        if kind == 9:
            return [value(rng, deep + 1) for _ in range(rng.randrange(4))]
        return {rng.choice(['id', 'scale', 'type', 'role', 'content', 'text', 'function', 'name', 'schema', 'image_url', 'include_usage']): value(rng, deep + 1) for _ in range(rng.randrange(4))}

    fields = ('prompt messages n_predict max_tokens temperature top_k top_p min_p seed n best_of echo stop stream logit_bias grammar json_schema samplers lora tools tool_choice '
              'response_format n_probs logprobs top_logprobs repeat_penalty dry_multiplier mirostat id_slot cache_prompt n_keep ignore_eos return_tokens stream_options '
              'chat_template_kwargs reasoning_format input model t_max_predict_ms n_discard timings_per_token post_sampling_probs speculative.n_max content tokens with_pieces documents query top_n').split()
    paths = ('/completion /v1/completions /v1/chat/completions /v1/messages /v1/responses /tokenize /detokenize /apply-template /embeddings /v1/rerank /infill /props /lora-adapters '
             '/slots/0?action=erase /v1/chat/completions/control /v1/streams/lookup /v1/messages/count_tokens').split()

    def rude(n):
        rng = random.Random(n)
        kind = n % 10
        if kind == 0:           # anything at all
            send(bytes(rng.randrange(256) for _ in range(rng.randrange(1, 400))) + b'\r\n\r\n' * rng.randrange(2))
        elif kind == 1:         # JSON that is cut, or changed somewhere
            t = bytearray(json.dumps({**ask, 'messages': [{'role': 'user', 'content': 'w300'}]}).encode())
            for _ in range(rng.randrange(1, 6)):
                t[rng.randrange(len(t))] = rng.choice(b'{}[]",:0e-\\u\x00\xff')
            send(body(bytes(t[:rng.randrange(len(t) // 2, len(t) + 1)])))
        elif kind == 2:         # very deep, very long
            send(body(rng.choice(['[' * 100000, '{"a":' * 50000, '{"prompt":' + '[' * 5000 + ']' * 5000 + '}', '{"prompt":"' + 'w300 ' * 100000 + '"}',
                                  '{"prompt":[' + '300,' * 100000 + '300]}', '{' + ','.join(f'"k{i}":1' for i in range(20000)) + '}'])))
        elif kind == 3:         # wrong lengths and pieces
            send(rng.choice([body('{}', 10 ** 18), body('{"prompt":"w300"}', 5), body('{"prompt":"w3', 500), head + b'Content-Length: -1\r\n\r\n{}',
                             head + b'Transfer-Encoding: chunked\r\n\r\nfffffff\r\nx', head + b'Transfer-Encoding: chunked\r\n\r\n2\r\n{}', head + b'Transfer-Encoding: chunked\r\n\r\nzz\r\n']))
        elif kind == 4:         # they go away without waiting
            send(body(json.dumps({**ask, 'n_predict': 300, 'stream': rng.random() < 0.5})), wait=False)
        else:                   # every field with every kind of value
            x = {rng.choice(fields): value(rng) for _ in range(rng.randrange(1, 5))}
            x.setdefault('n_predict', 3)
            x.setdefault('max_tokens', 3)
            if kind == 5:
                x['messages'] = [{'role': rng.choice(['user', 'system', 'assistant', 'tool', 'x']), 'content': value(rng)} for _ in range(rng.randrange(1, 4))]
            if kind == 6:
                x.setdefault('prompt', 'w300')
            got = s.ask('POST', rng.choice(paths), x)
            check(f'random request {n}', got[0] in (200, 400, 401, 404, 413, 500, 501), (x, got))

    try:
        want = s.post('/completion', **ask)[1]['content']
        long = json.dumps({'x': 'w' * 200000})
        lost = []
        for path in ('/slots/0?action=erase', '/v1/streams/lookup', '/nowhere') * 10:
            try:
                s.ask('POST', path, long)
            except (ConnectionError, http.client.HTTPException) as e:
                lost.append((path, e))
        check('answers to bodies that are not read', not lost, lost[:3])
        side_by_side(rude, range(300), 16)
        check('alive after the first', s.p.poll() is None and s.post('/completion', **ask)[1]['content'] == want, s.log[-900:])
        for start in (300, 900):        # (the second time all buffers have their sizes)
            before = memory(s.p)
            side_by_side(rude, range(start, start + 600), 16)
        grown = memory(s.p) - before
        if '-v' in sys.argv: print('memory', before >> 10, 'KB, grown', grown >> 10, 'KB')
        check('memory stays', grown < 24 << 20, f'{grown >> 20} MB more after 600 requests')

        # one who asks for much and reads nothing does not hold up the others
        slow = socket.socket()
        slow.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        slow.connect(('127.0.0.1', s.port))
        slow.sendall(body(json.dumps({**ask, 'n_predict': 4000, 'n_probs': 20, 'stream': True})))
        time.sleep(1)
        t = time.time()
        others = [s.post('/completion', **ask)[1]['content'] for _ in range(4)]
        check('beside one that does not read', others == [want] * 4 and time.time() - t < 20, (time.time() - t, others))
        slow.close()
        t = time.time()
        while any(x['is_processing'] for x in s.get('/slots')) and time.time() < t + 10:
            time.sleep(0.05)
        check('its reply ends when it is gone', not any(x['is_processing'] for x in s.get('/slots')), s.get('/slots'))

        # more connections than are served at once: the next one gets a 503, many more are hung up
        idle = [socket.create_connection(('127.0.0.1', s.port), timeout=10) for _ in range(230)]
        for c in idle:
            c.close()
        t = time.time()
        while time.time() < t + 10:
            try:
                after = s.post('/completion', **ask)[1]['content']
                break
            except (ConnectionError, http.client.HTTPException, KeyError):
                time.sleep(0.1)
        check('after very many connections', after == want, after)
        too_many(s)
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def too_many(s):
    """More connections than are served at once: the next one is told so."""
    idle = []
    try:
        for _ in range(200):
            idle.append(socket.create_connection(('127.0.0.1', s.port), timeout=30))
        status, h, d = s.ask('POST', '/completion', {'prompt': 'w300', 'n_predict': 1})
        check('one connection too many', status == 503 and json.loads(d)['error']['type'] == 'unavailable_error', (status, d[:200]))
    finally:
        for c in idle:
            c.close()
    for _ in range(100):
        time.sleep(0.1)
        if s.ask('GET', '/health')[0] == 200:
            break
    check('... and afterwards they are served again', s.post('/completion', prompt='w300', n_predict=1)[0] == 200)


def guesses():
    """Speculative decoding: the replies are the same as without, whoever guesses, and however bad the guesses are."""
    folder = WORK / 'guesses'
    folder.mkdir()
    big = models.model(3, embd=128, layers=3, context=4096)
    (folder / 'large.gguf').write_bytes(big)
    (folder / 'other.gguf').write_bytes(models.model(4))
    (folder / 'window.gguf').write_bytes(models.model(6))
    # one that repeats itself: every token has a favourite follower
    (folder / 'strange.gguf').write_bytes(models.model(3, more={'tokenizer.ggml.tokens': [f'x{i}' for i in range(models.WORDS)]}))
    text = ' '.join(f'w{300 + i % 13}' for i in range(60))
    think = {'chat_template_kwargs': {'enable_thinking': False}}
    asks = [('/completion', {'prompt': text, 'n_predict': 90, 'temperature': 0, 'ignore_eos': True, 'n_probs': 2}),
            ('/completion', {'prompt': 'w301', 'n_predict': 120, 'temperature': 0.3, 'seed': 5, 'ignore_eos': True, 'repeat_penalty': 1.3, 'repeat_last_n': 7}),
            ('/completion', {'prompt': text[:90], 'n_predict': 60, 'temperature': 1.2, 'seed': 6, 'ignore_eos': True, 'dry_multiplier': 0.7}),            # (mirostat has hard limits: the last digits of the scores can decide there)
            ('/completion', {'prompt': text, 'n_predict': 40, 'temperature': 0, 'grammar': 'root ::= ("w3" [0-9] [0-9] " "?)+'}),
            ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'max_tokens': 60, 'temperature': 0, 'n': 2, **think}),
            ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'w400'}], 'max_tokens': 80, 'temperature': 0, 'stop': ['w33', 'w41', 'w5'], **think}),
            ('/completion', {'prompt': [1] + [310, 311, 312] * 40, 'n_predict': 300, 'temperature': 0, 'ignore_eos': True})]
    s = Server(folder, 'large', '-c', 2048, '-np', 1)
    try:
        want = [heart(s.post(p, **b)[1]) for p, b in asks]
    finally:
        s.end()
    for args, good in ((['--spec-type', 'ngram-simple', '--spec-ngram-size-n', 3], None), (['--spec-type', 'ngram-map-k', '--spec-ngram-size-n', 2, '--spec-ngram-min-hits', 2, '-b', 16], None),
                       (['--spec-type', 'ngram-map-k4v', '--spec-ngram-size-n', 2, '--spec-ngram-size-m', 9], None), (['--spec-type', 'ngram-cache', '--draft-max', 7], None),
                       (['--spec-type', 'ngram-mod,ngram-cache', '--spec-ngram-mod-n-match', 4, '--spec-ngram-mod-n-min', 5], None),
                       (['-md', 'large', '--draft-max', 6], 0.99), (['-md', 'other', '--draft-max', 5, '--draft-p-min', 0.01], None),
                       (['-md', 'large', '--draft-max', 16, '--spec-type', 'ngram-simple,draft-simple', '--spec-ngram-size-n', 6], 0.3)):
        s = Server(folder, 'large', '-c', 8192, '-np', 4, *args)
        try:
            name = ' '.join(map(str, args[:2]))
            drafted = right = 0
            sure = [0, 0]                       # the same of the replies where the best token is always taken
            for turn in range(2):
                got = {}

                def one(k):
                    p, b = asks[k % len(asks)]
                    if k >= len(asks) and p == '/completion':
                        e, _ = s.events(p, **b)
                        got[k] = {**heart(e[-1]), 'content': ''.join(x['content'] for x in e), 'tokens': []}
                        if 'n_probs' in b:
                            got[k]['completion_probabilities'] = [y for x in e for y in x.get('completion_probabilities', [])]
                        a = e[-1]
                    else:
                        a = s.post(p, **b)[1]
                        got[k] = heart(a)
                    t = a.get('timings', {})
                    if k % len(asks) in (0, 4, 6):
                        sure[0] += t.get('draft_n_accepted', 0)
                        sure[1] += t.get('draft_n', 0)
                    return t
                times = []
                side_by_side(lambda k: times.append(one(k)), range(len(asks) * 2), 1 + 5 * turn)
                for k in range(len(asks) * 2):
                    check(f'{name}: reply {k} is the same, turn {turn}', same(heart(got.get(k)), want[k % len(asks)]), differ(got.get(k), want[k % len(asks)]))
                drafted += sum(t.get('draft_n', 0) for t in times)
                right += sum(t.get('draft_n_accepted', 0) for t in times)
            check(f'{name}: there were guesses', drafted > 50 and right <= drafted and (good is None or sure[0] / sure[1] > good), (right, drafted, sure))
            m = s.ask('GET', '/metrics')[2].decode()
            n = [float(re.search(rf'^llamacpp:spec_decode_num_{k}_tokens_total(?:\{{.*\}})? (\S+)', m, re.M)[1]) for k in ('draft', 'accepted')]
            check(f'{name}: they are counted', n[0] >= drafted and n[1] >= right and s.get('/slots')[0]['speculative'], (n, drafted, right))
            a = s.post('/completion', **asks[0][1], **{'speculative.n_max': 0, 'speculative.type': 'none'})[1]
            check(f'{name}: not for this request', same(heart(a), want[0]) and 'draft_n' not in a['timings'], a)
            if 'other' in args:                 # another large model: the small one goes with it, or does not fit
                a = s.post('/completion', prompt='w300', n_predict=30, temperature=0, model='window', ignore_eos=True)[1]
                check('with another model', a['timings'].get('draft_n', 0) > 5, a['timings'])
                status, a = s.post('/completion', prompt='x300', n_predict=30, temperature=0, model='strange', ignore_eos=True)
                check('it does not fit', status == 200 and 'draft_n' not in a['timings'] and b'not that of the large one' in bytes(s.log), a)
                check('and the first again', heart(s.post('/completion', model='large', **{**asks[0][1]})[1])['content'] == want[0]['content'])
        finally:
            check('the program did not end', s.end(), s.log[-900:])
    for args, words in ((('--spec-type', 'magic'), '--spec-type knows'), (('--spec-type', 'draft-simple'), 'needs a small model'), (('-md', 'nobody'), 'there is no model file'),
                        (('-md', 'strange'), 'not that of the large one')):
        code, _, err = run(folder, 'run', 'large', '-p', 'w300', '-n', 4, *args)
        check(f'refused: {words}', code == 1 and words in err, err)
    plain = run(folder, 'run', 'large', '-p', text, '-n', 60, '--temp', 0)[1]
    for args in (('-md', 'large'), ('--spec-type', 'ngram-cache')):
        code, out, err = run(folder, 'run', 'large', '-p', text, '-n', 60, '--temp', 0, *args)
        check('in the terminal', code == 0 and out == plain and 'guesses were right' in err, (out, plain, err))


def with_key():
    s = Server(WORK / 'files', 'a', '--api-key', 'one,two', '--host', '127.0.0.1')
    try:
        check('page without a key', s.ask('GET', '/')[0] == 200 and s.ask('GET', '/v1/models')[0] == 200)
        for headers, want in (({}, 401), ({'Authorization': 'Bearer three'}, 401), ({'Authorization': 'Bearer one'}, 200),
                              ({'Authorization': 'bearer two'}, 200), ({'X-Api-Key': 'two'}, 200), ({'X-Api-Key': 'one,two'}, 401),
                              ({'Authorization': 'Bearer '}, 401), ({'Authorization': 'Bearer one', 'Origin': 'http://example.com'}, 200)):
            got = s.ask('POST', '/tokenize', {'content': 'a'}, headers)[0]
            check(f'key {headers}', got == want, got)
    finally:
        check('the program did not end', s.end(), s.log[-900:])


def manager():
    folder = WORK / 'hub'
    shutil.rmtree(folder, ignore_errors=True)
    small = {n: models.model(n) for n in (3, 4)}
    Hub.repos['my/three'] = {'three-Q4_K_M.gguf': small[3]}
    Hub.repos['my/four'] = {'four-Q8_0.gguf': small[4]}
    Hub.repos['my/slow'] = {'slow-Q4_0.gguf': bytes(3000000)}
    Hub.repos['my/bad'] = {'bad-Q4_0.gguf': b'no model at all'}
    Hub.slow['slow-Q4_0.gguf'] = 0.02
    s = Server(folder)
    ask = {'messages': [{'role': 'user', 'content': 'w300'}], 'max_tokens': 5, 'temperature': 0}

    def until(what, seconds=20):
        end = time.time() + seconds
        while time.time() < end:
            state = s.get('/hub/state')
            if what(state):
                return state
            time.sleep(0.05)
        return state
    try:
        state = s.get('/hub/state')
        check('begins without a model', state['model'] is None and state['downloads'] == [] and s.get('/v1/models')['data'] == [], state)
        status, d = s.post('/v1/chat/completions', **ask)
        check('no model is loaded', status == 503 and d['error']['type'] == 'unavailable_error', d)
        picks = s.get('/hub/picks')['data']
        check('picks', len(picks) > 9 and all(p['size'] > 1e8 and p['model'].count('/') == 1 and not p['here'] for p in picks), picks)
        found = s.get('/hub/search?q=MY%2F')['data']
        check('search', [f['id'] for f in found] == ['my/three', 'my/four', 'my/slow', 'my/bad'] and found[0]['supported'], found)
        check('search without words', len(s.get('/hub/search')['data']) >= 4)
        files = s.get('/hub/files?repo=my/four')['data']
        check('files', files == [{'file': 'four-Q8_0.gguf', 'quant': 'Q8_0', 'parts': 1, 'size': len(small[4])}], files)
        status, h, d = s.ask('GET', '/hub/files?repo=my/nothing')
        check('files of nothing', status == 503 and b'no such model' in d, d)
        check('files of what?', s.ask('GET', '/hub/files?repo=a/b/c')[0] == 400 and s.ask('GET', '/hub/files')[0] == 400)

        check('download', s.post('/models', model='my/three') == (200, {'success': True}))
        s.post('/models', model='my/four')
        s.post('/models', model='my/slow')
        s.post('/models', model='my/slow')      # it is on its way already
        until(lambda x: any(d['id'] == 'my/slow:Q4_0' for d in x['downloads']))
        s.post('/models', model='my/slow')      # also after it got its whole name
        state = until(lambda x: [d['state'] for d in x['downloads']][:2] == ['done', 'done'] and x['downloads'][2]['done'] > 0)
        check('downloads side by side', [(d['id'], d['state']) for d in state['downloads']]
              == [('my/three:Q4_K_M', 'done'), ('my/four:Q8_0', 'done'), ('my/slow:Q4_0', 'downloading')]
              and 0 < state['downloads'][2]['done'] < state['downloads'][2]['total'] == 3000000, state['downloads'])
        m = s.get('/v1/models')['data']
        check('models', [(x['id'], x['status']['value']) for x in m]
              == [('my/four:Q8_0', 'unloaded'), ('my/three:Q4_K_M', 'unloaded'), ('my/slow:Q4_0', 'downloading')], m)
        check('stop a download', s.post('/models/unload', model='my/slow:Q4_0')[0] == 200)
        state = until(lambda x: x['downloads'][2]['state'] == 'stopped')
        check('stopped', state['downloads'][2]['state'] == 'stopped', state['downloads'])
        Hub.slow.clear()
        s.post('/models', model='my/slow')
        state = until(lambda x: all(d['state'] == 'done' for d in x['downloads']))
        ranges = [r for p, r, a in Hub.seen if p.startswith('/store/my/slow')]
        check('goes on later', state['downloads'][2]['state'] == 'done' and len(ranges) == 2 and ranges[1] and ranges[1] != 'bytes=0-', (state, ranges))
        s.post('/models', model='my/nothing')
        state = until(lambda x: any(d['state'] == 'failed' for d in x['downloads']))
        check('download of nothing', any('no such model' in d['error'] for d in state['downloads']), state['downloads'])
        check('download of what?', s.post('/models', model='strange name')[0] == 400 and s.post('/models')[0] == 400)

        # loading, by hand and by the name in a request
        check('load', s.post('/models/load', model='my/three:Q4_K_M') == (200, {'success': True}))
        three = s.post('/v1/chat/completions', **ask)[1]
        four = s.post('/v1/chat/completions', **ask, model='my/four')[1]
        check('another model by its name', three['choices'] != four['choices'] and s.get('/hub/state')['model']['id'] == 'my/four:Q8_0', (three, four))
        again = s.post('/v1/chat/completions', **ask, model='my/three:Q4_K_M')[1]
        check('and back', again['choices'] == three['choices'], (three, again))
        check('a name nobody knows', s.post('/v1/chat/completions', **ask, model='gpt-4')[1]['choices'] == three['choices'])
        check('load what?', s.post('/models/load', model='my/nothing')[0] == 404 and s.post('/models/load')[0] == 400)
        s.post('/models', model='my/bad')
        until(lambda x: any(d['id'] == 'my/bad:Q4_0' and d['state'] == 'done' for d in x['downloads']))
        status, d = s.post('/models/load', model='my/bad:Q4_0')
        state = s.get('/hub/state')
        check('load of a broken file', status == 500 and state['model']['state'] == 'failed' and state['model']['error'] == d['error']['message'], (d, state['model']))
        check('after that another one', s.post('/models/load', model='my/four')[0] == 200
              and s.post('/v1/chat/completions', **ask)[1]['choices'] == four['choices'])

        # switching while others ask
        def switch(n):
            name, want = [('my/four:Q8_0', four), ('my/three:Q4_K_M', three)][n % 2]
            got = s.post('/v1/chat/completions', **ask, model=name)[1]
            check(f'switching {n}', got.get('choices') == want['choices'], got)
        side_by_side(switch, range(16), 8)

        check('unload', s.post('/models/unload', model='my/four:Q8_0')[0] == 200 and s.get('/hub/state')['model'] is None)
        check('unloaded', s.post('/v1/chat/completions', **ask)[0] == 503)
        s.post('/models/load', model='my/three')
        check('delete the open one', s.ask('DELETE', '/models?model=my%2Fthree%3AQ4_K_M')[0] == 200 and not (folder / 'my/three').exists()
              and s.get('/hub/state')['model'] is None)
        check('delete nothing', s.ask('DELETE', '/models?model=my%2Fthree')[0] == 404 and s.ask('DELETE', '/models')[0] == 404)
        # one that is gone behind its back, and one that comes back
        check('load again', s.post('/models/load', model='my/four')[0] == 200)
    finally:
        check('the program did not end', s.end(), s.log[-900:])


if __name__ == '__main__':
    start = time.time()
    try:
        steps = {'downloads': downloads, 'terminal': terminal, 'interface': interface, 'apis': apis, 'vectors': vectors, 'extras': extras, 'turns': taking_turns, 'options': options, 'moved': moved, 'load': load, 'together': together, 'choices': choices, 'tapes': tapes, 'guesses': guesses, 'adapters': adapters, 'stress': stress, 'with_key': with_key, 'manager': manager}
        if {'interface', 'apis', 'with_key'} & set(sys.argv):
            terminal()
        for name, step in steps.items():
            chosen = [a for a in sys.argv if a in steps]
            if not chosen or name in chosen:
                t = time.time()
                try:
                    step()
                except Exception as e:
                    __import__('traceback').print_exc()
                    check(name, False, repr(e))
                print(f'{name}: {time.time() - t:.1f} s', flush=True)
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    print('all good' if not failed else f'{failed} checks failed')
    sys.exit(bool(failed))
