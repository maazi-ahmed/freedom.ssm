"""Checks downloads, the server and its interface with small random models.  Hugging Face is
played by this script, so nothing of it uses the internet.

    python server.py [PROGRAM]
"""
import hashlib
import http.client
import http.server
import json
import math
import os
import re
import shutil
import socket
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

    code, out, err = run(folder, 'bench', 'a', '--read', 64, '-n', 8)
    check('bench', code == 0 and '64 tokens read' in err and '8 written' in err, (code, out, err))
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

    def raw(self, data, *pieces, wait=0.0):
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as c:
            for piece in (data, *pieces):
                c.sendall(piece)
                time.sleep(wait)
            got = b''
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
                           'several': '{"messages":[{"role":"user","content":"a"}],"n":2}',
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
        s.chat([{'role': 'user', 'content': 'w555 something else'}], max_tokens=3)
        status, u = s.chat(more, max_tokens=5, temperature=0)
        check('the cache changes nothing', u['choices'] == t['choices'] and u['timings']['cache_n'] < 20, (u, t))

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

        for body in ({}, {'prompt': []}, {'prompt': ['a', 'b'], 'n': 2}, {'prompt': [99999]}, {'prompt': [[1], [2]]}):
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
        steps = {'downloads': downloads, 'terminal': terminal, 'interface': interface, 'with_key': with_key, 'manager': manager}
        if 'interface' in sys.argv or 'with_key' in sys.argv:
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
