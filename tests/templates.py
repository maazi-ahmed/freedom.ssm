"""Chat templates: does the program write the same text as jinja2?

    python tests/templates.py FOLDER_OR_FILE ... [--show N] [--only TEXT]

Every template is filled with many conversations (system messages, several turns, content in
parts, tools, tool calls, reasoning ...) by the program and by jinja2 with the settings that
Hugging Face uses.  Python with jinja2 is needed for this test only, never for the program.
"""
import argparse, concurrent.futures, copy, json, os, subprocess, sys, tempfile
from datetime import datetime
import jinja2, jinja2.ext, jinja2.nodes, jinja2.sandbox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'bin', 'freedom.exe' if os.name == 'nt' else 'freedom')


class Generation(jinja2.ext.Extension):
    """{% generation %} marks what the model wrote; it changes nothing in the text."""
    tags = {'generation'}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method('_body'), [], [], body).set_lineno(line)

    def _body(self, caller):
        return caller()


def environment():
    # not the immutable one: some templates use list.append, and the program allows that
    env = jinja2.sandbox.SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                              extensions=[Generation, jinja2.ext.loopcontrols])

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env.filters['tojson'] = tojson
    env.filters['from_json'] = json.loads
    env.globals['raise_exception'] = raise_exception
    env.globals['strftime_now'] = lambda f: datetime.now().strftime(f)
    return env


TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Weather of a "place" <now>',
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string', 'description': "The city's name, like Zürich"},
            'days': {'type': 'integer', 'description': 'How many', 'default': 1, 'minimum': 0.5},
            'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']},
            'more': {'type': 'array', 'items': {'type': 'string'}},
            'deep': {'type': 'object', 'properties': {'x': {'type': ['string', 'null']}}, 'required': ['x']}},
            'required': ['city']}}},
    {'type': 'function', 'function': {'name': 'now', 'description': '', 'parameters': {'type': 'object', 'properties': {}}}},
]


def call(name, arguments, number):
    return {'id': f'call_{number:05d}', 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def conversations():
    system = {'role': 'system', 'content': 'You are brief. Answer in ﻿English.\n'}
    hello = {'role': 'user', 'content': 'Hello! What is 2+2?'}
    four = {'role': 'assistant', 'content': 'It is **4**.'}
    odd = {'role': 'user', 'content': '  Say "hi" & \'bye\' <b>now</b>\\n\n\n\ttab, é, 漢字, 😀, {{ x }} {% y %}  '}
    thought = {'role': 'assistant', 'content': '<think>\nEasy.\nReally.\n</think>\n\nIt is 4.'}
    reason = {'role': 'assistant', 'content': 'It is 4.', 'reasoning_content': 'Two and two.\n'}
    parts = {'role': 'user', 'content': [{'type': 'text', 'text': 'First part.'}, {'type': 'text', 'text': ' Second one.'}]}
    ask = {'role': 'user', 'content': 'How is the weather in Paris?'}
    use = {'role': 'assistant', 'content': '', 'tool_calls': [call('get_weather', {'city': 'Paris', 'days': 2, 'deep': {'x': None}, 'more': ['a', 'b'], 'ok': True}, 1)]}
    use_none = {'role': 'assistant', 'content': None, 'tool_calls': [call('get_weather', {'city': 'Paris'}, 1)]}
    use_text = {'role': 'assistant', 'content': 'Let me look.', 'tool_calls': [call('get_weather', '{"city": "Paris"}', 1)]}
    use_two = {'role': 'assistant', 'content': 'Both.', 'reasoning_content': 'I need two.', 'tool_calls': [
        call('get_weather', {'city': 'Paris'}, 1), call('get_weather', {'city': 'Rome "x"'}, 2)]}
    result = {'role': 'tool', 'name': 'get_weather', 'tool_call_id': 'call_00001', 'content': '{"temp": 21.5}'}
    result2 = {'role': 'tool', 'name': 'get_weather', 'tool_call_id': 'call_00002', 'content': 'warm'}
    thanks = {'role': 'user', 'content': 'Thanks!'}
    done = {'role': 'assistant', 'content': 'It is 21.5 degrees.'}

    def talk(*messages, **more):
        return {'messages': list(messages), 'add_generation_prompt': True, **more}

    yield 'user', talk(hello)
    yield 'system', talk(system, hello)
    yield 'turns', talk(system, hello, four, odd)
    yield 'no system', talk(hello, four, odd, thought, hello)
    yield 'finished', talk(system, hello, four, add_generation_prompt=False)
    yield 'last is user', talk(system, hello, add_generation_prompt=False)
    yield 'reasoning', talk(hello, reason, thanks)
    yield 'reasoning last', talk(hello, reason, add_generation_prompt=False)
    yield 'thinking on', talk(system, hello, enable_thinking=True)
    yield 'thinking off', talk(system, hello, enable_thinking=False)
    yield 'thinking off turns', talk(hello, thought, odd, enable_thinking=False)
    yield 'effort', talk(hello, reasoning_effort='high')
    yield 'parts', talk(parts)
    yield 'parts turns', talk({'role': 'system', 'content': [{'type': 'text', 'text': 'Be kind.'}]}, parts,
                              {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Yes.'}]}, hello)
    yield 'developer', talk({'role': 'developer', 'content': 'Be exact.'}, hello)
    yield 'tools', talk(ask, tools=TOOLS)
    yield 'tools system', talk(system, ask, tools=TOOLS)
    yield 'tools none', talk(system, ask, tools=None)
    yield 'tools empty', talk(system, ask, tools=[])
    yield 'call', talk(ask, use, result, tools=TOOLS)
    yield 'call none', talk(system, ask, use_none, result, tools=TOOLS)
    yield 'call text', talk(system, ask, use_text, result, done, thanks, tools=TOOLS)
    yield 'call two', talk(system, ask, use_two, result, result2, tools=TOOLS)
    yield 'call end', talk(ask, use, result, done, tools=TOOLS, add_generation_prompt=False)
    yield 'call last', talk(ask, use, tools=TOOLS, add_generation_prompt=False)
    yield 'call no tools', talk(ask, use, result)
    yield 'call thinking off', talk(system, ask, use_two, result, result2, done, thanks, tools=TOOLS, enable_thinking=False)
    yield 'user twice', talk(hello, thanks)
    yield 'empty', talk({'role': 'user', 'content': ''})


def check(job):
    path, bos, eos, folder, number, names, contexts = job
    source = open(path, encoding='utf-8', newline='').read()
    contexts = copy.deepcopy(contexts)
    for c in contexts:
        c['bos_token'], c['eos_token'] = bos, eos
    data = os.path.join(folder, f'{number}.json')
    with open(data, 'w', encoding='utf-8', newline='') as f:
        json.dump(contexts, f, ensure_ascii=False)
    run = subprocess.run([EXE, '--render', data, '--chat-template-file', path], capture_output=True)
    ours = run.stdout.decode('utf-8', 'replace').split('\0')[:-1]
    try:
        template = environment().from_string(source.replace('\r\n', '\n'))
    except Exception as e:
        return path, [('all', 'parse error', repr(e), (ours or ['?'])[0])]
    if len(ours) != len(contexts):
        return path, [('all', 'no answer', f'{len(contexts)} texts', f'{len(ours)}, exit {run.returncode}, {run.stderr[:300]}')]
    result = []
    for name, context, our in zip(names, contexts, ours):
        try:
            their = template.render(**copy.deepcopy(context))
        except Exception as e:
            kind = 'both fail' if our.startswith('\1') else 'only they fail'
            result.append((name, kind, repr(e), our))
            continue
        if our == their:
            result.append((name, 'same', '', ''))
        elif our.startswith('\1'):
            result.append((name, 'only we fail', their, our))
        else:
            result.append((name, 'different', their, our))
    return path, result


def first_difference(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f'{a[max(0, n-60):n+60]!r}\n        {b[max(0, n-60):n+60]!r}'


def main():
    args = argparse.ArgumentParser()
    args.add_argument('files', nargs='+')
    args.add_argument('--show', type=int, default=8)
    args.add_argument('--only', default='')
    args.add_argument('--kind', default='')
    args = args.parse_args()
    jobs, paths = [], []
    for name in args.files:
        if os.path.isdir(name):
            index = {}
            if os.path.exists(os.path.join(name, 'index.json')):
                # number, architecture, repository, repositories with it, length, bos_token, eos_token
                for e in json.load(open(os.path.join(name, 'index.json'), encoding='utf-8')):
                    index[e[0]] = e
            for f in sorted(os.listdir(name)):
                if f.endswith('.jinja') and args.only in f:
                    e = index.get(int(f.split('_')[0]) if f[:3].isdigit() else -1, [None] * 7)
                    paths.append((os.path.join(name, f), e[5] or '<s>', e[6] or '</s>'))
        else:
            paths.append((name, '<s>', '</s>'))
    names, contexts = zip(*conversations())
    counts, shown = {}, 0
    with tempfile.TemporaryDirectory() as folder:
        for i, (path, bos, eos) in enumerate(paths):
            jobs.append((path, bos, eos, folder, i, names, contexts))
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for path, result in pool.map(check, jobs):
                for name, kind, their, our in result:
                    counts[kind] = counts.get(kind, 0) + 1
                    if kind in ('same', 'both fail') and not args.kind:
                        continue
                    if args.kind and kind != args.kind:
                        continue
                    if shown < args.show:
                        shown += 1
                        print(f'{os.path.basename(path)}: {name}: {kind}')
                        if kind == 'different':
                            print('       ', first_difference(their, our))
                        else:
                            print('       ', their[:200].replace('\n', '|'), '\n       ', our[:200].replace('\n', '|'))
    print(len(paths), 'templates,', len(names), 'conversations:', ', '.join(f'{v} {k}' for k, v in sorted(counts.items())))
    return 1 if set(counts) & {'different', 'only we fail', 'no answer'} else 0


if __name__ == '__main__':
    sys.exit(main())
