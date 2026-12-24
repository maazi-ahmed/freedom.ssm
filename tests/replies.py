"""Replies of models: does the program find the same thoughts, answers and tool calls in them as llama.cpp?

    python tests/replies.py --tools FOLDER FOLDER_OR_FILE ... [--show N] [--only TEXT] [--case NAME]

FOLDER holds ref_chat (tests/ref_chat.cpp).  For every chat template, messages with tool calls are written the way the
template writes them; that text is the reply that both programs take apart.
"""
import argparse, collections, concurrent.futures, datetime, hashlib, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, 'bin', 'freedom.exe' if os.name == 'nt' else 'freedom')

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Weather of a place',
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string', 'description': "The city's name"},
            'days': {'type': 'integer', 'description': 'How many'},
            'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}},
            'required': ['city']}}},
    {'type': 'function', 'function': {'name': 'now', 'description': 'The time', 'parameters': {'type': 'object', 'properties': {}}}},
    {'type': 'function', 'function': {
        'name': 'write_file', 'description': 'Writes a file',
        'parameters': {'type': 'object', 'properties': {
            'path': {'type': 'string'}, 'text': {'type': 'string'}, 'mode': {'type': 'number'},
            'hidden': {'type': 'boolean'}, 'tags': {'type': 'array', 'items': {'type': 'string'}},
            'more': {'type': 'object', 'properties': {'x': {'type': 'integer'}, 'y': {'type': 'string'}}}},
            'required': ['path', 'text']}}},
]


def call(name, arguments, number=1):
    return {'id': f'call{number:05d}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments, ensure_ascii=False)}}


def answer(content='', reasoning=None, calls=()):
    m = {'role': 'assistant', 'content': content}
    if reasoning: m['reasoning_content'] = reasoning
    if calls: m['tool_calls'] = list(calls)
    return m


WEATHER = call('get_weather', {'city': 'Paris', 'days': 2})
CODE = 'def f(x):\n    if x < 3 and x > 1:\n        return "a\\n", {\'b\': [1]}\n'
CASES = {
    'text': answer('It is sunny in Paris.'),
    'thoughts': answer('It is sunny.', 'The user asks for the weather.\nI know it.'),
    'call': answer(calls=[WEATHER]),
    'text call': answer('Let me look.', calls=[WEATHER]),
    'thoughts call': answer('', 'I need the tool.', [WEATHER]),
    'thoughts text call': answer('One moment.', 'I need the tool.', [WEATHER]),
    'two calls': answer(calls=[WEATHER, call('get_weather', {'city': 'Rome', 'unit': 'celsius'}, 2)]),
    'three calls': answer(calls=[WEATHER, call('now', {}, 2), call('get_weather', {'city': 'Zürich'}, 3)]),
    'nothing given': answer(calls=[call('now', {})]),
    'one': answer(calls=[call('get_weather', {'city': 'Paris'})]),
    'code': answer(calls=[call('write_file', {'path': 'a b.py', 'text': CODE, 'mode': 0.5, 'hidden': True})]),
    'deep': answer(calls=[call('write_file', {'path': '42', 'text': '', 'hidden': False, 'tags': ['a', 'b "c"', '漢字 😀'], 'more': {'x': -3, 'y': 'z'}})]),
    'other order': answer(calls=[call('get_weather', {'days': 1, 'city': 'New York, NY'})]),
}
ASK = {'role': 'user', 'content': 'How is the weather in Paris?'}

# replies in a given form: what a request says, and answers that follow it
SCHEMA = {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': TOOLS[0]['function']['parameters']}}
FORMS = {
    'json': ({'response_format': SCHEMA}, answer('{"city": "Paris", "days": 2}')),
    'json thoughts': ({'response_format': SCHEMA}, answer('{"city": "Paris"}', 'The user wants JSON.\nHere it is.')),
    'json object': ({'response_format': {'type': 'json_object'}}, answer('{"a": [1, {"b": null}], "c": "d"}')),
    'own grammar': ({'grammar': 'root ::= "yes" | "no"'}, answer('no')),
}
CASES.update({name: message for name, (_, message) in FORMS.items()})


# conversations that have calls already: here the prompts are what matters
WEATHER_2 = call('get_weather', {'city': 'Rome', 'unit': 'celsius'}, 2)
RESULTS = [{'role': 'tool', 'tool_call_id': 'call00001', 'name': 'get_weather', 'content': '{"sky": "clear", "degrees": 21}'},
           {'role': 'tool', 'tool_call_id': 'call00002', 'name': 'get_weather', 'content': 'Rain.'}]
HISTORIES = {
    'after a call': [ASK, answer(calls=[WEATHER]), RESULTS[0]],
    'after two calls': [{'role': 'system', 'content': 'Be brief.'}, ASK, answer('Let me look.', calls=[WEATHER, WEATHER_2])] + RESULTS,
    'after thoughts': [ASK, answer('', 'I need the tool.', calls=[WEATHER]), RESULTS[0]],
    'after an answer': [ASK, answer(calls=[WEATHER]), RESULTS[0], answer('It is 21 degrees.', 'So warm!'), {'role': 'user', 'content': 'Thanks! And Rome?'}],
    'content is none': [ASK, dict(answer(calls=[WEATHER]), content=None), RESULTS[0]],
}
CASES.update({name: answer('It is sunny in Paris.') for name in HISTORIES})
# conversations that end with a message of the assistant: the reply goes on with it
GO_ON = {
    'go on': [ASK, answer('It is')],
    'go on after thoughts': [ASK, answer('It is', 'The user asks.')],
    'go on thinking': [ASK, answer('', 'The user')],
}
HISTORIES.update(GO_ON)
CASES.update({name: answer(' sunny in Paris.') for name in GO_ON})
CASES['go on thinking'] = answer('', ' sunny in Paris.')


def find(paths, only):
    for p in paths:
        names = [os.path.join(p, n) for n in sorted(os.listdir(p))] if os.path.isdir(p) else [p]
        for n in names:
            if n.endswith('.jinja') and (not only or only in os.path.basename(n)): yield n


# a model ends its turn with one of these control tokens; they are no part of the reply
ENDS = ['<|im_end|>', '<|calls|>', '</s>', '<|eot_id|>', '<|eom_id|>', '<|endoftext|>', '<|end_of_text|>', '<|end_of_turn|>', '<turn|>', '<end_of_turn>', '<eos>',
        '<\uff5cend\u2581of\u2581sentence\uff5c>', '<|END_OF_TURN_TOKEN|>', '<|call|>', '<|return|>', '<|role_end|>', '<|user|>', '<|observation|>', '[e~[',
        '<|assistant_end|>', '<|eom|>', '<|eot|>', '<SPECIAL_12>', '<|tool_response>', '<|content_model_end_sampling|>', '<|flush|>', '<|end_of_msg|>',
        '<|message_sep|>', '<|role_sep|>', '<|eos|>', '<|stop|>', '<seed:eos>', '<|hy_eos|>', '<\uff5chy_eos\uff5c>', '<|eos_token|>', '<|END_RESPONSE|>',
        '<end_of_sentence>',
        '<\uff5chy_place\u2581holder\u2581no\u25812\uff5c>', '<\uff5chy_place\u2581holder\u2581no\u25818\uff5c>', '<\uff5chy_end:6124c78e\uff5c>']
# some templates go on with the next turn
NEXT = ['<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>', '<|begin|>assistant', '<|start_header_id|>assistant<|end_header_id|>']


def without_end(text):
    while True:
        t = text.rstrip()
        for e in ENDS + NEXT:
            if t.endswith(e):
                text = t[:-len(e)]
                break
        else: return text


CONTROL = re.compile(r'<\|[^<>|]*\|?>|<[^<>|]*\|>|<\uff5c[^<>\uff5c]*\uff5c>|\[/?[A-Z_]+\]')


def pieces(text):
    """The reply as a model writes it: control tokens (as lists), all else in small pieces."""
    result, at = [], 0
    for m in list(CONTROL.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        result += [text[i:min(i + 3, end)] for i in range(at, end, 3)]
        if m: result.append([m.group()])
        at = m.end() if m else end
    return result


def ours(args, jobs, folder, number):
    data = os.path.join(folder, f'{number}.own.json')
    jobs = [dict(job, ends=ENDS) for job in jobs]
    with open(data, 'w', encoding='utf-8') as f: json.dump(jobs, f, ensure_ascii=False)
    run = subprocess.run([args.exe, '--replies', data], capture_output=True)
    if run.returncode: raise RuntimeError(f'{args.exe}: exit {run.returncode} {run.stdout[-300:]} {run.stderr[-300:]}')
    return json.loads(run.stdout.decode('utf-8', 'replace'))


def reference(args, jobs, folder, number):
    data = os.path.join(folder, f'{number}.json')
    exe = os.path.join(args.tools, 'ref_chat' + ('.exe' if os.name == 'nt' else ''))
    text = json.dumps(jobs, ensure_ascii=False)
    kept = None
    if getattr(args, 'cache', ''):      # its answers are kept: they change only with the questions, the day and the program
        key = hashlib.sha256(f'{os.path.getmtime(exe)} {datetime.date.today()} {text}'.encode()).hexdigest()[:24]
        kept = os.path.join(args.cache, key + '.json')
        if os.path.exists(kept): return json.load(open(kept, encoding='utf-8'))
    with open(data, 'w', encoding='utf-8') as f: f.write(text)
    run = subprocess.run([exe, data], capture_output=True)
    if run.returncode: raise RuntimeError(f'ref_chat: exit {run.returncode} {run.stderr[-300:]}')
    answers = json.loads(run.stdout.decode('utf-8', 'replace'))
    if kept:
        os.makedirs(args.cache, exist_ok=True)
        with open(kept, 'w', encoding='utf-8') as f: json.dump(answers, f, ensure_ascii=False)
    return answers


def group(args, paths, number, folder):
    names = [n for n in CASES if not args.case or n == args.case]
    jobs = [{'template': p.replace('\\', '/'), 'bos': '<s>', 'eos': '</s>',
             'cases': [dict({'messages': HISTORIES.get(n, [ASK]), 'tools': [] if n in FORMS else TOOLS, 'answer': CASES[n]}, **FORMS.get(n, ({}, 0))[0],
                            **({'continue': True} if n in GO_ON else {})) for n in names]} for p in paths]
    first = reference(args, jobs, folder, number)
    for job, answers in zip(jobs, first):
        for n, c, a in zip(names, job['cases'], answers):
            if n in HISTORIES: c['reply'] = CASES[n]['content'] or CASES[n]['reasoning_content']
            elif 'reply' in a:
                c['reply'] = without_end(a['reply'])
                c['whole'] = a['reply'].rstrip()
                if n in FORMS:      # nothing has to follow the answer
                    content = CASES[n]['content']
                    if content in a['reply']: c['whole'] = a['reply'][:a['reply'].rindex(content) + len(content)]
                # sometimes the prompt has begun something, such as thoughts, that this reply does not go on with
                c['skips'] = 'cut' in a or (re.search(r'(<think>|<thinking>|<\|think\|>)\s*$', a.get('prompt', '')) and '</' not in a['reply'])
    second = reference(args, jobs, folder, number)
    for job in jobs:
        for c in job['cases']:
            if c.setdefault('reply', None) is None: c.update(reply='', skips=True)
            c['skips'] = bool(c.get('skips'))
            c['pieces'] = pieces(c['reply'])
    result = []
    for p, job, answers, own in zip(paths, jobs, second, [[None] * len(names)] * len(jobs) if args.raw else ours(args, jobs, folder, number)):
        result += [(p, n, c, a, o) for n, c, a, o in zip(names, job['cases'], answers, own)]
    if args.raw: return result, []

    # The same replies when a request demands a call: they fit, and when it demands a call of another tool, they do not
    musts, asked = [], []
    for p, job in zip(paths, jobs):
        cases = []
        for n, c in zip(names, job['cases']):
            called = [x['function']['name'] for x in CASES[n].get('tool_calls', [])]
            if not called or c['skips'] or n in HISTORIES or CASES[n]['content'] or not written(called, c): continue
            for label, more, wanted in [('any', {}, 2), ('named', {'only': called}, 2), ('one', {'one_call': True}, 2 if len(called) == 1 else 0),
                                        ('other', {'only': [t['function']['name'] for t in TOOLS if t['function']['name'] not in called]}, 0)]:
                cases.append(dict(c, must=True, **more))
                asked.append((p, n, label, c, wanted))
        musts.append(dict(job, cases=cases))
    answers = [o for job in ours(args, [m for m in musts if m['cases']], folder, f'{number}.must') for o in job]
    return result, [(p, n, label, c, wanted, o) for (p, n, label, c, wanted), o in zip(asked, answers)]


def written(called, case):
    """Has the template written all these calls?  Some write none, or only one."""
    return all(case['reply'].count(x) >= called.count(x) for x in called)


def seen(message):
    """What matters of a message."""
    calls = []
    for c in message.get('tool_calls') or []:
        a = c['function']['arguments']
        try: a = json.loads(a) if isinstance(a, str) else a
        except ValueError: a = 'no JSON: ' + a
        calls.append((c['function']['name'], a))
    return {'thoughts': (message.get('reasoning_content') or '').strip(), 'text': (message.get('content') or '').strip(), 'calls': calls}


def same_ids(ref, own):
    """Where the reference has ids that the model has written, ours are the same."""
    for r, o in zip(ref.get('tool_calls') or [], own.get('tool_calls') or []):
        if r.get('id') and r['id'] != o.get('id'): return False
    return True


def judge(name, case, ref, own):
    if 'error' in own: return 'both fail' if 'error' in ref else 'error'
    if 'form_error' in own or (own.get('fits', 2) != 2 and not case.get('skips')): return 'does not fit'
    whole, parts = seen(own['message']), seen(own['pieces'])
    if whole != parts: return 'pieces differ'
    truth = seen(CASES[name])
    theirs = None if 'error' in ref else seen(ref['message'])
    if theirs and name in GO_ON:        # its message has the beginning too
        for k, begin in (('text', GO_ON[name][-1]['content']), ('thoughts', GO_ON[name][-1].get('reasoning_content', ''))):
            if theirs[k].startswith(begin): theirs[k] = theirs[k][len(begin):].strip()
    if theirs == whole: return 'same' if same_ids(ref['message'], own['message']) else 'other id'
    if whole == truth: return 'only ours'
    if theirs == truth: return 'only theirs'
    return 'reference fails' if theirs is None else 'different'


def grammar_of(own):
    return '\n         '.join(own.get('grammar', '').strip().split('\n'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('paths', nargs='+')
    p.add_argument('--tools', required=True)
    p.add_argument('--show', type=int, default=5)
    p.add_argument('--only', default='')
    p.add_argument('--case', default='')
    p.add_argument('--kind', default='', help='show only this kind of difference')
    p.add_argument('--list', action='store_true', help='only the names of the cases that differ')
    p.add_argument('--prompts', action='store_true', help='show prompts that differ')
    p.add_argument('--exe', default=EXE)
    p.add_argument('--cache', default='', help='folder in which the answers of llama.cpp are kept')
    p.add_argument('--raw', action='store_true', help='only shows what llama.cpp says')
    p.add_argument('--calls', action='store_true', help='show replies that the grammar for tool calls refuses, or templates without one')
    args = p.parse_args()
    paths = list(find(args.paths, args.only))
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(6) as pool:
        parts = [paths[i::12] for i in range(12)]
        groups = list(pool.map(lambda i: group(args, parts[i], i, folder), range(12)))
    results = sorted((r for g, _ in groups for r in g), key=lambda r: (r[0], r[1]))
    musts = sorted((r for _, g in groups for r in g), key=lambda r: (r[0], r[1]))
    if args.raw:
        for path, name, c, a, o in results:
            print(f'{os.path.basename(path)} [{name}]', json.dumps(a, ensure_ascii=False))
        return
    count, prompts, shown = collections.Counter(), collections.Counter(), collections.Counter()
    names, told = collections.defaultdict(list), set()
    for path, name, c, a, o in results:
        kind = judge(name, c, a, o)
        names[kind, os.path.basename(path)].append(name)
        count[kind] += 1
        if 'prompt' in a and 'prompt' in o:
            prompts['same' if a['prompt'] == o['prompt'] else 'different'] += 1
            if args.prompts and a['prompt'] != o['prompt'] and path not in told:
                told.add(path)
                n = next((i for i, (x, y) in enumerate(zip(a['prompt'], o['prompt'])) if x != y), min(len(a['prompt']), len(o['prompt'])))
                print(f'---- prompt: {os.path.basename(path)} [{name}]')
                print('  theirs', repr(a['prompt'][max(0, n - 100):n + 200]))
                print('  ours  ', repr(o['prompt'][max(0, n - 100):n + 200]))
        if kind in ('same', 'both fail') and args.kind != kind: continue
        if args.kind and kind != args.kind: continue
        shown[kind] += 1
        if args.list or shown[kind] > args.show: continue
        print(f'---- {kind}: {os.path.basename(path)} [{name}]')
        print('  reply ', json.dumps(c['reply'], ensure_ascii=False)[:900])
        print('  theirs', a.get('error') or json.dumps(a['message'], ensure_ascii=False)[:600])
        for k in ('message', 'pieces'):
            if k in o and (k == 'message' or kind == 'pieces differ'): print('  ours  ', json.dumps(o[k], ensure_ascii=False)[:600])
        if 'form_error' in o: print('  form  ', o['form_error'])
        if kind == 'does not fit': print('  prompt', json.dumps(o['prompt'][-160:], ensure_ascii=False), *o.get('grammar', '').split('\n')[-3:], sep='\n         ')
        print('  format', o.get('error') or json.dumps(o['format'], ensure_ascii=False))
    if args.list:
        for (kind, path), cases in sorted(names.items()):
            if kind != 'same' and (not args.kind or args.kind == kind): print(f'{kind}: {path}: {", ".join(cases)}')
    # the grammar for calls: when they are demanded, and when it begins with the first mark of one
    must, late, unknown = collections.Counter(), collections.Counter(), {}
    for path, name, label, c, wanted, o in musts:
        if 'error' in o: kind = 'error'
        elif 'form_error' in o: kind = 'wrong grammar'
        elif 'fits' not in o: kind = 'no grammar'
        else: kind = 'right' if (o['fits'] == 2) == (wanted == 2) else 'refused' if wanted else 'not refused'
        if kind == 'refused' and name == 'other order' and o['format']['shape']['args'] in (1, 5): kind = 'other order'     # an object has the order of its schema
        must[kind] += 1
        if kind == 'no grammar': unknown[os.path.basename(path)] = o['format']
        elif args.calls and kind not in ('right', 'error') and must[kind] <= args.show:
            print(f'---- must, {kind}: {os.path.basename(path)} [{name}, {label}]', o.get('form_error', o.get('fits')))
            print('  reply  ', json.dumps(c['whole'], ensure_ascii=False)[:900])
            print('  prompt ', json.dumps(o['prompt'][-160:], ensure_ascii=False))
            print('  shape  ', json.dumps(o['format']['shape'], ensure_ascii=False))
            print('  grammar', grammar_of(o))
    for path, name, c, a, o in results:
        if 'late' not in o or name in HISTORIES or c['skips']: continue
        calls = seen(CASES[name])['calls']
        if calls and not written([x for x, _ in calls], c): continue
        for which, state in zip(('reply', 'pieces'), o['late']):
            kind = 'right' if state == (2 if calls else -1) else 'began without a call' if not calls else 'did not begin' if state < 0 else 'refused' if not state else 'not complete'
            if kind == 'refused' and name == 'other order' and o['format']['shape']['args'] in (1, 5): kind = 'other order'
            late[kind] += 1
            if args.calls and kind != 'right' and late[kind] <= args.show:
                print(f'---- late, {kind}: {os.path.basename(path)} [{name}, {which}]')
                print('  reply  ', json.dumps(c['reply'], ensure_ascii=False)[:900])
                print('  shape  ', json.dumps(o['format']['shape'], ensure_ascii=False))
                print('  grammar', grammar_of(o))
    if args.calls:
        for path, form in unknown.items(): print(f'---- no grammar for calls: {path}', json.dumps(form, ensure_ascii=False))
    print('replies:', dict(count), ' prompts:', dict(prompts), ' must:', dict(must), ' late:', dict(late))
    return any(count[k] for k in ('only theirs', 'pieces differ', 'error', 'does not fit'))


if __name__ == '__main__': sys.exit(main())
