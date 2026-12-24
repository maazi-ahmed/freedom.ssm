"""Grammars and JSON schemas: does the program allow the same tokens as llama.cpp, step by step?

    python tests/grammars.py --tools FOLDER [--files FOLDER] [--cases FILE.json] MODEL.gguf ...

FOLDER holds ref_grammar (tests/ref_grammar.cpp, built against llama.cpp).  --files: a folder with *.gbnf files, such as
grammars/ of llama.cpp.  --cases: a JSON file {"schemas": {name: schema}, "grammars": {name: text}, "texts": [[grammar, [text, ...]], ...],
"schema_texts": [[name of a schema, [texts that it allows], [others]], ...]}.

1. Every schema is turned into a grammar by both programs, and the two texts are compared.
2. For every grammar llama.cpp takes random walks: at each step all tokens that fit are found, and one of them is taken.
   The program goes the same way, and must find exactly the same tokens at each step.
   In one point the program knows better: in [^\u2028] llama.cpp also forbids tokens that end in the middle of a character
   which begins with the same bytes as the forbidden one.  There the program may find some tokens more.
"""
import argparse, glob, hashlib, json, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "..", "bin", "freedom.exe" if os.name == "nt" else "freedom")

GRAMMARS = {
    "yes or no": 'root ::= "yes" | "no"',
    "number": 'root ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?',
    "not a quote": r'root ::= "\"" [^"\\\n]* "\""',
    "any character": 'root ::= "<" . . . ">"',
    "times": 'root ::= [a-c]{2,4} "-" [0-9]{3} "-" "x"{2,} "."',
    "times of a rule": 'root ::= item{1,3} "."\nitem ::= [a-z]+ ","',
    "times of nothing": 'root ::= item{2,5} "!"\nitem ::= [a-z]*',
    "nested": 'root ::= list\nlist ::= "[" (item ("," item)*)? "]"\nitem ::= list | [0-9]+',
    "expression": 'root ::= expr\nexpr ::= term (("+" | "-") term)*\nterm ::= factor (("*" | "/") factor)*\nfactor ::= [0-9]+ | "(" expr ")"',
    "right recursion": 'root ::= "a" root | "b"',
    "unclear": 'root ::= ("a" | "aa" | "aaa")* "b"',
    "letters of the world": 'root ::= [α-ω]+ " " [А-Яа-я]{2,5} " " [\\u4e00-\\u9fff]+ [😀-🙏]?',
    "not letters": 'root ::= [^a-zA-Z]{3,12} "z"',
    "escapes": r'root ::= "\x41\t\u00e9\U0001F600" [\x20-\x7e]+ "\\"',
    "comments": '# a comment\nroot ::= # another\n  "a" b # more\n\nb ::= "b" |\n  "c"',
    "empty text": 'root ::= "" | "a" ""',
    "lines": 'root ::= ("- " [^\\n]{1,20} "\\n"){1,4}',
    "dates": 'root ::= [0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ([0-2] [0-9] | "3" [0-1])',
    "json": 'root ::= object\nvalue ::= object | array | string | number | ("true" | "false" | "null") ws\nobject ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws\narray ::= "[" ws (value ("," ws value)*)? "]" ws\nstring ::= "\\"" ([^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\bfnrt] | "u" [0-9a-fA-F]{4}))* "\\"" ws\nnumber ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws\nws ::= | " " | "\\n" [ \\t]{0,20}',
}

SCHEMAS = {
    "person": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "age"]},
    "choice": {"enum": ["red", "green", "blue", 3, None, True]},
    "limits": {"type": "integer", "minimum": -17, "maximum": 1203},
    "list": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 4},
    "date": {"type": "string", "format": "date-time"},
    "tree": {"$ref": "#/$defs/node", "$defs": {"node": {"type": "object", "properties": {"value": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}}, "required": ["value", "next"]}}},
}


def random_schema(r, deep=0):
    def name(): return r.choice(["a", "b", "name", "name2", "long name", "x-y", "id", "zahl", "größe", "nam", '"q"', "a\\b", "", "city", "items", "root", "string", "_1"])
    def limits(s, low, high, *keys):
        x, y = sorted((r.randint(low, high), r.randint(low, high)))
        if r.random() < .6: s[keys[0]] = x
        if r.random() < .6: s[keys[1]] = y
        return s
    def more(): return random_schema(r, deep + 1)
    kind = r.choice(["object", "object", "array", "string", "string", "integer", "number", "enum", "const", "boolean", "null", "any", "types", "one", "all", "ref", "tuple"]
                    if deep < 3 else ["string", "integer", "number", "enum", "const", "boolean", "null", "any", "ref"])
    s = {}
    if kind == "object":
        s = {"type": "object"} if r.random() < .8 else {}
        s["properties"] = {name(): more() for _ in range(r.randint(0, 4))}
        if s["properties"] and r.random() < .8: s["required"] = r.sample(list(s["properties"]), r.randint(0, len(s["properties"])))
        if r.random() < .6: s["additionalProperties"] = r.choice([True, False, False, more()])
    elif kind == "array":
        s = {"type": "array", "items": more()}
        if r.random() < .5: limits(s, 0, 6, "minItems", "maxItems")
        if r.random() < .1: del s["items"]
    elif kind == "tuple": s = {r.choice(["items", "prefixItems"]): [more() for _ in range(r.randint(1, 3))]}
    elif kind == "string":
        s = {"type": "string"}
        x = r.random()
        if x < .3: limits(s, 0, 12, "minLength", "maxLength")
        elif x < .5: s["format"] = r.choice(["date", "time", "date-time", "uuid", "uuid4", "email", "uri"])
        elif x < .7: s["pattern"] = r.choice(["^[a-z]+$", "^a|b$", "^(ab|cd)*x{2,3}$", "^[0-9]{3}-[a-f]?$", "^x[^y]z$", "[a-z]", "^(foo)?bar.$", "^[A-Z][a-z]{0,5}( [A-Z][a-z]*)+$", "^(a(b(c)?)?)+$", "^$", "^a{3}$"])
    elif kind == "integer":
        s = limits({"type": "integer"}, r.choice([-9, -500, 0, -123456]), r.choice([9, 77, 1200, 9999999]), *r.choice([("minimum", "maximum"), ("exclusiveMinimum", "exclusiveMaximum")]))
    elif kind == "enum": s = {"enum": [r.choice(["x", "yes", "ä", 'a"b', 1, -2.5, True, None, [1, "a"], {"k": 2}, "a\nb"]) for _ in range(r.randint(1, 5))]}
    elif kind == "const": s = {"const": r.choice(["fixed", 7, False, None, {"a": [1]}, 1e30, 0.1])}
    elif kind == "types": s = {"type": r.sample(["string", "integer", "null", "boolean", "number", "array", "object"], r.randint(1, 3))}
    elif kind == "one": s = {r.choice(["anyOf", "oneOf"]): [more() for _ in range(r.randint(1, 4))]}
    elif kind == "all": s = {"allOf": [more() for _ in range(r.randint(1, 3))]}
    elif kind == "ref": s = {"$ref": "#/$defs/" + r.choice(["one", "two"])}
    elif kind != "any": s = {"type": kind}
    if r.random() < .1: s["description"] = "some words"
    if deep == 0: s["$defs"] = {"one": random_schema(r, 2), "two": random_schema(r, 2)}
    return s


def run(command, jobs, folder, name):
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jobs, f)
    since = time.time()
    r = subprocess.run(command + [path], capture_output=True)
    if r.returncode:
        sys.exit(f"{command[0]}: exit code {r.returncode & 0xffffffff:x}\n" + (r.stdout[-600:] + r.stderr[-2000:]).decode("utf-8", "replace"))
    return json.loads(r.stdout.decode("utf-8", "replace")), time.time() - since


def reference(tool, model, jobs, folder, name):         # its answers are kept: they do not change
    key = hashlib.sha256(json.dumps([model, os.path.getmtime(tool), jobs]).encode()).hexdigest()[:24]
    path = os.path.join(folder, "kept-" + key + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8")), 0
    answers = run([tool, model], jobs, folder, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(answers[0], f)
    return answers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--tools", required=True)
    p.add_argument("--files")
    p.add_argument("--work", help="folder for its files")
    p.add_argument("--cases", action="append", default=[])
    p.add_argument("--exe", default=EXE)
    p.add_argument("--only", default="")
    p.add_argument("--part", default="1/1", help="2/4 = the second quarter of the grammars, to run several parts side by side")
    p.add_argument("--random", type=int, default=0, help="so many random schemas more")
    p.add_argument("--no-cases", action="store_true", help="only these")
    p.add_argument("--walks", type=int, default=3)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--texts", action="store_true", help="show both texts where they differ")
    a = p.parse_args()
    ref = os.path.join(a.tools, "ref_grammar.exe" if os.name == "nt" else "ref_grammar")
    folder = a.work or a.tools
    grammars, schemas, texts, allowed = dict(GRAMMARS), dict(SCHEMAS), [], []
    if a.files:
        for path in sorted(glob.glob(os.path.join(a.files, "*.gbnf"))):
            grammars[os.path.basename(path)] = open(path, encoding="utf-8").read()
    for path in a.cases:
        more = json.load(open(path, encoding="utf-8"))
        schemas.update(more.get("schemas", {}))
        grammars.update(more.get("grammars", {}))
        texts += more.get("texts", [])
        allowed += more.get("schema_texts", [])
    if a.no_cases: grammars, schemas, texts, allowed = {}, {}, [], []
    dice = random.Random(a.seed)
    schemas.update({f"random {a.seed}.{i}": random_schema(dice) for i in range(a.random)})
    grammars = {k: v for k, v in grammars.items() if a.only in k}
    schemas = {k: v for k, v in schemas.items() if a.only in k}
    wrong = 0

    # schemas
    model = a.models[0]
    jobs = [{"schema": s} for s in schemas.values()]
    theirs, _ = reference(ref, model, jobs, folder, "schemas.json")
    ours, _ = run([a.exe, "-m", model, "--grammar-test"], jobs, folder, "schemas.json")
    counts, shown = {}, 0
    for name, x, y in zip(schemas, theirs, ours):
        kind = ("both refuse" if "error" in x and "error" in y else "only we refuse" if "error" in y else "only they refuse" if "error" in x
                else "same" if x == y else "different")
        if kind == "different":     # - and \\ in names (llama.cpp writes [\\] and ["-x], which means something else), and patterns
            l, m = x["grammar"].split("\n"), y["grammar"].split("\n")
            if len(l) == len(m) and all(p == q or re.sub(r"\\(.)", r"\1", q.replace("\\\\]", "\\]")) == re.sub(r"\\(.)", r"\1", p) or p.startswith("dot ::=") or '\\\\\\"' in q
                                        for p, q in zip(l, m)): kind = "different on purpose"
            if '"allOf"' in json.dumps(schemas[name]) and any(p.endswith('::= "{" space "}"') for p in l if p not in m): kind = "different on purpose"     # parts that contradict each other
            if re.search(r'"pattern": "[^"]*\\\\[wWdDsS]', json.dumps(schemas[name])) and "string ::=" in x["grammar"] and "string ::=" not in y["grammar"]: kind = "different on purpose"     # \\w: any text for llama.cpp
        counts[kind] = counts.get(kind, 0) + 1
        if kind not in ("same", "both refuse", "different on purpose") and shown < a.show:
            shown += 1
            print(f"[{kind}] {name}: {json.dumps(schemas[name], ensure_ascii=False)[:600]}")
            if "error" in y or "error" in x:
                print("   they:", x.get("error", "-"), "\n   we:  ", y.get("error", "-"))
            elif a.texts:
                print("--- they\n" + x["grammar"] + "\n--- we\n" + y["grammar"])
            else:
                l, m = x["grammar"].split("\n"), y["grammar"].split("\n")
                for q in [q for q in l if q not in m][:4]: print("   they:", q[:300])
                for q in [q for q in m if q not in l][:4]: print("   we:  ", q[:300])
        for z in (x, y):
            if "grammar" in z:
                grammars.setdefault("schema " + name + ("" if x == y else " (they)" if z is x else " (we)"), z["grammar"])
    print("schemas:", counts)

    # what they allow
    made = {n: y["grammar"] for n, y in zip(schemas, ours) if "grammar" in y}
    todo = [(n, good, bad) for n, good, bad in allowed if n in made]
    if todo:
        ours, _ = run([a.exe, "-m", model, "--grammar-test"], [{"grammar": made[n], "texts": good + bad} for n, good, bad in todo], folder, "allowed.json")
        n_good = 0
        for (n, good, bad), y in zip(todo, ours):
            t = y.get("texts", [])
            no = [x for x, v in zip(good, t) if v != 2] if t else good
            yes = [x for x, v in zip(bad, t[len(good):]) if v == 2]
            if not no and not yes: n_good += 1; continue
            wrong += 1
            print(f"[{n}] {json.dumps(schemas[n], ensure_ascii=False)[:400]}\n   must fit: {no}\n   must not fit: {yes}\n   {y.get('error', '')}")
        print("schemas with texts:", n_good, "of", len(todo), "right")

    # which texts fit
    if texts:
        jobs = [{"grammar": g, "texts": t} for g, t in texts]
        theirs, _ = reference(ref, model, jobs, folder, "texts.json")
        ours, _ = run([a.exe, "-m", model, "--grammar-test"], jobs, folder, "texts.json")
        good = 0
        for job, x, y in zip(jobs, theirs, ours):
            if x.get("texts") == y.get("texts") and ("error" in x) == ("error" in y): good += 1; continue
            wrong += 1
            if wrong <= a.show: print("[texts]", json.dumps(job, ensure_ascii=False)[:900], "\n   they:", x, "\n   we:  ", y)
        print("texts:", good, "of", len(jobs), "the same")

    part, parts = map(int, a.part.split("/"))
    grammars = dict(list(grammars.items())[part - 1::parts])

    # random walks
    for model in a.models if a.walks else []:
        jobs = [{"grammar": g, "steps": a.steps, "seed": a.seed * 1000 + i} for i in range(a.walks) for g in grammars.values()]
        names = [n for _ in range(a.walks) for n in grammars]
        theirs, took = reference(ref, model, jobs, folder, "walks.json")
        ways = [{"grammar": j["grammar"], "tokens": x.get("tokens", [])} for j, x in zip(jobs, theirs)]
        ours, took2 = run([a.exe, "-m", model, "--grammar-test"], ways, folder, "ways.json")
        good = steps = shown = more = larger = 0
        times = [0, 0]
        for name, x, y in zip(names, theirs, ours):
            if "error" in x or "error" in y:
                if "error" in x and "error" in y: good += 1
                elif "error" in x and ("(we)" in name or re.search(r"\d\d\d,?\}|\{0,99\}\)\{0,99\}", grammars[name])): good += 1; larger += 1
                else:
                    wrong += 1; shown += 1
                    if shown <= a.show: print(f"[{name}] they: {x.get('error', 'good')}; we: {y.get('error', 'good')}\n{grammars[name][:1500]}")
                continue
            steps += len(x["fits"]); times[0] += x["time"]; times[1] += y["time"]
            if x["fits"] == y["fits"]: good += 1; continue
            if (re.search(r"\[\^[^\]]*(\\x[89a-fA-F]|\\u|\\U|[^\x00-\x7f])", grammars[name]) and len(x["fits"]) == len(y["fits"])
                    and all(0 <= v[0] - u[0] < 70 for u, v in zip(x["fits"], y["fits"]))): good += 1; more += 1; continue
            wrong += 1; shown += 1
            if shown <= a.show:
                at = next((i for i, (u, v) in enumerate(zip(x["fits"], y["fits"])) if u != v), min(len(x["fits"]), len(y["fits"])))
                print(f"[{name}] step {at}: they {x['fits'][at:at + 1]}, we {y['fits'][at:at + 1]}; text {x['text']!r}, tokens {x['tokens'][:at + 1]}")
        print(f"{os.path.basename(model)}: {good} of {len(names)} walks the same (in {more} we know better, {larger} are too large for llama.cpp), "
              f"{steps} steps; per step {times[0] / max(steps, 1) / 1000:.2f} ms they, "
              f"{times[1] / max(steps, 1) / 1000:.2f} ms we (whole runs {took:.1f} and {took2:.1f} s)")
    print("all good" if not wrong else f"{wrong} wrong")
    sys.exit(wrong > 0)


main()
