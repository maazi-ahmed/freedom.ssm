#!/usr/bin/env python3
"""The program for ARM64 has to do exactly what the one for x86-64 does: the same scores to the last bit,
the same texts, the same choices.

    python tests/arm64_same.py make FOLDER PROGRAM [--models FILE ...]     with an x86-64 processor
    python tests/arm64_same.py check FOLDER PROGRAM [--threads 1,4]        with an ARM64 processor
    python tests/arm64_same.py check FOLDER python tests/arm64_run.py bin/freedom-arm64       in the emulator

"make" fills the folder with small models, texts and what the program makes of them.  It needs numpy, "check"
needs nothing but Python.  --models: further GGUF files, for a check on this computer."""
import argparse
import concurrent.futures
import json
import os
import random
import struct
import subprocess
import sys
import time

SETTINGS = "--cpu ssse3 -c 256 -t 1"


def write(folder, name, data):
    with open(os.path.join(folder, name), "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())


def jobs(folder, more, tokens):
    """Makes the files and yields (name, arguments)"""
    import decimals
    import models
    import sampling
    import weights
    rng = random.Random(1)
    write(folder, "ids.txt", " ".join(str(rng.randrange(3, 120)) for _ in range(tokens)))
    yield "version", ["--version"]
    yield "help", ["--help"]
    for kind in weights.TYPES:
        write(folder, kind + ".gguf", weights.model(kind))
        yield kind, ["-m", kind + ".gguf", "--ids", "ids.txt", "--dump", kind + ".new"] + SETTINGS.split()
    write(folder, "tiny.gguf", models.model())
    yield "F32", ["-m", "tiny.gguf", "--ids", "ids.txt", "--dump", "F32.new"] + SETTINGS.split()
    yield "cache of floats", ["-m", "tiny.gguf", "--ids", "ids.txt", "--dump", "cache of floats.new", "--kv", "f32"] + SETTINGS.split()
    write(folder, "text.txt", "A line of text, 1234 numbers and \u00fcn\u00efc\u00f6d\u00e9.\n\n  \u4e2d\u6587 \U0001F600\t<|im_end|> end")
    yield "tokens", ["-m", "tiny.gguf", "--tokenize", "text.txt"]
    for name, options in (("best", "--temp 0"), ("chosen", "--temp 1.2 --seed 7 --top-k 0"), ("held back", "--temp 0.9 --seed 5 --repeat-penalty 1.3 --dry-multiplier 0.8")):
        yield name, ["run", "tiny.gguf", "-p", "Say something.", "-n", "60"] + options.split() + SETTINGS.split()
    yield "vector", ["embed", "tiny.gguf", "--pooling", "mean", "-p", "Some words"] + SETTINGS.split()
    write(folder, "numbers.json", json.dumps(decimals.make(2000)))
    write(folder, "numbers.jinja", decimals.TEMPLATE)
    yield "numbers", ["--render", "numbers.json", "--chat-template-file", "numbers.jinja"]
    write(folder, "cases.json", json.dumps(sampling.make(6)[0]))
    yield "choices", ["--sample-test", "cases.json"]
    for i, path in enumerate(more):
        yield f"{i} {os.path.basename(path)}", ["-m", os.path.abspath(path), "--ids", "ids.txt", "--dump", f"{i} {os.path.basename(path)}.new"] + SETTINGS.split()


def run(program, args, folder, limit=None):
    try:
        done = subprocess.run(program + args, cwd=folder, capture_output=True, stdin=subprocess.DEVNULL, timeout=limit)
    except subprocess.TimeoutExpired:
        return "too slow", b"", b""
    return done.returncode, done.stdout.replace(b"\r\n", b"\n"), done.stderr


def read(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def make(program, folder, more, tokens):
    todo = []
    for name, args in jobs(folder, more, tokens):
        code, out, err = run(program, args, folder)
        if code and "--ids" in args:        # it makes vectors, not text
            code, out, err = run(program, ["embed", "--pooling", "none"] + args, folder)
            if code == 0:
                args = ["embed", "--pooling", "none"] + args
        if code:
            print(f"{name}: exit code {code}, {err.decode('utf-8', 'replace').strip().splitlines()[-1:]}")
        write(folder, name + ".out", out)
        new = os.path.join(folder, name + ".new")
        if os.path.exists(new):
            os.replace(new, os.path.join(folder, name + ".dump"))
        todo.append((name, args, code))
    write(folder, "jobs.json", json.dumps(todo))
    print(len(todo), "things to compare")


def compare(program, folder, job, threads, limit):
    name, args, code = job
    own = f"{name}.{threads}.new"
    args = [own if a.endswith(".new") else a for a in args]
    if "-t" in args:
        args[args.index("-t") + 1] = threads
    begin = time.time()
    got, out, err = run(program, args, folder, limit)
    took = time.time() - begin
    said = err.decode("utf-8", "replace").strip()
    if got != code:
        return f"exit code {got}, not {code}: {said[-600:]}", took
    if out != read(folder, name + ".out"):
        return f"another text: {out[:200]!r}, not {read(folder, name + '.out')[:200]!r}", took
    a, b = read(folder, own), read(folder, name + ".dump")
    if a is not None:
        os.remove(os.path.join(folder, own))
    if a == b:
        return "", took
    if a is None or b is None or len(a) != len(b):
        return f"{a and len(a)} bytes, not {b and len(b)}", took
    a, b = (struct.unpack(f"<{len(x) // 4}f", x) for x in (a, b))
    far = max((abs(x - y), i) for i, (x, y) in enumerate(zip(a, b)))
    return f"{sum(x != y for x, y in zip(a, b))} of {len(a)} numbers differ, by {far[0]:.3g} at {far[1]}: {a[far[1]]} and {b[far[1]]}", took


def main():
    args = argparse.ArgumentParser()
    args.add_argument("what", choices=("make", "check"))
    args.add_argument("folder")
    args.add_argument("program", nargs="+")
    args.add_argument("--models", nargs="*", default=[], help="files, or folders full of them")
    args.add_argument("--tokens", type=int, default=40, help="how many the models read")
    args.add_argument("--threads", default="1")
    args.add_argument("--at-once", type=int, default=4)
    args.add_argument("--limit", type=float, default=300, help="seconds for each")
    args.add_argument("--only", default="", help="names with this in them")
    args = args.parse_args()
    program = [os.path.abspath(p) if os.path.exists(p) else p for p in args.program]
    folder = os.path.abspath(args.folder)
    os.makedirs(folder, exist_ok=True)
    if args.what == "make":
        more = [os.path.join(m, f) for m in args.models if os.path.isdir(m) for f in sorted(os.listdir(m)) if f.endswith(".gguf")]
        return make(program, folder, more + [m for m in args.models if not os.path.isdir(m)], args.tokens)
    todo = [(job, t) for job in json.loads(read(folder, "jobs.json")) for t in args.threads.split(",") if args.only in job[0] and (t == args.threads.split(",")[0] or "-t" in job[1])]
    wrong = 0
    with concurrent.futures.ThreadPoolExecutor(args.at_once) as pool:
        for (job, t), (text, took) in zip(todo, pool.map(lambda j: compare(program, folder, *j, args.limit), todo)):
            wrong += bool(text)
            print(f"{'FAIL' if text else 'ok  '}  {job[0]}, {t} thread{'s' * (t != '1')}, {took:.1f} s  {text}", flush=True)
    print(f"{wrong} of {len(todo)} wrong" if wrong else f"all good ({len(todo)} compared)")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
