#!/usr/bin/env python3
"""Layers on graphics processors: do they calculate what the processor calculates?

    python tests/gpu.py PROGRAM MODEL [--device 0] [--none]       a real model: texts, scores, the server
    python tests/gpu.py PROGRAM types [--device 0] [--tiles]      small models of all types of weights (needs numpy)

MODEL is a file, or what `freedom run` takes.  A driver that calculates on the processor will do: lavapipe, the
package mesa-vulkan-drivers.  --none: this computer has no Vulkan, and everything must work without it.
--tiles: the device has matrix units, and they are to be used for these short texts, too."""
import argparse
import array
import concurrent.futures
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

PROMPTS = {"What is the capital of France?": "Paris", "What is the capital of Germany?": "Berlin", "What is the capital of Italy?": "Rome"}
TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "text.txt")
wrong = 0


def check(name, good, more=""):
    global wrong
    wrong += not good
    print("ok  " if good else "FAIL", name, "" if good else more, flush=True)


def run(*args, **more):
    done = subprocess.run(args, capture_output=True, stdin=subprocess.DEVNULL, timeout=600, **more)
    return done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")


def serve(program, model, options):
    """Several requests at the same time -> their texts, and what the server says about itself"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen([program, "serve", model, "--port", str(port), "-np", "2", *options], stdout=log, stderr=log, stdin=subprocess.DEVNULL)

        def ask(prompt):
            body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 24}
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as reply:
                return json.loads(reply.read())["choices"][0]["message"]["content"]
        try:
            for _ in range(600):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                    break
                except OSError:
                    if server.poll() is not None:
                        break
                    time.sleep(0.1)
            with concurrent.futures.ThreadPoolExecutor(len(PROMPTS)) as pool:
                texts = list(pool.map(ask, PROMPTS))
        except OSError as e:
            texts = [f"{e}, exit code {server.poll()}"]
        finally:
            server.terminate()
            server.wait(30)
        log.seek(0)
        return texts, log.read().decode("utf-8", "replace")


def with_worker(program, there, model, ids):
    """The scores when a worker, on the device, has the first layers"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        worker = subprocess.Popen([program, "worker", "--port", str(port), *there], stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        try:
            for _ in range(100):        # (it listens at once, or not at all)
                log.seek(0)
                if b"waiting" in log.read() or worker.poll() is not None:
                    break
                time.sleep(0.1)
            return scores(program, ["-dev", "none", "--workers", f"127.0.0.1:{port}"], model, ids)
        finally:
            worker.terminate()
            worker.wait(30)


def scores(program, options, model, ids):
    """The scores after every token -> a list of them, one after the other; or what the program complains about"""
    with tempfile.TemporaryDirectory() as folder:
        out = os.path.join(folder, "scores")
        code, said, err = run(program, "-m", model, "--ids", ids, "--dump", out, "-c", "512", *options)
        if "VUID-" in said + err:       # with VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
            return (said + err)[(said + err).index("VUID-") - 60:][:900]
        if code or not os.path.exists(out):
            return f"exit code {code}: {err[-400:]}"
        with open(out, "rb") as f:
            return array.array("f", f.read())


def compare(name, here, there, tokens, most):
    """most: how far they may be from each other, relative to their size"""
    if isinstance(here, str) or isinstance(there, str) or len(here) != len(there):
        return check(name, False, f"{str(here)[:400]}\n{str(there)[:400]}")
    row = len(here) // tokens
    size = sum(x * x for x in here) ** 0.5
    far = sum((x - y) ** 2 for x, y in zip(here, there)) ** 0.5 / size
    same = sum(max(range(row), key=here[t * row:t * row + row].__getitem__) == max(range(row), key=there[t * row:t * row + row].__getitem__) for t in range(tokens))
    if far == 0:
        name += " (done here)"          # (no program for the device has this type)
    check(f"{name}: {far:.2g} apart, {same} of {tokens} times the same best token", far <= most)        # (not a number is false, too)


def types(program, there):
    import weights
    with tempfile.TemporaryDirectory() as folder:
        ids = os.path.join(folder, "ids")
        with open(ids, "w") as f:
            f.write(" ".join(str(i * i * 31 % 290 + 3) for i in range(24)))

        def one(kind):
            path = os.path.join(folder, kind)
            with open(path, "wb") as f:
                f.write(weights.model(kind))
            return [scores(program, o + ["--kv", "f32", "-t", "2"], path, ids) for o in (["-dev", "none"], there)]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for kind, both in zip(weights.TYPES, pool.map(one, weights.TYPES)):
                compare(kind, *both, 24, 0.05)


def real(program, model, there, none):
    code, out, err = run(program, "devices")
    print(out.strip(), err.strip())
    check("devices", code == 0 and bool(re.match(r"0: \S", out)) != none, f"exit code {code}")
    if hasattr(os, "symlink") and os.name != "nt":
        with tempfile.TemporaryDirectory() as folder:   # the program is somewhere with spaces, and is called through a link
            os.mkdir(os.path.join(folder, "a folder"))
            shutil.copy(program, os.path.join(folder, "a folder", "the program"))
            os.symlink(os.path.join(folder, "a folder", "the program"), os.path.join(folder, "link"))
            check("a path with spaces", run(os.path.join(folder, "link"), "devices")[:2] == (code, out))
    for prompt, word in PROMPTS.items():
        code, text, err = run(program, "run", model, "-p", prompt, "--temp", "0", "-n", "24", *there)
        check(f"{text.strip()!r}", code == 0 and word in text, f"exit code {code}\n{err}")
        check("  " + (re.search(r".*(layers on|no graphics).*", err) or [""])[0], bool(re.search(r"\d+ of \d+ layers on ", err)) != none, err)
    with tempfile.TemporaryDirectory() as folder:
        code, out, err = run(program, "-m", model, "--tokenize", TEXT)
        some = out.split()[:48]
        ids = os.path.join(folder, "ids")
        with open(ids, "w") as f:
            f.write(" ".join(some))
        check("tokens", code == 0 and len(some) == 48, err)
        here = scores(program, ["-dev", "none"], model, ids)
        compare("scores", here, scores(program, there, model, ids), 48, 0.1)
        if not none:
            compare("scores with a worker on the device", here, with_worker(program, there, model, ids), 48, 0.1)
    texts, log = serve(program, model, there)
    check("server, several requests at the same time", len(texts) == len(PROMPTS) and all(w in t for w, t in zip(PROMPTS.values(), texts)), f"{texts}\n{log}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("program")
    args.add_argument("model")
    args.add_argument("--device", default="0")
    args.add_argument("--none", action="store_true")
    args.add_argument("--tiles", action="store_true")
    args = args.parse_args()
    program = os.path.abspath(args.program)
    there = ["-ngl", "99", "-dev", args.device]
    if args.tiles:
        out = run(program, "devices")[1]
        check("matrix units", re.search(rf"(?m)^{args.device}: .*matrix units", out), out)
        there += ["--tiles-from", "4"]
    if args.model == "types":
        types(program, there)
    else:
        real(program, args.model, there, args.none)
    print(f"{wrong} wrong" if wrong else "all good")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
