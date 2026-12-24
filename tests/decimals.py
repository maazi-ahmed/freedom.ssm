"""Numbers with a point: read from JSON, written as text, rounded and calculated in chat templates, all compared
with Python, which does these things exactly.

    python tests/decimals.py [--count 20000] [--seed 1] [--exe bin/freedom]
"""
import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

TEMPLATE = "{{ x }} {{ x | round(n) }} {{ x | round(n, 'floor') }} {{ x | round(n, 'ceil') }} {{ ('%.' ~ d ~ 'f') % x }} {{ x * y }} {{ x / y }}"


def makers(rng):
    bits = lambda n: struct.unpack("<d", struct.pack("<Q", n))[0]
    power = lambda: 2.0 ** rng.randrange(-1022, 1023)
    return [
        lambda: rng.uniform(-1000, 1000),
        lambda: rng.uniform(1, 10) * 10.0 ** rng.randrange(-300, 300),
        lambda: bits(rng.getrandbits(64)),                                      # any number at all
        lambda: rng.randrange(10**6) / 10.0 ** rng.randrange(1, 6),             # few digits
        lambda: rng.randrange(-2000, 2000) / 2 + rng.choice((0, 0.25, 0.125)),  # in the middle between two
        lambda: rng.randrange(2**53, 2**62) * 1.0,
        power,
        lambda: math.nextafter(power(), rng.choice((0, math.inf))),
        lambda: float(f"{rng.randrange(1, 10**17)}e{rng.randrange(-20, 20)}"),
        lambda: rng.choice((0.0, -0.0, 1e15, 1e16, 1e17, 123456789012345680.0, 1e22, 1e23, 1.7976931348623157e308, 2.2250738585072014e-308, 1e-5, 1e-4, 9.999999999999999e22)),
    ]


def make(count, seed=1):
    rng = random.Random(seed)
    kinds, out = makers(rng), []
    while len(out) < count:
        x, y = rng.choice(kinds)(), rng.uniform(-30, 30)
        if math.isfinite(x) and (x == 0 or abs(x) > 1e-300):        # smaller ones are calculated as 0
            out.append({"x": x, "y": y, "n": rng.randrange(0, 12) if rng.random() < 0.8 else rng.randrange(-5, 25), "d": rng.randrange(0, 12)})
    return out


def text(x):
    if math.isinf(x):
        return "-Infinity" if x < 0 else "Infinity"
    return repr(x)


def expected(x, y, n, d):
    out = [text(x), text(round(x, n))]
    for f in (math.floor, math.ceil):
        v = x * float(f"1e{n}")
        out.append(text(x if abs(v) >= 2**63 else f(v) / 10**n if n >= 0 else float(f(v) * 10**-n)))
    out.append(f"{x:.{d}f}")
    return out + [text(x * y), text(x / y)]


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--count", type=int, default=20000)
    args.add_argument("--seed", type=int, default=1)
    args.add_argument("--exe", default=os.path.join("bin", "freedom.exe" if os.name == "nt" else "freedom"))
    args = args.parse_args()
    todo = make(args.count, args.seed)
    with tempfile.TemporaryDirectory() as folder:
        data, template = os.path.join(folder, "numbers.json"), os.path.join(folder, "numbers.jinja")
        with open(data, "w") as f:
            json.dump(todo, f)
        with open(template, "w") as f:
            f.write(TEMPLATE)
        begin = time.time()
        run = subprocess.run([os.path.abspath(args.exe), "--render", data, "--chat-template-file", template], capture_output=True)
        took = time.time() - begin
    got = run.stdout.decode().split("\0")[:-1]
    if run.returncode or len(got) != len(todo):
        sys.exit(f"{len(got)} answers to {len(todo)}, exit code {run.returncode}: {run.stderr.decode()[-300:]}")
    names = "the number|round|floor|ceil|digits|times|divided".split("|")
    wrong = dict.fromkeys(names, 0)
    for job, line in zip(todo, got):
        want = expected(**job)
        for name, a, b in zip(names, line.split(" "), want):
            if a != b and not (name == "digits" and abs(job["x"]) * 10.0 ** job["d"] > 2.0**60):      # those are written shorter
                wrong[name] += 1
                if wrong[name] <= 3:
                    print(f"{name}: {a}, Python {b}   {job}")
    total = sum(wrong.values())
    print(f"{len(todo)} numbers, {took:.1f} s: " + (", ".join(f"{k} {v}" for k, v in wrong.items() if v) + " wrong" if total else "all good"))
    return total > 0


if __name__ == "__main__":
    sys.exit(main())
