#!/usr/bin/env python3
# Compares what tools/arm64.py makes of single x86-64 instructions with the instructions themselves: these
# run on this computer (x86-64 with AVX2), the others in the emulator Unicorn, both with the same random
# registers, floats and memory.
#
#   python tests/arm64_insns.py [--rounds 24] [--seed 1] [part of a name ...]
#
# Needs nasm and the Python modules unicorn and capstone.
import argparse
import ctypes
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

import capstone
import unicorn as U
import unicorn.arm64_const as A

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import arm64 as T

CODE, DATA, STACK, TABLE, SIZE = 0x10000000, 0x10400000, 0x10500000, 0x12000000, 0x10000
BLOCK = TABLE + SIZE                    # registers of the x86 side: 16 of 8 bytes, 16 of 16 bytes, place, flags
NAMES = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
AR = [getattr(A, f"UC_ARM64_REG_X{i}") for i in range(16)]
AV = [getattr(A, f"UC_ARM64_REG_Q{i}") for i in range(16)]
N, Z, C, V, SIGN, OVER, ALL = T.F_N, T.F_Z, T.F_C, T.F_V, T.F_SIGN, T.F_OVER, T.F_ALL

# rsi, rdi and rbp point into the memory, r8 is a small number, the others are anything
REG = {8: ("rax", "rbx", "r10"), 4: ("eax", "ebx", "r10d"), 2: ("ax", "bx", "r10w"), 1: ("al", "bl", "r10b")}
WORD = {8: "qword", 4: "dword", 2: "word", 1: "byte"}
MASKS = (0, Z, C, C | Z, N | V, N | V | Z, N | SIGN, ALL)


def cases():
    """(name, code, the flags that are looked at afterwards, kind of the floats)"""
    out = []

    def add(code, live=0, kind="i"):
        out.append((code.replace("\n", "; "), code, live, kind))

    turn = 0
    for size in (8, 4, 2, 1):
        a, b, c = REG[size]
        for op in "add sub cmp and or xor test adc sbb".split():
            if op in ("adc", "sbb") and size < 4:
                continue
            forms = [f"{a}, {b}", f"{a}, {a}", f"{c}, {b}", f"{WORD[size]} [rsi+8], {b}"]
            forms += [f"{b}, [rdi+r8*{size}]"] if op != "test" else []
            forms += [f"{a}, {n}" for n in (1, -1, 0, 100, -128)] + [f"{WORD[size]} [rdi+5], 7", f"{WORD[size]} [rsi], -3"]
            forms += [f"{a}, {n}" for n in (0x3FC0, 0x12345678 if size > 2 else 0x1234, -5000)] if size > 1 else ["ah, bl", "cl, dh", "ah, 5"]
            for form in forms:
                for live in (MASKS if form == forms[0] else (MASKS[turn % 8], MASKS[(turn + 3) % 8])):
                    add(f"{op} {form}", live)
                turn += 1
        for op in "inc dec neg not".split():
            if size >= 4 or op in ("inc", "dec"):
                for live in ((0,) if op == "not" else (0, Z, N | V, ALL)):
                    add(f"{op} {b}", live)
                    if op in ("inc", "dec"):
                        add(f"{op} {WORD[size]} [rdi+r8*2+300]", live)
        for op in "shl shr sar rol ror".split():
            for n in (1, 3, 7, size * 8 - 1, "cl"):
                if size < 4 and (n == "cl" or op[0] == "r"):
                    continue
                for live in ((0,) if op[0] == "r" else (0, Z, C, N | SIGN | Z)):
                    add(f"{op} {b}, {n}", live)
            if size >= 4 or op[0] == "s":
                add(f"{op} {WORD[size]} [rsi+4], 2")
        for form in (f"{a}, {b}", f"{a}, [rsi+3]", f"[rdi+r8*{size}], {b}", f"[rdi+r8], {c}", f"{WORD[size]} [rsi+17], 0x55",
                     f"{WORD[size]} [rsi+17], 0", f"{b}, 0x7B", f"[rel spot], {a}", f"{c}, [rel spot+9]", f"{a}, [rdi+5000]", f"{a}, [rdi-300]"):
            add("mov " + form)
        add(f"xchg {a}, {b}")
        add(f"xchg {a}, [rsi+{2 * size}]")
    for code in ("mov ah, bl", "mov dh, 5", "mov cl, ah", "mov [rsi], ah", "mov rax, 0x123456789ABCDEF0", "mov eax, 0xFFFF1234", "mov rbx, -2",
                 "movzx eax, bl", "movzx ebx, bh", "movzx rax, bx", "movzx eax, byte [rsi+7]", "movzx eax, word [rsi+r8*2]",
                 "movsx eax, bl", "movsx rax, bx", "movsx rax, byte [rsi+3]", "movsx eax, word [rsi+3]", "movsxd rax, ebx", "movsxd rax, dword [rsi+9]",
                 "lea rax, [rbx+rcx*4]", "lea rax, [r10+rax*4+16]", "lea eax, [rbx+rcx*2-7]", "lea rax, [rax*8+5]", "lea rbx, [rbx+100000]",
                 "lea rcx, [rcx-70000]", "lea rdx, [rdx+0x12345678]", "lea r9, [rsp+64]", "lea eax, [rbx]", "cqo", "cdq", "cdqe", "bswap eax", "bswap rbx",
                 "push rax\npush rbx\npop rcx\npop rdx", "push rsp\npop rax", "push qword [rsi+8]\npop qword [rdi]", "push -5\npop r9", "push rax\npop rbx\npush rbx\npop rsi",
                 "imul rax, rbx", "imul eax, ebx", "imul ebx, eax, 13", "imul rbx, rax, -7", "imul rax, [rsi+8], 100", "imul r9d, [rdi+4]", "mul rbx", "mul ebx", "mul dword [rsi]",
                 "imul rbx", "imul ecx", "xor edx, edx\nor ebx, 1\ndiv ebx", "xor edx, edx\nor rbx, 1\ndiv rbx", "mov edx, 5\nmov ebx, 9\ndiv rbx",
                 "mov rdx, rbx\nshr rdx, 1\nor rbx, 1\ndiv rbx", "xor edx, edx\nmov dword [rsi], 77\ndiv dword [rsi]",
                 "mov ebx, 1234567\nmovsxd rax, eax\ncqo\nidiv rbx", "mov ecx, -77\nmovsxd rax, eax\ncqo\nidiv ecx", "clc", "stc"):
        add(code)
    for size in (8, 4):
        a, b, c = REG[size]
        for op in ("bt", "bts", "btr", "btc"):
            for live in (0, C):
                for form in (f"{a}, 13", f"{a}, {b}", f"{WORD[size]} [rsi+8], 21"):
                    add(f"{op} {form}", live)
                add(f"movsx {b}, r8b\n{op} [rsi+128], {b}", live)
        for op in ("bsf", "bsr"):                       # with 0, what becomes of the upper half is not defined
            add(f"mov {a}, {a}\n{op} {a}, {b}", Z)
            add(f"mov {a}, {a}\nxor {b}, {b}\n{op} {a}, {b}", Z)
    for live in (C, C | V | OVER, 0):
        add("mul rbx", live)
        add("mul ebx", live)
        add("imul rax, rbx", live & (C | V | OVER))
        add("imul eax, ebx", live)
    for cc in "e ne b ae be a l ge le g s ns o no".split():
        for pair in ("rax, rbx", "eax, 5", "al, bl", "ax, 100", "byte [rsi], 200"):
            add(f"cmp {pair}\nset{cc} cl\ncmov{cc} rdx, r9\ncmov{cc} r11d, [rdi]")
        add(f"test al, bl\nset{cc} cl")
        add(f"test ebx, 0x80000001\nset{cc} cl")
    for code in ("add rax, rbx\nadc rcx, rdx", "sub eax, ebx\nsbb ecx, edx", "add eax, ebx\nsbb ecx, ecx", "stc\nadc eax, 0", "clc\nsbb rax, rbx",
                 "cmp al, bl\nadc ecx, 7", "stc\ninc eax\nadc ebx, 0", "add rax, rbx\ndec rcx\nadc rdx, r9", "cmp eax, ebx\ncmc\nadc ecx, 0",
                 "cmp eax, ebx\nlea ecx, [rax+1]\npushfq\nadd ecx, 5\npopfq\nsetl dl\nseta dh"):
        add(code)
    for n in (0, 1, 7, 8, 31, 32, 33, 64, 100, 300):
        for code in ("rep movsb", "rep movsd", "rep movsq", "rep stosb", "rep stosw", "rep stosd", "rep stosq"):
            add(f"mov ecx, {n}\n{code}")
        add(f"mov ecx, {n}\nlea rsi, [rdi-1]\nrep movsb")
        add(f"mov ecx, {n}\nlea rsi, [rdi-24]\nrep movsb")
        add(f"mov ecx, {n}\nlea rsi, [rdi+5]\nrep movsb")
        for live in (Z, C | Z):
            add(f"mov ecx, {n}\nxor eax, eax\nrepe cmpsb", live)
            add(f"mov ecx, 100\nxor eax, eax\nmov r11, rsi\nxchg rsi, rdi\nrep movsb\nmov rsi, r11\nlea rdi, [rdi-100]\nlea rdi, [rel spot]\nmov ecx, {n}\nrepe cmpsb", live)
        add(f"mov ecx, {n}\nxor eax, eax\nrepe cmpsd", ALL)
        add(f"mov ecx, {n}\nxor ebx, ebx\nrepne scasb", ALL)
        add(f"mov ecx, {n}\nxor ebx, ebx\nmov al, [rdi]\nrepe scasb", ALL)
    for code in ("lodsb", "lodsd", "lodsq", "stosb", "stosw", "stosd", "stosq", "movsb", "movsd", "movsq", "mov ecx, 9\nstd\nrep movsd\ncld"):
        add(code)
    for code in ("lock inc dword [rsi]", "lock dec dword [rsi+8]", "lock xadd [rsi+16], eax", "lock xadd [rsi+16], rbx", "lock or dword [rsi], 0x80000000"):
        for live in (0, Z, N | V | Z, ALL):
            add(code, live)
    for code in ("lock cmpxchg [rsi], ebx", "mov eax, [rsi]\nlock cmpxchg [rsi], ebx", "lock cmpxchg [rdi+8], rbx", "mov rax, [rsi]\nlock cmpxchg [rsi], rbx"):
        for live in (Z, ALL):
            add(code, live)

    # vectors: registers, one register twice, memory
    def both(op, tail="", kind="i", size="oword"):
        for form in (f"xmm0, xmm1{tail}", f"xmm2, xmm2{tail}", f"xmm3, {size} [rsi+32]{tail}", f"xmm4, {size} [rel spot]{tail}"):
            add(f"{op} {form}", 0, kind)

    def three(op, kind="i"):
        for form in ("xmm0, xmm1, xmm2", "xmm0, xmm1, xmm0", "xmm3, xmm3, xmm3", "xmm3, xmm4, oword [rsi+33]"):
            add(f"v{op} {form}", 0, kind)

    for op in "addps subps mulps divps maxps minps haddps cmpltps andps orps xorps andnps".split():
        both(op, kind="f")
        if op != "cmpltps":
            three(op, "f")
    for op in "paddb paddw paddd psubb pcmpeqb pcmpeqd pcmpgtd pmaxub psubusb pavgb phaddw psadbw pmaddwd pmaddubsw pmullw psubw psubd psignb packssdw packsswb packuswb pand por pxor pandn pshufb".split() + [
            "punpck" + x for x in "lbw hbw lwd hwd ldq hdq lqdq hqdq".split()]:
        both(op)
        three(op)
    for op in "addss subss mulss divss maxss minss sqrtss".split():
        both(op, kind="f", size="dword")
    for op in "addsd subsd mulsd divsd maxsd minsd sqrtsd".split():
        both(op, kind="d", size="qword")
    for op in ("fmadd231ps", "fnmadd231ps", "fmadd213ps"):
        three(op, "f")
    for op, kind, size in (("ucomiss", "f", "dword"), ("comiss", "f", "dword"), ("ucomisd", "d", "qword"), ("comisd", "d", "qword")):
        for form in ("xmm0, xmm1", "xmm0, xmm0", f"xmm1, {size} [rsi+8]"):
            add(f"{op} {form}", Z | C | V | OVER, kind)
        add(f"{op} xmm0, xmm1\nseta al\nsetb bl\nsetp cl\nsete dl", 0, kind)
    for n in (1, 4, 15, 16, 31, 40):
        for op in "psllw pslld psrlw psrld psraw psrad".split():
            add(f"{op} xmm1, {n}")
            add(f"v{op} xmm1, xmm2, {n}")
    for n in (0, 0x1B, 0x44, 0x4E, 0x50, 0x55, 0x88, 0x93, 0xA0, 0xB1, 0xD8, 0xDD, 0xE4, 0xEE, 0xF5, 0xFA, 0x39):
        both("pshufd", f", {n}", size="")
        both("shufps", f", {n}", size="")
    for n in (1, 5, 8, 15):
        add(f"psrldq xmm1, {n}")
    for op in ("pabsb", "cvtdq2ps", "movaps", "movdqu", "movups"):
        both(op)
    for form in ("xmm0, xmm1", "xmm2, xmm2", "xmm3, oword [rsi+32]"):       # (not with numbers beyond 2^31, see UNARY)
        add(f"cvtps2dq {form}", 0, "s")
    for code in ("movss xmm0, xmm1", "movss xmm0, [rsi+4]", "movss [rsi+5], xmm1", "movsd xmm0, xmm1", "movsd xmm0, [rsi]", "movsd [rdi+3], xmm1", "movd xmm0, eax",
                 "movq xmm0, rax", "movd eax, xmm1", "movq rax, xmm1", "movq xmm0, xmm1", "movd xmm0, [rsi+4]", "movq xmm0, [rsi+4]", "movd [rsi+4], xmm1", "movq [rsi+4], xmm1",
                 "movhlps xmm0, xmm1", "movlhps xmm0, xmm1", "movhlps xmm1, xmm1", "movhps xmm0, [rsi+5]", "movhps xmm9, [rsi+r8*8]", "movups [rdi+r8*4], xmm3", "movaps [rsi+16], xmm9", "movups xmm8, [rdi+r8*4+80]",
                 "vbroadcastss xmm0, xmm1", "vbroadcastss xmm0, [rsi+4]", "vbroadcastss xmm0, [rsi]", "xorps xmm0, [rel signs]", "andps xmm0, [rel nosign]", "xorpd xmm0, [rel signs2]",
                 "andpd xmm0, [rel nosign2]", "vxorps xmm3, xmm1, [rel signs]", "addps xmm1, [rel ones]", "addps xmm1, [rel half]", "pand xmm1, [rel nibbles]", "paddd xmm1, [rel sevens]",
                 "pshufb xmm1, [rel nibbles]", "pshufb xmm1, [rel order]", "movaps xmm1, [rel big]", "cvtsi2ss xmm0, ebx", "cvtsi2ss xmm0, rbx", "cvtsi2sd xmm0, rbx", "cvtsi2sd xmm0, dword [rsi]",
                 "vcvtph2ps xmm0, xmm1"):
        add(code, 0, "f" if "vcvtph" in code else "i")
    for code, kind in (("movmskpd eax, xmm1", "d"), ("cvtss2sd xmm0, xmm1", "f"), ("cvtss2sd xmm0, [rsi+4]", "f"), ("cvtsd2ss xmm0, xmm1", "d"), ("cvtsd2ss xmm0, [rsi]", "d"),
                       ("vcvtps2ph xmm0, xmm1, 0", "s"), ("vcvtps2ph [rsi+8], xmm1, 0", "s")):
        add(code, 0, kind)
    for op, kind in (("cvtsd2si", "d"), ("cvttsd2si", "d"), ("cvtss2si", "f"), ("cvttss2si", "f")):
        for r in ("rax", "ebx"):
            add(f"{op} {r}, xmm1", 0, kind)
        add(f"cmp eax, ebx\n{op} rcx, xmm1\nsetl dl", 0, kind)
    return out


TABLES = """
        section .rdata align=16
spot:   incbin "random.bin"
        align 16
signs:  times 4 dd 0x80000000
nosign: times 4 dd 0x7FFFFFFF
signs2: times 2 dq 0x8000000000000000
nosign2: times 2 dq 0x7FFFFFFFFFFFFFFF
ones:   times 4 dd 1.0
half:   times 4 dd -0.5
nibbles: times 16 db 0x0F
sevens: times 4 dd 7
order:  db 1, 0, 3, 2, 128, 128, 255, 15, 14, 9, 8, 7, 6, 5, 4, 128
big:    times 4 dd 0x00120000
end:
"""


def entry():
    """Loads all registers from BLOCK, jumps to a snippet, which comes back to "back", and stores them again"""
    kept = "rbx rbp rsi rdi r12 r13 r14 r15".split()
    code = [f"block equ {BLOCK}"] + [f"push {r}" for r in kept] + ["sub rsp, 168"]
    code += [f"movups [rsp+{16 * i}], xmm{i + 6}" for i in range(10)] + ["mov [block+400], rsp", "ldmxcsr [block+408]"]
    code += [f"movups xmm{i}, [block+{128 + 16 * i}]" for i in range(16)] + ["push 0x202", "popfq"]
    code += [f"mov {r}, [block+{8 * i}]" for i, r in enumerate(NAMES)] + ["jmp [block+384]", "back:"]
    code += [f"mov [block+{8 * i}], {r}" for i, r in enumerate(NAMES)] + ["mov rsp, [block+400]", "pushfq", "pop qword [block+392]", "cld"]
    code += [f"movups [block+{128 + 16 * i}], xmm{i}" for i in range(16)] + ["ldmxcsr [block+412]"]
    code += [f"movups xmm{i + 6}, [rsp+{16 * i}]" for i in range(10)] + ["add rsp, 168"]
    return code + [f"pop {r}" for r in reversed(kept)] + ["ret"]


class Snippets:
    """All cases in one program for each processor"""

    def __init__(self, todo, rng):
        with tempfile.TemporaryDirectory() as folder:
            lines = ["bits 64", "default rel", f"section .text start=0 vstart={CODE}"] + entry()
            for i, (_, code, _, _) in enumerate(todo):
                lines += [f"s{i}:", code, f"e{i}: nop", "jmp back"]
            lines += [TABLES.replace("section .rdata align=16", f"section .rdata follows=.text align=16 vstart={TABLE}"), "section .index follows=.rdata align=16 vstart=0"]
            lines += [f"dd s{i}, e{i}" for i in range(len(todo))] + ["dd end"]
            with open(os.path.join(folder, "t.asm"), "w") as f:
                f.write("\n".join(lines) + "\n")
            with open(os.path.join(folder, "random.bin"), "wb") as f:
                f.write(rng.randbytes(512))
            run = subprocess.run(["nasm", "-f", "bin", "t.asm", "-o", "t.bin"], cwd=folder, capture_output=True, text=True)
            if run.returncode:
                sys.exit(run.stderr)
            with open(os.path.join(folder, "t.bin"), "rb") as f:
                image = f.read()
        count = 2 * len(todo) + 1
        index = struct.unpack(f"<{count}I", image[-4 * count:])
        self.places = list(zip(index[:-1:2], index[1::2]))
        self.x86 = image[:self.places[-1][1] - CODE + 6]
        size = index[-1] - TABLE
        start = len(self.x86) + 15 & ~15
        self.tables = image[start:start + size]
        data = TABLE
        at = {"text_begin": CODE, "text_end": CODE + len(self.x86), "rdata_begin": data, "rdata_end": data + size, "data_begin": data + size, "data_end": data + size, "mbss_end": data + size}
        t = T.Translator(b"\0" * data + self.tables, at, {})
        t.place.update({"unix_start": 0, "on_crash": 0, "on_ctrl_c": 0, "c_main": 0, "c_thread": 0})
        t.runtime()
        md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        md.detail = True
        self.arm = []
        for (_, _, live, _), (a, b) in zip(todo, self.places):
            insns = list(md.disasm(self.x86[a - CODE:b - CODE + 1], a))         # with the nop behind it
            behind = [0] * len(insns)
            wanted = live
            for i in range(len(insns) - 2, -1, -1):
                behind[i] = wanted
                wanted = T.flags_read(insns[i]) | wanted & ~T.flags_written(insns[i])
            behind[-1] = live
            first = len(t.words)
            t.program(insns, behind, [], set())
            self.arm.append((first, t.place[b]))
        t.resolve()
        self.start = data - t.rdata + t.text                                    # the constants are at the same address then
        self.code = struct.pack(f"<{len(t.words)}I", *t.words)
        self.arm = [(self.start + 4 * a, self.start + 4 * b) for a, b in self.arm]


def number(rng, bits):
    k = rng.randrange(6)
    if k == 0:
        return rng.choice((0, 1, 2, (1 << bits) - 1, 1 << (bits - 1), (1 << (bits - 1)) - 1))
    return rng.getrandbits(bits) if k > 2 else rng.getrandbits(bits) & rng.getrandbits(bits)


F32 = [0.0, -0.0, 1.0, -1.0, 0.5, 2.5, -2.5, 1e20, -1e20, 2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0, math.inf, -math.inf, math.nan, 1e-40]
F64 = [0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 1e100, 2147483647.0, 2147483648.0, -2147483648.0, 9.3e18, -9.3e18, 9223372036854775807.0, math.inf, -math.inf, math.nan]


def floats(rng, kind, n):
    out = b""
    while len(out) < n:
        if kind == "f":
            out += struct.pack("<f", rng.choice(F32) if rng.randrange(4) == 0 else rng.uniform(-100, 100))
        elif kind == "s":
            out += struct.pack("<f", rng.uniform(-3e4, 3e4))
        elif kind == "d":
            out += struct.pack("<d", rng.choice(F64) if rng.randrange(4) == 0 else rng.uniform(-1e4, 1e4))
        else:
            out += rng.choice((rng.randbytes(8), b"\0\x7f\x80\xff\x01\xfe\x10\xef"))
    return out[:n]


def same_floats(a, b, code, letter, lanes):
    """Equal, or both not a number.  A maximum may be a tiny number where the other one is 0, and the packed
    maximum of two zeros, or with something that is no number, may be another one"""
    any_nan = any(x in code for x in ("maxps", "minps"))
    tiny = 2.0 ** (-126 if letter == "f" else -1022)
    for x, y in zip(struct.unpack(f"<{lanes}{letter}", a), struct.unpack(f"<{lanes}{letter}", b)):
        if "max" in code or "min" in code:
            x, y = (0.0 if abs(v) < tiny else v for v in (x, y))
        if struct.pack("<" + letter, x) == struct.pack("<" + letter, y) or math.isnan(x) and math.isnan(y):
            continue
        if any_nan and (x == y or math.isnan(x) or math.isnan(y)):
            continue
        return False
    return True


class This:
    """The processor of this computer"""

    def __init__(self, parts):
        for at, n in ((CODE, len(parts.x86)), (DATA, SIZE), (STACK, SIZE), (TABLE, 2 * SIZE)):
            if os.name == "nt":
                alloc = ctypes.windll.kernel32.VirtualAlloc
                alloc.restype, alloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
                got = alloc(at, n, 0x3000, 0x40)                                # reserved and committed, may be run
            else:
                alloc = ctypes.CDLL(None).mmap
                alloc.restype, alloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t] + 3 * [ctypes.c_int] + [ctypes.c_long]
                got = alloc(at, n, 7, 0x100022, -1, 0)                          # private, at this address
            if got != at:
                sys.exit(f"no memory at {at:#x}")
        self.write(CODE, parts.x86)
        self.write(BLOCK + 408, struct.pack("<2I", 0x9FC0, 0x1F80))             # tiny numbers are 0, as in the program
        self.call = ctypes.CFUNCTYPE(None)(CODE)

    write = staticmethod(lambda at, data: ctypes.memmove(at, bytes(data), len(data)))
    read = staticmethod(ctypes.string_at)

    def run(self, regs, vectors, first, _):
        self.write(BLOCK, struct.pack("<16Q", *regs) + b"".join(vectors) + struct.pack("<Q", first))
        self.call()
        out = self.read(BLOCK, 400)
        return "", list(struct.unpack("<16Q", out[:128])), [out[i:i + 16] for i in range(128, 384, 16)], struct.unpack("<Q", out[392:])[0]


class Arm:
    """The emulator"""

    def __init__(self, parts):
        self.mu = mu = U.Uc(U.UC_ARCH_ARM64, U.UC_MODE_ARM)
        mu.ctl_set_cpu_model(A.UC_CPU_ARM64_MAX)
        first = parts.start & -0x1000
        mu.mem_map(first, (parts.start + len(parts.code) + 0xFFF & -0x1000) - first)
        mu.mem_write(parts.start, parts.code)
        for at in (DATA, STACK, TABLE):
            mu.mem_map(at, SIZE)
        self.write, self.read = mu.mem_write, lambda at, n: bytes(mu.mem_read(at, n))

    def run(self, regs, vectors, first, last):
        mu = self.mu
        for r, value in zip(AR, regs):
            mu.reg_write(r, value)
        for r, value in zip(AV, vectors):
            mu.reg_write(r, int.from_bytes(value, "little"))
        mu.reg_write(A.UC_ARM64_REG_NZCV, 0x20000000)
        mu.reg_write(A.UC_ARM64_REG_FPCR, 1 << 24)
        mu.reg_write(A.UC_ARM64_REG_X28, 0)
        try:
            mu.emu_start(first, last, count=20000)
        except U.UcError as e:
            return str(e), [], [], 0
        return "", [mu.reg_read(r) for r in AR], [mu.reg_read(r).to_bytes(16, "little") for r in AV], mu.reg_read(A.UC_ARM64_REG_NZCV) >> 28


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--rounds", type=int, default=24)
    args.add_argument("--seed", type=int, default=1)
    args.add_argument("names", nargs="*")
    args = args.parse_args()
    rng = random.Random(args.seed)
    todo = [c for c in cases() if not args.names or any(n in c[0] for n in args.names)]
    parts = Snippets(todo, rng)
    this, arm = This(parts), Arm(parts)
    wrong = 0
    for (name, code, live, kind), (xa, xb), (aa, ab) in zip(todo, parts.places, parts.arm):
        for turn in range(args.rounds):
            regs = [number(rng, 64) for _ in range(16)]
            regs[4], regs[5], regs[6], regs[7], regs[8] = STACK + 0x8000, DATA + 0x3000, DATA + 0x1000, DATA + 0x2000, rng.randrange(60)
            memory = floats(rng, kind, 0x100) * 0x60
            vectors = [floats(rng, kind, 16) for _ in range(16)]
            results = []
            for cpu, first, last in ((this, xa, xb), (arm, aa, ab)):
                cpu.write(DATA, memory)
                cpu.write(TABLE, parts.tables)
                cpu.write(STACK + 0x7F00, b"\0" * 0x100)
                results.append(cpu.run(regs, vectors, first, last) + (cpu.read(DATA, 0x6000) + cpu.read(TABLE, len(parts.tables)),))
            (ex, rx, vx, fx, mx), (ea, ra, va, fa, ma) = results
            over = fx >> 2 if "comis" in code else fx >> 11
            fx = (fx >> 7 & 1) * N | (fx >> 6 & 1) * Z | (~fx & 1) * C | (over & 1) * V
            text = ""
            if ex or ea:
                text = f"x86: {ex or 'fine'}, ARM64: {ea or 'fine'}"
            for i, (a, b) in enumerate(zip(rx, ra)):
                if a != b and not text:
                    text = f"{NAMES[i]}: x86 {a:#x}, ARM64 {b:#x}"
            for i, (a, b) in enumerate(zip(vx, va)):
                if a != b and not text and not (kind in "fsd" and same_floats(a, b, code, "d" if kind == "d" else "f", 2 if kind == "d" else 4)) and not (
                        "cvtps2dq" not in code and kind == "f" and same_floats(a, b, code, "f", 4)):
                    text = f"xmm{i}: x86 {a.hex()}, ARM64 {b.hex()}"
            if mx != ma and not text:
                k = next(i for i in range(len(mx)) if mx[i] != ma[i])
                text = f"memory+{k:#x}: x86 {mx[k:k + 16].hex()}, ARM64 {ma[k:k + 16].hex()}"
            mask = live & 15
            if live & N and live & V and not live & (SIGN | OVER):              # only whether they differ
                fx, fa = (f & ~(N | V) | (bool(f & N) != bool(f & V)) * N for f in (fx, fa))
                mask &= ~V
            if (fx ^ fa) & mask and not text:
                text = f"flags NZCV: x86 {fx & mask:04b}, ARM64 {fa & mask:04b}"
            if text:
                wrong += 1
                print(f"{name}   (looked at: {live:06b}, round {turn})\n    {text}\n    rax {regs[0]:#x} rbx {regs[3]:#x} rcx {regs[1]:#x} rdx {regs[2]:#x} r8 {regs[8]:#x}")
                break
    print(f"{len(todo)} cases, {args.rounds} rounds each, {wrong} wrong")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
