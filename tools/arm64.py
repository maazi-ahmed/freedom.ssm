#!/usr/bin/env python3
# ======================================================================
# arm64.py - the program for ARM64 processors, made from the same assembly
#
#   python tools/arm64.py [-o bin/freedom-arm64] [--work FOLDER] [--map FILE]
#
# NASM assembles src/main.asm for Linux (with -DARM64) into x86-64 machine code.  Every instruction
# of it is then translated here into one or a few of ARM64, and the result is written as a program of
# its own.  Nothing is translated or interpreted while the program runs, and no compiler, linker or
# library is needed: only Python, NASM and the module capstone, which takes x86-64 code apart.
#
#   registers   rax rcx rdx rbx rsp rbp rsi rdi r8-r15 are x0-x15, xmm0-xmm15 are v0-v15.  rsp is an
#               ordinary register here: the real sp only serves the signals.
#   flags       kept as after an ARM comparison: C is the opposite of the carry of x86.  Most flags
#               are never looked at; which ones are is found out first (class Flags).
#   memory      a store of x86 is seen by other threads in the order of the program, one of ARM is not.
#               In the files where threads meet (strict_parts), barriers keep that order.
#   addresses   the source holds 32-bit offsets of code and data in its tables.  The program is
#               assembled twice, the second time with the sections moved: what differs is an offset.
# ======================================================================
import argparse
import bisect
import os
import re
import struct
import subprocess
import sys
from contextlib import contextmanager

import capstone
import capstone.x86 as X
from capstone.x86 import X86_OP_IMM as IMM, X86_OP_MEM as MEM, X86_OP_REG as REG

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm64_enc as E

PAGE = 0x10000                          # segments fit pages of 4, 16 and 64 KB
SIGNAL_STACK = 0x10000                  # for the first thread; the others have it below their stack
THREAD_SIGNALS = 0x1E0000               # how far below the top of the stack of a thread that is
STRICT = ("pool_run", "desk_take", "serve", "hub_init", "plat_thread", "plat_exit")     # a label of each file that surely is one

# ---- registers -------------------------------------------------------

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10 = range(11)
T0, T1, T2, T3, T4, T5, T6 = 16, 17, 19, 20, 21, 22, 23         # free for every instruction
T_ADDR, T_CNT, T_FLAGS = 24, 25, 26
BASE = 28                               # address of the image
V0, V1, V2, V3, V4 = 16, 17, 18, 19, 20


def _registers():
    """x86 register -> (number, bytes, 1 = the second byte of it)"""
    names = ["rax eax ax al", "rcx ecx cx cl", "rdx edx dx dl", "rbx ebx bx bl",
             "rsp esp sp spl", "rbp ebp bp bpl", "rsi esi si sil", "rdi edi di dil"]
    names += [f"r{i} r{i}d r{i}w r{i}b" for i in range(8, 16)]
    table = {}
    for number, row in enumerate(names):
        for name, size in zip(row.split(), (8, 4, 2, 1)):
            table[getattr(X, "X86_REG_" + name.upper())] = (number, size, 0)
    for number, name in enumerate(("AH", "CH", "DH", "BH")):
        table[getattr(X, "X86_REG_" + name)] = (number, 1, 1)
    return table


GPR = _registers()
XMM = {getattr(X, f"X86_REG_XMM{i}"): i for i in range(16)}
LOG2 = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}

# ---- flags -----------------------------------------------------------

F_N, F_Z, F_C, F_V = 8, 4, 2, 1
F_SIGN, F_OVER = 16, 32                 # N or V is looked at alone, not only whether they differ
F_ALL = 63

# condition -> (ARM condition, the flags it looks at).  After ucomiss, V is the parity flag.
CONDITIONS = {}
for _names, _arm, _flags in (
        ("e z", E.EQ, F_Z), ("ne nz", E.NE, F_Z),
        ("b c nae", E.LO, F_C), ("ae nb nc", E.HS, F_C),
        ("be na", E.LS, F_C | F_Z), ("a nbe", E.HI, F_C | F_Z),
        ("l nge", E.LT, F_N | F_V), ("ge nl", E.GE, F_N | F_V),
        ("le ng", E.LE, F_N | F_V | F_Z), ("g nle", E.GT, F_N | F_V | F_Z),
        ("s", E.MI, F_N | F_SIGN), ("ns", E.PL, F_N | F_SIGN),
        ("o p pe", E.VS, F_V | F_OVER), ("no np po", E.VC, F_V | F_OVER)):
    for _name in _names.split():
        CONDITIONS[_name] = (_arm, _flags)

WRITES_ALL = set("add sub cmp adc sbb neg imul mul and or xor test ucomiss ucomisd comisd comiss popf popfq "
                 "idiv div shl shr sar rol ror".split())
WRITES_ALL |= {"lock " + m for m in "xadd cmpxchg add sub or and xor".split()}


def condition_of(m):
    """The condition in the name of a jump, a cmov or a set, or None."""
    for front in ("cmov", "set", "j"):
        if m.startswith(front):
            return CONDITIONS.get(m[len(front):])
    return None


def flags_read(ins):
    m = ins.mnemonic
    c = condition_of(m)
    if c:
        return c[1]
    if m in ("adc", "sbb", "cmc"):
        return F_C
    return F_ALL if m in ("pushf", "pushfq") else 0


def flags_written(ins):
    """Those that surely are new afterwards: nothing happens to them when a count is 0."""
    m = ins.mnemonic
    if m[:3] == "rep" or m in ("shl", "shr", "sar") and ins.operands[1].type == REG:
        return 0
    if m in WRITES_ALL:
        return F_ALL
    if m in ("inc", "dec", "lock inc", "lock dec"):
        return F_ALL & ~F_C
    if m in ("bt", "btc", "btr", "bts", "clc", "stc", "cmc"):
        return F_C
    return F_Z if m in ("bsf", "bsr") else 0


def live_flags(insns, index, taken):
    """Which flags are still looked at behind every instruction, through calls and returns, too.
    taken = the addresses that are kept in tables or loaded: where a jump through a register can lead."""
    count = len(insns)
    reads = [flags_read(i) for i in insns]
    keeps = [F_ALL & ~flags_written(i) for i in insns]
    PLAIN, JUMP, COND, CALL, RET, FAR = range(6)        # FAR: a jump through a register
    kind, target = [PLAIN] * count, [-1] * count
    for i, ins in enumerate(insns):
        m = ins.mnemonic
        if m == "ret":
            kind[i] = RET
        elif m == "call" or m[0] == "j":
            op = ins.operands[0]
            if op.type == IMM:
                target[i] = index[op.imm]
                kind[i] = CALL if m == "call" else JUMP if m == "jmp" else COND
            else:
                kind[i] = CALL if m == "call" else FAR
    taken = sorted(index[a] for a in taken)
    before, behind = [0] * (count + 1), [0] * count
    wanted = [0] * (count + 1)          # what whoever called the function that is here looks at afterwards
    changed = True
    while changed:
        changed = False
        far = 0
        for i in taken:
            far |= before[i]
        for i in range(count - 1, -1, -1):
            k = kind[i]
            if k == PLAIN or k == CALL:
                live = before[i + 1]
            elif k == COND:
                live = before[i + 1] | before[target[i]]
            elif k == JUMP:
                live = before[target[i]]
            elif k == RET:
                live = wanted[i]
            else:
                live = far
            new = reads[i] | live & keeps[i]
            if live != behind[i] or new != before[i]:
                behind[i], before[i], changed = live, new, True
        anywhere = 0
        for i in range(count):
            k, w = kind[i], wanted[i]
            if k == CALL:
                back = before[i + 1]
                if target[i] < 0:
                    anywhere |= back
                elif back & ~wanted[target[i]]:
                    wanted[target[i]] |= back
                    changed = True
            elif k == JUMP or k == COND:
                if w & ~wanted[target[i]]:
                    wanted[target[i]] |= w
                    changed = True
            elif k == FAR:
                anywhere |= w
            if k in (PLAIN, CALL, COND) and w & ~wanted[i + 1]:
                wanted[i + 1] |= w
        for i in taken:
            if anywhere & ~wanted[i]:
                wanted[i] |= anywhere
                changed = True
    return behind


# ---- the x86-64 program ----------------------------------------------

def nasm(root, work, name, include=None):
    """Assembles the program -> its bytes, its sections of code, its labels"""
    wrap, out, table = (os.path.join(work, name + end) for end in (".asm", ".bin", ".map"))
    with open(wrap, "w", encoding="utf-8") as f:
        f.write('[map all %s]\n%%include "main.asm"\n' % os.path.relpath(table, root).replace(os.sep, "/"))
    command = ["nasm", "-f", "bin", "-O2", "-w-reloc-rel-dword", "-w-reloc-abs-dword", "-w-reloc-abs-qword"]
    if include:
        command += ["-I", include]
    command += ["-I", os.path.join(root, "src"), "-DLINUX", "-DARM64", wrap, "-o", out]
    run = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def done():
        text = run.communicate()[0]
        if run.returncode:
            raise SystemExit("nasm: " + text)
        with open(table, encoding="utf-8", errors="replace") as f:
            text = f.read()
        number = r"([0-9A-Fa-f]+)"
        code = [(int(a, 16), int(b, 16), int(c, 16)) for a, b, c, n in
                re.findall(rf"^\s*{number}\s+{number}\s+{number}\s+{number}\s+\S+\s+\.text\S*$", text, re.M)]
        code = [(address, start, stop) for address, start, stop in code if stop > start]
        labels = {name: int(a, 16) for a, name in re.findall(rf"^\s*[0-9A-Fa-f]+\s+{number}\s+(\S+)$", text, re.M)}
        with open(out, "rb") as f:
            return f.read(), code, labels
    return done


def moved_sections(root, work):
    """A copy of elf64.inc with the code 0x1000, the constants 0x4000 and the data 0x9000 further back"""
    with open(os.path.join(root, "src", "elf64.inc"), encoding="utf-8") as f:
        text = f.read()
    for name, room in ((".text", 0x1000), (".rdata", 0x3000), (".data", 0x5000)):
        line = re.search(rf"^section {re.escape(name)}\s+progbits follows=(\S+)\s.*$", text, re.M)
        pad = ".pad" + name.replace(".", "_")
        text = text.replace(line.group(0), (
            f"section {pad} progbits follows={line.group(1)} align=0x1000 vfollows={line.group(1)} valign=0x1000\n"
            f"        times {room} db 0\n" + line.group(0).replace("follows=" + line.group(1), "follows=" + pad)))
    folder = os.path.join(work, "moved")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "elf64.inc"), "w", encoding="utf-8") as f:
        f.write(text)
    return folder


class Program:
    """The x86-64 program: its code taken apart, and the places in its tables that hold offsets"""

    def __init__(self, root, work):
        jobs = nasm(root, work, "arm64_a"), nasm(root, work, "arm64_b", moved_sections(root, work))
        (self.image, code, self.labels), (other, code_b, labels_b) = (job() for job in jobs)
        self.insns = self.decode(self.image, code)
        self.index = {ins.address: i for i, ins in enumerate(self.insns)}
        self.strict = self.strict_parts(code)
        at = self.at = {name: self.labels[name] for name in (
            "text_begin", "text_end", "rdata_begin", "rdata_end", "data_begin", "data_end", "mbss_end")}
        parts = ((at["text_begin"], at["text_end"]), (at["rdata_begin"], at["rdata_end"]), (at["data_begin"], at["mbss_end"]))
        moves = [labels_b[name] - at[name] for name in ("text_begin", "rdata_begin", "data_begin")]
        if len(set(moves)) != 3:
            raise SystemExit("the sections did not move")

        def moved(value):
            """Where something is in the second program"""
            for (low, high), by in zip(parts, moves):
                if low <= value < high or value == high == at["mbss_end"]:
                    return value + by
            return value

        # the code must be the same but for the distances
        second = self.decode(other, code_b)
        if len(second) != len(self.insns):
            raise SystemExit("the two programs differ")
        for a, b in zip(self.insns, second):
            if a.mnemonic != b.mnemonic or moved(a.address) != b.address:
                raise SystemExit(f"the two programs differ at {a.address:#x}")
            if a.bytes == b.bytes:
                continue
            for x, y in zip(a.operands, b.operands):
                if x.type == IMM and x.imm != y.imm and not ((a.mnemonic[0] == "j" or a.mnemonic == "call") and moved(x.imm) == y.imm):
                    raise SystemExit(f"an offset inside the code at {a.address:#x}: {a.mnemonic} {a.op_str}")
                if x.type == MEM and x.mem.base == X.X86_REG_RIP:
                    if moved(self.target(a, x.mem)) != self.target(b, y.mem):
                        raise SystemExit(f"a strange address at {a.address:#x}: {a.mnemonic} {a.op_str}")
                elif x.type == MEM and x.mem.disp != y.mem.disp:
                    raise SystemExit(f"an offset inside the code at {a.address:#x}: {a.mnemonic} {a.op_str}")

        self.offsets = []               # (address, what it points to)
        for begin, end in ((at["rdata_begin"], at["rdata_end"]), (at["data_begin"], at["data_end"])):
            i, by = begin, moved(begin) - begin
            while i < end:
                if self.image[i] == other[i + by]:
                    i += 1
                    continue
                for k in range(i, max(begin, i - 4) - 1, -1):   # the first byte of it may be the same
                    a, b = (struct.unpack_from("<I", p, q)[0] for p, q in ((self.image, k), (other, k + by)))
                    if a != b and moved(a) == b and (not self.is_code(a) or a in self.index):
                        break
                else:
                    raise SystemExit(f"a strange number in a table at {i:#x}")
                self.offsets.append((k, a))
                i = k + 4

    @staticmethod
    def decode(image, code):
        md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        md.detail = True
        insns = []
        for address, start, stop in code:
            insns += md.disasm(image[start:stop], address)
            end = insns[-1].address + insns[-1].size - address + start
            if any(b not in (0, 0x90, 0xCC) for b in image[end:stop]):
                raise SystemExit(f"no instruction at {address - start + end:#x}: {image[end:end + 16].hex()}")
        return insns

    @staticmethod
    def target(ins, mem):
        return ins.address + ins.size + mem.disp

    def is_code(self, address):
        return self.at["text_begin"] <= address < self.at["text_end"]

    def taken(self):
        """All places in the code whose address is used"""
        found = {to for _, to in self.offsets if self.is_code(to)}
        for ins in self.insns:
            if ins.mnemonic == "lea" and ins.operands[1].mem.base == X.X86_REG_RIP:
                to = self.target(ins, ins.operands[1].mem)
                if self.is_code(to):
                    found.add(to)
        return found

    def strict_parts(self, code):
        """The sections of code (one for each file) where the order of loads and stores is kept: those above, and all that
        lock something.  A lone "lock xadd" only takes the next chunk of a job, and says nothing about other data"""
        starts = sorted(code)
        locks = [i.address for i in self.insns if i.mnemonic.startswith("lock ") and i.mnemonic != "lock xadd"]
        found = [(a, a + stop - start) for a, start, stop in starts if any(a <= at < a + stop - start for at in locks)]
        for name in STRICT:
            address = self.labels[name]
            found.append(next((a, a + stop - start) for a, start, stop in starts if a <= address < a + stop - start))
        return found


# ---- translation -----------------------------------------------------

class Ref:
    """Where a load or a store goes: a base register and a distance, or a second register"""
    __slots__ = ("base", "disp", "index", "shift", "private")

    def __init__(self, base, disp=0, index=None, shift=0, private=False):
        self.base, self.disp, self.index, self.shift, self.private = base, disp, index, shift, private


def fits(disp, size):
    return -256 <= disp < 256 or 0 <= disp < 4096 * size and disp % size == 0


def signed(value, size):
    bits = size * 8
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


class Translator:
    def __init__(self, image, at, labels):
        self.image, self.at, self.labels = image, at, labels
        self.words = []                 # the ARM64 code
        self.fixes = []                 # (number of the word, kind, target, register or condition)
        self.place = {}                 # x86 address or name -> number of the word
        self.live = F_ALL               # the flags that are looked at behind this instruction
        self.strict = False
        self.text = PAGE                # where the code will be; the constants come behind it
        self.rdata = None
        self.signal_stack = (at["mbss_end"] + 128 + SIGNAL_STACK + 15) & ~15

    def emit(self, *words):
        self.words.extend(words)

    def label(self, name):
        self.place[name] = len(self.words)

    def to(self, kind, target, extra=0):
        """An instruction with the distance to an x86 address or a name in it"""
        self.fixes.append((len(self.words), kind, target, extra))
        self.words.append(0)

    def hole(self):
        self.words.append(0)
        return len(self.words) - 1

    def jump_here(self, hole, make):
        """The instruction left out at `hole` jumps to this place"""
        self.words[hole] = make((len(self.words) - hole) * 4)

    def back_to(self, place):
        return (place - len(self.words)) * 4

    @contextmanager
    def keep_flags(self):
        """Around ARM instructions that change flags where the x86 one does not"""
        if self.live:
            self.emit(E.mrs(T_FLAGS, E.SYS_NZCV))
        yield
        if self.live:
            self.emit(E.msr(E.SYS_NZCV, T_FLAGS))

    # ---- numbers and addresses ----

    def number(self, rd, value, sf=1):
        self.emit(*E.mov_imm(rd, value, sf))

    def add_to(self, rd, rn, n, sf=1):
        """rd = rn + n"""
        if not sf:
            n = signed(n, 4)
        m = abs(n)
        add = E.add_imm if n > 0 else E.sub_imm
        if n == 0:
            if rd != rn or not sf:
                self.emit(E.mov_reg(rd, rn, sf))
        elif m < 1 << 12:
            self.emit(add(rd, rn, m, 0, sf))
        elif m < 1 << 24:
            self.emit(add(rd, rn, m >> 12, 12, sf))
            if m & 4095:
                self.emit(add(rd, rd, m & 4095, 0, sf))
        else:
            self.number(T5, n, sf)
            self.emit(E.add_reg(rd, rn, T5, sf))

    def address_of(self, rd, target):
        """rd = the address of something in the program"""
        at = self.at
        if isinstance(target, str) or at["text_begin"] <= target < at["text_end"]:
            self.to("page", target, rd)
            self.to("low", target, rd)
        elif target < at["text_begin"]:
            self.add_to(rd, BASE, target)
        else:
            self.to("page", target, rd)
            low = target - at["rdata_begin"] & 4095
            if low:
                self.emit(E.add_imm(rd, rd, low))

    def lea(self, rd, ins, mem, sf=1):
        """rd = the address that x86 calculates"""
        if mem.segment:
            raise SystemExit(f"a segment register at {ins.address:#x}")
        if mem.base == X.X86_REG_RIP:
            target = Program.target(ins, mem)
            name = next((n for n in ("c_main", "c_thread") if self.labels.get(n) == target), None)
            self.address_of(rd, "from c " + name if name else target)
            return
        base = GPR[mem.base] if mem.base else None
        index = GPR[mem.index] if mem.index else None
        if (base or index or (0, 8))[1] == 4:
            sf = 0
        if index:
            if base:
                self.emit(E.add_reg(rd, base[0], index[0], sf, 0, LOG2[mem.scale]))
            else:
                self.emit(E.lsl_imm(rd, index[0], LOG2[mem.scale], sf))
            if mem.disp:
                self.add_to(rd, rd, mem.disp, sf)
        elif base:
            self.add_to(rd, base[0], mem.disp, sf)
        else:
            self.number(rd, mem.disp, sf)

    def address(self, ins, mem):
        """-> a register with the address and nothing to add"""
        if mem.base and mem.base != X.X86_REG_RIP and not mem.index and not mem.disp and GPR[mem.base][1] == 8:
            return GPR[mem.base][0]
        self.lea(T_ADDR, ins, mem)
        return T_ADDR

    def ref(self, ins, mem, size):
        """Where a load or store of `size` bytes goes.  May use T_ADDR"""
        disp = mem.disp
        if mem.base == X.X86_REG_RIP and not mem.segment:
            target = Program.target(ins, mem)
            if target < self.at["text_begin"]:
                return Ref(BASE, target)
            if target < self.at["rdata_begin"]:
                raise SystemExit(f"data inside the code at {ins.address:#x}")
            self.to("page", target, T_ADDR)
            low = target - self.at["rdata_begin"] & 4095
            if fits(low, size):
                return Ref(T_ADDR, low)
            self.emit(E.add_imm(T_ADDR, T_ADDR, low))
            return Ref(T_ADDR)
        private = mem.base == X.X86_REG_RSP
        wide = not mem.segment and mem.base and GPR[mem.base][1] == 8
        if not wide:
            self.lea(T_ADDR, ins, mem)
            return Ref(T_ADDR)
        base = GPR[mem.base][0]
        if mem.index:
            index, shift = GPR[mem.index][0], LOG2[mem.scale]
            if disp == 0 and shift in (0, LOG2[size]):
                return Ref(base, 0, index, shift, private)
            self.emit(E.add_reg(T_ADDR, base, index, 1, 0, shift))
            base = T_ADDR
        if fits(disp, size):
            return Ref(base, disp, private=private)
        if 0 < disp < 1 << 24 and fits(disp & 4095, size):
            self.emit(E.add_imm(T_ADDR, base, disp >> 12, 12))
            return Ref(T_ADDR, disp & 4095, private=private)
        self.add_to(T_ADDR, base, disp)
        return Ref(T_ADDR, private=private)

    # ---- loads and stores ----

    def move(self, rt, ref, size, store=False, sign=0, vector=False):
        """sign: 8 or 4 = the sign fills a register of that many bytes"""
        strict = self.strict and not ref.private
        if strict and store:
            self.emit(E.dmb_ish())
        if vector:
            kind, opc = (0, 2) if size == 16 else (LOG2[size], 0)
            opc += not store
        else:
            kind, opc = LOG2[size], 0 if store else {0: 1, 8: 2, 4: 3}[sign]
        word = kind << 30 | vector << 26 | opc << 22 | ref.base << 5 | rt
        if ref.index is not None:
            self.emit(word | 0x38206800 | ref.index << 16 | bool(ref.shift) << 12)
        elif 0 <= ref.disp < 4096 * size and ref.disp % size == 0:
            self.emit(word | 0x39000000 | ref.disp // size << 10)
        else:
            assert -256 <= ref.disp < 256
            self.emit(word | 0x38000000 | (ref.disp & 511) << 12)
        if strict and not store:
            self.emit(E.dmb_ishld())

    def value(self, ins, op, tmp, sign=0):
        """-> the register that holds an operand: its own if possible, otherwise tmp.  Of 8 and 16 bits
        the rest is 0; or, with sign = 4, they are made a signed number of 32 bits"""
        size = op.size
        if op.type == REG:
            r, _, second = GPR[op.reg]
            if size >= 4:
                return r
            if sign:
                self.emit(E.sbfx(tmp, r, 8 * second, 8 * size, 0))
            else:
                self.emit(E.ubfx(tmp, r, 8 * second, 8 * size, 0))
            return tmp
        if op.type == IMM:
            n = signed(op.imm, size)
            if size < 4 and not sign:
                n &= (1 << 8 * size) - 1
            if n == 0:
                return E.XZR
            self.number(tmp, n, size == 8)
            return tmp
        self.move(tmp, self.ref(ins, op.mem, size), size, sign=sign if size < 4 else 0)
        return tmp

    def put(self, ins, op, r, ref=None):
        """Stores register r in an operand"""
        if op.type == MEM:
            self.move(r, ref or self.ref(ins, op.mem, op.size), op.size, store=True)
            return
        rd, size, second = GPR[op.reg]
        if size < 4:
            self.emit(E.bfi(rd, r, 8 * second, 8 * size, 1))
        elif size == 4 or rd != r:
            self.emit(E.mov_reg(rd, r, size == 8))

    def push(self, r):
        self.emit(E.str_pre(r, RSP, -8))

    def pop(self, r):
        self.emit(E.ldr_post(r, RSP, 8))

    # ---- flags ----

    def turn_carry(self):
        """C = not C: the carry of an addition is the opposite of that of a comparison"""
        self.emit(E.mrs(T5, E.SYS_NZCV), E.eor_imm(T5, T5, 1 << 29), E.msr(E.SYS_NZCV, T5))

    def set_carry(self, r):
        """The carry flag of x86 = r (0 or 1); the other flags stay if someone looks at them"""
        if self.live & ~F_C:
            self.emit(E.eor_imm(T6, r, 1), E.mrs(T5, E.SYS_NZCV), E.bfi(T5, T6, 29, 1), E.msr(E.SYS_NZCV, T5))
        else:
            self.emit(E.cmp_reg(E.XZR, r))

    def carry_back(self):
        """The carry as it was when the flags were put in T_FLAGS, the others as they are now"""
        self.emit(E.mrs(T5, E.SYS_NZCV), E.lsr_imm(T_FLAGS, T_FLAGS, 29), E.bfi(T5, T_FLAGS, 29, 1), E.msr(E.SYS_NZCV, T5))

    def compare_number(self, r, n, sf):
        """Flags of r - n"""
        if 0 <= n < 4096:
            self.emit(E.cmp_imm(r, n, sf))
        elif -4096 < n < 0:
            self.emit(E.cmn_imm(r, -n, sf))
        elif 0 < n < 1 << 24 and not n & 4095:
            self.emit(E.subs_imm(E.XZR, r, n >> 12, 12, sf))
        else:
            self.number(T1, n, sf)
            self.emit(E.cmp_reg(r, T1, sf))

    def flags_of(self, r, size):
        """Flags of a result: zero, sign, no carry, no overflow"""
        if size < 4:
            if self.live & (F_N | F_SIGN):
                self.emit(E.lsl_imm(T5, r, 32 - 8 * size, 0), E.cmp_imm(T5, 0, 0))
            else:
                self.emit(E.ubfx(T5, r, 0, 8 * size, 0), E.cmp_imm(T5, 0, 0))
        else:
            self.emit(E.cmp_imm(r, 0, size == 8))

    # ---- what the translated code calls ----

    def runtime(self):
        e, to = self.emit, self.to
        flush = E.mrs(T0, E.SYS_FPCR), E.orr_imm(T0, T0, 1 << 24), E.msr(E.SYS_FPCR, T0)    # denormals count as 0

        self.label("entry")             # the kernel begins here, or the loader of the system; sp = the arguments
        to("image", 0, BASE)
        e(E.mov_sp(RSP, E.SP), E.mov_reg(RDX, 0))
        self.address_of(T0, self.signal_stack)
        e(E.mov_sp(E.SP, T0), *flush)
        to("b", "unix_start")

        # A signal: x0 = number, x1 = what happened, x2 = the registers, x30 = where to go afterwards.  The
        # kernel has kept all registers in front of sp and brings them back
        for name in ("on_crash", "on_ctrl_c"):
            self.label("signal " + name)
            to("image", 0, BASE)                            # (a library may have been at work)
            e(E.mov_reg(RDI, 0), E.mov_reg(RSI, 1), E.mov_sp(RSP, E.SP))
            e(E.sub_imm(E.SP, E.SP, 4, 12))                 # room for the function, below it for another signal
            e(E.str_pre(E.LR, RSP, -16), E.adr(T0, 12), E.str_pre(T0, RSP, -8))
            to("b", name)
            e(E.ldr_post(E.LR, RSP, 16), E.add_imm(E.SP, E.SP, 4, 12), E.ret())

        # syscall: rax = number, rdi rsi rdx r10 r8 r9 -> rax.  The kernel changes no register but x0, and
        # nothing may be kept in memory: a new thread has a stack of its own, one that ends has none
        self.label("syscall")
        e(E.mov_reg(T1, RBX), E.mov_reg(T2, RSP), E.mov_reg(T3, RBP), E.mov_reg(T4, R8), E.mov_reg(T5, RDX))
        e(E.mov_reg(T0, RAX, 0), E.mov_reg(0, RDI), E.mov_reg(1, RSI), E.mov_reg(3, R10), E.mov_reg(4, T4), E.mov_reg(5, R9))
        e(E.mov_reg(8, T0, 0), E.cmp_imm(8, 220, 0))
        to("cond", "syscall clone", E.EQ)
        e(E.cmp_imm(8, 134, 0))
        to("cond", "syscall sigaction", E.EQ)
        e(E.subs_imm(E.XZR, 8, 16, 12, 0))
        to("cond", "syscall vfork", E.EQ)
        e(E.subs_imm(E.XZR, 8, 17, 12, 0))
        to("cond", "syscall c_call", E.EQ)
        self.label("syscall go")
        e(E.svc())
        self.label("syscall back")
        e(E.mov_reg(RDX, T5), E.mov_reg(RBX, T1), E.mov_reg(RSP, T2), E.mov_reg(RBP, T3), E.mov_reg(R8, T4), E.ret())

        self.label("syscall clone")     # x86 has the last two arguments the other way round
        e(E.mov_reg(3, T4), E.mov_reg(4, R10), E.svc())
        to("cbnz", "syscall back", 0)
        e(E.mov_reg(RSP, 1), E.movz(T0, THREAD_SIGNALS >> 16, 16), E.sub_reg(T0, RSP, T0), E.add_imm(T0, T0, 32))
        e(E.mov_sp(E.SP, T0), *flush)
        e(E.ret())

        self.label("syscall vfork")     # shares memory and stack until it has become another program
        e(E.movz(0, 0x4111), E.movz(1, 0), E.movz(2, 0), E.movz(3, 0), E.movz(4, 0), E.movz(8, 220), E.svc())
        to("b", "syscall back")

        # A function of a library: x0 = function, x1 = our rsp = 16 arguments, the last 8 stay on the stack; there is
        # room for one more number behind them.  It keeps x19-x28.  Its stack goes on below ours
        self.label("syscall c_call")
        e(E.mov_reg(21, T1), E.mov_reg(22, 12), E.mov_reg(23, 13), E.mov_reg(24, 14), E.mov_reg(25, 15), E.mov_reg(27, E.LR))
        e(E.mov_reg(T0, 0), E.mov_reg(9, 1), E.mov_sp(10, E.SP), E.str_(10, 9, 128), E.add_imm(E.SP, 9, 64))
        e(*(E.ldp(i, i + 1, 9, 8 * i) for i in (0, 2, 4, 6)), E.blr(T0))
        e(E.ldr(9, E.SP, 64), E.mov_sp(E.SP, 9), E.mov_reg(RBX, 21), E.mov_reg(RSP, 19), E.mov_reg(RBP, 20))
        e(E.mov_reg(12, 22), E.mov_reg(13, 23), E.mov_reg(14, 24), E.mov_reg(15, 25), E.ret(27))

        # Where libraries call the program: x0 = its argument.  Its stack goes on below theirs
        for name in ("c_main", "c_thread"):
            self.label("from c " + name)
            e(E.sub_imm(E.SP, E.SP, 160))
            e(*(E.stp(i, i + 1, E.SP, 8 * (i - 19)) for i in (19, 21, 23, 25, 27, 29)))
            e(*(E.str_d(i, E.SP, 96 + 8 * (i - 8)) for i in range(8, 16)))
            to("image", 0, BASE)
            e(E.mov_sp(RSP, E.SP), E.mov_reg(RDI, 0), *flush)
            to("adr", "to c", T0)
            e(E.str_pre(T0, RSP, -8))
            if name == "c_main":
                self.address_of(T0, self.signal_stack)
            else:
                e(E.movz(T0, THREAD_SIGNALS >> 16, 16), E.sub_reg(T0, RSP, T0), E.and_imm(T0, T0, 0xFFFFFFFFFFFFFFF0))
            e(E.mov_sp(E.SP, T0))
            to("b", name)
        self.label("to c")
        e(E.mov_sp(E.SP, RSP))
        e(*(E.ldr_d(i, E.SP, 96 + 8 * (i - 8)) for i in range(8, 16)))
        e(*(E.ldp(i, i + 1, E.SP, 8 * (i - 19)) for i in (19, 21, 23, 25, 27, 29)))
        e(E.add_imm(E.SP, E.SP, 160), E.ret())

        self.label("syscall sigaction")
        to("cbz", "syscall go", 1)
        e(E.ldr(T_ADDR, 1))
        for name in ("on_crash", "on_ctrl_c"):
            self.address_of(T_CNT, name)
            e(E.cmp_reg(T_ADDR, T_CNT), E.b_cond(E.NE, 20))
            self.address_of(T_CNT, "signal " + name)
            e(E.str_(T_CNT, 1))
            to("b", "syscall go")
        to("b", "syscall go")

        # rep movs: T0 = bytes, not 0; rsi rdi move on, rcx = 0.  When the copy begins a few bytes behind
        # the source, these bytes are repeated, as x86 does it
        self.label("copy")
        e(E.sub_reg(T1, RDI, RSI), E.movz(RCX, 0), E.cmp_imm(T1, 32))
        to("cond", "copy bytes", E.LO)
        e(E.subs_imm(T0, T0, 32), E.b_cond(E.LO, 20))
        e(E.ldp_q(V0, V1, RSI, 32, "post"), E.stp_q(V0, V1, RDI, 32, "post"), E.subs_imm(T0, T0, 32), E.b_cond(E.HS, -12))
        for bit, load, store in ((4, E.ldr_q_post, E.str_q_post), (3, E.ldr_d_post, E.str_d_post), (2, E.ldr_s_post, E.str_s_post),
                                 (1, E.ldr_h_post, E.str_h_post), (0, E.ldr_b_post, E.str_b_post)):
            e(E.tbz(T0, bit, 12), load(V0, RSI, 1 << bit), store(V0, RDI, 1 << bit))
        e(E.ret())
        self.label("copy bytes")
        e(E.ldrb_post(T1, RSI, 1), E.strb_post(T1, RDI, 1), E.subs_imm(T0, T0, 1), E.b_cond(E.NE, -12), E.ret())

        # rep stos: V0 = 16 bytes of the pattern, T0 = bytes, not 0
        self.label("fill")
        e(E.movz(RCX, 0), E.subs_imm(T0, T0, 32), E.b_cond(E.LO, 16))
        e(E.stp_q(V0, V0, RDI, 32, "post"), E.subs_imm(T0, T0, 32), E.b_cond(E.HS, -8))
        for bit, store in ((4, E.str_q_post), (3, E.str_d_post), (2, E.str_s_post), (1, E.str_h_post), (0, E.str_b_post)):
            e(E.tbz(T0, bit, 8), store(V0, RDI, 1 << bit))
        e(E.ret())

        # repe cmpsb: rcx = bytes, not 0
        self.label("same")
        e(E.cmp_imm(RCX, 8), E.b_cond(E.LO, 36))
        e(E.ldr(T0, RSI), E.ldr(T1, RDI), E.cmp_reg(T0, T1), E.b_cond(E.NE, 24))
        e(E.add_imm(RSI, RSI, 8), E.add_imm(RDI, RDI, 8), E.sub_imm(RCX, RCX, 8), E.b(-36))
        e(E.cbz(RCX, 32))
        e(E.ldrb_post(T0, RSI, 1), E.ldrb_post(T1, RDI, 1), E.sub_imm(RCX, RCX, 1), E.cmp_reg(T0, T1, 0), E.b_cond(E.NE, 8))
        e(E.cbnz(RCX, -20), E.ret())
        e(E.cmp_reg(E.XZR, E.XZR), E.ret())

    # ---- one instruction ----

    def one(self, ins):
        m, ops = ins.mnemonic, ins.operands
        make = getattr(self, "i_" + m, None)
        if make:
            make(ins, *ops)
        elif m.startswith("lock "):
            self.locked(ins, m[5:], ops)
        elif condition_of(m):
            arm = condition_of(m)[0]
            if m[0] == "j":
                self.to("cond", ops[0].imm, arm)
            elif m[0] == "c":
                rd, size, _ = GPR[ops[0].reg]
                self.emit(E.csel(rd, self.value(ins, ops[1], T0), rd, arm, size == 8))
            else:
                self.emit(E.cset(T0, arm, 0))
                self.put(ins, ops[0], T0)
        elif m in ("add", "sub", "adc", "sbb", "and", "or", "xor"):
            self.arithmetic(ins, m, *ops)
        elif m in ("shl", "shr", "sar", "rol", "ror"):
            self.shift(ins, m, *ops)
        elif m in ("bt", "bts", "btr", "btc"):
            self.bit(ins, m, *ops)
        elif re.fullmatch(r"(rep |repe |repne )?(lods|stos|movs|cmps|scas)[bwdq]", m) and not any(o.type == REG and o.reg in XMM for o in ops):
            self.string(ins, m)
        elif not self.vector(ins, m, ops):
            raise SystemExit(f"unknown instruction at {ins.address:#x}: {m} {ins.op_str}")

    def nothing(self, ins, *ops):
        pass

    i_nop = i_cld = i_vzeroupper = nothing

    def i_pause(self, ins):
        self.emit(E.isb())              # yield does nothing on most processors; this takes about as long as pause

    def i_std(self, ins):
        self.down = True                # only in front of a rep movsd (see string)

    def i_syscall(self, ins):
        with self.keep_flags():
            self.to("bl", "syscall")

    def i_rdtsc(self, ins):
        self.emit(E.mrs(T0, E.SYS_CNTVCT_EL0), E.lsr_imm(RDX, T0, 32), E.mov_reg(RAX, T0, 0))

    def i_clc(self, ins):
        self.set_carry(E.XZR)

    def i_stc(self, ins):
        self.emit(E.movz(T0, 1))
        self.set_carry(T0)

    def i_cmc(self, ins):
        self.turn_carry()

    def i_pushfq(self, ins):
        self.emit(E.mrs(T0, E.SYS_NZCV))
        self.push(T0)

    def i_popfq(self, ins):
        self.pop(T0)
        self.emit(E.msr(E.SYS_NZCV, T0))

    def i_push(self, ins, op):
        r = self.value(ins, op, T0)
        if r == RSP:
            self.emit(E.mov_reg(T0, RSP))
            r = T0
        self.push(r)

    def i_pop(self, ins, op):
        if op.type == REG and op.reg != X.X86_REG_RSP:
            self.pop(GPR[op.reg][0])
        else:
            self.pop(T0)
            self.put(ins, op, T0)

    def i_leave(self, ins):
        self.emit(E.mov_reg(RSP, RBP))
        self.pop(RBP)

    def i_ret(self, ins, *ops):
        self.pop(E.LR)
        self.emit(E.ret())

    def i_call(self, ins, op):
        far = None if op.type == IMM else self.value(ins, op, T1)
        self.emit(E.adr(T0, 12))
        self.push(T0)
        if far is None:
            self.to("bl", op.imm)
        else:
            self.emit(E.blr(far))

    def i_jmp(self, ins, op):
        if op.type == IMM:
            self.to("b", op.imm)
        else:
            self.emit(E.br(self.value(ins, op, T0)))

    def i_jecxz(self, ins, op):
        self.to("cbz_w", op.imm, RCX)

    def i_jrcxz(self, ins, op):
        self.to("cbz", op.imm, RCX)

    def i_mov(self, ins, d, s):
        if s.type == MEM and s.mem.segment:                             # [fs:0], the first word of what belongs to a thread
            assert s.mem.segment == X.X86_REG_FS and not (s.mem.base or s.mem.index or s.mem.disp)
            self.emit(E.mrs(T0, E.SYS_TPIDR_EL0), E.ldr(GPR[d.reg][0], T0))
        elif d.type == REG and d.size >= 4 and s.type == IMM:
            self.number(GPR[d.reg][0], s.imm, d.size == 8)
        elif d.type == REG and d.size >= 4 and s.type == MEM:
            self.move(GPR[d.reg][0], self.ref(ins, s.mem, s.size), s.size)
        elif s.type == REG and not GPR[s.reg][2]:
            self.put(ins, d, GPR[s.reg][0])                             # the rest of the register does no harm
        else:
            self.put(ins, d, self.value(ins, s, T0))

    i_movabs = i_mov

    def i_lea(self, ins, d, s):
        self.lea(GPR[d.reg][0], ins, s.mem, d.size == 8)

    def i_movzx(self, ins, d, s):
        rd = GPR[d.reg][0]
        if d.size < 4:
            self.put(ins, d, self.value(ins, s, T0))
        else:
            self.value(ins, s, rd)

    def i_movsx(self, ins, d, s):
        rd, sf = GPR[d.reg][0], d.size == 8
        if s.type == MEM:
            self.move(rd, self.ref(ins, s.mem, s.size), s.size, sign=d.size)
        else:
            r, size, second = GPR[s.reg]
            self.emit(E.sbfx(rd, r, 8 * second, 8 * size, sf))

    i_movsxd = i_movsx

    def i_cqo(self, ins):
        self.emit(E.asr_imm(RDX, RAX, 63))

    def i_cdq(self, ins):
        self.emit(E.asr_imm(RDX, RAX, 31, 0))

    def i_cdqe(self, ins):
        self.emit(E.sxtw(RAX, RAX))

    def i_bswap(self, ins, op):
        r = GPR[op.reg][0]
        self.emit(E.rev(r, r, op.size == 8))

    def i_xchg(self, ins, a, b):
        if a.type == REG and b.type == REG:
            va = self.value(ins, a, T0)
            self.emit(E.mov_reg(T1, va))
            self.put(ins, a, self.value(ins, b, T0))
            self.put(ins, b, T1)
            return
        m, r = (a, b) if a.type == MEM else (b, a)
        new = self.value(ins, r, T0)
        if not self.strict or m.mem.base == X.X86_REG_RSP:
            ref = self.ref(ins, m.mem, m.size)
            self.move(T1, ref, m.size)
            self.move(new, ref, m.size, store=True)
        else:
            at, size = self.address(ins, m.mem), LOG2[m.size]
            self.emit(E.ldaxr(T1, at, size), E.stlxr(T2, new, at, size), E.cbnz(T2, -8, 0), E.dmb_ish())
        self.put(ins, r, T1)

    # ---- arithmetic ----

    def i_cmp(self, ins, a, b):
        size, live = a.size, self.live
        if size >= 4:
            left = self.value(ins, a, T0)
            if b.type == IMM:
                self.compare_number(left, signed(b.imm, size), size == 8)
            else:
                self.emit(E.cmp_reg(left, self.value(ins, b, T1), size == 8))
            return
        by_sign = live & (F_N | F_V)
        if live & (F_SIGN | F_OVER) or by_sign and live & F_C:          # all flags as they are
            shift = 32 - 8 * size
            self.emit(E.lsl_imm(T5, self.value(ins, a, T0), shift, 0), E.lsl_imm(T6, self.value(ins, b, T1), shift, 0), E.cmp_reg(T5, T6, 0))
            return
        sign = 4 if by_sign else 0
        left = self.value(ins, a, T0, sign)
        if b.type == IMM:
            n = signed(b.imm, size)
            self.compare_number(left, n if sign else n & (1 << 8 * size) - 1, 0)
        else:
            self.emit(E.cmp_reg(left, self.value(ins, b, T1, sign), 0))

    def i_test(self, ins, a, b):
        size, live = a.size, self.live
        sf = size == 8
        carry = live & F_C
        if size >= 4:
            left = self.value(ins, a, T0)
            if b.type == REG and a.type == REG and a.reg == b.reg:
                self.emit(E.cmp_imm(left, 0, sf))
                return
            mask = b.type == IMM and signed(b.imm, size)
            if b.type == IMM and E.encode_log_imm(mask, 8 * size):
                self.emit(E.ands_imm(T5, left, mask, sf))
            else:
                self.emit(E.ands_reg(T5, left, self.value(ins, b, T1), sf))
            if carry:
                self.emit(E.cmp_imm(T5, 0, sf))
            return
        mask = b.imm & (1 << 8 * size) - 1 if b.type == IMM else 0
        if live & (F_N | F_SIGN) or carry:
            self.emit(E.and_reg(T2, self.value(ins, a, T0), self.value(ins, b, T1), 0))
            self.flags_of(T2, size)
        elif mask and E.encode_log_imm(mask, 32):
            r = GPR[a.reg][0] if a.type == REG and not GPR[a.reg][2] else self.value(ins, a, T0)
            self.emit(E.tst_imm(r, mask, 0))
        else:
            self.emit(E.tst_reg(self.value(ins, a, T0), self.value(ins, b, T1), 0))

    def arithmetic(self, ins, m, d, s):
        size, live, e = d.size, self.live, self.emit
        sf = size == 8
        if m == "xor" and d.type == REG and s.type == REG and d.reg == s.reg:
            if size >= 4:
                e(E.movz(GPR[d.reg][0], 0, 0, 0))
            else:
                self.put(ins, d, E.XZR)
            if live:
                e(E.cmp_reg(E.XZR, E.XZR))
            return
        ref = None
        if d.type == MEM:
            ref = self.ref(ins, d.mem, size)
            self.move(T0, ref, size)
            left, rd = T0, T2
        else:
            left = self.value(ins, d, T0)
            rd = left if size >= 4 else T2
        n = signed(s.imm, size) if s.type == IMM else None

        if m in ("add", "sub") and size >= 4:
            if n is not None and abs(n) < 4096:
                up = (m == "add") == (n >= 0)
                e((E.add_imm if up else E.sub_imm)(rd, left, abs(n), 0, sf, 1 if live else 0))
            else:
                if n is not None:
                    self.number(T1, n, sf)
                    right = T1
                else:
                    right = self.value(ins, s, T1)
                table = {("add", False): E.add_reg, ("add", True): E.adds_reg, ("sub", False): E.sub_reg, ("sub", True): E.subs_reg}
                e(table[m, bool(live)](rd, left, right, sf))
            if m == "add" and live & F_C:
                self.turn_carry()
        elif m in ("and", "or", "xor"):
            if n is not None and size < 4:
                n &= (1 << 8 * size) - 1
            width = 8 * max(size, 4)
            if n is not None and E.encode_log_imm(n, width):
                make = {"and": E.and_imm, "or": E.orr_imm, "xor": E.eor_imm}[m]
                if m == "and" and live and not live & F_C and size >= 4:
                    e(E.ands_imm(rd, left, n, sf))
                    live = 0
                else:
                    e(make(rd, left, n, sf))
            else:
                make = {"and": E.and_reg, "or": E.orr_reg, "xor": E.eor_reg}[m]
                right = self.value(ins, s, T1)
                if m == "and" and live and not live & F_C and size >= 4:
                    e(E.ands_reg(rd, left, right, sf))
                    live = 0
                else:
                    e(make(rd, left, right, sf))
            if live:
                self.flags_of(rd, size)
        else:
            right = self.value(ins, s, T1)
            if m == "adc":
                self.turn_carry()
            if size >= 4:
                e((E.adcs if m == "adc" else E.sbcs)(rd, left, right, sf))
                if m == "adc" and live & F_C:
                    self.turn_carry()
            elif m in ("add", "sub") and not live:
                e((E.add_reg if m == "add" else E.sub_reg)(rd, left, right, 0))
            elif m in ("add", "sub"):
                shift = 32 - 8 * size
                e(E.lsl_imm(T5, left, shift, 0), E.lsl_imm(T6, right, shift, 0))
                e((E.adds_reg if m == "add" else E.subs_reg)(T4, T5, T6, 0), E.lsr_imm(rd, T4, shift, 0))
                if m == "add" and live & F_C:
                    self.turn_carry()
            else:
                raise SystemExit(f"{m} of {size} bytes at {ins.address:#x}")
        if ref:
            self.move(rd, ref, size, store=True)
        elif size < 4:
            self.put(ins, d, rd)

    def step(self, ins, op, up):
        """inc, dec: they leave the carry alone"""
        size, live, e = op.size, self.live, self.emit
        ref = None
        if op.type == MEM:
            ref = self.ref(ins, op.mem, size)
            self.move(T0, ref, size)
            left, rd = T0, T2
        else:
            left = self.value(ins, op, T0)
            rd = left if size >= 4 else T2
        if live & F_C:
            e(E.mrs(T_FLAGS, E.SYS_NZCV))
        if size >= 4 or not live:
            e((E.add_imm if up else E.sub_imm)(rd, left, 1, 0, size == 8, 1 if live else 0))
        else:
            shift = 32 - 8 * size
            e(E.lsl_imm(T5, left, shift, 0), E.movz(T6, 1 << shift - 16, 16))
            e((E.adds_reg if up else E.subs_reg)(T4, T5, T6, 0), E.lsr_imm(rd, T4, shift, 0))
        if live & F_C:
            self.carry_back()
        if ref:
            self.move(rd, ref, size, store=True)
        elif size < 4:
            self.put(ins, op, rd)

    def i_inc(self, ins, op):
        self.step(ins, op, True)

    def i_dec(self, ins, op):
        self.step(ins, op, False)

    def i_neg(self, ins, op):
        assert op.size >= 4 and op.type == REG
        r = GPR[op.reg][0]
        self.emit((E.subs_reg if self.live else E.sub_reg)(r, E.XZR, r, op.size == 8))

    def i_not(self, ins, op):
        assert op.size >= 4 and op.type == REG
        r = GPR[op.reg][0]
        self.emit(E.mvn_reg(r, r, op.size == 8))

    def shift(self, ins, m, d, count):
        size, live, e = d.size, self.live, self.emit
        bits, sf = 8 * size, size == 8
        ref = None
        if d.type == MEM:
            ref = self.ref(ins, d.mem, size)
            self.move(T0, ref, size, sign=4 if m == "sar" and size < 4 else 0)
            left, rd = T0, T2
        else:
            left = self.value(ins, d, T0, 4 if m == "sar" else 0)
            rd = left if size >= 4 else T2
        if m in ("rol", "ror") and size < 4 or live and m in ("rol", "ror"):
            raise SystemExit(f"{m} at {ins.address:#x}")
        skip = None
        if count.type == IMM:
            n = count.imm & (63 if sf else 31)
            if n == 0:
                return
            if live & F_C:              # the last bit that falls out
                e(E.ubfx(T_CNT, left, bits - n if m == "shl" else n - 1, 1, sf))
            if m == "shl":
                e(E.lsl_imm(rd, left, n, sf))
            elif m == "shr":
                e(E.lsr_imm(rd, left, n, sf))
            elif m == "sar":
                e(E.asr_imm(rd, left, n, sf))
            else:
                e(E.ror_imm(rd, left, n % bits if m == "ror" else -n % bits, sf))
        else:
            if size < 4:
                raise SystemExit(f"{m} of {size} bytes at {ins.address:#x}")
            by = RCX                    # the processor only looks at its lowest bits, as x86 does
            if live:                    # the flags stay as they are when these are 0
                if ref is None and size == 4:
                    e(E.mov_reg(rd, left, 0))
                e(E.and_imm(T1, RCX, bits - 1, sf))
                skip = self.hole()
                if live & F_C:
                    if m == "shl":
                        e(E.neg_reg(T_CNT, T1, sf), E.lsrv(T_CNT, left, T_CNT, sf))
                    else:
                        e(E.sub_imm(T_CNT, T1, 1, 0, sf), E.lsrv(T_CNT, left, T_CNT, sf))
                    e(E.and_imm(T_CNT, T_CNT, 1))
                by = T1
            if m == "rol":
                e(E.neg_reg(T1, by, sf))
                by = T1
            e({"shl": E.lslv, "shr": E.lsrv, "sar": E.asrv, "rol": E.rorv, "ror": E.rorv}[m](rd, left, by, sf))
        if live:
            self.flags_of(rd, size)
            if live & F_C:
                self.set_carry(T_CNT)
        if ref:
            self.move(rd, ref, size, store=True)
        elif size < 4:
            self.put(ins, d, rd)
        if skip is not None:
            self.jump_here(skip, lambda off: E.cbz(T1, off, sf))

    def bit(self, ins, m, d, which):
        e, size = self.emit, d.size
        bits, sf = 8 * size, size == 8
        change = {"bts": E.orr_reg, "btr": E.bic_reg, "btc": E.eor_reg}.get(m)
        if d.type == MEM:               # which: any distance from there, in bits
            if which.type == IMM:
                n = which.imm & bits - 1
                at = self.address(ins, d.mem)
                ref, n = Ref(at, n >> 3), n & 7
                self.move(T0, ref, 1)
                if self.live & F_C:
                    e(E.ubfx(T3, T0, n, 1, 0))
                e(E.movz(T2, 1 << n))
            else:
                r = GPR[which.reg][0]
                if which.size == 4:
                    e(E.sxtw(T1, r))
                    r = T1
                self.lea(T_ADDR, ins, d.mem)
                e(E.add_reg(T_ADDR, T_ADDR, r, 1, 2, 3))        # plus which >> 3, signed
                ref = Ref(T_ADDR)
                self.move(T0, ref, 1)
                e(E.and_imm(T1, r, 7, 0))
                if self.live & F_C:
                    e(E.lsrv(T3, T0, T1, 0), E.and_imm(T3, T3, 1, 0))
                e(E.movz(T2, 1), E.lslv(T2, T2, T1, 0))
            if change:
                e(change(T0, T0, T2, 0))
                self.move(T0, ref, 1, store=True)
        else:
            r = GPR[d.reg][0]
            if which.type == IMM:
                n = which.imm & bits - 1
                if self.live & F_C:
                    e(E.ubfx(T3, r, n, 1, sf))
                if change:
                    if m == "btr":
                        e(E.and_imm(r, r, ~(1 << n) & (1 << bits) - 1, sf))
                    else:
                        e((E.orr_imm if m == "bts" else E.eor_imm)(r, r, 1 << n, sf))
            else:
                n = GPR[which.reg][0]
                if self.live & F_C:
                    e(E.lsrv(T3, r, n, sf), E.and_imm(T3, T3, 1))
                if change:
                    e(E.movz(T2, 1), E.lslv(T2, T2, n, sf), change(r, r, T2, sf))
        if self.live & F_C:
            self.set_carry(T3)

    def scan(self, ins, d, s, last):
        rd, sf = GPR[d.reg][0], d.size == 8
        if self.live & ~F_Z:
            raise SystemExit(f"flags of {ins.mnemonic} at {ins.address:#x}")
        r = self.value(ins, s, T0)
        self.emit(E.cmp_imm(r, 0, sf))
        if last:
            self.emit(E.clz(T1, r, sf), E.eor_imm(T1, T1, d.size * 8 - 1, sf))
        else:
            self.emit(E.rbit(T1, r, sf), E.clz(T1, T1, sf))
        self.emit(E.csel(rd, rd, T1, E.EQ, sf))                 # of 0 there is none: nothing changes

    def i_bsf(self, ins, d, s):
        self.scan(ins, d, s, False)

    def i_bsr(self, ins, d, s):
        self.scan(ins, d, s, True)

    def i_mul(self, ins, op):
        r, e = self.value(ins, op, T1), self.emit
        if op.size == 8:
            e(E.umulh(T3, RAX, r), E.mul(RAX, RAX, r), E.mov_reg(RDX, T3))
        else:
            assert op.size == 4
            e(E.umull(T2, RAX, r), E.mov_reg(RAX, T2, 0), E.lsr_imm(RDX, T2, 32))
        if self.live & (F_C | F_OVER):  # carry and overflow: the upper half is not 0; the others mean nothing
            e(E.cmp_imm(RDX, 0), E.movz(T5, 0x2000, 16), E.movz(T6, 0x1000, 16), E.csel(T5, T5, T6, E.EQ), E.msr(E.SYS_NZCV, T5))

    def i_imul(self, ins, *ops):
        e, size = self.emit, ops[0].size
        sf = size == 8
        if self.live & (F_C | F_OVER) and len(ops) > 1:
            self.imul_flags(ins, ops)
            return
        if len(ops) == 1:
            r = self.value(ins, ops[0], T1)
            if sf:
                e(E.smulh(T3, RAX, r), E.mul(RAX, RAX, r), E.mov_reg(RDX, T3))
            else:
                e(E.smull(T2, RAX, r), E.mov_reg(RAX, T2, 0), E.lsr_imm(RDX, T2, 32))
            return
        rd = GPR[ops[0].reg][0]
        a = self.value(ins, ops[-2], T0)
        b = self.value(ins, ops[-1], T1)
        e(E.mul(rd, a, b, sf))

    def imul_flags(self, ins, ops):
        """Only whether the result fits: jo, jc"""
        e, sf = self.emit, ops[0].size == 8
        rd = GPR[ops[0].reg][0]
        a = self.value(ins, ops[-2], T0)
        b = self.value(ins, ops[-1], T1)
        if sf:
            e(E.smulh(T3, a, b), E.mul(rd, a, b), E.cmp_reg(T3, rd, 1, 2, 63))
        else:
            e(E.smull(T3, a, b), E.mov_reg(rd, T3, 0), E.sxtw(T4, T3), E.cmp_reg(T3, T4))
        e(E.movz(T5, 0x2000, 16), E.movz(T6, 0x1000, 16), E.csel(T5, T5, T6, E.EQ), E.msr(E.SYS_NZCV, T5))

    def i_div(self, ins, op):
        e = self.emit
        r = self.value(ins, op, T1)
        if op.size == 4:
            e(E.mov_reg(T0, RAX, 0), E.bfi(T0, RDX, 32, 32), E.mov_reg(T1, r, 0), E.udiv(T2, T0, T1), E.msub(T3, T2, T1, T0))
            e(E.mov_reg(RAX, T2, 0), E.mov_reg(RDX, T3, 0))
            return
        assert op.size == 8
        if r in (RAX, RDX):
            e(E.mov_reg(T1, r))
            r = T1
        with self.keep_flags():
            long = self.hole()
            e(E.udiv(T2, RAX, r), E.msub(RDX, T2, r, RAX), E.mov_reg(RAX, T2))
            done = self.hole()
            self.jump_here(long, lambda off: E.cbnz(RDX, off))
            # 128 bits by 64: a bit after the other
            e(E.movz(T_CNT, 64))
            again = len(self.words)
            e(E.lsr_imm(T5, RDX, 63), E.extr(RDX, RDX, RAX, 63), E.lsl_imm(RAX, RAX, 1))
            e(E.cbnz(T5, 12), E.cmp_reg(RDX, r), E.b_cond(E.LO, 12))
            e(E.sub_reg(RDX, RDX, r), E.add_imm(RAX, RAX, 1))
            e(E.sub_imm(T_CNT, T_CNT, 1))
            e(E.cbnz(T_CNT, self.back_to(again)))
            self.jump_here(done, E.b)

    def i_idiv(self, ins, op):
        e = self.emit
        r = self.value(ins, op, T1)
        if op.size == 4:
            e(E.mov_reg(T0, RAX, 0), E.bfi(T0, RDX, 32, 32), E.sxtw(T1, r), E.sdiv(T2, T0, T1), E.msub(T3, T2, T1, T0))
            e(E.mov_reg(RAX, T2, 0), E.mov_reg(RDX, T3, 0))
        else:                           # behind a cqo: rdx is only the sign
            assert op.size == 8 and r != RDX
            e(E.sdiv(T2, RAX, r), E.msub(RDX, T2, r, RAX), E.mov_reg(RAX, T2))

    def locked(self, ins, m, ops):
        """Threads meet here: the whole of it happens at once, and nothing moves across it"""
        e, size = self.emit, ops[0].size
        sf, log = size == 8, LOG2[size]
        assert size >= 4
        at = self.address(ins, ops[0].mem)
        if m == "cmpxchg":
            new = self.value(ins, ops[1], T1)
            e(E.ldaxr(T2, at, log), E.cmp_reg(RAX, T2, sf), E.b_cond(E.NE, 12), E.stlxr(T3, new, at, log), E.cbnz(T3, -16, 0))
            e(E.dmb_ish(), E.mov_reg(RAX, T2, sf))
            return
        n = self.value(ins, ops[1], T1) if len(ops) > 1 else T1
        if len(ops) == 1:
            e(E.movz(T1, 1))
            if self.live & F_C:
                e(E.mrs(T_FLAGS, E.SYS_NZCV))
        make = {"xadd": E.add_reg, "add": E.add_reg, "inc": E.add_reg, "sub": E.sub_reg, "dec": E.sub_reg,
                "or": E.orr_reg, "and": E.and_reg, "xor": E.eor_reg}[m]
        e(E.ldaxr(T0, at, log), make(T2, T0, n, sf), E.stlxr(T3, T2, at, log), E.cbnz(T3, -12, 0), E.dmb_ish())
        if self.live:
            if m in ("or", "and", "xor"):
                self.flags_of(T2, size)
            else:
                e((E.cmp_reg if m in ("sub", "dec") else E.cmn_reg)(T0, n, sf))
                if self.live & F_C and len(ops) == 1:
                    self.carry_back()
                elif self.live & F_C and m != "sub":
                    self.turn_carry()
        if m == "xadd":
            self.put(ins, ops[1], T0)

    # ---- strings ----

    def string(self, ins, m):
        e = self.emit
        size = {"b": 1, "w": 2, "d": 4, "q": 8}[m[-1]]
        load = lambda r, at, by: E._ldst_post(LOG2[size], 1, r, at, by)
        store = lambda r, at, by: E._ldst_post(LOG2[size], 0, r, at, by)
        what = m.split()[-1][:-1]
        down, self.down = self.down, False
        if down and not m.startswith("rep movs"):
            raise SystemExit(f"{m} backwards at {ins.address:#x}")
        if m.startswith("rep"):
            none = self.hole()          # rcx = 0
            if what == "movs" and down:
                e(load(T0, RSI, -size), store(T0, RDI, -size), E.sub_imm(RCX, RCX, 1), E.cbnz(RCX, -12))
            elif what in ("movs", "stos"):
                with self.keep_flags():
                    if what == "stos":
                        e(E.dup_gp_v(V0, RAX, LOG2[size]))
                    e(E.lsl_imm(T0, RCX, LOG2[size]))
                    self.to("bl", "copy" if what == "movs" else "fill")
            elif m == "repe cmpsb" and not self.live & (F_N | F_V):
                self.to("bl", "same")
            elif what == "cmps":
                e(load(T0, RSI, size), load(T1, RDI, size), E.sub_imm(RCX, RCX, 1))
                self.compare_parts(T0, T1, size)
                e(E.b_cond(E.NE, 8), E.cbnz(RCX, -4 * (5 + (size < 4) * 2)))
            else:                       # scas
                e(load(T1, RDI, size), E.sub_imm(RCX, RCX, 1))
                self.compare_parts(RAX, T1, size)
                e(E.b_cond(E.EQ if m.startswith("repne") else E.NE, 8), E.cbnz(RCX, -4 * (4 + (size < 4) * 2)))
            self.jump_here(none, lambda off: E.cbz(RCX, off))
        elif what == "lods":
            if size < 4:
                e(load(T0, RSI, size), E.bfi(RAX, T0, 0, 8 * size))
            else:
                e(load(RAX, RSI, size))
        elif what == "stos":
            e(store(RAX, RDI, size))
        elif what == "movs":
            e(load(T0, RSI, size), store(T0, RDI, size))
        else:
            raise SystemExit(f"{m} at {ins.address:#x}")

    down = False

    def compare_parts(self, a, b, size):
        if size < 4:
            self.emit(E.lsl_imm(T5, a, 32 - 8 * size, 0), E.lsl_imm(T6, b, 32 - 8 * size, 0), E.cmp_reg(T5, T6, 0))
        else:
            self.emit(E.cmp_reg(a, b, size == 8))

    # ---- vectors and floats ----

    def constant(self, ins, op):
        """The 16 bytes of a constant, or None"""
        if op.type != MEM or op.mem.base != X.X86_REG_RIP:
            return None
        at = Program.target(ins, op.mem)
        if not self.at["rdata_begin"] <= at <= self.at["rdata_end"] - 16:
            return None
        return bytes(self.image[at:at + 16])

    def vec(self, ins, op, tmp):
        """-> the number of the register with a vector or a float, tmp if it comes from memory"""
        if op.type == REG:
            return XMM[op.reg]
        data = self.constant(ins, op) if op.size == 16 else None
        word = data and splat(tmp, data)
        if word:
            self.emit(word)
        else:
            self.move(tmp, self.ref(ins, op.mem, op.size), op.size, vector=True)
        return tmp

    def vector(self, ins, m, ops):
        """-> False when it is unknown.  The form with three operands and a v in front is the same but for
        the first source"""
        e = self.emit
        name = m[1:] if m[0] == "v" else m
        d = XMM.get(ops[0].reg) if ops and ops[0].type == REG else None

        if name in ("movaps", "movups", "movdqa", "movdqu", "movapd", "movupd", "movss", "movsd", "movd", "movq") and len(ops) == 2:
            s = ops[1]
            size = {"movss": 4, "movd": 4, "movsd": 8, "movq": 8}.get(name, 16)
            if ops[0].type == MEM:
                self.move(XMM[s.reg], self.ref(ins, ops[0].mem, size), size, store=True, vector=True)
            elif s.type == MEM:
                v = self.vec(ins, s, d)
            elif d is None:
                e(E.fmov_fp_to_gp(GPR[ops[0].reg][0], XMM[s.reg], size == 8))
            elif s.reg in GPR:
                e(E.fmov_gp_to_fp(d, GPR[s.reg][0], size == 8))
            elif name == "movq":
                e(E.fmov_fp(d, XMM[s.reg], 1))
            elif size == 16:
                if d != XMM[s.reg]:
                    e(E.mov_v(d, XMM[s.reg]))
            else:
                e(E.ins_lane_v(d, 0, XMM[s.reg], 0, LOG2[size]))
            return True

        if name == "movhps" and d is not None:
            if len(ops) == 3 and XMM[ops[1].reg] != d:
                raise SystemExit(f"{m} at {ins.address:#x}")
            self.move(V0, self.ref(ins, ops[-1].mem, 8), 8, vector=True)
            e(E.ins_lane_v(d, 1, V0, 0, 3))
            return True

        if name in PACKED or name in SPECIAL:
            data = self.constant(ins, ops[-1])
            a = XMM[ops[-2].reg]
            if data and name in ("xorps", "xorpd", "andps", "andpd"):   # a sign turned or taken away
                for lane, wide in ((4, 0), (8, 1)):
                    sign = b"\0" * (lane - 1) + b"\x80"
                    if name[0] == "x" and data == sign * (16 // lane):
                        e(E.fneg_v(d, a, wide))
                        return True
                    if name[0] == "a" and data == bytes(255 - b for b in sign) * (16 // lane):
                        e(E.fabs_v(d, a, wide))
                        return True
            if name in ("xorps", "xorpd", "pxor") and ops[-1].type == REG and XMM[ops[-1].reg] == a:
                e(E.movi_zero_q(d))
                return True
            b = self.vec(ins, ops[-1], V0)
            if name in PACKED:
                e(PACKED[name](d, a, b))
            else:
                SPECIAL[name](self, d, a, b, data)
            return True

        if name in UNARY:
            e(UNARY[name](d, self.vec(ins, ops[-1], V0)))
            return True

        if name[-2:] in ("ss", "sd") and name[:-2] in SCALAR:
            wide = name[-1] == "d"
            a, b = XMM[ops[-2].reg] if len(ops) == 3 else d, self.vec(ins, ops[-1], V0)
            SCALAR[name[:-2]](self, a, b, wide)
            if d != a:
                e(E.mov_v(d, a))
            e(E.ins_lane_v(d, 0, V1, 0, 2 + wide))
            return True

        if name in ("ucomiss", "ucomisd", "comisd", "comiss"):
            e(E.fcmp(d, self.vec(ins, ops[1], V0), name[-1] == "d"))
            # one is not a number: x86 sets the zero, parity and carry flags
            e(E.b_cond(E.VC, 12), E.movz(T5, 0x5000, 16), E.msr(E.SYS_NZCV, T5))
            return True

        if name in ("fmadd231ps", "fnmadd231ps"):                       # d += a * b, d -= a * b
            a, b = XMM[ops[1].reg], self.vec(ins, ops[2], V0)
            e((E.fmla_v if name[1] == "m" else E.fmls_v)(d, a, b))
            return True
        if name == "fmadd213ps":                                        # d = a * d + b
            a, b = XMM[ops[1].reg], self.vec(ins, ops[2], V1)
            if b != V1:
                e(E.mov_v(V1, b))
            e(E.fmla_v(V1, d, a), E.mov_v(d, V1))
            return True
        if name == "broadcastss":
            if ops[1].type == REG:
                e(E.dup_lane_v(d, XMM[ops[1].reg], 2, 0))
            else:
                ref = self.ref(ins, ops[1].mem, 4)
                if ref.index is None and ref.disp == 0 and not self.strict:
                    e(E.ld1r_v(d, ref.base, 2))
                else:
                    self.move(d, ref, 4, vector=True)
                    e(E.dup_lane_v(d, d, 2, 0))
            return True

        if name in ("cvtss2sd", "cvtsd2ss"):
            b = self.vec(ins, ops[-1], V0)
            if len(ops) == 3 and XMM[ops[1].reg] != d:
                raise SystemExit(f"{m} at {ins.address:#x}")
            if name == "cvtss2sd":
                e(E.fcvt_s_to_d(V1, b), E.ins_lane_v(d, 0, V1, 0, 3))
            else:
                e(E.fcvt_d_to_s(V1, b), E.ins_lane_v(d, 0, V1, 0, 2))
            return True
        if name in ("cvtsi2ss", "cvtsi2sd"):
            wide = name[-1] == "d"
            r = self.value(ins, ops[-1], T0)
            e(E.scvtf_gp(V1, r, ops[-1].size == 8, wide), E.ins_lane_v(d, 0, V1, 0, 2 + wide))
            return True
        if name in ("cvtsd2si", "cvttsd2si", "cvtss2si", "cvttss2si"):
            rd, size, _ = GPR[ops[0].reg]
            self.to_integer(rd, size == 8, self.vec(ins, ops[1], V0), "sd" in name, name[3] == "t")
            return True
        if name == "cvtps2ph":
            e(E.fcvtn_v(V1, XMM[ops[1].reg]))
            if d is None:
                self.move(V1, self.ref(ins, ops[0].mem, 8), 8, store=True, vector=True)
            else:
                e(E.fmov_fp(d, V1, 1))
            return True

        if name == "movmskpd":
            v = XMM[ops[1].reg]
            e(E.umov(T0, v, 3, 0), E.umov(T1, v, 3, 1), E.lsr_imm(T0, T0, 63), E.lsr_imm(T1, T1, 63))
            e(E.orr_reg(GPR[ops[0].reg][0], T0, T1, 0, 0, 1))
            return True

        if name in ("psllw", "pslld", "psrlw", "psrld", "psraw", "psrad", "psrldq") and ops[-1].type == IMM:
            a, n = XMM[ops[-2].reg], ops[-1].imm & 255
            if name == "psrldq":
                e(E.movi_zero_q(V0), E.ext_v(d, a, V0, n) if n < 16 else E.mov_v(d, V0))
                return True
            log = 1 if name[-1] == "w" else 2
            bits = 8 << log
            if n == 0:
                e(E.mov_v(d, a))
            elif name[3] == "a":
                e(E.sshr_imm_v(d, a, log, min(n, bits - 1) or bits))
            elif n >= bits:
                e(E.movi_zero_q(d))
            else:
                e((E.shl_imm_v if name[2] == "l" and name[3] == "l" else E.ushr_imm_v)(d, a, log, n))
            return True

        if name == "pshufd":
            self.shuffle(d, self.vec(ins, ops[1], V0), ops[2].imm & 255)
            return True
        if name == "shufps":
            a, b, how = XMM[ops[-3].reg], self.vec(ins, ops[-2], V0), ops[-1].imm & 255
            if len(ops) == 3:
                a = d
            if a == b:
                self.shuffle(d, a, how)
            else:
                e(*(E.ins_lane_v(V1, i, a if i < 2 else b, how >> 2 * i & 3, 2) for i in range(4)), E.mov_v(d, V1))
            return True
        return False

    def shuffle(self, d, s, how):
        """The four floats of s in any order"""
        e = self.emit
        lanes = how & 3, how >> 2 & 3, how >> 4 & 3, how >> 6 & 3
        if len(set(lanes)) == 1:
            e(E.dup_lane_v(d, s, 2, lanes[0]))
        elif lanes in SHUFFLES:
            e(SHUFFLES[lanes](d, s))
        elif all(lane == (lanes[0] + i) % 4 for i, lane in enumerate(lanes)):
            e(E.ext_v(d, s, s, 4 * lanes[0]))
        else:
            e(*(E.ins_lane_v(V1, i, s, lane, 2) for i, lane in enumerate(lanes)), E.mov_v(d, V1))

    def to_integer(self, rd, sf, v, wide, cut):
        """What does not fit becomes the lowest number; ARM would take the nearest one"""
        e = self.emit
        low = {(0, 0): 0xCF000000, (0, 1): 0xDF000000, (1, 0): 0xC1E0000000000000, (1, 1): 0xC3E0000000000000}[int(wide), int(sf)]
        with self.keep_flags():
            e((E.fcvtzs_gp if cut else E.fcvtns_gp)(T0, v, sf, wide))
            self.number(T1, low, wide)
            e(E.fmov_gp_to_fp(V1, T1, wide), E.fneg_s(V2, V1, wide))
            e(E.fcmp(v, V1, wide), E.fccmp(v, V2, 0, E.GE, wide))       # from low on (and a number), and then below -low?
            self.number(T1, 1 << (63 if sf else 31), sf)
            hole = self.hole()
            e(E.mov_reg(rd, T1, sf))
            over = self.hole()
            self.jump_here(hole, lambda off: E.b_cond(E.MI, off))
            e(E.mov_reg(rd, T0, sf))
            self.jump_here(over, E.b)

    # ---- the whole program ----

    def program(self, insns, live, strict, targets):
        """strict: (begin, end) of code where order counts.  targets: where a jump can come from elsewhere"""
        gap = False
        skip = 0
        for i, ins in enumerate(insns):
            at = ins.address
            if ins.mnemonic == "nop":
                self.place[at] = len(self.words)
                gap = True
                continue
            if gap and at % 32 == 0:                    # a loop that begins on a line of the cache
                while len(self.words) % 8:
                    self.emit(E.nop())
            gap = False
            self.place[at] = len(self.words)
            if skip:
                skip -= 1
                continue
            self.live = live[i]
            self.strict = any(a <= at < b for a, b in strict)
            if ins.mnemonic in ("push", "pop") and i + 1 < len(insns):
                other = insns[i + 1]                    # two at a time
                if other.mnemonic == ins.mnemonic and other.address not in targets:
                    a, b = ins.operands[0], other.operands[0]
                    if a.type == b.type == REG and X.X86_REG_RSP not in (a.reg, b.reg) and a.reg != b.reg:
                        a, b = GPR[a.reg][0], GPR[b.reg][0]
                        self.emit(E.stp(b, a, RSP, -16, "pre") if ins.mnemonic == "push" else E.ldp(a, b, RSP, 16, "post"))
                        skip = 1
                        continue
            self.one(ins)

    def word_of(self, target):
        if isinstance(target, str) and target not in self.place:
            target = self.labels[target]
        return self.place[target]

    def address_in_image(self, target):
        """Where something of the x86 program is now"""
        if isinstance(target, str) or self.at["text_begin"] <= target < self.at["text_end"]:
            return self.text + 4 * self.word_of(target)
        return target - self.at["rdata_begin"] + self.rdata if target >= self.at["text_begin"] else target

    def resolve(self):
        """Fills in the distances, now that all places are known"""
        self.rdata = (self.text + 4 * len(self.words) + PAGE - 1) & -PAGE
        for at, kind, target, extra in self.fixes:
            here = self.text + 4 * at
            goal = 0 if kind == "image" else self.address_in_image(target)
            off = goal - here
            if kind == "b":
                word = E.b(off)
            elif kind == "bl":
                word = E.bl(off)
            elif kind == "cond":
                word = E.b_cond(extra, off)
            elif kind in ("cbz", "cbz_w"):
                word = E.cbz(extra, off, kind == "cbz")
            elif kind == "cbnz":
                word = E.cbnz(extra, off)
            elif kind == "adr":
                word = E.adr(extra, off)
            elif kind in ("page", "image"):
                word = E.adrp(extra, here & -4096, goal & -4096)
            else:
                assert kind == "low"
                word = E.add_imm(extra, extra, goal & 4095)
            self.words[at] = word


# ---- vector instructions that are one of ARM64, or nearly --------------

PACKED = {                              # d, a, b
    "addps": E.fadd_v, "subps": E.fsub_v, "mulps": E.fmul_v, "divps": E.fdiv_v,
    "maxps": E.fmax_v, "minps": E.fmin_v, "haddps": E.faddp_v,
    "cmpltps": lambda d, a, b: E.fcmgt_v(d, b, a),
    "andnps": lambda d, a, b: E.bic_v(d, b, a), "pandn": lambda d, a, b: E.bic_v(d, b, a),
    "movhlps": None, "movlhps": None,
}
for _names, _make in (("andps andpd pand", E.and_v), ("orps orpd por", E.orr_v), ("xorps xorpd pxor", E.eor_v)):
    for _name in _names.split():
        PACKED[_name] = _make
for _name, _make, _log in (
        ("paddb", E.add_v, 0), ("paddw", E.add_v, 1), ("paddd", E.add_v, 2), ("psubb", E.sub_v, 0), ("psubw", E.sub_v, 1), ("psubd", E.sub_v, 2),
        ("pcmpeqb", E.cmeq_v, 0), ("pcmpeqd", E.cmeq_v, 2), ("pcmpgtd", E.cmgt_v, 2), ("pmaxub", E.umax_v, 0),
        ("psubusb", E.uqsub_v, 0), ("pavgb", E.urhadd_v, 0), ("phaddw", E.addp_v, 1), ("pmullw", E.mul_v, 1),
        ("punpcklbw", E.zip1_v, 0), ("punpcklwd", E.zip1_v, 1), ("punpckldq", E.zip1_v, 2), ("punpcklqdq", E.zip1_v, 3),
        ("punpckhbw", E.zip2_v, 0), ("punpckhwd", E.zip2_v, 1), ("punpckhdq", E.zip2_v, 2), ("punpckhqdq", E.zip2_v, 3),
        ("unpcklps", E.zip1_v, 2), ("unpckhps", E.zip2_v, 2)):
    PACKED[_name] = lambda d, a, b, make=_make, log=_log: make(d, a, b, log)
del PACKED["movhlps"], PACKED["movlhps"]

UNARY = {                               # d, a
    "pabsb": lambda d, a: E.abs_v(d, a, 0),
    "cvtdq2ps": E.scvtf_v,
    "cvtps2dq": E.fcvtns_v,             # beyond 2^31 it differs from x86: the nearest number, not the lowest
    "cvtph2ps": E.fcvtl_v,
}


def _pmaddwd(t, d, a, b, data):
    t.emit(E.smull_v(V1, a, b, 1), E.smull_v(V2, a, b, 1, 1), E.addp_v(d, V1, V2, 2))


def _pmaddubsw(t, d, a, b, data):
    t.emit(E.ushr_imm_v(V1, a, 1, 8), E.sshr_imm_v(V2, b, 1, 8), E.mul_v(V1, V1, V2, 1))                # the odd ones
    t.emit(E.shl_imm_v(V2, b, 1, 8), E.sshr_imm_v(V2, V2, 1, 8), E.movi_zero_q(V4), E.trn1_v(V3, a, V4, 0), E.mul_v(V2, V2, V3, 1))
    t.emit(E.sqadd_v(d, V1, V2, 1))


def _pshufb(t, d, a, b, data):
    if not (data and all(x < 16 or x > 127 for x in data)):     # the upper bits of a number do not count
        t.emit(E.movi_b_q(V1, 0x8F), E.and_v(V1, b, V1))
        b = V1
    t.emit(E.tbl1_v(d, a, b))


def _psignb(t, d, a, b, data):
    t.emit(E.cmlt_zero_v(V1, b, 0), E.cmeq_zero_v(V2, b, 0), E.neg_v(V3, a, 0), E.bsl_v(V1, V3, a), E.bic_v(d, V1, V2))


def _psadbw(t, d, a, b, data):
    t.emit(E.uabd_v(V1, a, b, 0), E.uaddlp_v(V1, V1, 0), E.uaddlp_v(V1, V1, 1), E.uaddlp_v(d, V1, 2))


def _pack(log, narrow=E.sqxtn_v):
    def make(t, d, a, b, data):
        to = d if d != b else V1
        t.emit(narrow(to, a, log), narrow(to, b, log, 1))
        if to != d:
            t.emit(E.mov_v(d, to))
    return make


def _half(to, frm):
    def make(t, d, a, b, data):
        if d != a:
            raise SystemExit("movhlps with three operands")
        t.emit(E.ins_lane_v(d, to, b, frm, 3))
    return make


SPECIAL = {
    "pmaddwd": _pmaddwd, "pmaddubsw": _pmaddubsw, "pshufb": _pshufb, "psignb": _psignb, "psadbw": _psadbw,
    "packssdw": _pack(1), "packsswb": _pack(0), "packuswb": _pack(0, E.sqxtun_v), "movhlps": _half(0, 1), "movlhps": _half(1, 0),
}


def _scalar(make):
    return lambda t, a, b, wide: t.emit(make(V1, a, b, wide))


def _larger(more):
    def make(t, a, b, wide):            # the second one unless the first is larger (smaller), as x86
        t.emit(E.fcmgt_v(V1, a, b, wide) if more else E.fcmgt_v(V1, b, a, wide), E.bsl_v(V1, a, b))
    return make


SCALAR = {
    "add": _scalar(E.fadd_s), "sub": _scalar(E.fsub_s), "mul": _scalar(E.fmul_s), "div": _scalar(E.fdiv_s),
    "sqrt": lambda t, a, b, wide: t.emit(E.fsqrt_s(V1, b, wide)), "max": _larger(True), "min": _larger(False),
}

SHUFFLES = {
    (1, 0, 3, 2): lambda d, s: E.rev64_v(d, s, 2), (0, 0, 2, 2): lambda d, s: E.trn1_v(d, s, s, 2),
    (1, 1, 3, 3): lambda d, s: E.trn2_v(d, s, s, 2), (0, 1, 0, 1): lambda d, s: E.zip1_v(d, s, s, 3),
    (2, 3, 2, 3): lambda d, s: E.zip2_v(d, s, s, 3), (0, 0, 1, 1): lambda d, s: E.zip1_v(d, s, s, 2),
    (2, 2, 3, 3): lambda d, s: E.zip2_v(d, s, s, 2), (0, 2, 0, 2): lambda d, s: E.uzp1_v(d, s, s, 2),
    (1, 3, 1, 3): lambda d, s: E.uzp2_v(d, s, s, 2),
}


def splat(d, data):
    """The instruction that makes this constant, or None"""
    if data[:1] * 16 == data:
        return E.movi_b_q(d, data[0])
    if data[:4] * 4 != data:
        return None
    bits = struct.unpack("<I", data[:4])[0]
    top = bits >> 25 & 63               # a float with a short mantissa and a small exponent
    if not bits & 0x7FFFF and top in (0b011111, 0b100000):
        return E.fmov_imm_v(d, bits >> 24 & 0x80 | bits >> 19 & 0x7F)
    for shift in (0, 8, 16, 24):
        if bits & ~(255 << shift) == 0:
            return E.movi_s_q(d, bits >> shift, shift)
    return None


# ---- the program as a file -------------------------------------------

def write_elf(path, program, t):
    at = program.at
    t.resolve()
    image, begin = program.image, at["rdata_begin"]
    tables = bytearray(image[begin:at["data_end"]])             # the constants and the data as they are, with the gap between them
    for place, target in program.offsets:
        struct.pack_into("<I", tables, place - begin, t.address_in_image(target))
    code = struct.pack(f"<{len(t.words)}I", *t.words)
    data = at["data_begin"] - begin
    total = t.signal_stack - begin
    text_end = t.text + len(code)

    def segment(kind, flags, place, size, memory):
        return struct.pack("<IIQQQQQQ", kind, flags, place, place, place, size, memory, PAGE)

    size = program.labels["dynamic_end"] - program.labels["dynamic"]
    dynamic = t.address_in_image(program.labels["dynamic"]), size, size
    segments = (segment(1, 5, 0, text_end, text_end) +
                segment(1, 4, t.rdata, at["rdata_end"] - begin, at["rdata_end"] - begin) +
                segment(1, 6, t.rdata + data, len(tables) - data, total - data) +
                segment(2, 6, *dynamic) +                       # for the loader of the system, see linux.asm
                segment(0x6474E551, 6, 0, 0, 0))                # nothing is run from the stack
    header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 3, 183, 1,        # may be loaded anywhere; ARM64
                         t.text + 4 * t.place["entry"], 64, 0, 0, 64, 56, len(segments) // 56, 64, 0, 0)
    out = bytearray(t.rdata + len(tables))
    out[:len(header) + len(segments)] = header + segments
    out[t.text:text_end] = code
    out[t.rdata:] = tables
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)
    os.chmod(path, 0o755)
    return len(out)


def translate(root, work):
    program = Program(root, work)
    taken = program.taken()
    for name in ("unix_start", "on_crash", "on_ctrl_c"):
        taken.add(program.labels[name])
    live = live_flags(program.insns, program.index, taken)
    t = Translator(program.image, program.at, program.labels)
    targets = set(taken)
    targets.update(ins.operands[0].imm for ins in program.insns
                   if (ins.mnemonic[0] == "j" or ins.mnemonic == "call") and ins.operands[0].type == IMM)
    t.runtime()
    t.program(program.insns, live, program.strict, targets)
    return program, t


def main():
    args = argparse.ArgumentParser(description="Makes the program for ARM64 Linux.")
    args.add_argument("-o", "--out", default="bin/freedom-arm64")
    args.add_argument("--work", default="bin/arm64", help="folder for what is made on the way")
    args.add_argument("--map", help="writes where every label is, to look up the address a crash shows")
    args = args.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    program, t = translate(root, work)
    size = write_elf(args.out, program, t)
    if args.map:
        rows = sorted((t.address_in_image(a), name) for name, a in program.labels.items()
                      if program.is_code(a) and a in t.place)
        rows += sorted((t.text + 4 * w, name) for name, w in t.place.items() if isinstance(name, str))
        with open(args.map, "w", encoding="utf-8") as f:
            f.writelines(f"{a:x} {name}\n" for a, name in sorted(rows))
    print(f"{args.out}: {size:,} bytes, {len(program.insns):,} instructions became {len(t.words):,}")


if __name__ == "__main__":
    main()
