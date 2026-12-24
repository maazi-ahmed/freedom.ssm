#!/usr/bin/env python3
"""Run a static-PIE ARM64 Linux ELF inside Unicorn with a minimal Linux syscall layer.

Usage:
    python tests/arm64_run.py bin/arm/freedom-arm64 [args...]
"""
import errno
import os
import struct
import sys
import time

from unicorn import (
    Uc, UC_ARCH_ARM64, UC_MODE_ARM, UC_HOOK_INTR, UC_HOOK_CODE,
    UC_PROT_ALL, UC_PROT_READ, UC_PROT_WRITE, UC_PROT_EXEC, UcError,
)
from unicorn.arm64_const import (
    UC_ARM64_REG_PC, UC_ARM64_REG_SP, UC_ARM64_REG_X0, UC_ARM64_REG_X1,
    UC_ARM64_REG_X2, UC_ARM64_REG_X3, UC_ARM64_REG_X4, UC_ARM64_REG_X5,
    UC_ARM64_REG_X8, UC_ARM64_REG_X28, UC_ARM64_REG_X30, UC_ARM64_REG_NZCV,
    UC_ARM64_REG_TPIDR_EL0,
)

BASE = 0x40000000
STACK_SIZE = 16 * 1024 * 1024
STACK_BASE = 0x7F000000
STACK_TOP = STACK_BASE + STACK_SIZE
MMAP_BASE = 0x100000000
PAGE = 0x1000


def align_up(x, a=PAGE):
    return (x + a - 1) & ~(a - 1)


def align_down(x, a=PAGE):
    return x & ~(a - 1)


def _cstr(mu, ptr):
    if ptr == 0:
        return b""
    out = bytearray()
    while True:
        b = mu.mem_read(ptr + len(out), 1)
        if b[0] == 0:
            break
        out += b
        if len(out) > 4096:
            break
    return bytes(out)


def _write_arm64_stat(mu, buf, st):
    # asm-generic struct stat (128 bytes)
    data = struct.pack(
        "<QQIIIIQQqIiqqqQqQq",
        st.st_dev & 0xFFFFFFFFFFFFFFFF,
        st.st_ino & 0xFFFFFFFFFFFFFFFF,
        st.st_mode & 0xFFFFFFFF,
        st.st_nlink & 0xFFFFFFFF,
        0, 0,
        0, 0,
        st.st_size,
        4096, 0,
        (st.st_size + 511) // 512,
        int(st.st_atime), 0,
        int(st.st_mtime), 0,
        int(st.st_ctime), 0,
    )[:128]
    data = data.ljust(128, b"\x00")
    mu.mem_write(buf, data)


class Arm64Runner:
    def __init__(self, elf_path, argv, env=None, stdin_bytes=b"", capture=False, trace=False):
        self.elf_path = os.path.abspath(elf_path)
        self.argv = argv
        self.env = env if env is not None else []
        self.stdin = bytearray(stdin_bytes)
        self.capture = capture
        self.trace = trace
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.exit_code = None
        self.fds = {}       # guest_fd -> host_fd (or None for stdio)
        self.next_fd = 3
        self.mmap_cursor = MMAP_BASE
        self.mapped_ranges = []
        self.mu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        self.entry = self._load_elf()
        self._setup_stack()
        self.mu.hook_add(UC_HOOK_INTR, self._on_intr)
        if trace:
            self.mu.hook_add(UC_HOOK_CODE, self._on_code)

    def _on_code(self, mu, addr, size, data):
        print(f"pc={addr - BASE:#x} x0={mu.reg_read(UC_ARM64_REG_X0):#x} x4={mu.reg_read(UC_ARM64_REG_X4):#x}")

    def _load_elf(self):
        raw = open(self.elf_path, "rb").read()
        e_ident, e_type, e_machine, e_version, e_entry, e_phoff, _, _, _, e_phentsize, e_phnum = struct.unpack_from("<16sHHIQQQIHHH", raw, 0)
        assert e_ident[:4] == b"\x7fELF" and e_machine == 183, "Not an ARM64 ELF"
        assert e_type in (2, 3)
        base = BASE if e_type == 3 else 0
        for i in range(e_phnum):
            p_type, p_flags, p_off, p_vaddr, _, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", raw, e_phoff + i * e_phentsize)
            if p_type != 1:
                continue
            lo = align_down(base + p_vaddr)
            hi = align_up(base + p_vaddr + p_memsz)
            # Expand overlapping mappings safely
            for mlo, mhi in list(self.mapped_ranges):
                if lo < mhi and hi > mlo:
                    if lo < mlo:
                        self.mu.mem_map(lo, mlo - lo, UC_PROT_ALL)
                        self.mapped_ranges.append((lo, mlo))
                    if hi > mhi:
                        self.mu.mem_map(mhi, hi - mhi, UC_PROT_ALL)
                        self.mapped_ranges.append((mhi, hi))
                    lo = hi
                    break
            if hi > lo:
                self.mu.mem_map(lo, hi - lo, UC_PROT_ALL)
                self.mapped_ranges.append((lo, hi))
            if p_filesz:
                self.mu.mem_write(base + p_vaddr, raw[p_off:p_off + p_filesz])
        return base + e_entry

    def _setup_stack(self):
        self.mu.mem_map(STACK_BASE, STACK_SIZE, UC_PROT_ALL)
        sp = STACK_TOP - 0x1000
        # Write argv and envp strings
        argv_ptrs = []
        for a in self.argv:
            b = a.encode("utf-8") + b"\x00"
            sp -= len(b)
            self.mu.mem_write(sp, b)
            argv_ptrs.append(sp)
        env_ptrs = []
        for e in self.env:
            b = e.encode("utf-8") + b"\x00"
            sp -= len(b)
            self.mu.mem_write(sp, b)
            env_ptrs.append(sp)
        sp &= ~15
        words = [len(argv_ptrs)] + argv_ptrs + [0] + env_ptrs + [0] + [0, 0]
        if len(words) & 1:
            words.append(0)
        sp -= len(words) * 8
        assert (sp & 15) == 0
        self.mu.mem_write(sp, struct.pack(f"<{len(words)}Q", *words))
        self.mu.reg_write(UC_ARM64_REG_SP, sp)

    def _host_open_flags(self, flags):
        hf = os.O_BINARY if hasattr(os, "O_BINARY") else 0
        acc = flags & 3
        if acc == 0:
            hf |= os.O_RDONLY
        elif acc == 1:
            hf |= os.O_WRONLY
        elif acc == 2:
            hf |= os.O_RDWR
        if flags & 0x40:
            hf |= os.O_CREAT
        if flags & 0x200:
            hf |= os.O_TRUNC
        if flags & 0x400:
            hf |= os.O_APPEND
        return hf

    def _on_intr(self, mu, intno, user_data):
        if intno != 2:
            raise RuntimeError(f"Unexpected ARM64 interrupt {intno} at pc={mu.reg_read(UC_ARM64_REG_PC):#x}")
        nr = mu.reg_read(UC_ARM64_REG_X8)
        a0 = mu.reg_read(UC_ARM64_REG_X0)
        a1 = mu.reg_read(UC_ARM64_REG_X1)
        a2 = mu.reg_read(UC_ARM64_REG_X2)
        a3 = mu.reg_read(UC_ARM64_REG_X3)
        a4 = mu.reg_read(UC_ARM64_REG_X4)
        a5 = mu.reg_read(UC_ARM64_REG_X5)
        res = self._syscall(mu, nr, a0, a1, a2, a3, a4, a5)
        if self.exit_code is not None:
            mu.emu_stop()
            return
        mu.reg_write(UC_ARM64_REG_X0, res & 0xFFFFFFFFFFFFFFFF)

    def _syscall(self, mu, nr, a0, a1, a2, a3, a4, a5):
        if nr in (93, 94):  # exit / exit_group
            self.exit_code = a0 & 0xFFFFFFFF
            return 0
        if nr == 64:  # write(fd, buf, len)
            data = bytes(mu.mem_read(a1, a2))
            if a0 == 1:
                if self.capture:
                    self.stdout += data
                else:
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                return len(data)
            if a0 == 2:
                if self.capture:
                    self.stderr += data
                else:
                    sys.stderr.buffer.write(data)
                    sys.stderr.buffer.flush()
                return len(data)
            hf = self.fds.get(a0)
            if hf is None:
                return -errno.EBADF
            return os.write(hf, data)
        if nr == 63:  # read(fd, buf, len)
            if a0 == 0:
                chunk = bytes(self.stdin[:a2])
                del self.stdin[:a2]
                if chunk:
                    mu.mem_write(a1, chunk)
                return len(chunk)
            hf = self.fds.get(a0)
            if hf is None:
                return -errno.EBADF
            chunk = os.read(hf, a2)
            if chunk:
                mu.mem_write(a1, chunk)
            return len(chunk)
        if nr == 56:  # openat(dirfd, path, flags, mode)
            path = _cstr(mu, a1).decode("utf-8", errors="replace")
            try:
                if os.path.isdir(path):
                    return -errno.EISDIR
                hf = os.open(path, self._host_open_flags(a2), a3 & 0o777 or 0o666)
                gfd = self.next_fd
                self.next_fd += 1
                self.fds[gfd] = hf
                return gfd
            except OSError as e:
                return -(e.errno or errno.ENOENT)
        if nr == 57:  # close(fd)
            hf = self.fds.pop(a0, None)
            if hf is not None:
                try:
                    os.close(hf)
                except OSError:
                    pass
            return 0
        if nr == 80:  # fstat(fd, buf)
            hf = self.fds.get(a0)
            if hf is None:
                return -errno.EBADF
            try:
                _write_arm64_stat(mu, a1, os.fstat(hf))
                return 0
            except OSError as e:
                return -(e.errno or errno.EINVAL)
        if nr == 79:  # newfstatat(dirfd, path, buf, flags)
            path = _cstr(mu, a1).decode("utf-8", errors="replace")
            try:
                _write_arm64_stat(mu, a2, os.stat(path))
                return 0
            except OSError as e:
                return -(e.errno or errno.ENOENT)
        if nr == 78:  # readlinkat(dirfd, path, buf, sz)
            path = _cstr(mu, a1).decode("utf-8", errors="replace")
            if path == "/proc/self/exe":
                b = self.elf_path.encode("utf-8")[:a3]
                mu.mem_write(a2, b)
                return len(b)
            return -errno.EINVAL
        if nr == 222:  # mmap(addr, len, prot, flags, fd, off)
            length = align_up(max(a1, 1))
            addr = self.mmap_cursor
            self.mmap_cursor = addr + align_up(length, 0x10000)
            mu.mem_map(addr, length, UC_PROT_ALL)
            fd = struct.unpack("<i", struct.pack("<I", a4 & 0xFFFFFFFF))[0]
            if fd >= 0 and (a3 & 0x20) == 0:
                hf = self.fds.get(fd)
                if hf is None:
                    return -errno.EBADF
                pos = os.lseek(hf, 0, os.SEEK_CUR)
                os.lseek(hf, a5, os.SEEK_SET)
                data = os.read(hf, a1)
                os.lseek(hf, pos, os.SEEK_SET)
                if data:
                    mu.mem_write(addr, data)
            return addr
        if nr == 215:  # munmap
            return 0
        if nr == 226:  # mprotect
            return 0
        if nr == 233:  # madvise
            return 0
        if nr == 134:  # rt_sigaction
            if a2:
                mu.mem_write(a2, b"\x00" * 32)
            return 0
        if nr == 135:  # rt_sigprocmask
            return 0
        if nr == 113:  # clock_gettime(clk, tp)
            ns = time.monotonic_ns() if a0 == 1 else time.time_ns()
            mu.mem_write(a1, struct.pack("<qq", ns // 1_000_000_000, ns % 1_000_000_000))
            return 0
        if nr == 101:  # nanosleep
            return 0
        if nr == 124:  # sched_yield
            return 0
        if nr == 123:  # sched_getaffinity(pid, sz, mask)
            mu.mem_write(a2, b"\x01" + b"\x00" * (a1 - 1))
            return min(8, a1)
        if nr == 179:  # sysinfo(buf)
            info = bytearray(112)
            struct.pack_into("<Q", info, 32, 4 * 1024 * 1024 * 1024)  # 4 GB RAM
            struct.pack_into("<I", info, 104, 1)
            mu.mem_write(a0, bytes(info))
            return 0
        if nr == 43:  # statfs
            buf = bytearray(120)
            struct.pack_into("<QQQ", buf, 8, 4096, 10_000_000, 10_000_000)
            struct.pack_into("<Q", buf, 32, 10_000_000)
            mu.mem_write(a0, bytes(buf))
            return 0
        if nr == 34:  # mkdirat
            try:
                os.makedirs(_cstr(mu, a1).decode("utf-8", errors="replace"), exist_ok=True)
                return 0
            except OSError as e:
                return -(e.errno or errno.EIO)
        if nr == 35:  # unlinkat
            path = _cstr(mu, a1).decode("utf-8", errors="replace")
            try:
                if a2 & 0x200:
                    os.rmdir(path)
                else:
                    os.unlink(path)
                return 0
            except OSError as e:
                return -(e.errno or errno.ENOENT)
        if nr == 38:  # renameat
            try:
                os.replace(_cstr(mu, a1).decode(), _cstr(mu, a3).decode())
                return 0
            except OSError as e:
                return -(e.errno or errno.ENOENT)
        if nr == 98:  # futex
            return 0
        if nr == 73:  # ppoll
            return 0
        return -errno.ENOSYS

    def run(self, timeout=0, count=0):
        try:
            self.mu.emu_start(self.entry, 0, timeout=timeout, count=count)
        except UcError as e:
            pc = self.mu.reg_read(UC_ARM64_REG_PC)
            x4 = self.mu.reg_read(UC_ARM64_REG_X4)
            lr = self.mu.reg_read(UC_ARM64_REG_X30)
            raise RuntimeError(f"Unicorn error: {e} at pc={pc - BASE:#x} (abs={pc:#x}), lr={lr - BASE:#x}, x4={x4:#x}") from e
        finally:
            for hf in list(self.fds.values()):
                try:
                    os.close(hf)
                except OSError:
                    pass
            self.fds.clear()
        return self.exit_code if self.exit_code is not None else -1


def main():
    args = sys.argv[1:]
    trace = False
    if args and args[0] == "--trace":
        trace = True
        args = args[1:]
    if not args:
        print("usage: arm64_run.py [--trace] ELF [args...]", file=sys.stderr)
        sys.exit(2)
    runner = Arm64Runner(args[0], args, trace=trace)
    rc = runner.run()
    sys.exit(rc)


if __name__ == "__main__":
    main()
