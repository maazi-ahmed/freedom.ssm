# The program for ARM64 processors

The source is x86-64 assembly. The program for 64-bit ARM processors with Linux (servers, Raspberry Pi 4 and 5, …) is made from the same source: `tools/arm64.py` lets NASM assemble it and then translates every instruction into ARM64. This happens once, when the program is built. The result is an ordinary program: nothing in it is interpreted or translated while it runs, and like the others it needs nothing but the kernel.

```
apt install nasm python3-capstone        (or: pip install capstone)
./build.sh                               on a computer with an ARM64 processor
python tools/arm64.py -o bin/freedom-arm64        on any other
```

It takes about 15 seconds. Besides NASM it needs Python and its module [capstone](https://www.capstone-engine.org), which takes x86-64 machine code apart. The instructions for ARM64 are put together by `tools/arm64_enc.py`.

## How it works

**Offsets.** The tables of the source hold 32-bit offsets of code and data. To find them, the program is assembled twice, the second time with its sections at other places: whatever differs is an offset, and by how much it differs says into which section. A difference that cannot be explained stops the build.

**Registers.** `rax rcx rdx rbx rsp rbp rsi rdi r8`–`r15` are `x0`–`x15`, and `xmm0`–`xmm15` are `v0`–`v15`. `rsp` is an ordinary register: ARM wants its own `sp` to be a multiple of 16 all the time, so `sp` only serves the signals. `x28` holds the address of the image; a few more registers are free for the parts of one instruction.

**Flags.** Most instructions of x86-64 change the flags, but few of these changes are ever looked at. The translator follows the program, also through its functions, to find out which ones are, and only makes those. The carry is kept as ARM has it after a comparison, the opposite of x86.

**Vectors.** Only the inner loops for SSSE3 are taken over. Each of their instructions has a counterpart that gives the same bits, also with numbers that are too large and with "not a number". So this program calculates exactly what the one for x86-64 with `--cpu ssse3` does. Loops of its own, with the instructions that ARM has for this work, would be faster; they are not written yet.

**Threads.** What one processor core of x86-64 stores, the others see in the same order. ARM does not promise that. In the files where threads meet - all that lock something, and the calls of the system -, barriers keep the order.

**The system.** `src/linux.asm` calls the kernel. Where Linux has other calls or structures on ARM64, it says so itself, under `%ifdef ARM64`.

**Libraries.** With graphics processors the program calls Vulkan and libc. These use `x3`, `x5` and `x12`–`x15` as they like and want their stack in `sp`: `syscall c_call` in the translator puts everything where they expect it, and `from c ...` does the same when libc starts a thread of the program.

## Tests

| | |
|---|---|
| `tests/arm64_insns.py` | every kind of instruction in many forms, with random numbers: the original on this computer, the translation in the emulator [Unicorn](https://www.unicorn-engine.org) |
| `tests/arm64_same.py` | models of all types of weights, vocabularies, chat templates and more: both programs must give the same bytes |
| `tests/arm64_run.py` | runs the program for ARM64 in the emulator, with one thread, on a computer without such a processor |

GitHub builds the program on a computer with an ARM64 processor, runs it there with one and with four threads, and compares the results with those of the x86-64 program. The tests of the server and of the command line run there too.

