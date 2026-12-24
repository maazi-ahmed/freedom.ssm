#!/bin/sh
# Builds bin/freedom for Linux or macOS.  Only NASM is needed:
#   apt install nasm, dnf install nasm, pacman -S nasm, brew install nasm
# On Linux with an ARM64 processor also Python and its module capstone (docs/arm64.md):
#   apt install python3-capstone, or pip install capstone
set -e
cd "$(dirname "$0")"
command -v nasm > /dev/null || { echo "NASM is missing: https://www.nasm.us" >&2; exit 1; }
mkdir -p bin
case "$(uname -s) $(uname -m)" in
    Darwin*) system=MACOS ;;
    *aarch64 | *arm64) exec python3 tools/arm64.py -o bin/freedom "$@" ;;
    *) system=LINUX ;;
esac
nasm -f bin -O2 -w+all -w-unknown-warning -w-reloc-rel-dword -w-reloc-abs-dword -w-reloc-abs-qword \
     -I src/ -D$system src/main.asm -o bin/freedom "$@"
chmod +x bin/freedom
echo "bin/freedom is ready."
