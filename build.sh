#!/bin/sh
# Builds bin/freedom for Linux or macOS.  Only NASM is needed:
#   apt install nasm, dnf install nasm, pacman -S nasm, brew install nasm
set -e
cd "$(dirname "$0")"
command -v nasm > /dev/null || { echo "NASM is missing: https://www.nasm.us" >&2; exit 1; }
[ "$(uname -s)" = Darwin ] && system=MACOS || system=LINUX
mkdir -p bin
nasm -f bin -O2 -w+all -w-unknown-warning -w-reloc-rel-dword -w-reloc-abs-dword -w-reloc-abs-qword \
     -I src/ -D$system src/main.asm -o bin/freedom "$@"
chmod +x bin/freedom
echo "bin/freedom is ready."
