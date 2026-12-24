#!/bin/sh
# Builds bin/freedom for Linux.  Only NASM is needed: apt install nasm, dnf install nasm, pacman -S nasm
set -e
cd "$(dirname "$0")"
command -v nasm > /dev/null || { echo "NASM is missing: https://www.nasm.us" >&2; exit 1; }
mkdir -p bin
nasm -f bin -O2 -w+all -w-unknown-warning -w-reloc-rel-dword -w-reloc-abs-dword -w-reloc-abs-qword \
     -I src/ -DLINUX src/main.asm -o bin/freedom "$@"
chmod +x bin/freedom
echo "bin/freedom is ready."
