@echo off
rem Builds bin\freedom.exe.  Only NASM is needed: https://www.nasm.us
cd /d "%~dp0"
where nasm >nul 2>nul || (echo NASM is missing: winget install NASM.NASM, or https://www.nasm.us & exit /b 1)
if not exist bin mkdir bin
nasm -f bin -O2 -w+all -w-unknown-warning -w-reloc-rel-dword -w-reloc-abs-dword -w-reloc-abs-qword -I src/ src/main.asm -o bin/freedom.exe && echo bin\freedom.exe is ready.
