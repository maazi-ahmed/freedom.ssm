@echo off
rem Opens the chat page in the browser.  A model file can be dragged onto this file.
if not exist "%~dp0bin\freedom.exe" call "%~dp0build.bat"
if "%~1"=="" ("%~dp0bin\freedom.exe") else ("%~dp0bin\freedom.exe" serve "%~1" --open)
if errorlevel 1 pause
