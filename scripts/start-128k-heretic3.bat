@echo off
cd /d %~dp0
ninfer-serve.exe --config configs\qwen4-8gb-heretic3-128k.ini
pause
