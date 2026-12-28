@echo off
cd /d %~dp0
ninfer-serve.exe --config configs\qwen4-8gb-final-iq2s.ini
pause
