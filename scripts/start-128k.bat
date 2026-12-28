@echo off
cd /d %~dp0
ninfer-serve.exe --config configs\qwen4-8gb-128k-idxint8.ini
pause
