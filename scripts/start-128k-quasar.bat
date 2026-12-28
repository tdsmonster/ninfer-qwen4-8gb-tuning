@echo off
cd /d %~dp0
ninfer-serve.exe --config configs\qwen4-8gb-128k-quasar.ini
pause
