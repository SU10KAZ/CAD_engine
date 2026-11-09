@echo off
setlocal
cd /d "%~dp0"
python -B "%~dp0run.py" --operator-uploads
if errorlevel 1 pause
