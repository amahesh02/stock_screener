@echo off
cd /d "%~dp0"
python main.py
if not "%1"=="auto" pause
