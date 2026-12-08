@echo off
rem Makes VoiceType start automatically when you sign in to Windows.
rem (Same as ticking "Start with Windows" in the tray menu.)
cd /d "%~dp0"
".venv\Scripts\python.exe" "%~dp0voicetype.py" --startup on
pause
