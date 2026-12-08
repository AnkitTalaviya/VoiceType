@echo off
rem Stops VoiceType from starting automatically.
rem (Same as unticking "Start with Windows" in the tray menu.)
cd /d "%~dp0"
".venv\Scripts\python.exe" "%~dp0voicetype.py" --startup off
pause
