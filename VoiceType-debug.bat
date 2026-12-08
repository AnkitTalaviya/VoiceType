@echo off
rem Runs VoiceType with a console window so you can see what it's doing.
cd /d "%~dp0"
".venv\Scripts\python.exe" "%~dp0voicetype.py" --console
pause
