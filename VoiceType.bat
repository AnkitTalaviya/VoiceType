@echo off
rem Starts VoiceType in the background (look for the mic icon in the system tray).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo VoiceType is not installed yet. Run setup.bat first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "%~dp0voicetype.py"
