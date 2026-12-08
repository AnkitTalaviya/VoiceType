@echo off
rem One-time setup: creates a private Python environment, downloads the free AI models,
rem and adds VoiceType to the Start menu.
cd /d "%~dp0"
where python >nul 2>nul || (
  echo Python 3.10 or newer is required: https://www.python.org/downloads/
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (pause & exit /b 1)

set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
where ollama >nul 2>nul && set "OLLAMA=ollama"
"%OLLAMA%" pull gemma3:4b || echo Ollama not found. Install it free from https://ollama.com/download then run:  ollama pull gemma3:4b

echo.
echo Downloading the speech models (English, German, Hindi, Gujarati: about 1.6 GB)...
".venv\Scripts\python.exe" voicetype.py --download-models
".venv\Scripts\python.exe" voicetype.py --install
echo.
echo Done. Start VoiceType from the Start menu (or double-click VoiceType.bat).
echo Right-click its tray icon and tick "Start with Windows" to have it always running.
pause
