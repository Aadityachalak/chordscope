@echo off
REM chordscope: double-click to start. Installs anything missing, adds new songs from
REM data\songs, and opens the app in your browser. Close this window to stop the app.
cd /d "%~dp0"
title chordscope
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PY=.venv\Scripts\python.exe
if not exist logs mkdir logs

if not exist %PY% (
  echo Setting up Python for the first time...
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo Python 3.11 was not found. Install it with:  winget install Python.Python.3.11
    pause
    exit /b 1
  )
)

echo Checking packages (the first time this downloads a few GB and takes a while)...
%PY% -m pip install -r requirements.txt > logs\install.txt 2>&1
if errorlevel 1 (
  echo Installing packages failed. See logs\install.txt
  pause
  exit /b 1
)

%PY% scripts\serve.py --open --import-folder data\songs --log-file logs\server.txt
pause
