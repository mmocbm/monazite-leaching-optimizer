@echo off
REM ================================
REM One-click launcher for app.py
REM ================================

REM Set virtual environment folder
set VENV_DIR=venv

REM Create venv if not exists
if not exist %VENV_DIR% (
    echo Creating virtual environment...
    python -m venv %VENV_DIR%
)

REM Activate venv
call %VENV_DIR%\Scripts\activate

REM Install dependencies if missing
echo Installing dependencies...
pip install --upgrade pip >nul
pip install -r requirements.txt

REM Run the app
echo Starting Flask app...
python app.py

REM Keep window open after exit
pause
