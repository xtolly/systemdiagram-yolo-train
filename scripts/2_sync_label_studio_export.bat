@echo off
title [Step 2] Sync Label Studio Export
echo ==================================================
echo       Step 2: Sync Label Studio JSON to Local
echo ==================================================
echo.
cd /d "%~dp0\.."

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found! Please run 'uv venv' first.
    pause
    exit /b
)

call .venv\Scripts\activate.bat
python src/parse_label_studio_json.py

echo.
pause
