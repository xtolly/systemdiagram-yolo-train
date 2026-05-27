@echo off
title Label Studio Launcher
echo ==================================================
echo           Starting Label Studio...
echo ==================================================
echo.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found! Please run 'uv venv' first.
    pause
    exit /b
)

call .venv\Scripts\activate.bat
echo Local Label Studio starting...
echo Please visit http://localhost:8080 in your browser once it runs.
echo.
set DATA_UPLOAD_MAX_NUMBER_FILES=2000
label-studio start
if %errorlevel% neq 0 (
    echo.
    echo [TIP] Start failed. If label-studio is not installed, please run:
    echo       uv pip install label-studio
    echo.
)
pause

