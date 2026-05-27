@echo off
title [Step 1] Prepare Label Studio Import
echo ==================================================
echo       Step 1: Rename Files and Generate JSON
echo ==================================================
echo.
cd /d "%~dp0\.."

:input_loop
set /p batch_dir="? Please drag or input your batch folder (e.g. data/origin/batch_20260527): "
set batch_dir=%batch_dir:"=%
set batch_dir=%batch_dir:'=%

if not exist "%batch_dir%\images" (
    echo [ERROR] Directory "%batch_dir%\images" does not exist!
    echo Please make sure your images are stored in a subfolder named "images" under the batch folder.
    echo.
    goto :input_loop
)

call .venv\Scripts\activate.bat
echo.
echo [1/2] Renaming files in "%batch_dir%" to 8-char UUIDs...
python src/rename_dataset.py --raw_dir "%batch_dir%"

echo.
echo [2/2] Generating Label Studio JSON in "%batch_dir%"...
python src/prepare_label_studio_json.py --raw_dir "%batch_dir%" --output_json "%batch_dir%\label_studio_import.json"

echo.
echo ==================================================
echo Success! Please find the import file at:
echo "%batch_dir%\label_studio_import.json"
echo.
echo Action Required:
echo Import this single JSON file into your Label Studio project to start labeling.
echo ==================================================
echo.
pause
