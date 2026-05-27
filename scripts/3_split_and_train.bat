@echo off
title [Step 3] Partition and Train Model
echo ==================================================
echo       Step 3: Partition Dataset and Start Training
echo ==================================================
echo.
cd /d "%~dp0\.."

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found! Please run 'uv venv' first.
    pause
    exit /b
)

call .venv\Scripts\activate.bat

echo [1/2] Splitting and partitioning all batch datasets...
echo.
python -m src.data_prepare --raw_dir data/origin --dataset_dir data/dataset --ratio 0.8

echo.
echo [2/2] Starting YOLO training...
echo.
python -m src.train --config configs/train_config.yaml --data configs/data.yaml

echo.
pause
