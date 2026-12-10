@echo off
chcp 65001 >nul
title V9 Volatility Monitor - OANDA
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if not exist "..\.venv\Scripts\python.exe" (
    echo [ERROR] Python venv not found:
    echo         %~dp0..\.venv\Scripts\python.exe
    echo         Keep this start.bat inside the tcn\v9 folder.
    echo.
    pause
    exit /b 1
)

if not exist "models\tcn_v9_xauusd_m1.onnx" (
    echo [ERROR] Model not found: models\tcn_v9_xauusd_m1.onnx
    echo         Run export_mt5_v9.py first.
    echo.
    pause
    exit /b 1
)

echo ============================================================
echo   V9 Volatility Monitor  -  OANDA feed
echo   Press Ctrl+C to stop
echo ============================================================
echo.

..\.venv\Scripts\python.exe -u live_monitor.py --source oanda %*

echo.
echo Monitor stopped.
pause
