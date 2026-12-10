@echo off
chcp 65001 >nul
title V9 Volatility Monitor - MT5
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

set MT5_EXE=D:\MetaTrader 5\terminal64.exe

set PY=python
if exist "..\.venv\Scripts\python.exe" set PY=..\.venv\Scripts\python.exe
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe

if not exist "models\tcn_v9_xauusd_m1.onnx" (
    echo [ERROR] Model not found: models\tcn_v9_xauusd_m1.onnx
    echo.
    pause
    exit /b 1
)

%PY% -c "import MetaTrader5" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] MetaTrader5 package not installed.
    echo         Run:  %PY% -m pip install MetaTrader5
    echo.
    pause
    exit /b 1
)

tasklist /fi "imagename eq terminal64.exe" 2>nul | "%SystemRoot%\System32\findstr.exe" /i "terminal64" >nul
if errorlevel 1 (
    echo MT5 terminal not running. Starting it now...
    if exist "%MT5_EXE%" (
        start "" "%MT5_EXE%"
        echo Waiting 15s for terminal to log in...
        "%SystemRoot%\System32\ping.exe" -n 16 127.0.0.1 >nul
    ) else (
        echo [WARN] Terminal not found at: %MT5_EXE%
        echo        Edit MT5_EXE near the top of this file to match your install path.
        echo.
        pause
    )
)

echo Checking MT5 connection...
%PY% -c "import sys,MetaTrader5 as m;ok=m.initialize();print('  MT5 connect OK' if ok else '  MT5 connect FAILED '+str(m.last_error()));m.shutdown();sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo.
    echo [ERROR] Cannot connect to MT5 terminal.
    echo         Checklist:
    echo           1. Terminal is logged in to your account
    echo           2. Tools - Options - Expert Advisors - Allow automated trading is checked
    echo           3. Symbol name matches: default XAUUSDm
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   V9 Volatility Monitor  -  MT5 feed
echo   Press Ctrl+C to stop
echo ============================================================
echo.

%PY% -u live_monitor.py --source mt5 %*

echo.
echo Monitor stopped.
pause
