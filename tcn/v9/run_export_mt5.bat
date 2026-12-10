@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=..\.venv\Scripts\python.exe
echo ==== 1/2 安装 onnx（导出需要）和 onnxruntime（CPU 版，只用于校验；不会安装 GPU 版）====
echo torch==2.6.0+cu124> torch_pin.txt
%PY% -m pip install --disable-pip-version-check -q onnx onnxruntime -c torch_pin.txt
if errorlevel 1 (
  echo 安装 onnx / onnxruntime 失败，请把上面的错误发给我
  pause
  exit /b 1
)
echo ==== 2/2 V9 导出：ONNX（纯 CPU）+ 2026 逐根特征文件，并复制到 MT5 ====
%PY% export_mt5_v9.py
echo.
pause
