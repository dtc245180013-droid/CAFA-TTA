@echo off
setlocal
cd /d "%~dp0"
title CAFA-TTA Gradio Web Demo

echo ===================================================
echo Starting CAFA-TTA Gradio Web Demo...
echo Web UI will be available at: http://127.0.0.1:7860
echo ===================================================

if exist ".venv\Scripts\python.exe" (
    start http://127.0.0.1:7860
    ".venv\Scripts\python.exe" -u "app\demo_gradio.py"
) else (
    echo No local virtual environment found. Using installed Python.
    start http://127.0.0.1:7860
    python -u "app\demo_gradio.py"
)

if errorlevel 1 (
    echo.
    echo Gradio demo failed to start.
    pause
)
