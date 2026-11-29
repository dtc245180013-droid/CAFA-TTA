@echo off
setlocal
cd /d "%~dp0"
title CAFA-TTA Gradio Web Demo

echo ===================================================
echo Starting CAFA-TTA Gradio Web Demo...
echo Web UI will automatically open at: http://127.0.0.1:7860
echo ===================================================

set "PYTHONPATH=%~dp0;%PYTHONPATH%"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u "app\demo_gradio.py"
) else (
    echo No local virtual environment found. Using installed Python.
    python -u "app\demo_gradio.py"
)

if errorlevel 1 (
    echo.
    echo Gradio demo failed to start.
    pause
)
