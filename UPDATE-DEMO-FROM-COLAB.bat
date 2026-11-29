@echo off
setlocal
cd /d "%~dp0"
title Cap nhat Demo CAFA-TTA tu ket qua Colab

echo ========================================================
echo DANG KIEM TRA VA CAP NHAT KET QUA TU COLAB VAO DEMO...
echo ========================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "scripts\import_colab_results.py"
) else (
    python "scripts\import_colab_results.py"
)

echo.
pause
