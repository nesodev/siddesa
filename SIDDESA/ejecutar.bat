@echo off
REM SIDDESA - Inicia el servidor local y abre el navegador
title SIDDESA
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Primero ejecute instalar.bat
    pause
    exit /b 1
)
.venv\Scripts\python.exe iniciar.py
pause
