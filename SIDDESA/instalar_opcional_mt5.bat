@echo off
REM SIDDESA - Instala las librerias del resumen abstractivo (mT5). Es OPCIONAL.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Primero ejecute instalar.bat
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements-opcional.txt
echo.
echo Listo. El modelo mT5 (~2.3 GB) se descargara la primera vez que use el resumen abstractivo.
pause
