@echo off
REM ==========================================================
REM  SIDDESA - Instalador para Windows 10/11
REM  Crea un entorno virtual e instala todas las dependencias.
REM ==========================================================
title Instalador de SIDDESA
cd /d "%~dp0"
echo ==========================================================
echo   INSTALACION DE SIDDESA
echo ==========================================================
echo.

REM ---- 1. Buscar Python (se recomienda 3.11) ----
set "PY="
py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
if not defined PY py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.10 --version >nul 2>&1 && set "PY=py -3.10"
if not defined PY py -3.13 --version >nul 2>&1 && set "PY=py -3.13"
if not defined PY python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo No se encontro Python 3.10 a 3.13. Intentando instalar Python 3.11 con winget...
    winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
    py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
)
if not defined PY (
    echo.
    echo [ERROR] No se pudo encontrar Python.
    echo Instale Python 3.11 desde https://www.python.org/downloads/
    echo marcando la opcion "Add python.exe to PATH" y vuelva a ejecutar este archivo.
    pause
    exit /b 1
)
echo [1/5] Python encontrado:
%PY% --version

REM ---- 2. Crear el entorno virtual ----
echo.
echo [2/5] Creando el entorno virtual (.venv)...
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se pudo crear el entorno virtual.
    pause
    exit /b 1
)
set "VPY=.venv\Scripts\python.exe"
%VPY% -m pip install --upgrade pip

REM ---- 3. Instalar PyTorch (GPU o CPU) ----
echo.
echo [3/5] Instalacion de PyTorch
set "OPCION=2"
nvidia-smi >nul 2>&1 && set "OPCION=1"
if "%OPCION%"=="1" echo Se detecto una tarjeta NVIDIA.
echo   [1] GPU NVIDIA con CUDA 12.6 (descarga ~2.5 GB, recomendado si tiene NVIDIA)
echo   [2] Solo CPU (descarga ~200 MB)
set /p "OPCION=Elija 1 o 2 y presione Enter [%OPCION%]: "
if "%OPCION%"=="1" (
    %VPY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else (
    %VPY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de PyTorch. Revise su conexion a internet.
    pause
    exit /b 1
)

REM ---- 4. Instalar el resto de librerias ----
echo.
echo [4/5] Instalando librerias (FastAPI, scikit-learn, statsmodels, OpenCV...)
%VPY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de librerias.
    pause
    exit /b 1
)

REM ---- 5. Descargar pesos de MobileNetV2 y verificar ----
echo.
echo [5/5] Descargando el modelo preentrenado MobileNetV2 (ImageNet, ~14 MB)...
%VPY% -c "import backend.config; from torchvision import models; models.mobilenet_v2(weights='IMAGENET1K_V1'); print('Modelo descargado correctamente.')"
%VPY% -c "import torch; ok=torch.cuda.is_available(); print('GPU disponible:', torch.cuda.get_device_name(0) if ok else 'NO (se usara la CPU)')"

echo.
echo ==========================================================
echo   INSTALACION TERMINADA
echo   Para iniciar la aplicacion haga doble clic en ejecutar.bat
echo ==========================================================
pause
