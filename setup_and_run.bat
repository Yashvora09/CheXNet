@echo off
echo ============================================
echo       CheXNet - Setup and Run
echo ============================================
echo.

:: Step 1: Install dependencies
echo [1/3] Installing Python dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [2/3] Dependencies installed successfully.
echo.

:: Step 2: Check for model weights
if not exist "model.pth.tar" (
    echo [ERROR] model.pth.tar not found!
    echo         Please ensure the pre-trained weights are in this directory.
    pause
    exit /b 1
)
echo [3/3] Pre-trained model weights found.
echo.

:: Step 3: Run inference
echo ============================================
echo  Usage: python inference.py --image IMAGE_PATH
echo.
echo  Example:
echo    python inference.py --image sample_xray.jpg
echo ============================================
echo.

:: If a %1 argument is given, run inference directly
if not "%~1"=="" (
    echo Running inference on: %1
    python inference.py --image "%~1"
) else (
    echo Drag and drop a chest X-ray image onto this batch file,
    echo or run it from command line:
    echo   setup_and_run.bat path\to\xray.jpg
    echo.
)

pause
