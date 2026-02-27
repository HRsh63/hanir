@echo off
echo ╔══════════════════════════════════════════╗
echo ║     Hand Mouse Controller - Setup        ║
echo ╚══════════════════════════════════════════╝
echo.

:: Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

:: Install requirements
echo [INFO] Installing dependencies...
pip install -r requirements.txt

echo.
echo [INFO] Dependencies installed. Starting Hand Mouse Controller...
echo.
python hand_mouse.py

pause
