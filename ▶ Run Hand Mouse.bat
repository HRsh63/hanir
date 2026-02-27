@echo off
title Hand Mouse Controller
color 0A
cls

echo.
echo  ╔══════════════════════════════════════════════╗
echo  ║         Hand Mouse Controller v5.0          ║
echo  ╚══════════════════════════════════════════════╝
echo.

cd /d "%~dp0"

:: ─── Find Python ──────────────────────────────────────────────────────────────
set PYTHON=

python --version >nul 2>&1
if not errorlevel 1 ( set PYTHON=python & goto :found_python )

py --version >nul 2>&1
if not errorlevel 1 ( set PYTHON=py & goto :found_python )

for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "C:\Python313\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%ProgramFiles%\Python313\python.exe"
) do (
    if exist %%P ( set PYTHON=%%P & goto :found_python )
)

echo  [ERROR] Python not found. Install from: https://www.python.org/downloads/
echo          Tick "Add Python to PATH" during install.
pause & exit /b 1

:found_python
echo  [OK] Found Python:
%PYTHON% --version
echo.

:: ─── Install packages ─────────────────────────────────────────────────────────
echo  [INFO] Installing required packages...
%PYTHON% -m pip install --quiet --upgrade opencv-python mediapipe pyautogui numpy
if errorlevel 1 (
    echo  [ERROR] Failed to install packages.
    pause & exit /b 1
)
echo  [OK] Packages ready.
echo.

:: ─── Run ──────────────────────────────────────────────────────────────────────
echo  [INFO] Starting... (model will auto-download on first run if needed)
echo  [INFO] Press Q in the webcam window to quit.
echo.
%PYTHON% hand_mouse.py

echo.
if errorlevel 1 ( echo  [ERROR] Program exited with an error — see above. )
pause
