@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [SPARK] Virtual environment not found. Running setup.bat first...
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m spark
if errorlevel 1 (
    echo.
    echo [SPARK] Application exited with an error.
    pause
    exit /b 1
)
exit /b 0
