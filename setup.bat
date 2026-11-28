@echo off
setlocal
cd /d "%~dp0"

echo [SPARK] Setting up Python 3.14 virtual environment...

if exist ".venv\Scripts\python.exe" (
    echo [SPARK] Existing .venv found. Updating packages from requirements-lock.txt...
    ".venv\Scripts\python.exe" -m pip install --only-binary :all: -r "requirements-lock.txt"
    if errorlevel 1 goto :fail
    goto :done
)

where uv >nul 2>nul
if %errorlevel%==0 (
    echo [SPARK] Using uv to create Python 3.14 .venv...
    uv venv --python 3.14 --seed ".venv"
    if errorlevel 1 goto :fail
    uv pip install --python ".venv\Scripts\python.exe" --only-binary :all: -r "requirements-lock.txt"
    if errorlevel 1 goto :fail
    goto :done
)

where py >nul 2>nul
if %errorlevel%==0 (
    py -3.14 --version >nul 2>nul
    if %errorlevel%==0 (
        echo [SPARK] Using Python 3.14 via py launcher...
        py -3.14 -m venv ".venv"
        if errorlevel 1 goto :fail
        ".venv\Scripts\python.exe" -m pip install --only-binary :all: -r "requirements-lock.txt"
        if errorlevel 1 goto :fail
        goto :done
    )
)

where python >nul 2>nul
if %errorlevel%==0 (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 14) else 1)" >nul 2>nul
    if %errorlevel%==0 (
        echo [SPARK] Using system Python 3.14...
        python -m venv ".venv"
        if errorlevel 1 goto :fail
        ".venv\Scripts\python.exe" -m pip install --only-binary :all: -r "requirements-lock.txt"
        if errorlevel 1 goto :fail
        goto :done
    )
)

echo.
echo [ERROR] Python 3.14 (64-bit) or uv was not found on this PC.
echo Please install either:
echo   1) uv (https://docs.astral.sh/uv/) - automatically fetches Python 3.14
echo   2) Python 3.14 (64-bit) from https://www.python.org/downloads/
echo Then re-run setup.bat.
echo.
pause
exit /b 1

:done
echo.
echo [SPARK] Setup complete. Run run.bat or ".venv\Scripts\python.exe -m spark" to launch.
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Check the messages above.
pause
exit /b 1
