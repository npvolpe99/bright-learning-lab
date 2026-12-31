@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo.
echo BRIGHT Learning Lab - Windows Setup
echo This script sets up local Python and runs the synthetic demo.
echo It never downloads the large image dataset or uses paid computing.
echo No software is installed until you confirm.
echo.

if not exist "requirements.txt" (
    echo Extract the entire project ZIP first, then run this script from that folder.
    goto fail
)

rem Prefer the project's existing environment if it uses Python 3.12.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
    if not errorlevel 1 goto dependencies
    echo The existing .venv is not Python 3.12 or is broken.
    echo Rename that folder to .venv-backup, then run setup again.
    goto fail
)

call :find_python
if defined PYTHON_CMD goto create_environment

echo Python 3.12 was not found. Install it using Microsoft WinGet?
choice /C YN /N /M "[Y/N] "
if errorlevel 2 goto fail
where winget >nul 2>&1
if errorlevel 1 (
    echo WinGet is unavailable. Install Python 3.12 from https://www.python.org/downloads/ and rerun setup.
    goto fail
)
winget install --id Python.Python.3.12 --exact --source winget --no-upgrade
if errorlevel 1 (
    echo Python installation was not completed. Follow the installer instructions and rerun setup.
    goto fail
)
call :find_python
if not defined PYTHON_CMD (
    echo Python may need a new terminal session to appear. Close this window and rerun setup.
    goto fail
)

:create_environment
echo Creating Python virtual environment...
%PYTHON_CMD% -m venv ".venv"
if errorlevel 1 goto fail

:dependencies
echo Installing project dependencies inside .venv...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo.
echo Running the 30-epoch CPU-only demonstration...
".venv\Scripts\python.exe" -m bright_lab.train --demo --epochs 30 --output runs/demo.json
if errorlevel 1 goto fail

echo.
echo Running automated tests...
".venv\Scripts\python.exe" -m unittest discover -s tests
if errorlevel 1 goto fail
echo.
echo SUCCESS: Python environment and synthetic training demo are working.
echo Results: runs\demo.json
echo.
echo Optional tooling: Git for version control and VS Code for editing.
where git >nul 2>&1
if errorlevel 1 call :optional_install Git.Git "Git"
where code >nul 2>&1
if errorlevel 1 call :optional_install Microsoft.VisualStudioCode "VS Code"
echo.
echo Open this folder in VS Code when ready. See README.md for the real-data experiment.
pause
exit /b 0

:find_python
set "PYTHON_CMD="
py -3.12 -c "import sys; assert sys.version_info[:2]==(3,12)" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.12"
    exit /b 0
)
python -c "import sys; assert sys.version_info[:2]==(3,12)" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    exit /b 0
)
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -c "import sys; assert sys.version_info[:2]==(3,12)" >nul 2>&1
    if not errorlevel 1 set PYTHON_CMD="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
exit /b 0

:optional_install
echo %~2 not found on PATH. Install %~2 with WinGet?
choice /C YN /N /M "[Y/N] "
if errorlevel 2 exit /b 0
where winget >nul 2>&1
if errorlevel 1 (
    echo WinGet is unavailable; skip this optional install and use the official installer if needed.
    exit /b 0
)
winget install --id "%~1" --exact --source winget --no-upgrade
if errorlevel 1 echo Optional tool installation did not complete.
exit /b 0

:fail
echo.
echo Setup did not complete. Scroll up for the error, then rerun this file.
pause
exit /b 1
