@echo off
REM ------------------------------------------------------------
REM  run_app.bat - double-click to start the Fruit Ripeness app.
REM  First time: creates a "venv" folder and installs the libraries
REM  (needs internet, takes a few minutes). After that it starts fast.
REM ------------------------------------------------------------
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo  Python is not installed, or "Add python.exe to PATH" was not ticked.
    echo  Install Python 3.12 from https://www.python.org/downloads/
    echo  and tick "Add python.exe to PATH" on the first installer screen.
    echo.
    pause
    exit /b 1
)

python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 (
    echo.
    echo  This project needs Python 3.12 or newer. You have:
    python --version
    echo  Install Python 3.12 from https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo  First run: creating the virtual environment...
    python -m venv venv
    if errorlevel 1 goto failed
)

if not exist "venv\installed.txt" (
    echo  Installing the libraries - this takes a few minutes the first time...
    venv\Scripts\python.exe -m pip install --upgrade pip
    venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    echo done > venv\installed.txt
)

echo.
echo  Starting the app. It opens in your browser at http://localhost:8501
echo  Keep this window open while you use the app. Close it to stop the app.
echo.
REM Open the browser after 6 seconds (the app needs a moment to start).
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
REM headless = do not ask for an email address on the first run.
venv\Scripts\python.exe -m streamlit run app.py --server.headless true
pause
exit /b 0

:failed
echo.
echo  Something went wrong (see the messages above).
echo  Check your internet connection and try again.
pause
exit /b 1
