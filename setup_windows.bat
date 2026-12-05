@echo off
REM ---------------------------------------------------------------------------
REM One-time setup on Windows: creates .venv and installs requirements.
REM Double-click this file or run it from the project folder.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10-3.12 from python.org and tick "Add to PATH".
    pause
    exit /b 1
)

if not exist .venv (
    echo Creating virtual environment .venv ...
    python -m venv .venv || (echo Failed to create .venv & pause & exit /b 1)
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel --timeout 120 --retries 10
pip install -r requirements.txt --timeout 120 --retries 10 || (echo Package installation failed & pause & exit /b 1)

echo.
python -c "import tensorflow as tf, ultralytics, streamlit; print('TensorFlow', tf.__version__, '| ultralytics', ultralytics.__version__, '| streamlit', streamlit.__version__)"
echo.
echo Setup complete. Next: run_app.bat (after you have the trained models)
echo                  or run_pipeline.bat (to train everything on this PC).
pause
