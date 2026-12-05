@echo off
REM ---------------------------------------------------------------------------
REM Trains EVERYTHING unattended (double-click this file):
REM   GPU check -> EDA -> Custom CNN -> Transfer learning -> evaluation ->
REM   YOLOv8 -> Model Comparison Report.
REM Keep the laptop plugged in with the lid open. Windows will not sleep while
REM this runs. Progress: logs\pipeline.log   Current step: logs\status.json
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
set TF_CPP_MIN_LOG_LEVEL=2
set PYTHONIOENCODING=utf-8
python -m src.run_all --gpu-setup %*
echo.
if errorlevel 1 (echo A step failed - see logs\pipeline.log) else (echo All done. Report: reports\Model_Comparison_Report.docx)
pause
