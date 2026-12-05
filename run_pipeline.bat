@echo off
REM ---------------------------------------------------------------------------
REM Runs the full pipeline locally: EDA -> train classifiers -> evaluate ->
REM YOLOv8 -> model comparison report. On a CPU-only laptop the YOLO step can
REM take many hours; the Colab notebook (notebooks/00_Colab_Full_Pipeline.ipynb)
REM is much faster.
REM
REM Usage:  run_pipeline.bat            full run
REM         run_pipeline.bat quick      5-minute dry run to check the setup
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
set TF_CPP_MIN_LOG_LEVEL=2

set CLS_FLAGS=
set YOLO_FLAGS=--epochs 50 --workers 0
if /i "%1"=="quick" (
    set CLS_FLAGS=--epochs-scale 0.05 --max-per-split 64
    set YOLO_FLAGS=--epochs 1 --fraction 0.05 --imgsz 320 --batch 8 --workers 0
)

echo ===== 1/6 EDA =====
python -m src.eda || goto :fail
echo ===== 2/6 Custom CNN =====
python -m src.train_classifier --model custom_cnn %CLS_FLAGS% || goto :fail
echo ===== 3/6 Transfer learning (MobileNetV2) =====
python -m src.train_classifier --model mobilenetv2 %CLS_FLAGS% || goto :fail
echo ===== 4/6 Evaluate and compare =====
python -m src.evaluate || goto :fail
echo ===== 5/6 YOLOv8 =====
python -m src.yolo_detection --step all %YOLO_FLAGS% || goto :fail
echo ===== 6/6 Model comparison report =====
python -m src.report || goto :fail

echo.
echo All done. Report: reports\Model_Comparison_Report.docx
echo Start the app with run_app.bat
pause
exit /b 0

:fail
echo.
echo A step failed - scroll up for the error message.
pause
exit /b 1
