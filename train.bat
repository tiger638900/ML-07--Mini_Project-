@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   STORMVAULT — Reproducible ML Training Pipeline
echo ============================================================
echo.
python -m backend.ml.train_all
if %errorlevel% neq 0 (
    echo [ERROR] Training pipeline failed with exit code %errorlevel%.
    pause
    exit /b %errorlevel%
)
echo.
echo Training complete! Reports saved in reports\ and models in models\.
pause
