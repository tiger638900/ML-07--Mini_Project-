@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   STORMVAULT — Starting Backend (8000) and Frontend (5173)
echo ============================================================
echo.
if not exist "reports\classification_report.json" (
    echo [WARNING] Trained reports not found. Run train.bat first!
)

start "STORMVAULT Backend" cmd /k "cd /d "%~dp0" && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
start "STORMVAULT Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev -- --host 127.0.0.1 --port 5173"

echo.
echo Backend API:  http://127.0.0.1:8000/docs
echo Frontend UI:  http://127.0.0.1:5173
echo.
start http://127.0.0.1:5173
