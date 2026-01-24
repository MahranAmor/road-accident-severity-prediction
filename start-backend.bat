@echo off
REM Start Backend Server
echo ========================================
echo   BACKEND API SERVER
echo ========================================
echo.
echo Starting backend on port 8000...
echo.
echo Once started, test at:
echo   - Health: http://localhost:8000/health
echo   - API Docs: http://localhost:8000/api/docs
echo.
echo ========================================
echo.

cd /d "%~dp0"
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

pause
