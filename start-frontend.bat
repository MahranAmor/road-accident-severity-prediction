@echo off
REM Start Frontend Server
echo ========================================
echo   FRONTEND WEB SERVER
echo ========================================
echo.
echo Starting frontend on port 3000...
echo.
echo IMPORTANT: Make sure backend is running first!
echo   Backend should be on: http://localhost:8000
echo.
echo Once started, open in browser:
echo   - Main App: http://localhost:3000/index.html
echo   - Test Page: http://localhost:3000/test-connection.html
echo.
echo ========================================
echo.

cd /d "%~dp0\frontend\src"
start http://localhost:3000/test-connection.html
python -m http.server 3000

pause
