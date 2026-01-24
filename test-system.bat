@echo off
echo ========================================
echo   COMPLETE SYSTEM TEST
echo ========================================
echo.
echo This will:
echo 1. Test if backend is running
echo 2. Test if it responds correctly
echo 3. Open test page in browser
echo.
echo ========================================
echo.

REM Test backend health
echo [1/3] Testing backend health...
curl -s http://localhost:8000/health > nul 2>&1
if %errorlevel% == 0 (
    echo   SUCCESS - Backend is running!
    echo.
) else (
    echo   ERROR - Backend is NOT running!
    echo.
    echo   Please start backend first:
    echo   1. Double-click: start-backend.bat
    echo   2. Wait for "Application startup complete"
    echo   3. Then run this test again
    echo.
    pause
    exit /b
)

REM Test features endpoint
echo [2/3] Testing features endpoint...
curl -s http://localhost:8000/api/v1/features > nul 2>&1
if %errorlevel% == 0 (
    echo   SUCCESS - API is responding!
    echo.
) else (
    echo   WARNING - API might not be fully ready
    echo.
)

REM Open test page
echo [3/3] Opening test page in browser...
start http://localhost:3000/test-connection.html
echo.

echo ========================================
echo   TEST COMPLETE
echo ========================================
echo.
echo The test page should now be open.
echo Click the buttons to test each endpoint.
echo.
echo If you see errors, check:
echo   - Backend terminal for error messages
echo   - Browser console (F12) for JavaScript errors
echo.
pause
