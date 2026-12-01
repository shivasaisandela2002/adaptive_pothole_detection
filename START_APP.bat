@echo off
REM Double-click to start the Pothole Detection app and open it in the browser.
cd /d "%~dp0"

REM Already running? Just open the browser.
netstat -ano | findstr ":5000" | findstr "LISTENING" >nul
if %errorlevel%==0 (
    start "" http://127.0.0.1:5000
    exit /b
)

echo.
echo  Pothole Detection app
echo  ---------------------
echo  Use it from a PHONE on the same Wi-Fi too? (needed for Live ride on a phone)
choice /c YN /n /m "  Allow phones? [Y/N]: "
set LAN=
if %errorlevel%==1 set LAN=--lan

echo.
echo  Starting... keep this window open, close it to stop the app.
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:5000"
.venv\Scripts\python.exe -m dashboard.app %LAN%
pause
