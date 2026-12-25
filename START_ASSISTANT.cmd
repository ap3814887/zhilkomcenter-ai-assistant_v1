@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" copy ".env.example" ".env" >nul || goto fail
docker compose up --build -d --wait --wait-timeout 900
if errorlevel 1 goto fail
if not defined API_PORT for /f "tokens=2 delims==" %%P in ('findstr /b "API_PORT=" ".env"') do set "API_PORT=%%P"
if not defined API_PORT set "API_PORT=8000"
start "" "http://127.0.0.1:%API_PORT%/assistant"
exit /b 0
:fail
echo Docker startup failed. See the message above.
pause
exit /b 1
