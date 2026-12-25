@echo off
setlocal
set "SEQ44_RATE=30"
set "SEQ44_MODE=paced"
if /i "%~1"=="fast" (
    set "SEQ44_RATE=1000"
    set "SEQ44_MODE=fast"
)
cd /d "%~dp0.."
if not exist "compose.benchmark.yml" goto layout
if not exist "table9_auto\100_requests.csv" goto layout
if not exist ".env" copy /y ".env.example" ".env" >nul || goto fail
if not exist "perf44_seq\results" mkdir "perf44_seq\results"
set "ENVFILES=--env-file .env"
if exist ".env.ryzen" set "ENVFILES=--env-file .env --env-file .env.ryzen"
set "STACK=docker compose %ENVFILES% -p zkc-sequential-table13-%SEQ44_MODE% -f compose.benchmark.yml -f perf44_seq/compose.seq.yml"
%STACK% up --build --force-recreate -d --wait --wait-timeout 900 db api
if errorlevel 1 goto failedstack
%STACK% run --rm --no-deps -T --entrypoint python -v "%CD%\perf44_seq:/bench" -v "%CD%\table9_auto:/benchdata:ro" api /bench/sequential.py
if errorlevel 1 goto failedstack
%STACK% down
echo Finished. Open perf44_seq\results for the ZIP report.
pause
exit /b 0
:failedstack
%STACK% logs --tail 30 api
%STACK% down
goto fail
:layout
echo Extract perf44_seq next to docker-compose.yml in version 0.7.8.
:fail
echo Test did not complete successfully. Check messages above.
pause
exit /b 1
