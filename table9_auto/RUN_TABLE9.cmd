@echo off
chcp 65001 >nul
setlocal
for %%I in ("%~dp0.") do set "bench_dir=%%~fI"
pushd "%~dp0.." || exit /b 1
if not exist "docker-compose.yml" goto layout
if not exist "app\services\chat.py" goto layout
if not exist "compose.experiment.yml" goto layout
if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  if errorlevel 1 goto fail
)
echo Запуск проекта. Docker использует доступные локальные образы.
docker compose -f docker-compose.yml -f compose.experiment.yml up -d --wait --wait-timeout 600 bench-db
if errorlevel 1 goto startup
docker compose -f docker-compose.yml -f compose.experiment.yml run --build --rm --no-deps -T --entrypoint python -v "%bench_dir%:/bench" api /bench/paired.py
if errorlevel 1 goto fail
popd
if /I not "%~1"=="--no-pause" pause
exit /b 0

:layout
echo Распакуйте весь архив v0.7.8. В корне должны быть docker-compose.yml, compose.experiment.yml и папка app.
goto fail

:startup
echo Эксперимент ещё не запущен. Сообщение Docker находится выше.
echo Если там TLS handshake timeout для python:3.12-slim, проверьте доступ к Docker Hub командой:
echo   docker pull python:3.12-slim

:fail
popd
if /I not "%~1"=="--no-pause" pause
exit /b 1
