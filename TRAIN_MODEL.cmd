@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" copy ".env.example" ".env" >nul || goto fail
docker compose build api
if errorlevel 1 goto fail
docker compose run --rm --no-deps -T -v "%cd%/training:/app/training" -v "%cd%/app/data/encoder:/app/app/data/encoder" --entrypoint sh api -c "python -m training.build_dataset && python -m training.train"
if errorlevel 1 goto fail
echo Training finished. To use the new weights, run START_ASSISTANT.cmd.
pause
exit /b 0
:fail
echo Training failed. See the message above.
pause
exit /b 1
