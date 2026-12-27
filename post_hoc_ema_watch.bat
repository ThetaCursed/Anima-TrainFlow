@echo off
rem Post-Hoc EMA watcher: drag & drop a project output folder
rem (training\output\<project>) onto this file before/during training.
rem Every time a new checkpoint appears, *_ema_latest_*.safetensors
rem are refreshed. Stop with Ctrl+C.
setlocal
if "%~1"=="" (
  echo Usage: drag and drop the project output folder onto this file,
  echo or run: post_hoc_ema_watch.bat "training\output\PROJECT"
  pause
  exit /b 1
)
"%~dp0python_embeded\python.exe" "%~dp0post_hoc_ema_watch.py" "%~1"
pause
