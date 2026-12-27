@echo off
rem Post-Hoc EMA helper: drag & drop a project output folder
rem (training\output\<project>) onto this file, or run:
rem   post_hoc_ema.bat "training\output\<project>"
setlocal
if "%~1"=="" (
  echo Usage: drag and drop the project output folder onto this file,
  echo or run: post_hoc_ema.bat "training\output\PROJECT"
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0post_hoc_ema.ps1" -Folder "%~1"
pause
