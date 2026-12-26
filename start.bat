@echo off
cd /d "%~dp0"
title YOLO Dataset Studio
python server.py
if errorlevel 1 (
  echo.
  echo Server stopped with an error. Press any key to close.
  pause >nul
)
