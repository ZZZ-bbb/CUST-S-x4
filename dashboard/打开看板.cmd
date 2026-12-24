@echo off
setlocal
py -3.11 -B "%~dp0launcher.py" %*
if errorlevel 1 (
    if "%~1"=="" pause
    exit /b 1
)
exit /b 0
