@echo off
setlocal
cd /d "%~dp0"
py -3.12 scripts\start_all.py --sim %*
set "MAXBOT_EXIT_CODE=%ERRORLEVEL%"
if not "%MAXBOT_EXIT_CODE%"=="0" echo [ERROR] Max Trading Bot exited with code %MAXBOT_EXIT_CODE%.
pause
exit /b %MAXBOT_EXIT_CODE%
