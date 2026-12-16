@echo off
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -File "%~dp0Install.ps1" -Diagnostics
set "result=%errorlevel%"
if not "%result%"=="0" echo Please see ReadMe.html for recovery steps.
pause
exit /b %result%
