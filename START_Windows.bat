@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [MoreMTQE] 启动失败，退出码 %EXIT_CODE%。
)
echo.
pause
endlocal & exit /b %EXIT_CODE%
