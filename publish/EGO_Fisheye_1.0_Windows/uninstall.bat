@echo off
title EGO Fisheye - Uninstaller
net session >nul 2>&1
if %errorlevel% NEQ 0 (
  echo Requesting administrator privileges...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
REM --- refuse to run while Resolve is open (it locks the .ofx) ---
tasklist /FI "IMAGENAME eq Resolve.exe" 2>nul | find /I "Resolve.exe" >nul
if %errorlevel% EQU 0 (
  echo [STOP] DaVinci Resolve is running.
  echo Close DaVinci Resolve COMPLETELY, then run this uninstaller again.
  echo.
  pause
  exit /b 1
)
set "DEST=%CommonProgramFiles%\OFX\Plugins\EgoFX.Fisheye.ofx.bundle"
if not exist "%DEST%" (
  echo Not installed ^(nothing at %DEST%^).
  echo.
  pause
  exit /b 0
)
echo Removing %DEST% ...
rmdir /s /q "%DEST%"
if exist "%DEST%" (
  echo [ERROR] Could not fully remove it. Make sure DaVinci Resolve is closed, then retry.
) else (
  echo [OK] Removed. Restart DaVinci Resolve to refresh the effects list.
)
echo.
pause
