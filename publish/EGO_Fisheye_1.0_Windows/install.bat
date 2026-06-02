@echo off
title EGO Fisheye - Installer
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
  echo Close DaVinci Resolve COMPLETELY, then run this installer again.
  echo.
  pause
  exit /b 1
)
set "BUNDLE=EgoFX.Fisheye.ofx.bundle"
set "SRC=%~dp0%BUNDLE%"
set "DEST=%CommonProgramFiles%\OFX\Plugins"
echo.
echo Installing EGO Fisheye (OpenFX)
echo   To: %DEST%\%BUNDLE%
echo.
if not exist "%SRC%" (
  echo [ERROR] %BUNDLE% not found next to this installer. Extract the ZIP first.
  pause
  exit /b 1
)
REM remove older builds that used different bundle names
if exist "%DEST%\DomeLens.ofx.bundle" rmdir /s /q "%DEST%\DomeLens.ofx.bundle"
if exist "%DEST%\Fisheye.egotv.ofx.bundle" rmdir /s /q "%DEST%\Fisheye.egotv.ofx.bundle"
if not exist "%DEST%" mkdir "%DEST%"
robocopy "%SRC%" "%DEST%\%BUNDLE%" /MIR /NJH /NJS /NDL /NFL /NP >nul
set "RC=%errorlevel%"
if exist "%DEST%\%BUNDLE%\Contents\Win64\EgoFX.Fisheye.ofx" (
  echo [OK] Installed. Now START DaVinci Resolve Studio.
  echo Find it under OpenFX ^> EgoFX ^> EGO Fisheye ^> Fisheye.
) else (
  echo [ERROR] Install failed ^(robocopy code %RC%^). Run as administrator and retry.
)
echo.
pause
