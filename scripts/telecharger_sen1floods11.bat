@echo off
REM Double-cliquer pour télécharger Sen1Floods11 (HandLabeled) dans data\sen1floods11
cd /d "%~dp0\.."
set PY=
where python >nul 2>nul && set PY=python
if "%PY%"=="" if exist "%USERPROFILE%\anaconda3\python.exe" set PY="%USERPROFILE%\anaconda3\python.exe"
if "%PY%"=="" where py >nul 2>nul && set PY=py
if "%PY%"=="" (
  echo Python introuvable. Installez Python ou Anaconda.
  pause
  exit /b 1
)
%PY% scripts\telecharger_sen1floods11.py %*
pause
