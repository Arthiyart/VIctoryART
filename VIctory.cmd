@echo off
rem Lanceur VIctory : double-cliquez pour choisir la console, le ray tracing et
rem la generation d'images, puis jouer. Demarre VIctory-Launcher.exe (fenetre
rem native, apps\victory-launcher) ; pour le construire :
rem   cargo build --release -p victory-launcher
if exist "%~dp0VIctory-Launcher.exe" (
  start "" "%~dp0VIctory-Launcher.exe"
  exit /b 0
)
if exist "%~dp0target\release\VIctory-Launcher.exe" (
  start "" "%~dp0target\release\VIctory-Launcher.exe"
  exit /b 0
)
echo VIctory-Launcher.exe est introuvable.
echo Construisez-le depuis ce dossier avec :
echo   cargo build --release -p victory-launcher
echo puis relancez VIctory.cmd. Sans lanceur : Play-VIctory.cmd
pause
exit /b 1
