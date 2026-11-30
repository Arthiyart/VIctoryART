@echo off
rem Lanceur VIctory : double-cliquez pour choisir la console, le ray tracing et
rem la generation d'images, puis jouer (tools\launcher\VIctory-Launcher.ps1).
start "" powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0tools\launcher\VIctory-Launcher.ps1"
