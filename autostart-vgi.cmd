@echo off
rem Starts the server supervisor hidden; it restarts the server after a crash.
rem Exits at once if a supervisor is already running (named mutex).
rem Run in place, or install it with install-autostart.ps1, which writes a copy with this folder's path.
start "" /min powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0scripts\supervise-server.ps1"
