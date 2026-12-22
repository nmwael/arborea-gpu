@echo off
rem Starts the server supervisor hidden; it restarts the server after a crash.
rem Exits at once if a supervisor is already running (named mutex).
start "" /min powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "E:\visualgpuinferance\scripts\supervise-server.ps1"
