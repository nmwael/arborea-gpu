# Installs a per-user Startup entry that starts the server supervisor (scripts\supervise-server.ps1),
# which keeps the GPU API running and restarts it after a crash. Re-run after updating autostart-vgi.cmd.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$startup = [Environment]::GetFolderPath("Startup")
$linkPath = Join-Path $startup "arborea-gpu-inference.cmd"
Copy-Item -Path (Join-Path $root "autostart-vgi.cmd") -Destination $linkPath -Force
"Installed: $linkPath"
