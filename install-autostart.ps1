# Installs a per-user Startup shortcut that starts the GPU API if it is not already listening.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$startup = [Environment]::GetFolderPath("Startup")
$linkPath = Join-Path $startup "arborea-gpu-inference.cmd"
Copy-Item -Path (Join-Path $root "autostart-vgi.cmd") -Destination $linkPath -Force
"Installed: $linkPath"
