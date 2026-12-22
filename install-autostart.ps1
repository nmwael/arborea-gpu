# Installs a per-user Startup entry that starts the server supervisor (scripts\supervise-server.ps1),
# which keeps the GPU API running and restarts it after a crash. The entry holds this folder's absolute
# path, so re-run this script after moving or renaming the folder.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$startup = [Environment]::GetFolderPath("Startup")
$linkPath = Join-Path $startup "arborea-gpu-inference.cmd"
$template = Get-Content -Raw (Join-Path $root "autostart-vgi.cmd")
$content = $template.Replace("%~dp0", ($root.TrimEnd("\") + "\"))
Set-Content -Path $linkPath -Value $content -Encoding ascii
"Installed: $linkPath -> $root"
