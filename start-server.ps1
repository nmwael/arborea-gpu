# Run the Visual GPU Inference server
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
if (Test-Path ".\.venv\Scripts\Activate.ps1") { . .\.venv\Scripts\Activate.ps1 }
$env:VGI_HF_HOME = if ($env:VGI_HF_HOME) { $env:VGI_HF_HOME } else { Join-Path $root "models" }
$env:VGI_HOST = if ($env:VGI_HOST) { $env:VGI_HOST } else { "127.0.0.1" }
$env:VGI_PORT = if ($env:VGI_PORT) { $env:VGI_PORT } else { "8188" }
python -m server.main
