# Start the Visual GPU Inference server for access from the Arborea devcontainer.
# Binds to 0.0.0.0 so host.docker.internal:8188 works from containers.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$env:VGI_HF_HOME = if ($env:VGI_HF_HOME) { $env:VGI_HF_HOME } else { Join-Path $root "models" }
$env:VGI_OUTPUT_DIR = if ($env:VGI_OUTPUT_DIR) { $env:VGI_OUTPUT_DIR } else { Join-Path $root "outputs" }
$env:VGI_HOST = "0.0.0.0"
$env:VGI_PORT = if ($env:VGI_PORT) { $env:VGI_PORT } else { "8188" }
$env:VGI_ALLOW_NONLOCAL = "1"
$env:VGI_DEVICE = if ($env:VGI_DEVICE) { $env:VGI_DEVICE } else { "cuda" }
$env:VGI_IMAGE_VARIANT = if ($env:VGI_IMAGE_VARIANT) { $env:VGI_IMAGE_VARIANT } else { "" }
$env:VGI_IMAGE_CPU_OFFLOAD = "0"
$env:VGI_KEEP_ONE_LOADED = "0"
$env:HF_HUB_DISABLE_SYMLINKS = "1"

python -m server.main
