# Keeps the GPU inference server running: starts it, waits, restarts it after a crash.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\supervise-server.ps1
#
# One supervisor per user (named mutex). Restart delay doubles from 5 s up to
# 120 s while the server keeps dying within 5 minutes of starting, and resets
# after a run that lasted longer. Each crash's stderr is kept as server.err.log.1.
# Settings come from the environment; defaults match the devcontainer setup.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

$created = $false
$mutex = New-Object System.Threading.Mutex($true, "Local\arborea-gpu-supervisor", [ref]$created)
if (-not $created) { "supervisor already running"; exit 0 }

function Set-Default([string]$name, [string]$value) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { [Environment]::SetEnvironmentVariable($name, $value) }
}
Set-Default "VGI_ROOT" $root
Set-Default "VGI_HF_HOME" (Join-Path $root "models")
Set-Default "VGI_OUTPUT_DIR" (Join-Path $root "outputs")
Set-Default "VGI_HOST" "0.0.0.0"
Set-Default "VGI_PORT" "8188"
Set-Default "VGI_ALLOW_NONLOCAL" "1"
Set-Default "VGI_DEVICE" "cuda"
Set-Default "VGI_IMAGE_CPU_OFFLOAD" "0"
Set-Default "VGI_KEEP_ONE_LOADED" "0"
Set-Default "VGI_LOW_VRAM" "1"  # encoders visit the GPU only while encoding; leaves room for games
Set-Default "HF_HUB_DISABLE_SYMLINKS" "1"
Set-Default "PYTHONUNBUFFERED" "1"

$python = Join-Path $root ".venv\Scripts\python.exe"
$log = Join-Path $root "supervisor.log"
$out = Join-Path $root "server.log"
$err = Join-Path $root "server.err.log"
$port = [int]$env:VGI_PORT

function Write-Log([string]$msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8
}

$delay = 5
Write-Log "supervisor started (pid $PID, port $port)"
try {
    while ($true) {
        $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        if ($listener) {
            # Someone else (a manual start) owns the port: watch it instead of fighting over it.
            Start-Sleep -Seconds 30
            continue
        }
        $started = Get-Date
        $proc = Start-Process -FilePath $python -ArgumentList "-m", "server.main" -WorkingDirectory $root `
            -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
        $null = $proc.Handle  # open the handle now, or ExitCode is empty after exit
        Write-Log "server started (pid $($proc.Id))"
        $proc.WaitForExit()
        $ran = ((Get-Date) - $started).TotalSeconds
        Write-Log ("server exited with code {0} after {1:N0} s" -f $proc.ExitCode, $ran)
        if (Test-Path $err) { Copy-Item $err "$err.1" -Force }
        if ($ran -gt 300) { $delay = 5 } else { $delay = [Math]::Min($delay * 2, 120) }
        Write-Log "restarting in $delay s"
        Start-Sleep -Seconds $delay
    }
} finally {
    Write-Log "supervisor stopped"
    $mutex.ReleaseMutex()
}
