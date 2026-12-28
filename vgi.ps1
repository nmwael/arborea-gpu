<#
.SYNOPSIS
  One script for the arborea-gpu (VGI) server: setup, start, stop, restart, status, logs, autostart.

.DESCRIPTION
  .\vgi.ps1 setup [-Dev] [-NoAutostart]   Create .venv, install CUDA PyTorch + requirements, enable autostart.
  .\vgi.ps1 start [-Foreground] [-Full] [-LocalOnly] [-Port N]
                                          Start the server under a watchdog (hidden, restarts after a crash).
                                          -Foreground runs it in this console instead (development).
                                          Does nothing if a server already answers on the port.
  .\vgi.ps1 stop [-Port N] [-WhatIf]      Stop the watchdog and the server(s) of this folder.
  .\vgi.ps1 restart [...]                 stop, then start. Use it after changing server code.
  .\vgi.ps1 status [-Port N]              Health, listeners, watchdog, autostart, and whether the running
                                          server is older than the code on disk.
  .\vgi.ps1 logs [server|supervisor]      Follow a log (Ctrl+C to stop).
  .\vgi.ps1 autostart on|off|status       Per-user Startup entry that runs "vgi.ps1 start" at login.
  .\vgi.ps1 music [musicgen|ace-step]     Show or choose the music engine (saved in music-engine.txt, used by start).
  .\vgi.ps1 [menu]                        Interactive menu with all of the above. Runs when no command is given.

  Defaults suit everyday use and the Arborea devcontainer: binds 0.0.0.0 (reachable as host.docker.internal),
  VGI_LOW_VRAM=1 (a game can share the GPU). -Full uses all VRAM (VGI_LOW_VRAM=0); -LocalOnly binds 127.0.0.1.
  Any VGI_* variable already set in the environment wins over these defaults.

  Replaces start-server.ps1, start-server-devcontainer.ps1, install-autostart.ps1, autostart-vgi.cmd and
  scripts\supervise-server.ps1.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('setup', 'start', 'stop', 'restart', 'status', 'logs', 'autostart', 'music', 'menu', 'supervise', 'help')]
    [string]$Command = 'menu',
    [Parameter(Position = 1)] [string]$Arg,
    [int]$Port = 0,
    [switch]$Foreground,
    [switch]$Full,
    [switch]$LocalOnly,
    [switch]$Dev,
    [switch]$NoAutostart
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if ($Port -le 0) { $Port = if ($env:VGI_PORT) { [int]$env:VGI_PORT } else { 8188 } }
$startupCmd = Join-Path ([Environment]::GetFolderPath('Startup')) 'arborea-gpu-inference.cmd'
$logSupervisor = Join-Path $root 'supervisor.log'
$logOut = Join-Path $root 'server.log'
$logErr = Join-Path $root 'server.err.log'
$musicFile = Join-Path $root 'music-engine.txt'

# Music engines the menu can choose between. The first is the default.
$musicEngines = [ordered]@{
    'musicgen' = @{ Model = 'facebook/musicgen-small'; Label = 'MusicGen small'; Note = 'mono 32 kHz, max 30 s, about 1.2 GB VRAM, fast' }
    'musicgen-medium' = @{ Model = 'facebook/musicgen-medium'; Label = 'MusicGen medium'; Note = 'mono 32 kHz, max 30 s, about 4 GB VRAM, better quality, 6 GB download' }
    'ace-step' = @{ Model = (Join-Path $root 'models\ace-step-1.5-turbo-diffusers'); Label = 'ACE-Step 1.5 turbo'; Note = 'stereo 48 kHz, max 4 min, optional lyrics, about 6 GB VRAM with offload' }
}

# Load the CIM module before -WhatIf can turn its import into noise.
$savedWhatIf = $WhatIfPreference; $WhatIfPreference = $false
Import-Module CimCmdlets -ErrorAction SilentlyContinue
$WhatIfPreference = $savedWhatIf

function Say([string]$m) { Write-Host $m }
function Warn([string]$m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }

function Set-Default([string]$name, [string]$value) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { [Environment]::SetEnvironmentVariable($name, $value) }
}

function Get-MusicEngine {
    if (Test-Path $musicFile) {
        $v = (Get-Content $musicFile -TotalCount 1).Trim().ToLower()
        if ($musicEngines.Contains($v)) { return $v }
    }
    return 'musicgen'
}

function Set-MusicEngine([string]$name) {
    $name = $name.Trim().ToLower() -replace '^ace[-_ ]?step.*$', 'ace-step'
    if (-not $musicEngines.Contains($name)) { throw "Unknown music engine '$name'. Choose: $($musicEngines.Keys -join ', ')" }
    Set-Content -Path $musicFile -Value $name -Encoding ascii
    Say "Music engine: $($musicEngines[$name].Label) ($($musicEngines[$name].Model)). Takes effect on the next server start."
}

function Set-ServerEnv {
    Set-Default 'VGI_AUDIO_MODEL' $musicEngines[(Get-MusicEngine)].Model
    Set-Default 'VGI_ROOT' $root
    Set-Default 'VGI_HF_HOME' (Join-Path $root 'models')
    Set-Default 'VGI_OUTPUT_DIR' (Join-Path $root 'outputs')
    Set-Default 'VGI_HOST' $(if ($LocalOnly) { '127.0.0.1' } else { '0.0.0.0' })
    Set-Default 'VGI_ALLOW_NONLOCAL' $(if ($LocalOnly) { '0' } else { '1' })
    Set-Default 'VGI_DEVICE' 'cuda'
    Set-Default 'VGI_IMAGE_CPU_OFFLOAD' '0'
    Set-Default 'VGI_KEEP_ONE_LOADED' '0'
    Set-Default 'VGI_LOW_VRAM' $(if ($Full) { '0' } else { '1' })
    Set-Default 'HF_HUB_DISABLE_SYMLINKS' '1'
    Set-Default 'PYTHONUNBUFFERED' '1'
    [Environment]::SetEnvironmentVariable('VGI_PORT', "$Port")
}

function Get-Health {
    try { return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 } catch { return $null }
}

function Get-Listeners {
    @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

# Python processes running "-m server.main" from this folder's venv (the venv launcher and its base-python child).
function Get-ServerProcs {
    $prefix = $venv + '\'
    $all = @(Get-CimInstance Win32_Process)
    $byId = @{}
    foreach ($p in $all) { $byId[[int]$p.ProcessId] = $p }
    $inVenv = { param($proc) $proc -and $proc.ExecutablePath -and $proc.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) }
    $all | Where-Object {
        $_.CommandLine -match '-m\s+server\.main' -and
        ((& $inVenv $_) -or (& $inVenv $byId[[int]$_.ParentProcessId]))
    }
}

# Watchdogs: this script's "supervise" command, or the legacy scripts\supervise-server.ps1. Port from "-Port N".
function Get-Supervisors {
    Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and $_.Name -match 'powershell' -and
        ($_.CommandLine -match 'vgi\.ps1["'']?\s+supervise' -or $_.CommandLine -match 'supervise-server\.ps1')
    } | ForEach-Object {
        $p = 8188
        if ($_.CommandLine -match '-Port\s+(\d+)') { $p = [int]$Matches[1] }
        $_ | Add-Member -NotePropertyName WatchPort -NotePropertyValue $p -PassThru
    }
}

function Wait-Port-Free([int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        if (@(Get-Listeners).Count -eq 0) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return (@(Get-Listeners).Count -eq 0)
}

# ---------------------------------------------------------------- setup
function Invoke-Setup {
    Set-Location $root
    if (-not (Test-Path $python)) {
        Say 'Creating .venv (Python 3.12)...'
        if (Get-Command py -ErrorAction SilentlyContinue) { & py -3.12 -m venv $venv } else { & python -m venv $venv }
        if (-not (Test-Path $python)) { throw 'Could not create .venv. Install Python 3.12 and retry.' }
    } else { Say '.venv exists.' }

    Say 'Upgrading pip...'
    & $python -m pip install --upgrade pip --quiet
    $cuda = $false
    & $python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $cuda = $true }
    if ($cuda) {
        Say 'CUDA PyTorch already installed.'
    } else {
        Say 'Installing PyTorch (CUDA 12.8 build, needed for RTX 50-series)...'
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch install failed.' }
    }
    Say 'Installing server dependencies...'
    & $python -m pip install -r (Join-Path $root 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'requirements.txt install failed.' }
    if ($Dev) {
        Say 'Installing dev dependencies...'
        & $python -m pip install -r (Join-Path $root 'requirements-dev.txt')
        if ($LASTEXITCODE -ne 0) { throw 'requirements-dev.txt install failed.' }
    }
    & $python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

    foreach ($d in 'models', 'outputs') { New-Item -ItemType Directory -Force (Join-Path $root $d) | Out-Null }
    if (-not $NoAutostart) { Set-Autostart 'on' }

    Say ''
    Say 'Setup done. Models download on first use (about 10 GB for SDXL + adapters).'
    Say 'The audio effects model (stable-audio-open) is gated: accept its licence on Hugging Face and run "hf auth login".'
    Say 'If the Arborea devcontainer cannot connect, allow inbound TCP 8188 in Windows Firewall.'
    Say 'Next: .\vgi.ps1 start'
}

# ---------------------------------------------------------------- start / supervise
function Start-Server {
    Set-Location $root
    if (-not (Test-Path $python)) { throw 'No .venv yet. Run: .\vgi.ps1 setup' }
    $h = Get-Health
    if ($h) {
        Say "Already running on port $Port (pid $((Get-Listeners | Select-Object -First 1).OwningProcess)). Use '.\vgi.ps1 restart' to reload the code."
        return
    }
    if (@(Get-Listeners).Count -gt 0) { throw "Port $Port is in use by something that does not answer /health. Run '.\vgi.ps1 status'." }

    if ($Foreground) {
        Set-ServerEnv
        Say "Starting in the foreground on $($env:VGI_HOST):$Port (Ctrl+C stops it)..."
        & $python -m server.main
        return
    }

    $sargs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', $PSCommandPath, 'supervise', '-Port', "$Port")
    if ($Full) { $sargs += '-Full' }
    if ($LocalOnly) { $sargs += '-LocalOnly' }
    Start-Process -FilePath 'powershell' -ArgumentList $sargs -WindowStyle Hidden | Out-Null
    Say "Starting the server under the watchdog (port $Port)..."
    $end = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $end) {
        $h = Get-Health
        if ($h) { break }
        Start-Sleep -Seconds 1
    }
    if ($h) { Say "Up: $($h.gpu.name), VRAM $($h.gpu.vram_allocated_mb)/$($h.gpu.vram_total_mb) MB, low_vram=$($h.low_vram)." }
    else { Warn "No answer on port $Port after 90 s. See: .\vgi.ps1 logs" }
}

function Invoke-Supervise {
    Set-Location $root
    $created = $false
    $mutex = New-Object System.Threading.Mutex($true, "Local\arborea-gpu-supervisor-$Port", [ref]$created)
    if (-not $created) { 'supervisor already running'; return }
    Set-ServerEnv
    function Write-Log([string]$msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -FilePath $logSupervisor -Append -Encoding utf8 }
    $delay = 5
    Write-Log "supervisor started (pid $PID, port $Port)"
    try {
        while ($true) {
            if (@(Get-Listeners).Count -gt 0) {
                # Someone else (a manual start) owns the port: watch it instead of fighting over it.
                Start-Sleep -Seconds 30
                continue
            }
            $started = Get-Date
            $proc = Start-Process -FilePath $python -ArgumentList '-m', 'server.main' -WorkingDirectory $root `
                -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr -PassThru
            $null = $proc.Handle  # open the handle now, or ExitCode is empty after exit
            Write-Log "server started (pid $($proc.Id))"
            $proc.WaitForExit()
            $ran = ((Get-Date) - $started).TotalSeconds
            Write-Log ('server exited with code {0} after {1:N0} s' -f $proc.ExitCode, $ran)
            if (Test-Path $logErr) { Copy-Item $logErr "$logErr.1" -Force }
            if ($ran -gt 300) { $delay = 5 } else { $delay = [Math]::Min($delay * 2, 120) }
            Write-Log "restarting in $delay s"
            Start-Sleep -Seconds $delay
        }
    } finally {
        Write-Log 'supervisor stopped'
        $mutex.ReleaseMutex()
    }
}

# ---------------------------------------------------------------- stop / restart
function Stop-Server {
    $sups = @(Get-Supervisors | Where-Object { $_.WatchPort -eq $Port })
    $listenPids = @(Get-Listeners | ForEach-Object { [int]$_.OwningProcess })
    $servers = @(Get-ServerProcs | Where-Object {
        $listenPids -contains [int]$_.ProcessId -or $listenPids -contains [int]$_.ParentProcessId -or
        @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($_.ProcessId)" | Where-Object { $listenPids -contains [int]$_.ProcessId }).Count -gt 0
    })
    if ($sups.Count -eq 0 -and $servers.Count -eq 0) { Say "Nothing to stop on port $Port."; return }
    # Watchdog first, or it would restart the server.
    foreach ($s in $sups) {
        if ($PSCmdlet.ShouldProcess("watchdog pid $($s.ProcessId)", 'stop')) { Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue; Say "Stopped watchdog $($s.ProcessId)." }
    }
    foreach ($s in $servers) {
        if ($PSCmdlet.ShouldProcess("server pid $($s.ProcessId)", 'stop')) { Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue; Say "Stopped server $($s.ProcessId)." }
    }
    if (-not $WhatIfPreference) {
        if (Wait-Port-Free 20) { Say "Port $Port is free." } else { Warn "Port $Port is still in use. Run '.\vgi.ps1 status'." }
    }
}

# ---------------------------------------------------------------- status
function Show-Status {
    Say "arborea-gpu @ $root (port $Port)"
    $h = Get-Health
    if ($h) {
        $img = if ($h.image_model_loaded) { $h.image_model_loaded } else { 'none loaded' }
        Say ("  health:    OK | {0} | VRAM {1}/{2} MB | image model: {3} | low_vram={4}" -f $h.gpu.name, $h.gpu.vram_allocated_mb, $h.gpu.vram_total_mb, $img, $h.low_vram)
    } else { Say '  health:    NOT RESPONDING' }
    $me = Get-MusicEngine
    Say ("  music:     {0} ({1})" -f $musicEngines[$me].Label, $musicEngines[$me].Model)
    if ($h -and $h.PSObject.Properties['audio_model_loaded'] -and $h.audio_model_loaded) { Say "  audio loaded: $($h.audio_model_loaded)" }

    $ls = @(Get-Listeners)
    if ($ls.Count -eq 0) { Say '  listeners: none' }
    foreach ($l in $ls) {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$($l.OwningProcess)" -ErrorAction SilentlyContinue
        $when = if ($p) { $p.CreationDate.ToString('yyyy-MM-dd HH:mm:ss') } else { '?' }
        Say ("  listener:  {0}:{1} pid {2} started {3}" -f $l.LocalAddress, $l.LocalPort, $l.OwningProcess, $when)
    }
    if ($ls.Count -gt 1) {
        Warn "$($ls.Count) servers share port ${Port}: host and container requests may reach different code. Run '.\vgi.ps1 restart'."
    }

    $sups = @(Get-Supervisors | Where-Object { $_.WatchPort -eq $Port })
    if ($sups.Count -eq 0) { Say '  watchdog:  none (a crash will not restart the server)' }
    foreach ($s in $sups) { Say "  watchdog:  pid $($s.ProcessId)$(if ($s.CommandLine -match 'supervise-server') { ' (legacy script)' })" }

    if (Test-Path $startupCmd) {
        $target = if ((Get-Content -Raw $startupCmd) -match 'vgi\.ps1') { 'vgi.ps1' } else { 'LEGACY script: run ".\vgi.ps1 autostart on"' }
        Say "  autostart: on -> $target"
    } else { Say '  autostart: off' }

    # Code freshness: is the running server older than the code on disk?
    if ($ls.Count -gt 0) {
        $oldest = $ls | ForEach-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.OwningProcess)" -ErrorAction SilentlyContinue).CreationDate } | Where-Object { $_ } | Sort-Object | Select-Object -First 1
        $newest = Get-ChildItem (Join-Path $root 'server') -Recurse -Filter '*.py' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($oldest -and $newest -and $newest.LastWriteTime -gt $oldest) {
            Warn ("the running server started {0} but {1} changed {2}. Run '.\vgi.ps1 restart' to load the new code." -f $oldest.ToString('yyyy-MM-dd HH:mm'), $newest.Name, $newest.LastWriteTime.ToString('yyyy-MM-dd HH:mm'))
        } else { Say '  code:      up to date with server\*.py' }
    }
}

# ---------------------------------------------------------------- logs / autostart
function Show-Logs {
    $file = if ($Arg -eq 'supervisor') { $logSupervisor } elseif ($Arg -eq 'out') { $logOut } else { $logErr }
    if (-not (Test-Path $file)) { throw "No log yet: $file" }
    Say "Following $file (Ctrl+C to stop)"
    Get-Content $file -Tail 40 -Wait
}

function Set-Autostart([string]$mode) {
    switch ($mode) {
        'on' {
            $content = "@echo off`r`nrem Starts the arborea-gpu server under its watchdog at login. Managed by vgi.ps1 (autostart on|off).`r`nstart `"`" /min powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\vgi.ps1`" start`r`n"
            Set-Content -Path $startupCmd -Value $content -Encoding ascii
            Say "Autostart on: $startupCmd"
        }
        'off' {
            if (Test-Path $startupCmd) { Remove-Item $startupCmd -Force; Say 'Autostart off.' } else { Say 'Autostart was not installed.' }
        }
        default {
            if (Test-Path $startupCmd) { Say "Autostart on: $startupCmd"; Get-Content $startupCmd | Select-Object -Last 1 } else { Say 'Autostart off.' }
        }
    }
}

# ---------------------------------------------------------------- music / menu
function Invoke-Music {
    if ($Arg) { Set-MusicEngine $Arg; return }
    $cur = Get-MusicEngine
    foreach ($k in $musicEngines.Keys) {
        Say ("  {0} {1,-16} {2} - {3}" -f $(if ($k -eq $cur) { '*' } else { ' ' }), $k, $musicEngines[$k].Label, $musicEngines[$k].Note)
    }
    Say "Choose with: .\vgi.ps1 music <name>"
}

function Read-Choice([string]$prompt) { (Read-Host $prompt).Trim().ToLower() }

function Show-MusicMenu {
    while ($true) {
        $cur = Get-MusicEngine
        Say ''
        Say 'Music engine'
        $i = 1
        $keys = @($musicEngines.Keys)
        foreach ($k in $keys) {
            Say ("  {0}) {1} {2} - {3}" -f $i, $(if ($k -eq $cur) { '*' } else { ' ' }), $musicEngines[$k].Label, $musicEngines[$k].Note)
            $i++
        }
        Say '  b) back'
        $c = Read-Choice 'Choose'
        if ($c -eq 'b' -or $c -eq '') { return }
        if ($c -match '^\d+$' -and [int]$c -ge 1 -and [int]$c -le $keys.Count) {
            $new = $keys[[int]$c - 1]
            if ($new -ne $cur) {
                Set-MusicEngine $new
                if (Get-Health) {
                    if ((Read-Choice 'The server is running with the old engine. Restart it now? [Y/n]') -ne 'n') { Stop-Server; Start-Server }
                }
            } else { Say 'Already selected.' }
            return
        }
        Warn 'Pick a number from the list, or b.'
    }
}

function Show-Menu {
    while ($true) {
        $h = Get-Health
        $me = Get-MusicEngine
        Say ''
        Say "arborea-gpu (VGI) - port $Port - server: $(if ($h) { 'running' } else { 'stopped' }) - music: $($musicEngines[$me].Label)"
        Say '  1) Start'
        Say '  2) Stop'
        Say '  3) Restart'
        Say '  4) Status'
        Say '  5) Music engine...'
        Say '  6) Logs (Ctrl+C returns to the shell)'
        Say "  7) Autostart: $(if (Test-Path $startupCmd) { 'on -> turn off' } else { 'off -> turn on' })"
        Say '  8) Setup (venv + dependencies)'
        Say '  q) Quit'
        $c = Read-Choice 'Choose'
        try {
            switch ($c) {
                '1' { Start-Server }
                '2' { Stop-Server }
                '3' { Stop-Server; Start-Server }
                '4' { Show-Status }
                '5' { Show-MusicMenu }
                '6' { $script:Arg = 'server'; Show-Logs }
                '7' { Set-Autostart $(if (Test-Path $startupCmd) { 'off' } else { 'on' }) }
                '8' { Invoke-Setup }
                { $_ -in 'q', 'quit', 'exit', '' } { return }
                default { Warn 'Pick 1-8 or q.' }
            }
        } catch { Warn $_.Exception.Message }
    }
}

# ---------------------------------------------------------------- dispatch
switch ($Command) {
    'setup'     { Invoke-Setup }
    'start'     { Start-Server }
    'supervise' { Invoke-Supervise }
    'stop'      { Stop-Server }
    'restart'   { Stop-Server; Start-Server }
    'status'    { Show-Status }
    'logs'      { Show-Logs }
    'music'     { Invoke-Music }
    'menu'      { if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) { Show-Menu } else { Get-Help $PSCommandPath -Detailed } }
    'autostart' { Set-Autostart $(if ($Arg) { $Arg } else { 'status' }) }
    default     { Get-Help $PSCommandPath -Detailed }
}
