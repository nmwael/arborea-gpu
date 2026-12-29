param(
  [Parameter(Mandatory=$true)][string]$Prompt,
  [string]$Name = "",
  [double]$Duration = 8.0,
  [string]$Engine = "music",       # music | sfx
  [string]$Lyrics = "",            # ACE-Step only: sung lyrics, [verse]/[chorus] tags on their own lines; empty = instrumental
  [string]$VocalLanguage = "",     # ACE-Step only: language code of the lyrics, for example da, de, ja (server default en)
  [int]$Bpm = 0,                   # ACE-Step only: tempo hint (0 = none)
  [string]$Keyscale = "",          # ACE-Step only: for example "D minor"
  [string]$TimeSignature = "",     # ACE-Step only: 2, 3, 4 or 6
  [long]$Seed = -1,                # same seed + prompt reproduces a clip (-1 = random)
  [string]$Out = "",               # also copy the result here, for example .\minecraft.wav (otherwise only outputs\audio\ on the server)
  [ValidateSet("wav","ogg")][string]$Format = "wav",  # ogg = compressed Vorbis, full quality (16-bit, 48 kHz), about 10x smaller than the master
  [switch]$Raw,                    # skip the Amiga 8-bit standard: 48 kHz stereo master
  [string]$Server = "http://127.0.0.1:8188"
)
$ErrorActionPreference = "Stop"
$payload = @{ prompt = $Prompt; duration = $Duration; name = $Name }
if ($Seed -ge 0) { $payload.seed = $Seed }
if ($Format -eq "ogg") { $payload.post = @{ format = "ogg"; bits = 16; sample_rate = 48000 } }
elseif ($Raw) { $payload.post = $null }
if ($Engine) { $payload.engine = $Engine }
# Typed "\n" or "\\n" in double quotes is literal text in PowerShell: turn it into real line breaks.
if ($Lyrics) { $payload.lyrics = ($Lyrics -replace '\\+n', "`n") }
if ($VocalLanguage) { $payload.vocal_language = $VocalLanguage }
if ($Bpm -gt 0) { $payload.bpm = $Bpm }
if ($Keyscale) { $payload.keyscale = $Keyscale }
if ($TimeSignature) { $payload.timesignature = $TimeSignature }
# Send UTF-8 bytes: Windows PowerShell 5.1 would otherwise encode a string body in a legacy codepage and break æ, ø, å.
$body = [System.Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json))
$resp = Invoke-RestMethod -Method Post -Uri "$Server/v1/audio/generate" -ContentType "application/json; charset=utf-8" -Body $body -TimeoutSec 1800
if ($Out) {
  $src = if ($Raw -and $resp.master_path) { $resp.master_path } else { $resp.path }
  Copy-Item -LiteralPath $src -Destination $Out -Force
  Write-Host "Copied $src -> $((Resolve-Path -LiteralPath $Out).Path)"
}
$resp | ConvertTo-Json -Depth 6
