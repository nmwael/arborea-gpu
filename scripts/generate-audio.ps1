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
  [string]$Server = "http://127.0.0.1:8188"
)
$ErrorActionPreference = "Stop"
$payload = @{ prompt = $Prompt; duration = $Duration; name = $Name }
if ($Engine) { $payload.engine = $Engine }
if ($Lyrics) { $payload.lyrics = $Lyrics }
if ($VocalLanguage) { $payload.vocal_language = $VocalLanguage }
if ($Bpm -gt 0) { $payload.bpm = $Bpm }
if ($Keyscale) { $payload.keyscale = $Keyscale }
if ($TimeSignature) { $payload.timesignature = $TimeSignature }
$body = $payload | ConvertTo-Json
$resp = Invoke-RestMethod -Method Post -Uri "$Server/v1/audio/generate" -ContentType "application/json" -Body $body
$resp | ConvertTo-Json -Depth 6
