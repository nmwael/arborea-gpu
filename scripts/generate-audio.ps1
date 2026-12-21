param(
  [Parameter(Mandatory=$true)][string]$Prompt,
  [string]$Name = "",
  [double]$Duration = 8.0,
  [string]$Server = "http://127.0.0.1:8188"
)
$ErrorActionPreference = "Stop"
$payload = @{ prompt = $Prompt; duration = $Duration; name = $Name }
$body = $payload | ConvertTo-Json
$resp = Invoke-RestMethod -Method Post -Uri "$Server/v1/audio/generate" -ContentType "application/json" -Body $body
$resp | ConvertTo-Json -Depth 6
