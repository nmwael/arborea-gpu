param(
  [string]$Name = "brannoc-tull",
  [string]$Prompt = "",
  [string]$Server = "http://127.0.0.1:8188"
)
$ErrorActionPreference = "Stop"
if (-not $Prompt) {
  Write-Error "Provide -Prompt (see docs/assets/ai-portraits.md for the style template)."
}
$body = @{ prompt = $Prompt; name = $Name; width = 768; height = 1024; steps = 30; guidance_scale = 7.5 } | ConvertTo-Json
$resp = Invoke-RestMethod -Method Post -Uri "$Server/v1/images/generate" -ContentType "application/json" -Body $body
$resp | ConvertTo-Json -Depth 6
