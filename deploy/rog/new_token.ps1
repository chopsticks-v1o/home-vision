# new_token.ps1 - make the secret HV_REMOTE_TOKEN (64 random hex characters) in C:\home-vision\.env.
#
#   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\new_token.ps1          (writes it, if missing)
#   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\new_token.ps1 -Copy    (+ copies it to the clipboard
#                                                         so you can paste it into Vercel as HV_REMOTE_TOKEN)
# Never prints the token. Never replaces a token that is already there.
param([switch]$Copy)
$ErrorActionPreference = 'Stop'
$EnvFile = 'C:\home-vision\.env'
$utf8 = New-Object System.Text.UTF8Encoding $false            # no BOM: server.py reads .env as plain UTF-8

$existing = $null
if (Test-Path $EnvFile) {
    foreach ($line in [System.IO.File]::ReadAllLines($EnvFile, $utf8)) {
        if ($line -match '^\s*HV_REMOTE_TOKEN\s*=\s*(.+?)\s*$') { $existing = $Matches[1].Trim('"', "'") }
    }
}
if ($existing) {
    Write-Host 'HV_REMOTE_TOKEN is already in .env - left as it is.'
    $token = $existing
} else {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    $token = -join ($bytes | ForEach-Object { $_.ToString('x2') })
    $prefix = ''
    if ((Test-Path $EnvFile) -and (Get-Item -LiteralPath $EnvFile).Length -gt 0) {
        $last = [System.IO.File]::ReadAllBytes($EnvFile)[-1]
        if ($last -ne 10) { $prefix = "`r`n" }
    }
    [System.IO.File]::AppendAllText($EnvFile, "$prefix" + "HV_REMOTE_TOKEN=$token`r`n", $utf8)
    Write-Host 'HV_REMOTE_TOKEN written to .env (64 hex characters). Restart the server to use it.'
}
if ($Copy) {
    Set-Clipboard -Value $token
    Write-Host 'Copied to the clipboard - paste it into Vercel (HV_REMOTE_TOKEN), then clear the clipboard.'
}
