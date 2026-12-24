# start_hv.ps1 - start Home Vision + the Cloudflare quick tunnel on the ROG-G14 (both hidden, in the background).
#
#   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\start_hv.ps1
#
# Safe to run again: if the PIDs in run\*.pid are still alive, nothing is started twice.
# server.py reads C:\home-vision\.env by itself (UniFi key, HV_REMOTE_TOKEN, ...). The settings below are only
# defaults: a key that is already in .env wins, except HV_HOST / PORT / HV_REMOTE_PORT (the tunnel needs those).
$ErrorActionPreference = 'Stop'
$Home_ = 'C:\home-vision'
$Run = Join-Path $Home_ 'run'
$Cloudflared = Join-Path $Home_ 'bin\cloudflared.exe'
New-Item -ItemType Directory -Force -Path $Run | Out-Null

# ---- settings -----------------------------------------------------------------------------
$Fixed = [ordered]@{
    HV_HOST        = '127.0.0.1'   # this laptop only; the tunnel reaches the remote port from here too
    PORT           = '8090'        # the normal page (this laptop / home)
    HV_REMOTE_PORT = '8091'        # the JSON-only remote listener the tunnel points at
}
$Defaults = [ordered]@{
    HV_GPU_NAME        = '3060'                         # pick the RTX 3060 for DirectML
    HV_MODELS          = (Join-Path $Home_ 'models')
    HV_REALISM         = '0'                            # AI REALISM / AI FURNITURE never load (6 GB is not enough next to perception)
    HV_PERCEPTION_MAX  = '8'                            # at most 8 indoor cameras in the round (default 16)
    HV_PERCEPTION_FPS  = '3'                            # 3 pictures a second for the whole house (default 5)
    HV_DEPTH_EVERY     = '3'                            # depth model on every 3rd picture per camera (default 2)
    HV_AUTOCAL_REPEAT_MIN = '60'                        # re-check unlocked camera poses every hour (default 30 min)
}

function Get-DotEnvKeys([string]$Path) {
    # only the key names - values (the UniFi key, the token) are never read into this script
    $keys = @{}
    if (Test-Path $Path) {
        foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
            $t = $line.Trim()
            if ($t -and -not $t.StartsWith('#') -and $t.Contains('=')) { $keys[$t.Split('=', 2)[0].Trim()] = $true }
        }
    }
    return $keys
}

function Test-OurProcess([string]$PidFile, [string[]]$Names) {
    # the process in the PID file, if it is still alive AND is what we started (python / cloudflared)
    if (-not (Test-Path $PidFile)) { return $null }
    $id = (Get-Content -LiteralPath $PidFile -Raw).Trim()
    if ($id -notmatch '^\d+$') { return $null }
    $p = Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue
    if ($p -and ($Names -contains $p.ProcessName.ToLower())) { return $p }
    return $null
}

function Find-Python {
    $venv = Join-Path $Home_ '.venv\Scripts\python.exe'
    if (Test-Path $venv) { return $venv }
    $exe = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Path $exe.Trim())) { return $exe.Trim() }
    throw 'Python 3.12 not found (py -3.12). Install it or make C:\home-vision\.venv'
}

$envKeys = Get-DotEnvKeys (Join-Path $Home_ '.env')
if (-not $envKeys.ContainsKey('HV_REMOTE_TOKEN')) {
    Write-Host 'No HV_REMOTE_TOKEN in .env - run deploy\rog\new_token.ps1 first (the remote listener will not start without it).'
}
foreach ($k in $Fixed.Keys) { Set-Item -Path "Env:$k" -Value $Fixed[$k] }
foreach ($k in $Defaults.Keys) {
    if (-not $envKeys.ContainsKey($k)) { Set-Item -Path "Env:$k" -Value $Defaults[$k] }
}

# ---- 1. the server ------------------------------------------------------------------------
$serverPid = Join-Path $Run 'server.pid'
$server = Test-OurProcess $serverPid @('python', 'pythonw')
if ($server) {
    Write-Host "server already running (PID $($server.Id))"
} else {
    $python = Find-Python
    $p = Start-Process -FilePath $python -ArgumentList 'server.py' -WorkingDirectory $Home_ -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Run 'server.log') -RedirectStandardError (Join-Path $Run 'server.err')
    Set-Content -LiteralPath $serverPid -Value $p.Id -NoNewline
    Write-Host "server started (PID $($p.Id)) - log: run\server.log, run\server.err"
}

# ---- 2. the tunnel -> 127.0.0.1:8091 (the remote listener, NEVER 8090) ----------------------
$tunnelPid = Join-Path $Run 'cloudflared.pid'
$urlFile = Join-Path $Run 'tunnel_url.txt'
$tunnel = Test-OurProcess $tunnelPid @('cloudflared')
if ($tunnel) {
    Write-Host "tunnel already running (PID $($tunnel.Id))"
    if (Test-Path $urlFile) { Write-Host ("tunnel URL: " + (Get-Content -LiteralPath $urlFile -Raw).Trim()) }
    exit 0
}
if (-not (Test-Path $Cloudflared)) { throw "cloudflared not found at $Cloudflared" }
$log = Join-Path $Run 'cloudflared.log'
Remove-Item -LiteralPath $log, $urlFile -ErrorAction SilentlyContinue
$args_ = @('tunnel', '--no-autoupdate', '--url', "http://127.0.0.1:$($Fixed.HV_REMOTE_PORT)")
$c = Start-Process -FilePath $Cloudflared -ArgumentList $args_ -WorkingDirectory $Run -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $Run 'cloudflared.out.log') -RedirectStandardError $log
Set-Content -LiteralPath $tunnelPid -Value $c.Id -NoNewline
Write-Host "tunnel started (PID $($c.Id)) - waiting for its address (up to 60 s)..."

$url = $null
$until = (Get-Date).AddSeconds(60)
while (-not $url -and (Get-Date) -lt $until -and -not $c.HasExited) {
    Start-Sleep -Seconds 1
    $text = ''
    try {
        $fs = [System.IO.File]::Open($log, 'Open', 'Read', 'ReadWrite')   # cloudflared still has it open
        $text = (New-Object System.IO.StreamReader($fs)).ReadToEnd()
        $fs.Close()
    } catch { continue }
    foreach ($m in [regex]::Matches($text, 'https://[a-z0-9-]+\.trycloudflare\.com')) {
        if ($m.Value -ne 'https://api.trycloudflare.com') { $url = $m.Value; break }
    }
}
if ($url) {
    Set-Content -LiteralPath $urlFile -Value $url -NoNewline
    Write-Host "tunnel URL: $url  (saved in run\tunnel_url.txt)"
    Write-Host 'Next: on the box run  tools/update_tunnel.sh <that URL>  so the Vercel page uses it.'
} else {
    Write-Host 'No tunnel URL after 60 s - look at run\cloudflared.log'
    exit 1
}
