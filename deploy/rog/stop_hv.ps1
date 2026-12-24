# stop_hv.ps1 - stop the Home Vision server and the tunnel that start_hv.ps1 started.
#
#   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\stop_hv.ps1
#
# Only the PIDs in run\server.pid and run\cloudflared.pid, and only if that PID really is python / cloudflared
# (Windows re-uses PIDs - a stale file must never kill something else). No other process is touched.
$ErrorActionPreference = 'Stop'
$Run = 'C:\home-vision\run'

function Stop-Ours([string]$Name, [string]$PidFile, [string[]]$Names) {
    if (-not (Test-Path $PidFile)) { Write-Host "${Name}: not started by start_hv.ps1 (no PID file)"; return }
    $id = (Get-Content -LiteralPath $PidFile -Raw).Trim()
    $p = if ($id -match '^\d+$') { Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue } else { $null }
    if (-not $p) {
        Write-Host "${Name}: not running"
    } elseif ($Names -notcontains $p.ProcessName.ToLower()) {
        Write-Host "${Name}: PID $id is now '$($p.ProcessName)', not ours - left alone"
    } else {
        # /T also ends the child (a venv python.exe starts the real python as its child)
        & taskkill.exe /PID $p.Id /T /F | Out-Null
        Write-Host "${Name}: stopped (PID $id)"
    }
    Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue
}

Stop-Ours 'tunnel' (Join-Path $Run 'cloudflared.pid') @('cloudflared')
Stop-Ours 'server' (Join-Path $Run 'server.pid') @('python', 'pythonw')
Remove-Item -LiteralPath (Join-Path $Run 'tunnel_url.txt') -ErrorAction SilentlyContinue   # a quick tunnel's address dies with it
