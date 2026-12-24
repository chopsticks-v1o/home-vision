# status_hv.ps1 - is Home Vision running? is the tunnel up? how old is its address?
#
#   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\status_hv.ps1
$Run = 'C:\home-vision\run'

function Show-Ours([string]$Name, [string]$PidFile, [string[]]$Names) {
    $id = if (Test-Path $PidFile) { (Get-Content -LiteralPath $PidFile -Raw).Trim() } else { '' }
    $p = if ($id -match '^\d+$') { Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue } else { $null }
    if ($p -and ($Names -contains $p.ProcessName.ToLower())) {
        Write-Host ("{0,-8} running  (PID {1}, since {2:yyyy-MM-dd HH:mm})" -f $Name, $id, $p.StartTime)
    } else {
        Write-Host ("{0,-8} NOT running" -f $Name)
    }
}

Show-Ours 'server' (Join-Path $Run 'server.pid') @('python', 'pythonw')
Show-Ours 'tunnel' (Join-Path $Run 'cloudflared.pid') @('cloudflared')

$urlFile = Join-Path $Run 'tunnel_url.txt'
if (Test-Path $urlFile) {
    $age = (Get-Date) - (Get-Item -LiteralPath $urlFile).LastWriteTime
    Write-Host ("tunnel URL file: {0:N0} min old  ({1})" -f $age.TotalMinutes, (Get-Content -LiteralPath $urlFile -Raw).Trim())
} else {
    Write-Host 'tunnel URL file: none'
}

try {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8090/api/health' -TimeoutSec 3
    Write-Host ("health: ok={0}  uptime {1:N0} s  UniFi mode {2}" -f $h.ok, $h.uptime_s, $h.mode)
} catch {
    Write-Host "health: no answer on http://127.0.0.1:8090/api/health"
}
