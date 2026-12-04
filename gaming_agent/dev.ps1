# Local fast loop: keep ONE llama-server alive, play games against it.
#   .\dev.ps1 up                              start the model server detached (once; ~1 min), log: logs\dev_server.log
#   .\dev.ps1 play off_line 2                 play a game for 2 min against the running server (no server start)
#   .\dev.ps1 play cavebots 3 GGA_COACH=1 GGA_REASON=1     extra args are env vars for that run only
#   .\dev.ps1 status | down                   health + GPU memory | stop the server
param([Parameter(Position = 0)][string]$Cmd = "status", [Parameter(Position = 1)][string]$Game = "off_line",
      [Parameter(Position = 2)][double]$Minutes = 2, [Parameter(ValueFromRemainingArguments = $true)][string[]]$EnvVars)
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
function Healthy { try { (Invoke-WebRequest http://127.0.0.1:8891/health -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200 } catch { $false } }
switch ($Cmd) {
    "up" {
        if (Healthy) { "server already up"; break }
        New-Item -ItemType Directory -Force logs | Out-Null
        # lv.backend starts llama-server as its child and keeps running; this hidden python process IS the server's owner
        Start-Process python -ArgumentList "-m", "lv.backend" -WindowStyle Hidden -RedirectStandardOutput logs\dev_server.log -RedirectStandardError logs\dev_server.err
        for ($i = 0; $i -lt 180 -and -not (Healthy); $i++) { Start-Sleep 2 }
        if (Healthy) { "server ready on :8891" } else { "server did not come up, see logs\dev_server.err and logs\llama-server.log" }
    }
    "play" {
        if (-not (Healthy)) { "server is not up: run .\dev.ps1 up first"; break }
        foreach ($kv in $EnvVars) { $k, $v = $kv -split "=", 2; Set-Item "env:$k" $v }
        python play.py --game $Game --agent agent_lv.py --minutes $Minutes --no-open --out "runs\dev_$Game"
    }
    "down" {
        Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "lv\.backend|llama-server" -and $_.CommandLine -notmatch "dev\.ps1" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        "stopped"
    }
    default {
        "server healthy: $(Healthy)"
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    }
}
