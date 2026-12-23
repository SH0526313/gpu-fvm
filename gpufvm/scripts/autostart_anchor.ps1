# gpufvm anchor autostart: wait for a free GPU + commit gate (<70% of effective limit),
# run the HIP probe, then launch the full from-0 243.4733 s p2mid anchor.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\autostart_anchor.ps1 [-Force]
param([switch]$Force)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$log = Join-Path $root "runs\anchor_autostart.log"
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
$case = "D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid"
$probe = Join-Path $root "tmp\hip_probe.exe"
function Log($m) { $line = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + "  " + $m; Add-Content -Path $log -Value $line; Write-Host $line }
function Gate {
    $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $o = Get-CimInstance Win32_OperatingSystem
    $charge = [double]$m.CommittedBytes
    $lt = [double]$o.TotalVirtualMemorySize * 1024.0
    $lp = 0.0
    if ($null -ne $m.CommittedLimit) { $lp = [double]$m.CommittedLimit }
    $lim = $lt
    if ($lp -gt 0) { $lim = [Math]::Min($lt, $lp) }
    $pct = 100.0 * $charge / $lim
    $diskC = (Get-PSDrive C).Free / 1GB
    $diskD = (Get-PSDrive D).Free / 1GB
    return @($charge, $lim, $lt, $lp, $pct, $diskC, $diskD)
}
function OthersBusy {
    $busy = $false
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object {
        $cl = $_.CommandLine; if ($null -ne $cl -and ($cl -match 'fused_run|degenerate_check|lbm|lbmd|n294_tab')) { $busy = $true }
    }
    if ((Get-Process gpufvm -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0) { $busy = $true }
    return $busy
}
Log "autostart: waiting (Force=$Force)"
while ($true) {
    $g = Gate
    $busy = OthersBusy
    if (($g[4] -le 70.0) -and ($Force -or -not $busy)) { break }
    Log ("wait: commit {0:N1}% (charge {1:N2} / limit {2:N2} GB) busy={3}" -f $g[4], ($g[0]/1GB), ($g[1]/1GB), $busy)
    Start-Sleep -Seconds 60
}
$probeOut = & $probe 2>&1
Log ("HIP probe: " + ($probeOut -join " | "))
if ($LASTEXITCODE -ne 0) { Log "HIP probe failed - aborting"; exit 1 }
Log ("GO: charge={0:N2}GB limit_effective={1:N2}GB (Total={2:N2}, PerfLimit={3:N2}) ({4:N1}%) diskC={5:N1}GB diskD={6:N1}GB" -f ($g[0]/1GB), ($g[1]/1GB), ($g[2]/1GB), ($g[3]/1GB), $g[4], $g[5], $g[6])
$env:GPUFVM_PTOL = '1e-2'
$args = @("run", "--case", $case, "--time", "0", "--end-time", "243.4733",
          "--out", (Join-Path $root "runs\p2mid_full_t243_final.json"),
          "--write-fields", (Join-Path $root "runs\fc_full_t243_final"),
          "--print-every", "20000", "--quiet")
& (Join-Path $root "build\gpufvm.exe") @args > (Join-Path $root "runs\p2mid_full_t243_final.log") 2>&1
$rc = $LASTEXITCODE
Log ("anchor run finished rc=$rc")
