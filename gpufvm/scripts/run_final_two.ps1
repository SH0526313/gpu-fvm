# Two final long runs per M2 schedule:
#   03:25 -> formal cAlpha=0 full 243.4733 s
#   then   -> re-exam cAlpha=0.1 x airvisc(3e-4) full 243.4733 s
# Same locked hash v021131; no code change. commit gate + HIP probe before start.
param([switch]$Now)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runs = Join-Path $root "runs"
$log = Join-Path $runs "final_two_scheduler.log"
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
$case = "D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid"
$exe = Join-Path $root "build\gpufvm.exe"
$probe = Join-Path $root "tmp\hip_probe.exe"
function Log($m) { $line = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + "  " + $m; Add-Content -Path $log -Value $line; Write-Host $line }
function GetGate {
    $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $o = Get-CimInstance Win32_OperatingSystem
    $charge = [double]$m.CommittedBytes
    $lt = [double]$o.TotalVirtualMemorySize * 1024.0
    $lp = 0.0
    if ($null -ne $m.CommittedLimit) { $lp = [double]$m.CommittedLimit }
    $lim = $lt
    if ($lp -gt 0) { $lim = [Math]::Min($lt, $lp) }
    return @($charge, $lim, $lt, $lp, (100.0 * $charge / $lim))
}
function OthersBusy {
    $busy = $false
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object {
        $cl = $_.CommandLine; if ($null -ne $cl -and ($cl -match 'fused_run|degenerate_check|n294_tab')) { $busy = $true }
    }
    if ((Get-Process gpufvm -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0) { $busy = $true }
    return $busy
}
# --- wait until 03:25:00 local (skipped with -Now)
$target = Get-Date -Year (Get-Date).Year -Month (Get-Date).Month -Day (Get-Date).Day -Hour 3 -Minute 25 -Second 0
while ((-not $Now) -and ((Get-Date) -lt $target)) {
    $g = GetGate
    if ($g[4] -le 70.0 -and -not (OthersBusy)) { Start-Sleep -Seconds ([Math]::Min(60, [Math]::Max(1, ($target - (Get-Date)).TotalSeconds))); }
    else { Log ("pre-wait: commit {0:N1}% busy={1}" -f $g[4], (OthersBusy)); Start-Sleep -Seconds 60 }
}
# wait for a free GPU + commit gate
while ($true) {
    $g = GetGate
    $busy = OthersBusy
    if ($g[4] -le 70.0 -and -not $busy) { break }
    Log ("wait for GPU: commit {0:N1}% busy={1}" -f $g[4], $busy)
    Start-Sleep -Seconds 60
}
$probeOut = & $probe 2>&1
Log ("HIP probe: " + ($probeOut -join " | "))
if ($LASTEXITCODE -ne 0) { Log "HIP probe failed - aborting"; exit 1 }
Log ("GO formal cAlpha=0: charge={0:N2}GB limit={1:N2}GB ({2:N1}%)" -f ($g[0]/1GB), ($g[1]/1GB), $g[4])
$env:GPUFVM_PTOL = '1e-2'
$args = @("run", "--case", $case, "--time", "0", "--end-time", "243.4733",
          "--out", (Join-Path $runs "p2mid_full_t243_final.json"),
          "--write-fields", (Join-Path $runs "fc_full_t243_final"),
          "--print-every", "20000", "--quiet")
& $exe @args > (Join-Path $runs "p2mid_full_t243_final.log") 2>&1
Log ("formal cAlpha=0 finished rc=$LASTEXITCODE")
# --- re-exam: cAlpha=0.1 x airvisc 3e-4
$g = GetGate
if ($g[4] -le 70.0) {
    $probeOut = & $probe 2>&1
    Log ("HIP probe (re-exam): " + ($probeOut -join " | "))
    if ($LASTEXITCODE -eq 0) {
        $env:GPUFVM_CALPHA = '0.1'
        $env:GPUFVM_AIRVISC = '3e-4'
        Log ("GO re-exam cA=0.1 x airvisc: charge={0:N2}GB limit={1:N2}GB ({2:N1}%)" -f ($g[0]/1GB), ($g[1]/1GB), $g[4])
        $args2 = @("run", "--case", $case, "--time", "0", "--end-time", "243.4733",
                   "--out", (Join-Path $runs "p2mid_ca01_airvisc_t243.json"),
                   "--write-fields", (Join-Path $runs "fc_ca01_airvisc_t243"),
                   "--print-every", "20000", "--quiet")
        & $exe @args2 > (Join-Path $runs "p2mid_ca01_airvisc_t243.log") 2>&1
        Log ("re-exam finished rc=$LASTEXITCODE")
    } else { Log "re-exam HIP probe failed - skipped" }
} else { Log "commit gate blocked re-exam start - skipped" }
