# C-leg experiment per M2 (after 03:17 GPU handover): 30 s physical x 2 new legs
#   cA=0.1 x airvisc(3e-4) (same as re-exam baseline) + nCorr=6 with PTOL=1e-4 and PTOL=1e-3
# Baseline = existing re-exam run (nCorr=2, PTOL=1e-2): runs/p2mid_ca01_airvisc_t243.json (first 30 s).
param([switch]$Now)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runs = Join-Path $root "runs"
$log = Join-Path $runs "cleg_scheduler.log"
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
$case = "D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid"
$exe = Join-Path $root "build\gpufvm.exe"
$probe = Join-Path $root "tmp\hip_probe.exe"
function Log($m) { $line = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss") + "  " + $m; Add-Content -Path $log -Value $line; Write-Host $line }
function OthersBusy {
    $busy = $false
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object {
        $cl = $_.CommandLine; if ($null -ne $cl -and ($cl -match 'fused_run|degenerate_check|n294_tab')) { $busy = $true }
    }
    if ((Get-Process gpufvm -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0) { $busy = $true }
    return $busy
}
function CommitPct {
    $m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $o = Get-CimInstance Win32_OperatingSystem
    $charge = [double]$m.CommittedBytes
    $lt = [double]$o.TotalVirtualMemorySize * 1024.0
    $lp = 0.0
    if ($null -ne $m.CommittedLimit) { $lp = [double]$m.CommittedLimit }
    $lim = $lt; if ($lp -gt 0) { $lim = [Math]::Min($lt, $lp) }
    return (100.0 * $charge / $lim)
}
if (-not $Now) {
    Log "waiting for GPU free (OthersBusy) ..."
    while (OthersBusy) { Start-Sleep -Seconds 30 }
}
$probeOut = & $probe 2>&1
Log ("HIP probe: " + ($probeOut -join " | "))
if ($LASTEXITCODE -ne 0) { Log "HIP probe failed"; exit 1 }
foreach ($tol in @("1e-4", "1e-3")) {
    $pct = CommitPct
    if ($pct -gt 70.0) { Log ("commit gate blocked: {0:N1}%" -f $pct); continue }
    $tag = "ncorr6_ptol$tol"
    $env:GPUFVM_PTOL = $tol
    $env:GPUFVM_CALPHA = '0.1'
    $env:GPUFVM_AIRVISC = '3e-4'
    $env:GPUFVM_NCORR = '6'
    Log ("GO {0}: commit {1:N1}%" -f $tag, $pct)
    $args = @("run", "--case", $case, "--time", "0", "--end-time", "30",
              "--out", (Join-Path $runs ("cleg_" + $tag + "_30s.json")),
              "--print-every", "5000", "--quiet")
    & $exe @args > (Join-Path $runs ("cleg_" + $tag + "_30s.log")) 2>&1
    Log ("{0} finished rc={1}" -f $tag, $LASTEXITCODE)
    Remove-Item Env:GPUFVM_PTOL, Env:GPUFVM_CALPHA, Env:GPUFVM_AIRVISC, Env:GPUFVM_NCORR -ErrorAction SilentlyContinue
}
Log "cleg done"
