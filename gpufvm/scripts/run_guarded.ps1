param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
# gpufvm guarded launcher (M2 gate formula):
#   charge  = Win32_PerfFormattedData_PerfOS_Memory.CommittedBytes
#   limit   = min(Win32_OperatingSystem.TotalVirtualMemorySize*1024,
#                 PerfOS.CommittedLimit  if > 0)
#   70% line; disk free C:/D: logged (auto pagefile grows into disk).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "build\gpufvm.exe"
$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
$o = Get-CimInstance Win32_OperatingSystem
$charge = [double]$m.CommittedBytes
$lt = [double]$o.TotalVirtualMemorySize * 1024.0
$lp = 0.0
if ($null -ne $m.CommittedLimit) { $lp = [double]$m.CommittedLimit }
$lim = $lt
if ($lp -gt 0) { $lim = [Math]::Min($lt, $lp) }
$pct = 100.0 * $charge / $lim
Write-Host ("commit: charge={0:N2} GB limit_effective={1:N2} GB (Total={2:N2}, PerfLimit={3:N2}) ({4:N1}%)" -f ($charge/1GB), ($lim/1GB), ($lt/1GB), ($lp/1GB), $pct)
foreach ($d in Get-PSDrive C,D -ErrorAction SilentlyContinue) { Write-Host ("  disk {0}: free={1:N1} GB" -f $d.Name, ($d.Free/1GB)) }
if ($pct -gt 70.0) { Write-Host "gpufvm guarded launcher: REFUSE (commit > 70%)"; exit 9 }
& $exe @Rest
exit $LASTEXITCODE
