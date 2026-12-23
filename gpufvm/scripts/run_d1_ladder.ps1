param()
$root='D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm'
$case='D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid'
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
$env:GPUFVM_CALPHA='0.1'; $env:GPUFVM_AIRVISC='3e-4'; $env:GPUFVM_PTOL='1e-2'
foreach ($nc in 2,3,4) {
  $env:GPUFVM_NCORR="$nc"
  $t0=Get-Date
  & "$root\build\gpufvm.exe" run --case $case --time 0 --end-time 20 --out "$root\runs\d1_ncorr${nc}_20s.json" --print-every 5000 --quiet > "$root\runs\d1_ncorr${nc}_20s.log" 2>&1
  Write-Host ("ncorr=$nc rc=$LASTEXITCODE elapsed={0:N0}s" -f ((Get-Date)-$t0).TotalSeconds)
}
Remove-Item Env:GPUFVM_NCORR; Remove-Item Env:GPUFVM_CALPHA; Remove-Item Env:GPUFVM_AIRVISC; Remove-Item Env:GPUFVM_PTOL
