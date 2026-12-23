param()
# GPU-D3' 对拍腿 cAlpha 1.0 (单变量 vs 新语义 cA=0.1 五格基线; lead 代跑 06:57, fvmcfd 催办未醒时)
$root='D:\_c_offload\default-workspace\fleet3\work\lagrangian\gpufvm'
$case='D:\_c_offload\default-workspace\fleet3\work\lagrangian\vofs2\cases\vofs2_p2mid'
$env:PATH = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2\bin;$env:PATH"
$env:GPUFVM_CALPHA='1.0'; $env:GPUFVM_AIRVISC='3e-4'; $env:GPUFVM_PTOL='1e-2'
$t0=Get-Date
& "$root\build\gpufvm.exe" run --case $case --time 0 --end-time 50 --out "$root\runs\d3_ca10_50s.json" --print-every 5000 --quiet > "$root\runs\d3_ca10_50s.log" 2>&1
Write-Host ("d3_ca10 rc=$LASTEXITCODE elapsed={0:N0}s" -f ((Get-Date)-$t0).TotalSeconds)
Remove-Item Env:GPUFVM_CALPHA; Remove-Item Env:GPUFVM_AIRVISC; Remove-Item Env:GPUFVM_PTOL
