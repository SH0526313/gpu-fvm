param([string]$Arch = "gfx1200")
# gpufvm build: own sources + the reusable fvmcfd modules (foam_io, mesh_geom, ldu).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$ws = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $root)))
$fvm = Join-Path $ws "fvmcfd"
$vs = "E:\gpuoff\vsbt"
$rocm = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2"
New-Item -ItemType Directory -Force (Join-Path $root "build") | Out-Null
$srcs = @(
  "src\gpufvm_main.cpp",
  "src\vof_solver.cpp",
  "src\vof_kernels.hip",
  (Join-Path $fvm "src\foam_io.cpp"),
  (Join-Path $fvm "src\mesh_geom.cpp"),
  (Join-Path $fvm "src\ldu.hip"),
  (Join-Path $fvm "src\agmg.hip")
) -join " "
$cmd = '"' + $vs + '\Common7\Tools\VsDevCmd.bat" -arch=amd64 -no_logo >nul && set "PATH=' + $rocm + '\bin;%PATH%" && cd /d ' + $root + ' && hipcc --offload-arch=' + $Arch + ' -O2 -std=c++17 -I "' + (Join-Path $root "include") + '" -I "' + (Join-Path $fvm "include") + '" ' + $srcs + ' -lpdh -o build\gpufvm.exe'
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "built $root\build\gpufvm.exe"




