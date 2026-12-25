param([string]$Arch = "gfx1200")
# Build fvmcfd with the portable ROCm HIP SDK on E: and VS Build Tools.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$vs = "E:\gpuoff\vsbt"
$rocm = "E:\gpuoff\msi_scratch\PFiles64\AMD\ROCm\7.2"
New-Item -ItemType Directory -Force (Join-Path $root "build") | Out-Null
$srcs = "src\main.cpp src\solver.cpp src\foam_io.cpp src\mesh_geom.cpp src\amr.cpp src\mesh_tools.cpp src\kernels.hip src\ldu.hip src\agmg.hip src\vof_solver.cpp src\vof_kernels.hip"
$cmd = '"' + $vs + '\Common7\Tools\VsDevCmd.bat" -arch=amd64 -no_logo >nul && set "PATH=' + $rocm + '\bin;%PATH%" && cd /d ' + $root + ' && hipcc --offload-arch=' + $Arch + ' -O2 -std=c++17 -I include ' + $srcs + ' -o build\fvmcfd.exe'
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:PATH = "$rocm\bin;$env:PATH"
Write-Host "built $root\build\fvmcfd.exe"
