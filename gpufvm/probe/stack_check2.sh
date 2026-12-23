#!/bin/bash
# deeper probe of the conda foam2412 install
P=/root/mb/foam2412
echo "=== prefix top ==="
ls "$P" 2>&1 | head -30
echo "=== etc bashrc-ish ==="
ls "$P/etc" 2>&1 | head
echo "=== find libsixDoF ==="
find "$P" -iname '*sixDoF*' 2>/dev/null | head -20
echo "=== find libdynamicMesh ==="
find "$P" -iname 'libdynamicMesh*' 2>/dev/null | head
echo "=== find interDyMFoam / pimpleDyMFoam binaries ==="
find "$P" -type f \( -name 'interDyMFoam*' -o -name 'pimpleDyMFoam*' -o -name 'interFoam*' -o -name 'pimpleFoam*' \) 2>/dev/null | head -20
echo "=== bin dir openfoam entries ==="
ls "$P/bin" 2>/dev/null | grep -iE 'foam|DyM' | head -40
echo "=== lib dir sample ==="
ls "$P/lib/OpenFOAM"*"/platforms/linux64GccDPInt32Opt/lib" 2>/dev/null | head -40
ls "$P/lib" 2>/dev/null | head
echo "=== applications dir ==="
ls "$P/applications" 2>&1 | head
echo "=== activated env probe ==="
eval "$(/root/miniforge3/bin/conda shell.bash activate $P)" 2>/dev/null
env | grep -i '^FOAM' | sort
