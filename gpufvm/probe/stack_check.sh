#!/bin/bash
# stack probe: sixDoF / dynamicMesh / overset presence in WSL foam2412
eval "$(/root/miniforge3/bin/conda shell.bash activate /root/mb/foam2412)" >/dev/null 2>&1
echo "FOAM_VERSION=${FOAM_VERSION:-?}"
echo "FOAM_PREFIX=${FOAM_PREFIX:-?}"
echo "FOAM_LIB_DIR=${FOAM_LIB_DIR:-?}"
echo "FOAM_SOLVERS=${FOAM_SOLVERS:-?}"
echo "=== lib sixDoF/dynamicMesh/overset ==="
ls "${FOAM_LIB_DIR}" 2>/dev/null | grep -iE 'sixDoF|dynamicMesh|overset|meshMotion'
echo "=== solvers top ==="
ls "${FOAM_SOLVERS}" 2>/dev/null | head -40
echo "=== VoF solvers ==="
ls "${FOAM_SOLVERS}/multiphase/VoF" 2>/dev/null
echo "=== find DyM solvers ==="
find "${FOAM_SOLVERS}" -maxdepth 3 -iname '*DyM*' 2>/dev/null | head -20
echo "=== find sixDoF headers ==="
find "${FOAM_SRC:-$FOAM_PREFIX}" -maxdepth 4 -iname '*sixDoF*' 2>/dev/null | head -20
