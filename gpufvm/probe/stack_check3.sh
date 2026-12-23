#!/bin/bash
P=/root/mb/foam2412
echo "=== DyM/inter/over/pimple exes ==="
ls "$P/bin" | grep -E 'DyM|^inter|^over|^pimple|rigid' 
echo "=== overset libs ==="
ls "$P/lib" | grep -iE 'overset|meshMotion|dynamicFvMesh|fvModels|rigidBody'
echo "=== displacement + force symbols in sixDoF lib ==="
nm -D "$P/lib/libsixDoFRigidBodyMotion.so" 2>/dev/null | grep -oiE 'sixDoFRigidBodyDisplacement|sixDoFRigidBodyMotionSolver|sixDoFRigidBodyMotionForce|sixDoFRigidBodyMotion[a-zA-Z]*' | sort -u | head -25
echo "=== sixDoFMotion solidBodyMotionFunction symbol ==="
for L in "$P/lib"/*.so; do if nm -D "$L" 2>/dev/null | grep -qi sixDoFMotion; then echo "sixDoFMotion in: $(basename $L)"; fi; done | head
echo "=== fvModels sixDoFAcceleration ==="
ls "$P/lib" | grep -i fvModels
