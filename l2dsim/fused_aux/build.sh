#!/bin/bash
# Build libl2daux.so (sm_90 + sm_100 cubins, static cudart / libstdc++), as l2dsim/fused/build.sh.
#   build.sh                 build in place (l2dsim/fused_aux)
#   build.sh DIR             build a staging copy (DIR has tables.py + auxkern.cu; test it with L2D_AUX_DIR=DIR)
#   build.sh --install DIR   build DIR, then install its tables.py / auxkern.cu / header / .so here back to back
# ops.py checks that the loaded .so matches tables.layout_id(), so a half-installed pair fails loudly.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
INSTALL=0
[ "$1" = "--install" ] && { INSTALL=1; shift; }
D=$(cd "${1:-$HERE}" && pwd)
PY=${PY:-python3}
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
INC=$($PY -c "import jax.ffi; print(jax.ffi.include_dir())")
$PY "$D/tables.py"
CUDA_GENCODE=${CUDA_GENCODE:-"-gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100"}
$NVCC -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC -I"$INC" -I"$D" \
  $CUDA_GENCODE $NVFLAGS \
  -cudart static -Xcompiler "-static-libstdc++ -static-libgcc" --resource-usage \
  -o "$D/libl2daux.so.tmp" "$D/auxkern.cu" > "$D/build.log" 2>&1 || { cat "$D/build.log"; exit 1; }
mv -f "$D/libl2daux.so.tmp" "$D/libl2daux.so"     # atomic swap: running processes keep the old mapping
grep -E "warning|registers|spill" "$D/build.log" || true
if [ $INSTALL = 1 ] && [ "$D" != "$HERE" ]; then
  for f in tables.py auxkern.cu aux_gen.h libl2daux.so; do cp "$D/$f" "$HERE/.$f.new"; done
  for f in tables.py auxkern.cu aux_gen.h libl2daux.so; do mv -f "$HERE/.$f.new" "$HERE/$f"; done
  echo "installed $D -> $HERE"
fi
ls -la "$HERE/libl2daux.so" "$D/libl2daux.so"
