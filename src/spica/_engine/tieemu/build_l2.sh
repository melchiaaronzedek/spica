#!/bin/bash
# Build libtieemu_l2.so (tieemu_l2.cu: FAISS 1.8's L2 k-selection with Dir = false) with the CUDA 12.4 nvcc under
# Same layout as build.sh: the eight k buckets are separate translation units.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=${CUDA_HOME:?set CUDA_HOME to a CUDA 12.4 toolkit}
ARCH=${TIEEMU_ARCH:-90}
OBJ=${OBJDIR:-$HERE/build_l2}; mkdir -p "$OBJ"
FLAGS="-O3 -std=c++17 -Xcompiler -fPIC -gencode arch=compute_${ARCH},code=sm_${ARCH} -I$HERE/faiss_v1.8.0 -I$CUDA/include -diag-suppress 177 $EXTRA"
pids=()
for b in 0 1 2 3 4 5 6 7; do
  $CUDA/bin/nvcc $FLAGS -DTIE_BUCKET=$b -c -o "$OBJ/b$b.o" "$HERE/tieemu_l2.cu" > "$OBJ/b$b.log" 2>&1 & pids+=($!)
done
$CUDA/bin/nvcc $FLAGS -c -o "$OBJ/disp.o" "$HERE/tieemu_l2.cu" > "$OBJ/disp.log" 2>&1
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
if [ $rc != 0 ]; then grep -l -i "error\|Killed\|Segmentation" "$OBJ"/*.log; grep -h -i -A3 " error" "$OBJ"/*.log | head -40; exit 1; fi
$CUDA/bin/nvcc -shared -o "${OUTLIB:-$HERE/libtieemu_l2.so}" "$OBJ"/b*.o "$OBJ/disp.o" -L$CUDA/lib -lcudart
md5sum "${OUTLIB:-$HERE/libtieemu_l2.so}" "$HERE/tieemu_l2.cu" > "$HERE/BUILD_L2.md5"
echo built "${OUTLIB:-$HERE/libtieemu_l2.so}"
