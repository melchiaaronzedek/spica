#!/bin/bash
# Build libtdtr.so (TDTR exact re-score chains) with the CUDA 12.4 nvcc. No fast-math (no FTZ).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=${CUDA_HOME:?set CUDA_HOME to a CUDA 12.4 toolkit}
ARCH=${TDTR_ARCH:-90}
$CUDA/bin/nvcc -O3 -std=c++17 -Xcompiler -fPIC -gencode arch=compute_${ARCH},code=sm_${ARCH} -I$CUDA/include \
  -shared -o "$HERE/libtdtr.so" "$HERE/tdtr_chain.cu" -L$CUDA/lib -lcudart
(cd "$HERE" && md5sum tdtr_chain.cu libtdtr.so) > "$HERE/BUILD_TDTR.md5"
echo built "$HERE/libtdtr.so"
