#!/bin/bash
# Rerun of the selector check (CPU only). Sources: FAISS 1.8.0 shipped PTX; engine.
set -euo pipefail
cd "$(dirname "$0")"; P=python3; T=tools; O=out; mkdir -p "$O" "$T/out"
rm -f "$O/STATUS"
CUDA=${CUDA_HOME:?set CUDA_HOME to a CUDA 12.4 toolkit}; S=../src/spica/_engine/tieemu
F="-O3 -std=c++17 -arch=compute_90 -ptx -I$S/faiss_v1.8.0 -I$CUDA/include -diag-suppress 177"
$CUDA/bin/cuobjdump --version > $O/tool_versions.txt; $CUDA/bin/nvcc --version >> $O/tool_versions.txt
for b in 1 2 3 4 5 6 7; do
  nice $CUDA/bin/nvcc $F -DTIE_BUCKET=$b -o ptx/tieemu_b$b.compute_90.ptx $S/tieemu.cu > $O/nvcc_b$b.log 2>&1
  nice $CUDA/bin/nvcc $F -DTIE_BUCKET=$b -o ptx/tieemu_l2_b$b.compute_90.ptx $S/tieemu_l2.cu > $O/nvcc_l2_b$b.log 2>&1
done
FS="ptx/faiss_select/libfaiss_avx512.3[3-9].sm_80.ptx ptx/faiss_select/libfaiss_avx512.4*.ptx"; L2=ptx/faiss_select/libfaiss_avx512.26.sm_80.ptx
IP=$(ls ptx/tieemu_b?.compute_90.ptx); LM=$(ls ptx/tieemu_l2_b?.compute_90.ptx)
nice $P $T/ptx_taint.py --ptx $FS --entry-regex blockSelect --label "FAISS shipped" --out $O/taint_faiss.json > $O/taint_faiss.log 2>&1
nice $P $T/ptx_taint.py --ptx $L2 --entry-regex 'l2SelectMinKIif|l2SelectMinKIlf' --roles custom --roles-json $T/roles_l2select.json --label "unpatched" --out $O/taint_l2_plain.json > $O/taint_l2_plain.log 2>&1
nice $P $T/ptx_taint_keyform.py --ptx $L2 --entry-regex 'l2SelectMinKIif|l2SelectMinKIlf' --roles custom --roles-json $T/roles_l2select.json --key-forming-op add.f32 --label "keyform" --out $O/taint_l2.json > $O/taint_l2.log 2>&1
nice $P $T/ptx_taint.py --ptx $IP --entry-regex tieBlockSelectPair --roles custom --roles-json $T/roles_tieemu_pair.json --label ip --out $O/taint_merge_ip.json > $O/taint_merge_ip.log 2>&1
nice $P $T/ptx_taint.py --ptx $LM --entry-regex tieBlockSelectPairMin --roles custom --roles-json $T/roles_tieemu_l2pair.json --label l2 --out $O/taint_merge_l2.json > $O/taint_merge_l2.log 2>&1
nice $P $T/ptx_mutants.py --ptx $FS --entry-regex 'blockSelect(Pair)?IflLb' --out $O/mut_faiss.json > $O/mut_faiss.log 2>&1
nice $P $T/ptx_mutants_keyform.py --ptx $L2 --entry-regex 'l2SelectMinKIif|l2SelectMinKIlf' --roles custom --roles-json $T/roles_l2select.json --out $O/mut_l2.json > $O/mut_l2.log 2>&1
nice $P $T/ptx_mutants.py --ptx $IP --entry-regex tieBlockSelectPair --roles custom --roles-json $T/roles_tieemu_pair.json --out $O/mut_merge_ip.json > $O/mut_merge_ip.log 2>&1
nice $P $T/ptx_mutants.py --ptx $LM --entry-regex tieBlockSelectPairMin --roles custom --roles-json $T/roles_tieemu_l2pair.json --out $O/mut_merge_l2.json > $O/mut_merge_l2.log 2>&1
(cd $T && nice $P r1_warp_networks_01.py > ../$O/warp01.log 2>&1; nice $P r1_warp_control.py > ../$O/warp_control.log 2>&1)
$P $T/check_h3_from_taint.py $O/taint_faiss.json $O/taint_l2.json $O/taint_merge_ip.json $O/taint_merge_l2.json > $O/h3_check.txt
$P $T/check_l2_keyform_operands.py $L2 > $O/l2_keyform_operands.txt 2>&1
python3 "$T/verify.py"
echo DONE > $O/STATUS
