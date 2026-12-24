"""review1: PTX-level check of the Dir-symmetry lemma (PROOF 9). For every bucket compare the instruction streams of
 (a) AnchorK tieBlockSelectPair (Dir=true) vs tieBlockSelectPairMin (Dir=false)   [nvcc 12.4 PTX of libtieemu]
 (b) FAISS shipped blockSelectPair<float,long,true,...> vs <float,long,false,...>   [compute_80 PTX]
after removing the kernel's own mangled name. Expected if the two are mirror images: same length, and every differing
line differs only by setp.gt<->setp.lt / setp.geu<->setp.leu (operands unchanged) or by the sentinel constant
(-FLT_MAX 0fFF7FFFFF <-> +FLT_MAX 0f7F7FFFFF)."""
import re, sys, os, glob, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import ptx_taint_keyform as pt
def norm(name, body):
    return [re.sub(r"\$L__BB\d+_", "$L_", re.sub(r"_Z\w+", "SYM", re.sub(r"\s+", " ", ln.replace(name, "KERNEL")))).strip() for ln in body if ln.strip() and not ln.strip().startswith(".loc")
            and not ln.strip().startswith("//")]
SW = {"setp.gt.f32": "setp.lt.f32", "setp.lt.f32": "setp.gt.f32", "setp.geu.f32": "setp.leu.f32", "setp.leu.f32": "setp.geu.f32",
      "setp.ge.f32": "setp.le.f32", "setp.le.f32": "setp.ge.f32", "setp.ltu.f32": "setp.gtu.f32", "setp.gtu.f32": "setp.ltu.f32"}
def cmp(a, b):
    if len(a) != len(b):
        return dict(same_length=False, la=len(a), lb=len(b))
    kinds = {}
    other = []
    for x, y in zip(a, b):
        if x == y: continue
        ox, oy = x.split(" ")[0], y.split(" ")[0]
        if SW.get(ox) == oy and x.split(" ", 1)[1] == y.split(" ", 1)[1]:
            kinds[ox + "<->" + oy] = kinds.get(ox + "<->" + oy, 0) + 1
        elif x.replace("0fFF7FFFFF", "S").replace("-8388609", "S") == y.replace("0f7F7FFFFF", "S").replace("2139095039", "S"):
            kinds["sentinel"] = kinds.get("sentinel", 0) + 1
        else:
            other.append((x, y))
    return dict(same_length=True, lines=len(a), mirrored_diffs=kinds, other_diffs=len(other), other_examples=other[:6])
res = {}
for b in range(1, 8):
    A = list(pt.extract_kernels(f"{HERE}/../ptx/tieemu_b{b}.compute_90.ptx", "tieBlockSelectPairILi"))
    B = list(pt.extract_kernels(f"{HERE}/../ptx/tieemu_l2_b{b}.compute_90.ptx", "tieBlockSelectPairMinILi"))
    res[f"anchork_bucket{b}"] = cmp(norm(A[0][0], A[0][2]), norm(B[0][0], B[0][2]))
fa = {}
for f in sorted(glob.glob(f"{HERE}/../ptx/faiss180_all/*.ptx")):
    t = open(f, errors="replace").read()
    if "blockSelectPair" not in t: continue
    for name, params, body in pt.extract_kernels(f, "blockSelectPairIflLb"):
        m = re.search(r"blockSelectPairIflLb([01])ELi(\d+)ELi(\d+)ELi(\d+)E", name)
        key = (m.group(2), m.group(3), m.group(4))
        fa.setdefault(key, {})[m.group(1)] = norm(name, body)
for key, d in sorted(fa.items(), key=lambda kv: int(kv[0][0])):
    if "0" in d and "1" in d:
        res["faiss_WQ%s_TQ%s_T%s" % key] = cmp(d["1"], d["0"])
json.dump(res, open(f"{HERE}/out/r1_dir_ptx_diff.json", "w"), indent=1)
for k, v in res.items(): print(k, json.dumps(v)[:700])
