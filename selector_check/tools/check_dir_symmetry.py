"""Dir-symmetry of FAISS 1.8.0's selection code (used by the il2 route, PROOF.md section 9). Lists every comparison
site (Comp::gt / Comp::lt) in the selection headers and checks that each one is a Dir- (or lane-role-) mirrored pair:
X ? Comp::gt(a, b) : Comp::lt(a, b)  or  X ? Comp::lt(a, b) : Comp::gt(a, b), with the same operands, where X is Dir or
a geometry-only flag (`small`) evaluated inside an `if (Dir) ... else ...` whose two branches are mirror images.
Then running the code with Dir = true on keys phi(x) (phi strictly decreasing) makes every comparison take the
outcome it takes with Dir = false on x, which is all Theorem 2 needs."""
import re, sys, json
H = sys.argv[1]
files = ["Select.cuh", "MergeNetworkWarp.cuh", "MergeNetworkBlock.cuh"]
sites, bad = [], []
for f in files:
    for n, ln in enumerate(open(f"{H}/{f}"), 1):
        s = ln.split("//")[0]
        if "Comp::" not in s:
            continue
        m = re.search(r"(\w+)\s*\?\s*Comp::(gt|lt)\(([^)]*)\)\s*:\s*Comp::(gt|lt)\(([^)]*)\)", s)
        ok = bool(m) and m.group(2) != m.group(4) and m.group(3).replace(" ", "") == m.group(5).replace(" ", "")
        sites.append(dict(file=f, line=n, text=s.strip(), selector=m.group(1) if m else None, mirrored=ok))
        if not ok:
            bad.append(sites[-1])
# the `small` sites: check the enclosing if (Dir) / else pairs swap gt and lt (MergeNetworkWarp.cuh l.110-141)
src = open(f"{H}/MergeNetworkWarp.cuh").read().splitlines()
pairs = [(114, 119), (134, 139)]
for a, b in pairs:
    ta, tb = src[a - 1], src[b - 1]
    ga = re.search(r"small \? Comp::(gt|lt).*: Comp::(gt|lt)", ta).groups()
    gb = re.search(r"small \? Comp::(gt|lt).*: Comp::(gt|lt)", tb).groups()
    if not (ga[0] != gb[0] and ga[1] != gb[1]):
        bad.append(dict(pair=(a, b)))
print(json.dumps(dict(sites=len(sites), all_mirrored=not bad, bad=bad, list=sites), indent=1))
