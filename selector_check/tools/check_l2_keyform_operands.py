"""Every add.f32 in the 14 l2SelectMinK kernels (shipped FAISS 1.8.0 compute_80 PTX) has two operands that are each
defined by exactly one ld.global.f32 in the kernel (no multiply that ptxas could contract, no other arithmetic)."""
import re, sys, json
src = open(sys.argv[1]).read().splitlines()
res = []; cur = None; body = []
for ln in src:
    m = re.match(r"\.visible \.entry (\S*l2SelectMinKI[il]f\S*)\(", ln.strip()) or re.match(r"\.entry (\S*l2SelectMinKI[il]f\S*)\(", ln.strip())
    if m: cur = m.group(1).rstrip("("); body = []; continue
    if cur is not None:
        body.append(ln)
        if ln.strip() == "}" :
            text = "\n".join(body); ok = True; n = 0
            for a in re.finditer(r"add(\.rn)?\.f32\s+%f\d+,\s*(%f\d+),\s*(%f\d+);", text):
                n += 1
                for r in a.group(2, 3):
                    defs = re.findall(r"^\s*(\S+)\s+" + re.escape(r) + r",", text, re.M)
                    if defs != ["ld.global.f32"]: ok = False
            fm = len(re.findall(r"\b(fma|mul|mad)\.[a-z.]*f32", text))
            res.append(dict(kernel=cur[:70], adds=n, operands_are_single_loads=ok, f32_mul_fma_mad=fm)); cur = None
print(json.dumps(dict(kernels=len(res), all_ok=all(r["operands_are_single_loads"] and r["adds"] == 2 and r["f32_mul_fma_mad"] == 0 for r in res), rows=res), indent=1))
