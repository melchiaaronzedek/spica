"""review1: independent controls on the author's static analysis (CPU only; reads PTX, writes nothing but JSON here).
 T1 census of every floating-point opcode in the 14 shipped l2SelectMinK kernels (independent of the author's regex).
 T2 H3 negative control: inject %ctaid.x into a shared-memory store address; the author's H3 filter must fail it.
 T3 key-forming-rule laundering: with --key-forming-op add.f32, (a) a NEW add.f32 on two keys feeding a comparison
    and (b) an add.f32 with an immediate operand -- does the taint tool / check_l2_keyform_operands.py notice?
"""
import json, os, re, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ptx_taint_keyform as pt
PTX = os.path.join(HERE, "..", "ptx", "faiss180_all", "libfaiss_avx512.26.sm_80.ptx")
roles_l2 = json.load(open(os.path.join(HERE, "..", "roles_l2select.json")))["l2SelectMinK"]
roles_l2 = {"param_roles": {int(k): v for k, v in roles_l2["param_roles"].items()}, "global_roles": roles_l2["global_roles"]}
out = {}
kern = list(pt.extract_kernels(PTX, "l2SelectMinKIif|l2SelectMinKIlf"))
# ---- T1
cen = collections.Counter()
for name, params, body in kern:
    for ln in body:
        m = re.match(r"\s*(?:@!?%p\d+\s+)?([a-z][a-z0-9_.]*)\s", ln)
        if m and re.search(r"\.f(16|32|64)\b", m.group(1)):
            cen[m.group(1)] += 1
out["T1_fp_opcode_census_14_kernels"] = dict(cen)
out["T1_ftz_lines"] = sum(1 for _, _, b in kern for ln in b if ".ftz" in ln)
imm = sum(1 for _, _, b in kern for ln in b if re.search(r"\badd(\.rn)?\.f32\s", ln) and not
          re.search(r"add(\.rn)?\.f32\s+%f\d+,\s*%f\d+,\s*%f\d+;", ln))
out["T1_add_f32_not_reg_reg"] = imm

def h3_filter(k):
    probs = []
    for sink, labs in k["structural_dependence"].items():
        for lab in labs:
            if "cta" in lab.split(",") and not ("global" in sink and "address" in sink):
                probs.append((sink, lab))
    for v in list(k["violations"]) + list(k["outcome_dependent"]):
        probs.append(("viol", v))
    return probs

pt.KEYFORM = {"add.f32"}
name, params, body = kern[0]
base = pt.analyse_kernel(name, params, list(body), roles_l2)
out["T0_baseline"] = dict(viol=base["n_violations"], odep=base["n_outcome_dependent"], h3_problems=h3_filter(base))

def decl(b):
    j = next(i for i, ln in enumerate(b) if re.search(r"^\s*\.reg\s", ln))
    return b[:j + 1] + [".reg .b32 %mut<8>;", ".reg .b64 %mutd<4>;", ".reg .f32 %mutf<4>;", ".reg .pred %mutp<4>;"] + b[j + 1:]

# ---- T2: cta -> shared store address
b = decl(list(body))
i = next(i for i, ln in enumerate(b) if re.match(r"\s*st\.shared\.(f32|u32|u64)\s+\[%rd?\d+", ln))
m = re.match(r"(\s*st\.shared\.\w+\s+\[)(%rd?\d+)(.*)", b[i])
if m.group(2).startswith("%rd"):
    ins = ["mov.u32 %mut1, %ctaid.x;", "and.b32 %mut1, %mut1, 4;", "cvt.u64.u32 %mutd0, %mut1;", f"add.s64 %mutd1, {m.group(2)}, %mutd0;"]
    new = "%mutd1"
else:
    ins = ["mov.u32 %mut1, %ctaid.x;", "and.b32 %mut1, %mut1, 4;", f"add.s32 %mut2, {m.group(2)}, %mut1;"]
    new = "%mut2"
b[i] = m.group(1) + new + m.group(3)
b[i:i] = ins
r = pt.analyse_kernel(name, params, b, roles_l2)
out["T2_cta_into_shared_store_address"] = dict(site=b[i + len(ins)].strip(), viol=r["n_violations"],
    h3_problems=h3_filter(r)[:4], caught_by_h3_filter=bool(h3_filter(r)))

# ---- T3a: a new key computed from two keys by add.f32, then compared (a 'new key' the selector should not form)
b = decl(list(body))
ic = next(i for i, ln in enumerate(b) if re.match(r"\s*setp\.(gt|lt|geu|leu)\.f32\s+%p\d+,\s*%f\d+,\s*%f\d+", ln))
mm = re.match(r"(\s*setp\.\w+\.f32\s+%p\d+,\s*)(%f\d+)(,\s*)(%f\d+)(.*)", b[ic])
b[ic] = mm.group(1) + "%mutf0" + mm.group(3) + mm.group(4) + mm.group(5)
b.insert(ic, f"add.f32 %mutf0, {mm.group(2)}, {mm.group(4)};")
r = pt.analyse_kernel(name, params, b, roles_l2)
out["T3a_second_add_of_two_keys_feeding_a_comparison"] = dict(site=b[ic].strip() + "  " + b[ic + 1].strip(),
    viol=r["n_violations"], odep=r["n_outcome_dependent"], caught_by_taint=r["n_violations"] > base["n_violations"],
    add_f32_count_in_kernel=sum(1 for ln in b if re.search(r"\badd\.f32\s", ln)))
# ---- T3b: add.f32 with an immediate (not matched by the author's operand regex)
b = decl(list(body))
b[ic] = mm.group(1) + "%mutf0" + mm.group(3) + mm.group(4) + mm.group(5)
b.insert(ic, f"add.f32 %mutf0, {mm.group(2)}, 0f3F800000;")
r = pt.analyse_kernel(name, params, b, roles_l2)
text = "\n".join(b)
author_rx_adds = len(re.findall(r"add(\.rn)?\.f32\s+%f\d+,\s*(%f\d+),\s*(%f\d+);", text))
out["T3b_add_immediate_feeding_a_comparison"] = dict(viol=r["n_violations"], caught_by_taint=r["n_violations"] > base["n_violations"],
    adds_seen_by_author_operand_regex=author_rx_adds, note="author's all_ok requires adds == 2; %mutf dest and immediate are both outside its regex")
json.dump(out, open(os.path.join(HERE, "out", "r1_taint_controls.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
