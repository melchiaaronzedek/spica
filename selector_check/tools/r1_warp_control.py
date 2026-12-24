"""negative control for r1_warp_networks_01.py: break the network in three ways; each must produce failures."""
import numpy as np, importlib.util, sys, os, json, io, contextlib
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r1_warp_networks_01.py")).read().rsplit("\nrun()", 1)[0]
def trial(patch_from, patch_to, N1=1, N2=2, d=False):
    s = src.replace(patch_from, patch_to); assert s != src
    g = {}; exec(compile(s, "m", "exec"), g)
    A, B = g["sorted01"](32 * N1, d), g["sorted01"](32 * N2, d)
    k1 = np.repeat(A, len(B), 0).reshape(-1, N1, 32).copy(); k2 = np.tile(B, (len(A), 1)).reshape(-1, N2, 32).copy()
    ones = k1.reshape(len(k1), -1).sum(1) + k2.reshape(len(k2), -1).sum(1)
    want = (np.arange(32 * N1)[None, :] < np.minimum(ones, 32 * N1)[:, None]).astype(np.int8)
    g["warp_merge"](k1, k2, d, False)
    return int((k1.reshape(len(k1), -1) != want).any(1).sum())
out = {"drop_last_stride": trial("while stride > 0:", "while stride > 1:"),
       "no_lane_reversal": trial("oka, okb = ka[:, ::-1], kb[:, ::-1]", "oka, okb = ka, kb"),
       "wrong_direction_in_step": trial("s = np.where(small[None, :], better_first(k, other, d), better_first(other, k, d)) if True else None",
                                        "s = np.where(small[None, :], better_first(other, k, d), better_first(k, other, d))")}
print(json.dumps(out)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "r1_warp_control.json"), "w"))
