"""Rebuild Figures 1–10 and S1–S4 from the supplied measurements and diagrams."""
from pathlib import Path
import argparse, os, json, statistics as st, subprocess, sys
import numpy as np
from figstyle import *              # noqa: F401,F403
import matplotlib.ticker as mt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay
import studies

def local(name):
    return json.loads((HERE / name).read_text())

FV = local("series.json")
dump = {}
plt.rcParams.update({"hatch.linewidth": 0.5, "axes.titlesize": 8, "legend.fontsize": 7.5})
LRED, G1, G2, G3 = "#EBB1AC", "#5f5f5f", "#9b9b9b", "#d2d2d2"
def save(fig, n): fig.savefig(os.path.join(OUT, n + ".pdf")); plt.close(fig); print("wrote", n)
def bar(ax, x, h, w, c, **k): return ax.bar(x, h, w, color=c, edgecolor="none" if c != LRED else RED, linewidth=0 if c != LRED else 0.6, zorder=3, **k)

def tradeoff():
    rows = local("tradeoff.json"); COLL = list(FV["breadth"]); G = {"exact": "Exact, fp32", "low": "Low precision", "rr": "Low precision\n+ re-rank", "spica": "Exact"}
    fig, ax = plt.subplots(figsize=(COL, 2.1)); tidy(ax, "x"); y = 0; ys = []; prev = None
    for lab, g, v, *_ in rows[::-1]:
        if prev is not None and g != prev: y += 0.55
        prev = g; ys.append(y); vals = [v[c] for c in COLL]; md = st.median(vals)
        c = BLUE if lab.endswith("canonical order") else LRED if g == "spica" else G2
        ax.barh(y, md, 0.72, color=c, edgecolor=RED if c == LRED else c, linewidth=0.6, zorder=3)
        ax.plot([min(vals), max(vals)], [y, y], color=INK, lw=0.8, zorder=4); [ax.plot([q, q], [y - .17, y + .17], color=INK, lw=0.8, zorder=4) for q in (min(vals), max(vals))]
        ax.text(max(vals) + 0.6, y, f"{md:.1f}×", va="center", fontsize=7.5, fontweight="bold" if g == "spica" else "normal", zorder=5); y += 1
        dump.setdefault("tradeoff", {})[lab] = [md, min(vals), max(vals)]
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows[::-1]]); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.55, y - 0.45); ax.set_xlim(0, 36.5); ax.set_xticks([0, 10, 20, 30])
    ax.axvline(1, color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=5); ax.set_xlabel("Speed relative to FAISS fp32")
    for g, n in G.items():
        q = [ys[i] for i, r in enumerate(rows[::-1]) if r[1] == g]
        ax.text(36.5, np.mean(q) if g != "spica" else 1, n, ha="right", va="center", color=INK2, fontsize=7.5, zorder=4, bbox=dict(fc="white", ec="none", pad=1.0))
    fig.subplots_adjust(left=0.36, right=0.985, top=0.995, bottom=0.18); save(fig, "fig_tradeoff")

def cut():
    z = {k: np.asarray(v) for k,v in local("cut.json").items()}
    s, c_, a_, tau, th = [z[k] for k in ("s16","cand","answer","tau","cut")]
    n = 17; r = np.arange(1, n + 1); v = (s[:n] - tau) / (tau - th); c_, a_ = c_[:n], a_[:n]; assert c_.sum() == z["cand"].sum()
    top = 2.4; off = v > top; k0 = int(off.sum()); assert off[:k0].all()
    fig, ax = plt.subplots(figsize=(COL, 1.6)); tidy(ax); ax.grid(False)
    ax.axhspan(-1, 0, color="#dbe7f5", lw=0, zorder=1); ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2); ax.axhline(-1, color=BLUE, lw=1.1, zorder=2)
    ax.plot(r[off], [top] * k0, "^", color=BLUE, ms=4, zorder=4, clip_on=False); ax.plot(r[a_ & ~off], v[a_ & ~off], "o", color=BLUE, ms=4.2, zorder=4)
    ax.plot(r[c_ & ~a_], v[c_ & ~a_], "o", mfc="white", mec=BLUE, ms=4.4, zorder=4); ax.plot(r[~c_], v[~c_], "x", color=INK2, ms=4, mew=0.9, zorder=3)
    ax.set_ylim(-5.1, top + .15); ax.set_xlim(0.3, n + 0.7); ax.set_xticks([1, 5, 10, 15]); ax.set_yticks([-1, 0]); ax.set_yticklabels(["cut $\\theta$", "$\\tau$"])
    ax.text(0.6, 1.72, "in the answer, above the range shown", va="center", fontsize=7.5, color=INK2); ax.text(0.6, -0.5, "error margin 2$\\varepsilon$", va="center", fontsize=7.5, color=BLUE)
    ax.set_xlabel("Column, ranked by fp16 score"); ax.set_ylabel("fp16 score")
    h = [Line2D([], [], marker="o", color=BLUE, ls="", ms=4.2, label="kept, in the answer"), Line2D([], [], marker="o", mfc="white", mec=BLUE, ls="", ms=4.4, label="kept, not in the answer"), Line2D([], [], marker="x", color=INK2, ls="", ms=4, label="dropped")]
    ax.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.2, labelspacing=0.25, borderaxespad=0.1)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.965, bottom=0.215); save(fig, "fig_cut")

def breadth():
    B = FV["breadth"]; L = list(B); x = np.arange(len(L)); fig, ax = plt.subplots(1, 2, figsize=(TXT, 1.75), sharey=True, gridspec_kw={"wspace": 0.03})
    for a, o, t in zip(ax, ("canon", "faiss"), ("(a) Canonical order", "(b) Compatibility order")):
        tidy(a)
        for j, (b, c) in enumerate((("FAISS", G1), ("cuVS", G2), ("PyTorch", G3))): bar(a, x + (j - 1) * 0.27, [B[l][o][b] for l in L], 0.255, c, label=b)
        a.set_title(t, pad=3); a.set_xticks(x); a.set_xticklabels([l.split(" ")[1] for l in L]); a.tick_params(axis="x", length=0, labelsize=7.5)
        for n, q in (("Deep", (0, 2)), ("T2I", (3, 3)), ("LAION", (4, 4)), ("DataComp", (5, 5)), ("BIGANN", (6, 7))):
            assert L[q[0]].startswith(n) and L[q[1]].startswith(n); a.text(sum(q) / 2 + {"LAION": -0.08, "DataComp": 0.06}.get(n, 0), -0.21, n, transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=7.5 if n != "DataComp" else 7); a.set_xlim(-0.55, len(L) - 0.45); a.axhline(1, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax[0].set_ylim(0, 62); ax[0].set_yticks([0, 20, 40, 60]); ax[0].set_ylabel("Speed-up of Spica"); ax[1].tick_params(axis="y", length=0)
    ax[1].legend(title="Speed-up over", frameon=False, loc="upper right", ncol=3, handlelength=1.1, handletextpad=0.4, columnspacing=1.0, title_fontsize=7.5)
    fig.subplots_adjust(left=0.055, right=0.998, top=0.90, bottom=0.19); save(fig, "fig_breadth")

def byk():
    d = FV["byk"]; L = list(d); fig, ax = plt.subplots(1, len(L), figsize=(TXT, 1.55), sharey=True, gridspec_kw={"wspace": 0.10})
    for a, l in zip(ax, L):
        tidy(a)
        for o, sty in (("canon", CANON), ("faiss", COMPAT)): a.plot(range(4), [v for _, v in d[l][o]], zorder=3, **{**sty, "label": sty["label"].replace("Spica, c", "C")})
        assert [k for k, _ in d[l]["canon"]] == [1, 10, 100, 1000]
        a.set_xticks(range(4)); a.set_xticklabels(["1", "10", "100", "1000"]); a.set_xlim(-0.3, 3.35); a.set_title(l, pad=3); a.axhline(1, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax[0].set_ylim(0, 45); ax[0].set_yticks([0, 10, 20, 30, 40]); ax[0].set_ylabel("Speed-up over FAISS")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 1.03), handlelength=2.0)
    fig.supxlabel("Neighbours per query, $K$", x=0.52, y=0.015, fontsize=8); fig.subplots_adjust(left=0.055, right=0.995, top=0.77, bottom=0.245); save(fig, "fig_byk")

def certified():
    C = FV["certified"]; Ks = ["1", "10", "100", "1000"]; fig, ax = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, (n, m) in zip(ax, C.items()):
        tidy(a); a.axhline(1, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
        for j, K in enumerate(Ks):
            v = [m[c][K] for c in m]; md = st.median(v); dump.setdefault("certified_median", {}).setdefault(n, {})[K] = md
            a.plot([j - .3, j + .3], [md, md], color=BLUE, lw=2.2, solid_capstyle="butt", zorder=3)
            q5, q10 = [m[c][K] for c in m if c.endswith("q512")], [m[c][K] for c in m if c.endswith("q10k")]; assert len(q5) == len(q10) == 5
            a.plot([j - 0.13] * 5, q5, "o", color=INK, ms=2.6, mew=0, zorder=4, label="512 queries" if j == 0 else None); a.plot([j + 0.13] * 5, q10, "o", mfc="white", mec=INK, ms=2.8, mew=0.6, zorder=4, label="$10^4$ queries" if j == 0 else None)
            a.text(j, 37, f"{md:.2f}", ha="center", va="center", fontsize=7.5, color=BLUE, fontweight="bold")
        a.text(2.72, 15.5, "SIFT1M", ha="right", va="center", fontsize=7.5, color=INK2)
        a.set_xticks(range(4)); a.set_xticklabels(Ks); a.tick_params(axis="x", length=0); a.set_xlim(-0.5, 3.5); a.set_xlabel("$K$"); a.set_title("over " + n.replace(", best setting", ""), pad=3)
    logticks(ax[0], "y", [1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); ax[0].set_ylim(0.8, 52); ax[0].set_ylabel("Speed-up of Spica")
    h, l = ax[0].get_legend_handles_labels(); h.append(Line2D([], [], color=BLUE, lw=2.2)); l.append("Median"); fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.54, 1.03), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.815, bottom=0.205); save(fig, "fig_certified")

def phases():
    profiles = studies.calculate()["deep_phases"]
    P = {}
    for mode, label in (("Canonical","canon"), ("Compatibility","compat")):
        lookup = {(r["layout"], r["k"]):r for r in profiles if r["order"]==mode}
        for key in lookup["1x8",100]:
            if key in ("order", "layout", "k"):
                continue
            values = [lookup[layout,k][key] for k in (100,1000) for layout in ("1x8","2x4","3x4")]
            P[label,key] = [round(v,2 if v>=1 else 3) for v in values]
    grp = {"compat": [("Scan", ["Scan"]), ("Tile lists", ["List building", "Lists of flagged tiles"]), ("Exchange", ["Exchanges (wire)"]), ("Merge", ["Merge by the owner", "Root gather"])],
           "canon": [("Scan", ["First pass"]), ("Tile lists", []), ("Exchange", ["Exchange"]), ("Merge", ["Merge and root gather"])]}
    used = {(o, r) for o, g in grp.items() for _, rs in g for r in rs}; assert used | {("compat", "Call"), ("canon", "Call")} == set(P), set(P) - used
    cols = {"Scan": "#12817A", "Tile lists": "#E0A030", "Exchange": "#8E63B8", "Merge": G2}
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True, gridspec_kw={"wspace": 0.06})
    lay = ["1$\\times$8", "2$\\times$4", "3$\\times$4"]; ypos = {"canon": [0, 1, 2], "compat": [3.7, 4.7, 5.7]}
    for i, (a, K) in enumerate(zip(ax, (100, 1000))):
        tidy(a, "x"); a.grid(False)
        for o in ("canon", "compat"):
            for j in range(3):
                left = 0
                for n, rs in grp[o]:
                    w = sum(P[o, r][3 * i + j] for r in rs)
                    if w: a.barh(ypos[o][j], w, 0.74, left=left, color=cols[n], edgecolor="white", linewidth=0.4, zorder=3); left += w
                e = P[o, "Call"][3 * i + j]; a.plot([e, e], [ypos[o][j] - .46, ypos[o][j] + .46], color="black", lw=1.4, zorder=5); a.text(max(e, left) + 0.09, ypos[o][j], f"{e:.2f}", va="center", fontsize=7.5)
        a.set_xlim(0, 2.6); a.set_xticks([0, 1, 2]); a.set_title(f"$K={K}$", pad=3); a.set_xlabel("Seconds"); a.tick_params(axis="y", length=0)
        for o, n in (("canon", "Canonical order"), ("compat", "Compatibility order")): a.text(0.03, ypos[o][0] - 0.85, n, fontsize=7.5, color=INK, va="center", fontweight="bold")
    ax[0].set_yticks(ypos["canon"] + ypos["compat"]); ax[0].set_yticklabels(lay * 2); ax[0].set_ylim(6.25, -1.3); ax[0].set_ylabel("Nodes $\\times$ GPUs")
    fig.legend(handles=[Patch(color=c, label=n) for n, c in cols.items()] + [Line2D([], [], color="black", lw=1.4, ls="", marker="|", ms=7, mew=1.4, label="Call")], ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.015), handlelength=0.9, handletextpad=0.35, columnspacing=0.8, fontsize=7.5)
    fig.subplots_adjust(left=0.145, right=0.995, top=0.815, bottom=0.18); save(fig, "fig_phases")

def loss():
    acc = {}
    pre = {int(k): v for k,v in local("before_loss.json").items()}
    for r in replay.load("recovery"):
        if r["k"] == 100:
            acc.setdefault((r["workers"],r["lost"],r["strategy"]),[]).append((r["recover_s"],r["later_s"]))
    case = [(8, 1), (8, 2), (8, 4), (4, 1), (4, 2), (4, 3)]; S = sorted({k[2] for k in acc}); print("strategies", S, {k: len(v) for k, v in acc.items()})
    part, full = [s for s in S if s != "coalesce"][0], "coalesce"; m = lambda c, s, i: st.median(x[i] for x in acc[c[0], c[1], s])
    dump["loss"] = {f"{c} {s}": [m(c, s, 0), m(c, s, 1)] for c in case for s in (part, full)}; dump["pre"] = {g: st.median(v) for g, v in pre.items()}
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.8), gridspec_kw={"wspace": 0.24}); x = np.array([0, 1, 2, 3.5, 4.5, 5.5])
    for i, (a, t) in enumerate(zip(ax, ("(a) Recovery (s)", "(b) Later calls (s)"))):
        tidy(a)
        for q, s, c, n in ((-.2, part, "#A9D3CF", "Partial reload"), (.2, full, "#12817A", "Full reload")): a.bar(x + q, [m(k, s, i) for k in case], 0.4, color=c, edgecolor="white", linewidth=0.4, zorder=3, label=n)
        a.set_xticks(x); a.set_xticklabels([str(g - l) for g, l in case]); a.tick_params(axis="x", length=0); a.set_title(t, pad=3); a.set_xlim(-0.6, 6.1)
        for xx, g in ((1, 8), (4.5, 4)): a.text(xx, -0.27, f"of {g}", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=7.5)
    for lo, hi, g in ((-.5, 2.5, 8), (3.0, 6.0, 4)): ax[1].plot([lo, hi], [dump["pre"][g]] * 2, color=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=5, label="Before the loss" if g == 8 else None)
    ax[0].set_ylim(0, 18); ax[0].set_yticks([0, 5, 10, 15]); ax[1].set_ylim(0, 0.8); ax[1].set_yticks([0, .2, .4, .6, .8])
    h, l = ax[1].get_legend_handles_labels(); o = [l.index(n) for n in ("Partial reload", "Full reload", "Before the loss")]
    fig.legend([h[i] for i in o], [l[i] for i in o], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.02), handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
    for a in ax: a.text(0.5, -0.44, "GPUs left", transform=a.transAxes, ha="center", va="center", fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.29); save(fig, "fig_loss")

def model():
    pts, best = [], {}
    for r in replay.load("precision"):
        m = {k:st.median(t) for k,t in r["observed_ms"].items()}
        pts.extend((k,v,m[k]) for k,v in r["prediction_ms"].items())
        best[r["dataset"] + ("q10k" if r["queries"] == 10000 else ""),r["k"]] = (m,r["choice"])
    err = np.array([abs(a / b - 1) for _, a, b in pts]); right = sum(min(m, key=m.get) == w for m, w in best.values()); dump["model"] = [len(pts), float(np.median(err)), int((err > .5).sum()), right, len(best)]
    print("model", dump["model"]); assert len(pts) == 196 and right == 49 and len(best) == 51 and (err > .5).sum() == 7 and f"{100 * np.median(err):.1f}" == "4.5"
    ds = [128, 192, 256, 512, 640, 768, 1024, 1536, 3072]; Ks = [1, 10, 100, 1000]; M = np.zeros((9, 4)); miss = []
    for i, d in enumerate(ds):
        for j, K in enumerate(Ks):
            m, w = best[f"txt{d}", K]; M[i, j] = m["fp16"] / m["int8"]
            if min(m, key=m.get) != w: miss.append((i, j))
    print("misses in the map", miss, np.round(M, 2).tolist()); dump["map"] = M.tolist()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cm = LinearSegmentedColormap.from_list("d", ["#E0A030", "#F6F6F6", "#8E63B8"]); no = TwoSlopeNorm(1, 0.6, 1.85)
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.92), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.05]}); a = ax[0]
    a.imshow(M, cmap=cm, norm=no, aspect="auto")
    for i in range(9):
        for j in range(4): a.text(j, i, f"{M[i, j]:.2f}" + ("*" if (i, j) in miss else ""), ha="center", va="center", fontsize=7, color="white" if M[i, j] > 1.55 else INK)
    a.set_xticks(range(4)); a.set_xticklabels(["1", "10", "100", "1000"]); a.set_yticks(range(9)); a.set_yticklabels(ds); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]
    a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, 9), minor=True); a.grid(which="minor", color="white", lw=1); a.tick_params(which="minor", length=0)
    a.set_xlabel("$K$"); a.set_ylabel("Dimension $d$", labelpad=1); a.set_title("(a) int8 over fp16", pad=3)
    a = ax[1]; tidy(a, "both"); a.plot([3, 400], [3, 400], color=INK, lw=0.8, zorder=2)
    for ps, n, kw in ((("fp16", "tf32"), "fp16, TF32", dict(marker="o", color="#D08A12", mew=0, ms=3)), (("bf16",), "bf16", dict(marker="s", mfc="none", mec=INK2, ms=3, mew=0.7)), (("int8",), "int8", dict(marker="^", mfc="none", mec="#8E63B8", ms=3.4, mew=0.7))):
        q = [(b, c) for p, b, c in pts if p in ps]; a.plot([c for _, c in q], [b for b, _ in q], ls="", label=n, zorder=3, **kw)
    lo, hi = min(min(b, c) for _, b, c in pts), max(max(b, c) for _, b, c in pts); print("range", lo, hi)
    for A in "xy": logticks(a, A, [5, 20, 100, 500][: 4 if hi > 400 else 3])
    a.set_xlim(lo * .8, hi * 1.25); a.set_ylim(lo * .8, hi * 1.25); a.set_xlabel("Measured (ms)"); a.set_ylabel("Predicted (ms)", labelpad=1); a.set_title("(b) Time per call", pad=3)
    a.legend(frameon=True, fancybox=False, edgecolor=G3, framealpha=1, loc="lower right", handletextpad=0.0, labelspacing=0.2, borderaxespad=0.25, borderpad=0.3); fig.subplots_adjust(left=0.135, right=0.995, top=0.915, bottom=0.18); save(fig, "fig_model")

def scaling():
    cells = replay.scaling(replay.load("scaling"))
    S, bounds = {}, {}
    for (study,order,k,w),row in sorted(cells.items()):
        label = order.replace("Matched FAISS","FAISS")
        key = f"{study}/{label}/{k}"
        S.setdefault(key,[]).append(row["seconds"])
        bounds.setdefault(key,[]).append([row["minimum"],row["maximum"]])
    W = [1, 2, 4, 8, 16]; K = 100; fig, ax = plt.subplots(1, 2, figsize=(COL, 1.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for a, s, t in zip(ax, ("strong", "weak"), ("(a) 125M vectors in all", "(b) 41.7M per GPU")):
        for r, sty in (("FAISS", {**FAISS, "label": "Matched FAISS"}), ("Compatibility", COMPAT), ("Canonical", CANON)):
            v = S[f"{s}/{r}/{K}"]
            lo, hi = np.array(bounds[f"{s}/{r}/{K}"]).T
            a.errorbar(W, v, yerr=[v-lo, hi-v], fmt="none", ecolor=sty["color"], capsize=2.5, lw=0.8, zorder=4)
            v = v[0] if isinstance(v[0], list) else v; p = [(g, q) for g, q in zip(W, v) if q]
            a.plot(*zip(*[(g, p[0][1] / (g if s == "strong" else 1)) for g in W]), color=INK2, lw=0.8, ls=":", zorder=2); a.plot(*zip(*p), zorder=3, **{**sty, "label": sty["label"].replace("Spica, c", "C")})
        tidy(a); logticks(a, "x", W); a.set_xlim(0.85, 19); a.set_xlabel("GPUs"); a.set_title(t, pad=3)
    logticks(ax[0], "y", [0.1, 1, 10]); ax[0].set_ylim(0.035, 30); ax[0].set_ylabel("Time per call (s)"); h, l = ax[0].get_legend_handles_labels(); h.append(Line2D([], [], color=INK2, ls=":", lw=0.9)); l.append("Ideal")
    fig.legend(h, l, frameon=False, loc="upper center", ncol=4, columnspacing=0.6, handletextpad=0.25, handlelength=1.4, bbox_to_anchor=(0.52, 1.02), fontsize=6.9)
    fig.subplots_adjust(left=0.125, right=0.99, top=0.80, bottom=0.21); save(fig, "fig_scaling")

def certall():
    """supplement: all 40 ratios, light to dark blue on a log scale"""
    from matplotlib.colors import LogNorm, LinearSegmentedColormap
    C = FV["certified"]; N = {"sift": "SIFT1M", "deep10m": "Deep 10M", "deep50m": "Deep 50M", "big10m": "BIGANN 10M", "big50m": "BIGANN 50M"}; Ks = ["1", "10", "100", "1000"]; keys = list(C["CertEx"])
    cm = LinearSegmentedColormap.from_list("g", ["#EFF3FF", "#C6DBEF", "#9ECAE1", "#6BAED6", "#3182BD", "#08519C"]); no = LogNorm(1, max(v for m in C.values() for r in m.values() for v in r.values()))
    fig, ax = plt.subplots(1, 2, figsize=(COL, 2.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, (n, m) in zip(ax, C.items()):
        M = np.array([[m[k][K] for K in Ks] for k in keys]); a.imshow(M, cmap=cm, norm=no, aspect="auto")
        for i in range(10):
            for j in range(4): a.text(j, i, f"{M[i, j]:.2f}" if M[i, j] < 9.995 else f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if no(M[i, j]) > 0.62 else INK)
        a.set_xticks(range(4)); a.set_xticklabels(Ks); a.set_title("over " + n, pad=3); a.set_xlabel("$K$"); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]
        a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, 10), minor=True); a.grid(which="minor", color="white", lw=1.2); a.tick_params(which="minor", length=0)
    ax[0].set_yticks(range(10)); ax[0].set_yticklabels([N[k.rsplit("_", 1)[0]] + (", 512" if k.endswith("q512") else ", $10^4$") for k in keys])
    fig.subplots_adjust(left=0.30, right=0.99, top=0.93, bottom=0.125); save(fig, "fig_certified_all")

ALL = dict(tradeoff=tradeoff, cut=cut, breadth=breadth, byk=byk, certified=certified, phases=phases, loss=loss, model=model, scaling=scaling, certall=certall)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/figures"))
    parser.add_argument("--diagrams", action="store_true", help="also compile the four TikZ diagrams with Tectonic")
    args = parser.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    for fn in ALL.values():
        fn()
    if args.diagrams:
        for source in sorted((HERE/"diagrams").glob("*.tex")):
            subprocess.run(["tectonic","-X","compile",str(source),"--outdir",str(OUT)],check=True)
