"""Single-node GPU failure recovery. Stop only child workers created by this program."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import elastic_worker  # noqa: E402




def sha(D, I):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(D, np.float32).tobytes()); h.update(np.ascontiguousarray(I, np.int64).tobytes())
    return h.hexdigest()


def merge(parts, k):
    """parts: {r0: (D, I)} from disjoint pieces; (score desc, id asc) top k"""
    keys = sorted(parts)
    D = np.concatenate([parts[r][0] for r in keys], 1)
    I = np.concatenate([parts[r][1] for r in keys], 1)
    pos = np.argsort(-D, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(D, pos, 1), np.take_along_axis(I, pos, 1)


class Pool:
    def __init__(self, gpus, a):
        self.a = a
        ctx = mp.get_context("spawn")
        self.w = {}
        for g in gpus:
            pa, pb = ctx.Pipe()
            p = ctx.Process(target=elastic_worker.run, args=(pb, g, "canonical", a.base, a.queries, a.nq),
                            daemon=True)
            p.start()
            self.w[g] = {"p": p, "c": pa, "pieces": []}
        self.info = {}
        for g, w in self.w.items():
            tag, inf = w["c"].recv()
            assert tag == "ready", (g, tag, inf)
            self.info[g] = inf

    def ask(self, g, msg):
        self.w[g]["c"].send(msg)

    def get(self, g):
        tag, v = self.w[g]["c"].recv()
        if tag != "ok":
            raise RuntimeError(f"worker {g}: {v}")
        return v

    def add(self, plan):                         # plan: {g: [(r0, r1), ...]}
        t0 = time.perf_counter()
        for g, pcs in plan.items():
            self.ask(g, ("add", pcs))
        out = {g: self.get(g) for g in plan}
        for g, pcs in plan.items():
            self.w[g]["pieces"] += pcs
        return time.perf_counter() - t0, out

    def call(self, k, kill=(), kill_after=0.005):
        """one search call; kill: workers to SIGKILL after the request is sent. -> (D, I, rec)"""
        rec = {}
        t0 = time.perf_counter()
        live = list(self.w)
        for g in live:
            self.ask(g, ("search", k, None))
        if kill:
            time.sleep(kill_after)
            tk = time.perf_counter()
            for g in kill:
                self.w[g]["p"].kill()
            rec["killed"] = list(kill)
        parts, dead = {}, []
        for g in live:
            try:
                v = self.get(g)
                parts.update(v["res"])
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                dead.append(g)
        if dead:
            td = time.perf_counter()
            rec["dead"] = dead
            rec["detect_s"] = td - tk
            lost = sorted(p for g in dead for p in self.w[g]["pieces"])
            for g in dead:
                self.w[g]["p"].join(5)
                del self.w[g]
            surv = sorted(self.w)
            rec["strategy"] = self.a.strategy
            if self.a.strategy == "coalesce":       # every survivor ends with ONE contiguous range (neighbours absorb)
                own = {g: self.w[g]["pieces"] for g in surv}
                plan = coalesce(own, lost, self.a.tc, self.a.n)
                for g in surv:
                    self.ask(g, ("reset",))
                for g in surv:
                    self.get(g)
                    self.w[g]["pieces"] = []
                parts = {}
            else:
                plan = rehome(lost, surv, self.a.tc, self.a.n)
            rec["rehome"] = {str(g): pcs for g, pcs in plan.items()}
            tb, binfo = self.add(plan)
            rec["rebuild_s"] = tb
            rec["rebuild_detail"] = {str(g): v for g, v in binfo.items()}
            ts = time.perf_counter()
            for g, pcs in plan.items():
                self.ask(g, ("search", k, [p[0] for p in pcs]))
            for g in plan:
                parts.update(self.get(g)["res"])
            rec["rehomed_search_s"] = time.perf_counter() - ts
        tm = time.perf_counter()
        D, I = merge(parts, k)
        rec["merge_s"] = time.perf_counter() - tm
        rec["total_s"] = time.perf_counter() - t0
        if dead:
            rec["recovery_s"] = time.perf_counter() - tk
        rec["pieces"] = len(parts)
        return D, I, rec

    def close(self):
        for g, w in list(self.w.items()):
            try:
                w["c"].send(("quit",))
            except Exception:  # noqa: BLE001
                pass
        for g, w in list(self.w.items()):
            w["p"].join(30)
            if w["p"].is_alive():
                w["p"].kill()
        self.w = {}


def split_tiles(t0, t1, parts):
    """split tiles [t0, t1) into `parts` contiguous runs as equal as possible"""
    n = t1 - t0
    cut = [t0 + (n * i) // parts for i in range(parts + 1)]
    return [(cut[i], cut[i + 1]) for i in range(parts) if cut[i + 1] > cut[i]]


def rehome(lost, surv, tc, n):
    """lost row pieces -> {survivor: [(r0, r1), ...]}: every lost piece split along tile boundaries over all survivors"""
    plan = {g: [] for g in surv}
    for (r0, r1) in lost:
        t0, t1 = r0 // tc, -(-r1 // tc)
        for i, (a, b) in enumerate(split_tiles(t0, t1, len(surv))):
            plan[surv[i % len(surv)]].append((a * tc, min(n, b * tc)))
    return {g: p for g, p in plan.items() if p}


def coalesce(own, lost, tc, n):
    """own: {survivor: [(r0, r1)]} (one contiguous range each), lost: lost row pieces. Each lost run of tiles between
    two survivors is split in half along a tile boundary (left survivor extends right, right one extends left); a run
    at either end goes whole to its one neighbour. -> {survivor: [(r0', r1')]} covering [0, n)."""
    rng = {g: [p[0][0] // tc, -(-p[-1][1] // tc)] for g, p in own.items()}
    order = sorted(rng, key=lambda g: rng[g][0])
    nT = -(-n // tc)
    if rng[order[0]][0] > 0:
        rng[order[0]][0] = 0
    if rng[order[-1]][1] < nT:
        rng[order[-1]][1] = nT
    for a, b in zip(order, order[1:]):
        gap0, gap1 = rng[a][1], rng[b][0]
        if gap1 > gap0:
            mid = gap0 + (gap1 - gap0 + 1) // 2
            rng[a][1] = mid; rng[b][0] = mid
    return {g: [(rng[g][0] * tc, min(n, rng[g][1] * tc))] for g in order}


def equal_plan(gpus, tc, n):
    nT = -(-n // tc)
    return {g: [(a * tc, min(n, b * tc))] for g, (a, b) in zip(gpus, split_tiles(0, nT, len(gpus)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--inject-worker-loss", action="store_true", required=True,
                    help="Terminate selected child processes of this test during a search")
    ap.add_argument("--n", type=int, default=100_000_000)
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--ks", default="10,100")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--lose", default="1,2", help="numbers of workers lost, one fresh run each")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pre", type=int, default=2)
    ap.add_argument("--post", type=int, default=3)
    ap.add_argument("--ref1", type=int, default=1)
    ap.add_argument("--strategy", default="rehome", choices=["rehome", "coalesce"],
                    help="rehome: lost tiles become extra pieces on the survivors, only they are searched for the "
                         "in-flight call; coalesce: every survivor rebuilds one contiguous range, the call is repeated")
    ap.add_argument("--tc", type=int, default=262144, help="FAISS column tile of the H200 at d=96 (tile_cols_for)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gpus = [int(x) for x in a.gpus.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    G = len(gpus)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or G < 2 or len(set(gpus)) != G or min(gpus)<0 or max(gpus)>=len(visible.split(",")):
        ap.error("Specify distinct local indices into CUDA_VISIBLE_DEVICES for allocated GPUs")
    if not all(0 < int(n) < G for n in a.lose.split(",")):
        ap.error("Leave at least one worker alive")
    if os.path.exists(a.out):
        ap.error("Select a fresh output path")
    R = {"strategy": a.strategy, "n": a.n, "nq": a.nq, "gpus": G, "runs": {}}

    def save():
        json.dump(R, open(a.out + ".tmp", "w"), indent=1, default=str); os.replace(a.out + ".tmp", a.out)

    def log(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    ref = {}
    if a.ref1:
        P = Pool(gpus[:1], a)
        tb, _ = P.add(equal_plan(gpus[:1], a.tc, a.n))
        run = {"build_s": tb, "info": P.info, "k": {}}
        for k in ks:
            P.call(k)                                   # warm (lazy copies, calibration)
            D, I, rec = P.call(k)
            ref[("1", k)] = sha(D, I)
            run["k"][str(k)] = {"sha": ref[("1", k)], "call": rec}
            log(f"ref1 k={k} {rec['total_s']:.3f}s sha {ref[('1', k)][:16]}")
        P.close(); R["runs"]["ref1"] = run; save()

    P = Pool(gpus, a)
    tb, binfo = P.add(equal_plan(gpus, a.tc, a.n))
    run = {"build_s": tb, "build": {str(g): v for g, v in binfo.items()}, "info": P.info, "k": {}}
    for k in ks:
        for _ in range(a.warm):
            P.call(k)
        shas, ts = [], []
        for _ in range(a.reps):
            D, I, rec = P.call(k)
            shas.append(sha(D, I)); ts.append(rec["total_s"])
        ref[("G", k)] = shas[0]
        run["k"][str(k)] = {"shas_unique": sorted(set(shas)), "times_s": ts, "median_s": float(np.median(ts)),
                            "eq_ref1": (shas[0] == ref.get(("1", k))) if a.ref1 else None}
        log(f"refG G={G} k={k} median {np.median(ts):.3f}s unique {len(set(shas))} eq_ref1 {run['k'][str(k)]['eq_ref1']}")
    P.close(); R["runs"][f"refG{G}"] = run; save()

    for L in [int(x) for x in a.lose.split(",") if x]:
        for k in ks:
            P = Pool(gpus, a)
            tb, _ = P.add(equal_plan(gpus, a.tc, a.n))
            victims = gpus[1:1 + L] if L < G else None          # keep the first worker; lose the next L
            assert victims, "must keep at least one worker"
            for _ in range(a.warm):
                P.call(k)
            pre = []
            for _ in range(a.pre):
                D, I, rec = P.call(k); pre.append((sha(D, I), rec["total_s"]))
            D, I, frec = P.call(k, kill=victims)
            if sorted(frec.get("dead", [])) != sorted(victims):
                P.close()
                raise RuntimeError("The intended loss did not occur during the call")
            fsha = sha(D, I)
            post = []
            for _ in range(a.post):
                D, I, rec = P.call(k); post.append((sha(D, I), rec["total_s"]))
            allsha = [s for s, _ in pre] + [fsha] + [s for s, _ in post]
            ok = all(s == ref[("G", k)] for s in allsha) and (not a.ref1 or ref[("G", k)] == ref[("1", k)])
            R["runs"][f"lose{L}_k{k}" + ("" if a.strategy == "rehome" else "_" + a.strategy)] = {"victims": victims, "survivors": sorted(P.w), "pre": pre, "fail_call": frec,
                                         "fail_sha": fsha, "post": post, "all_identical_to_ref": ok,
                                         "post_median_s": float(np.median([t for _, t in post]))}
            log(f"lose {L} k={k}: identical {ok}; recovery {frec.get('recovery_s', float('nan')):.2f}s "
                f"(detect {frec.get('detect_s', 0):.3f}, rebuild {frec.get('rebuild_s', 0):.2f}, "
                f"rehomed search {frec.get('rehomed_search_s', 0):.3f}); post median {np.median([t for _, t in post]):.3f}s")
            P.close(); save()
    R["done"] = True
    R["passed"] = (all(len(v["shas_unique"]) == 1 for v in run["k"].values())
                   and all(v["all_identical_to_ref"] for k,v in R["runs"].items() if k.startswith("lose")))
    save()
    if not R["passed"]:
        raise SystemExit("At least one answer differed from the reference")
    log("elastic_canon done")


if __name__ == "__main__":
    main()
