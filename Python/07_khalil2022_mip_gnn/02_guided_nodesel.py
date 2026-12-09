# -*- coding: utf-8 -*-
"""
02_guided_nodesel.py - Khalil et al. (2022) MIP-GNN bias-guided node selection, stage 0: upper bound with the oracle bias.

Node selection of the paper (guided node selection):
  score(p_i) = 1 - |p_i - round(p_i)|  (0.5-1)
  node-score(N) = sum over branched variables i of [ score(p_i) if x_i^N = round(p_i), else 1 - score(p_i) ]
  the open node with the highest node-score is selected; every 100 nodes the best-bound node is selected instead
  (progress of the dual bound).
Stage 0: before training a GNN, the "perfect prediction" = the true bias (01_make_labels.py, Gurobi pool) gives the bound.
  bias source: none (SCIP default node selection), oracle (true bias), lp (y values of the root LP - learning-free)
  base setting: default (SCIP defaults) / root1nc (Zhang setting + no cuts = strongest SCIP baseline)
Implementation: PySCIPOpt Nodesel plug-in. nodecomp = node-score comparison (ties by lower bound),
  nodeselect = getBestNode() (getBestboundNode() every 100th call). The node-score accumulates the parent score and the
  contribution of the last branching (memoised by node number).
Metrics: time, nodes, primal integral (Berthold; z* = best solution of all runs on the instance), time to the best solution.
Instances: first --per-class per class of generated Gap train by seed (same as 01_make_labels.py --per-class)
Output: results/nodesel_<tag>.csv (+ _scored.csv)
Usage
  python 02_guided_nodesel.py --smoke
  python 02_guided_nodesel.py --per-class 10 --jobs 12
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN, base_params, build_scip  # noqa: E402

LAB = os.path.join(HERE, "labels")
OUT = os.path.join(HERE, "results")
R_MIN = -1.5
CONFIGS = [(b, s) for b in ("default", "root1nc") for s in ("none", "oracle", "lp")]


def _import(name):
    import pyscipopt
    try:
        return getattr(pyscipopt, name)
    except AttributeError:
        import pyscipopt.scip as s
        return getattr(s, name)


def col_index(var):
    """MPS column name (c<k>, after transformation t_c<k>) -> column number."""
    m = re.search(r"(\d+)$", var.name)
    return int(m.group(1)) if m else -1


def make_nodesel(bias, m, every=100):
    """bias: length n (bias of y); column of y_j = m + j."""
    Nodesel = _import("Nodesel")
    sc = 1.0 - np.abs(bias - np.round(bias))
    rb = np.round(bias)

    class Guided(Nodesel):
        def __init__(self):
            self.memo = {}
            self.calls = 0
            self.mapped = 0
            self.unmapped = 0

        def node_score(self, node):
            if node is None:
                return 0.0
            key = node.getNumber()
            if key in self.memo:
                return self.memo[key]
            s = self.node_score(node.getParent()) if node.getDepth() > 0 else 0.0
            pb = node.getParentBranchings()
            if pb:
                for v, bnd, btype in zip(*pb):
                    j = col_index(v) - m
                    if 0 <= j < len(bias):
                        val = round(bnd)            # y >= 1 (lower) -> 1, y <= 0 (upper) -> 0
                        s += sc[j] if val == rb[j] else 1.0 - sc[j]
                        self.mapped += 1
                    else:
                        self.unmapped += 1
            self.memo[key] = s
            return s

        def nodeselect(self):
            self.calls += 1
            if self.calls % every == 0:
                return {"selnode": self.model.getBestboundNode()}
            return {"selnode": self.model.getBestNode()}

        def nodecomp(self, n1, n2):
            s1, s2 = self.node_score(n1), self.node_score(n2)
            if abs(s1 - s2) > 1e-9:
                return -1 if s1 > s2 else 1
            l1, l2 = n1.getLowerbound(), n2.getLowerbound()
            return -1 if l1 < l2 else (1 if l1 > l2 else 0)

    return Guided()


def make_traj():
    Eventhdlr, SCIP_EVENTTYPE = _import("Eventhdlr"), _import("SCIP_EVENTTYPE")

    class Traj(Eventhdlr):
        def __init__(self):
            self.pts = []

        # at BESTSOLFOUND getPrimalbound() may not be updated yet (1e+20)
        # -> also read at NODESOLVED, as in 03_run_exact.py, and record only changes
        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
            self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)

        def eventexit(self):
            self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
            self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED, self)

        def eventexec(self, event):
            z = self.model.getPrimalbound()
            if abs(z) < 1e19 and (not self.pts or z < self.pts[-1][1] - 1e-9):
                self.pts.append((self.model.getSolvingTime(), z))

    return Traj()


def root_lp_bias(inst, p, m):
    """Learning-free alternative: y values of the LP relaxation (root LP solved once with HiGHS)."""
    import highspy
    from pilot_exact import highs_lp, pmp_matrix
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(highs_lp(*pmp_matrix(inst, p)))
    h.setOptionValue("solve_relaxation", True)        # ignore integrality -> LP relaxation
    h.run()
    x = np.array(h.getSolution().col_value)
    return np.clip(x[m:], 0, 1)


def run_one(task):
    base, src, file, p, tl = task
    from pmp_io import load_pmp
    from pilot_exact import pmp_matrix
    name = os.path.basename(file).replace(".pmp.gz", "")
    cname = f"{base}_{src}"
    try:
        inst = load_pmp(os.path.join(GEN, file))
        n, m = pmp_matrix(inst, p)[:2]
        md = build_scip(inst, p, tag=f"{name}_{os.getpid()}")
        base_params(md, tl, 0)
        if base == "root1nc":
            md.setParam("separating/maxroundsroot", 1)
            md.setParam("separating/maxrounds", 0)
            Cutsel, SCIP_RESULT = _import("Cutsel"), _import("SCIP_RESULT")

            class NoCuts(Cutsel):
                def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
                    return {"cuts": list(cuts), "nselectedcuts": 0, "result": SCIP_RESULT.SUCCESS}
            md.includeCutsel(NoCuts(), "nocuts", "select no cuts", 1000000)
        prep = 0.0
        sel = None
        if src != "none":
            t = time.perf_counter()
            if src == "oracle":
                bias = np.load(os.path.join(LAB, "train", name + ".npz"))["bias"].astype(float)
            else:
                bias = root_lp_bias(inst, p, m)
            prep = time.perf_counter() - t
            sel = make_nodesel(bias, m)
            md.includeNodesel(sel, "guided", "MIP-GNN guided node selection", 1000000, 1000000)
        tr = make_traj()
        md.includeEventhdlr(tr, "traj", "best solutions")
        t = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t
        return dict(config=cname, inst=name, cls=name[3].upper(), status=md.getStatus(), time=sec,
                    nodes=md.getNNodes(), obj=md.getObjVal() if md.getNSols() else np.nan, prep=prep,
                    nodesel_calls=sel.calls if sel else 0, mapped=sel.mapped if sel else 0,
                    unmapped=sel.unmapped if sel else 0, traj=";".join(f"{a:.3f}:{b:.6g}" for a, b in tr.pts),
                    tl=tl, error="")
    except Exception as e:  # noqa
        import traceback
        return dict(config=cname, inst=name, cls=name[3].upper(), status="error", time=np.nan, nodes=np.nan,
                    obj=np.nan, prep=np.nan, nodesel_calls=0, mapped=0, unmapped=0, traj="", tl=tl, error=traceback.format_exc()[-400:])


def primal_integral(traj, end, zref):
    """Berthold 2013: integral of gamma(t) dt, gamma = 1 without a solution."""
    pts = [(float(a), float(b)) for a, b in (s.split(":") for s in str(traj).split(";") if ":" in s)]
    t_prev, g_prev, I = 0.0, 1.0, 0.0
    for t, z in sorted(pts):
        t = min(t, end)
        I += g_prev * (t - t_prev)
        t_prev = t
        g_prev = 0.0 if abs(z - zref) < 1e-6 else abs(z - zref) / max(abs(z), abs(zref), 1e-9)
    return I + g_prev * max(end - t_prev, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.per_class, a.tl = 1, 120
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, "nodesel_smoke.csv" if a.smoke else "nodesel_main2.csv")   # v2: after the trajectory fix
    if a.smoke and os.path.exists(log):
        os.remove(log)
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    K = idx[idx.split == "train"].sort_values("seed").groupby("cls").head(a.per_class)
    miss = [r.file for r in K.itertuples()
            if not os.path.exists(os.path.join(LAB, "train", os.path.basename(r.file).replace(".pmp.gz", ".npz")))]
    if miss:
        print(f"!! {len(miss)} instances without bias labels - run 01_make_labels.py --split train --per-class {a.per_class} first")
        return
    done = set()
    if os.path.exists(log):
        L0 = pd.read_csv(log)
        L0 = L0[L0.status != "error"]
        done = set(zip(L0.config, L0.inst))
    tasks = [(b, s, r.file, int(r.p), a.tl) for b, s in CONFIGS for r in K.itertuples()
             if (f"{b}_{s}", os.path.basename(r.file).replace(".pmp.gz", "")) not in done]
    tasks.sort(key=lambda t: os.path.basename(t[2])[3] != "c")
    print(f"{len(CONFIGS)} configurations x {len(K)} instances -> {len(tasks)} runs ({len(done)} done skipped), "
          f"TL {a.tl:.0f} s, {a.jobs} parallel", flush=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if a.smoke or k % 15 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']:15s} {r['inst']} {r['status']} "
                      f"{r['time']:.1f} s nodes {r['nodes']} nodesel calls {r['nodesel_calls']} y branchings mapped {r['mapped']}/{r['mapped'] + r['unmapped']} {r['error']}", flush=True)

    L = pd.read_csv(log)
    L = L[L.status != "error"].drop_duplicates(["config", "inst"], keep="last").copy()
    ok = L.status.isin(["optimal", "gaplimit"])
    zref = L.groupby("inst")["obj"].min()        # (.obj is a GroupBy attribute that returns the original frame, hence ["obj"])
    L["end"] = np.where(ok, L.time, L.tl)
    L["pi"] = [primal_integral(r.traj, r.end, zref[r.inst]) for r in L.itertuples()]
    L["t_opt"] = [next((float(s.split(":")[0]) for s in str(r.traj).split(";")
                        if ":" in s and float(s.split(":")[1]) <= zref[r.inst] + 0.5), np.nan) for r in L.itertuples()]
    L["t_first"] = [next((float(s.split(":")[0]) for s in str(r.traj).split(";") if ":" in s), np.nan)
                    for r in L.itertuples()]
    rows = []
    for b in ("default", "root1nc"):
        B = L[L.config == f"{b}_none"].set_index("inst")
        for s in ("none", "oracle", "lp"):
            G = L[L.config == f"{b}_{s}"].set_index("inst")
            j = G.index.intersection(B.index)
            okj = ok[L.config == f"{b}_{s}"].values.sum()
            sg = lambda x, sh: float(np.exp(np.mean(np.log(np.asarray(x, float) + sh))) - sh)
            rows.append(dict(base=b, bias=s, solved=int(okj), runs=len(G), sgm_time=sg(G.loc[j, "end"], 10),
                             time_ratio_med=float((G.loc[j, "end"] / B.loc[j, "end"]).median()),
                             nodes_ratio_med=float((G.loc[j, "nodes"] / B.loc[j, "nodes"]).median()),
                             sgm_pi=sg(G.loc[j, "pi"], 1), mean_pi=float(G.loc[j, "pi"].mean()),
                             med_t_opt=float(G.loc[j, "t_opt"].median()), med_t_first=float(G.loc[j, "t_first"].median()),
                             solved_A=int((ok & (L.config == f"{b}_{s}") & (L.cls == "A")).sum()),
                             solved_B=int((ok & (L.config == f"{b}_{s}") & (L.cls == "B")).sum()),
                             solved_C=int((ok & (L.config == f"{b}_{s}") & (L.cls == "C")).sum())))
    T = pd.DataFrame(rows)
    L.to_csv(log.replace(".csv", "_scored.csv"), index=False)
    print("\n[bias-guided node selection - per base setting, vs 'none' (SCIP default node selection) of the same batch]")
    print(T.round(3).to_string(index=False))
    print("  sgm_time: shifted geometric mean, shift 10 (unsolved = TL), sgm_pi: primal integral shift 1, med_t_opt: median time to the best solution")
    print("=== done ===")


if __name__ == "__main__":
    main()
