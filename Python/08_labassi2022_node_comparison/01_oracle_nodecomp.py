# -*- coding: utf-8 -*-
"""
01_oracle_nodecomp.py - stage 0 of learning node comparison (Labassi et al. 2022): performance of the imitation target
(diving oracle).

Sec. 4.3 of the paper: ORACLE-NODECOMP(n1, n2) = n1 if x* in n1, n2 if x* in n2, else ESTIMATE-NODECOMP (best estimate).
Evaluation (Sec. 5.4): NODESELECT = top node under the comparison (plain highest-rank), **switch to ESTIMATE after two
feasible solutions**.
Sec. 5.5: "if the oracle does not beat the baseline, imitation can hardly help" -> measure the oracle before training.
Configurations (base setting x node comparison)
  base: default (SCIP defaults) / root1nc (Zhang setting + no cuts, strongest SCIP baseline)
  comparison: scip       - SCIP default node selection (+ default comparison)     (SCIP in Table 2 of the paper)
              estimate   - plain highest-rank + best-estimate comparison          (ESTIMATE in the paper)
              oracle2    - plain highest-rank + oracle comparison, ESTIMATE after two solutions (evaluation of the paper)
              oraclefull - plain highest-rank + oracle comparison throughout
x*: y_opt of 07_khalil2022_mip_gnn/labels/train/<instance>.npz (Gurobi optimum; for Gap-C the best solution of a 900 s
    pool search - approximate).
"A node contains x*" = every y branching on the path from the root agrees with y* (x is continuous, never branched on).
Metrics: SGM time (shift 10), SGM nodes (shift 1, as in the paper), primal integral, time to first/best solution,
         solved per class.
Instances: first --per-class per class of generated Gap train by seed (the same 30 as stage 0 of Khalil)
Output: results/oracle_<tag>.csv (+ _scored.csv)
Usage
  python 01_oracle_nodecomp.py --smoke
  python 01_oracle_nodecomp.py --per-class 10 --jobs 12
The ESTIMATE comparison and the oracle (oracle2) are also available on the original Gap set as the suffixes _est and _lo
of 01_exact_baselines/03_run_exact.py.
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

LAB = paths.step("khalil", "labels", "train")
OUT = os.path.join(HERE, "results")
CONFIGS = [(b, c) for b in ("default", "root1nc") for c in ("scip", "estimate", "oracle2", "oraclefull")]


def _import(name):
    import pyscipopt
    try:
        return getattr(pyscipopt, name)
    except AttributeError:
        import pyscipopt.scip as s
        return getattr(s, name)


def col_index(var):
    m = re.search(r"(\d+)$", var.name)
    return int(m.group(1)) if m else -1


def make_nodesel(mode, ystar, m, switch_after=2):
    """mode: estimate / oracle2 / oraclefull"""
    Nodesel = _import("Nodesel")

    class Comp(Nodesel):
        def __init__(self):
            self.memo = {}
            self.calls = 0
            self.oracle_decisions = 0

        def contains(self, node):
            """True if every y branching on the path root -> node agrees with y*."""
            if node is None:
                return True
            key = node.getNumber()
            if key in self.memo:
                return self.memo[key]
            ok = self.contains(node.getParent()) if node.getDepth() > 0 else True
            if ok:
                pb = node.getParentBranchings()
                if pb:
                    for v, bnd, btype in zip(*pb):
                        j = col_index(v) - m
                        if 0 <= j < len(ystar) and round(bnd) != ystar[j]:
                            ok = False
                            break
            self.memo[key] = ok
            return ok

        def nodeselect(self):
            self.calls += 1
            return {"selnode": self.model.getBestNode()}

        def nodecomp(self, n1, n2):
            use_oracle = mode == "oraclefull" or (mode == "oracle2" and self.model.getNSolsFound() < switch_after)
            if use_oracle:
                c1, c2 = self.contains(n1), self.contains(n2)
                if c1 != c2:
                    self.oracle_decisions += 1
                    return -1 if c1 else 1
            e1, e2 = n1.getEstimate(), n2.getEstimate()     # ESTIMATE: smaller estimate first (minimisation)
            if e1 < e2:
                return -1
            if e1 > e2:
                return 1
            l1, l2 = n1.getLowerbound(), n2.getLowerbound()
            return -1 if l1 < l2 else (1 if l1 > l2 else 0)

    return Comp()


def make_traj():
    Eventhdlr, SCIP_EVENTTYPE = _import("Eventhdlr"), _import("SCIP_EVENTTYPE")

    class Traj(Eventhdlr):
        def __init__(self):
            self.pts = []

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


def run_one(task):
    base, comp, file, p, tl = task
    from pmp_io import load_pmp
    from pilot_exact import pmp_matrix
    name = os.path.basename(file).replace(".pmp.gz", "")
    cname = f"{base}_{comp}"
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
        sel = None
        if comp != "scip":
            ystar = np.load(os.path.join(LAB, name + ".npz"))["y_opt"].astype(int)
            sel = make_nodesel(comp, ystar, m)
            md.includeNodesel(sel, "l2cn", "Labassi node comparison", 1000000, 1000000)
        tr = make_traj()
        md.includeEventhdlr(tr, "traj", "primal trajectory")
        t = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t
        return dict(config=cname, inst=name, cls=name[3].upper(), status=md.getStatus(), time=sec,
                    nodes=md.getNNodes(), obj=md.getObjVal() if md.getNSols() else np.nan,
                    oracle_decisions=sel.oracle_decisions if sel else 0,
                    traj=";".join(f"{a:.3f}:{b:.6g}" for a, b in tr.pts), tl=tl, error="")
    except Exception as e:  # noqa
        import traceback
        return dict(config=cname, inst=name, cls=name[3].upper(), status="error", time=np.nan, nodes=np.nan,
                    obj=np.nan, oracle_decisions=0, traj="", tl=tl, error=traceback.format_exc()[-400:])


def primal_integral(traj, end, zref):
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
    log = os.path.join(OUT, "oracle_smoke.csv" if a.smoke else "oracle_main.csv")
    if a.smoke and os.path.exists(log):
        os.remove(log)
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    K = idx[idx.split == "train"].sort_values("seed").groupby("cls").head(a.per_class)
    miss = [r.file for r in K.itertuples()
            if not os.path.exists(os.path.join(LAB, os.path.basename(r.file).replace(".pmp.gz", ".npz")))]
    if miss:
        print(f"!! {len(miss)} instances without optimal-solution labels - run 07_khalil2022_mip_gnn/01_make_labels.py first")
        return
    done = set()
    if os.path.exists(log):
        L0 = pd.read_csv(log)
        L0 = L0[L0.status != "error"]
        done = set(zip(L0.config, L0.inst))
    tasks = [(b, c, r.file, int(r.p), a.tl) for b, c in CONFIGS for r in K.itertuples()
             if (f"{b}_{c}", os.path.basename(r.file).replace(".pmp.gz", "")) not in done]
    tasks.sort(key=lambda t: os.path.basename(t[2])[3] != "c")
    print(f"{len(CONFIGS)} configurations x {len(K)} instances -> {len(tasks)} runs ({len(done)} done skipped), "
          f"TL {a.tl:.0f} s, {a.jobs} parallel", flush=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if a.smoke or k % 20 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']:18s} {r['inst']} {r['status']} "
                      f"{r['time']:.1f} s nodes {r['nodes']} oracle decisions {r['oracle_decisions']} {r['error']}", flush=True)

    L = pd.read_csv(log)
    L = L[L.status != "error"].drop_duplicates(["config", "inst"], keep="last").copy()
    ok = L.status.isin(["optimal", "gaplimit"])
    zref = L.groupby("inst")["obj"].min()
    L["end"] = np.where(ok, L.time, L.tl)
    L["pi"] = [primal_integral(r.traj, r.end, zref[r.inst]) for r in L.itertuples()]
    L["t_opt"] = [next((float(s.split(":")[0]) for s in str(r.traj).split(";")
                        if ":" in s and float(s.split(":")[1]) <= zref[r.inst] + 0.5), np.nan) for r in L.itertuples()]
    L["t_first"] = [next((float(s.split(":")[0]) for s in str(r.traj).split(";") if ":" in s), np.nan)
                    for r in L.itertuples()]
    sg = lambda x, sh: float(np.exp(np.mean(np.log(np.asarray(x, float) + sh))) - sh)
    rows = []
    for b in ("default", "root1nc"):
        B = L[L.config == f"{b}_scip"].set_index("inst")
        for c in ("scip", "estimate", "oracle2", "oraclefull"):
            G = L[L.config == f"{b}_{c}"].set_index("inst")
            j = G.index.intersection(B.index)
            okc = ok & (L.config == f"{b}_{c}")
            rows.append(dict(base=b, comp=c, solved=int(okc.sum()),
                             solved_ABC="/".join(str(int((okc & (L.cls == k)).sum())) for k in "ABC"),
                             sgm_time=sg(G.loc[j, "end"], 10), sgm_nodes=sg(G.loc[j, "nodes"], 1),
                             time_ratio_med=float((G.loc[j, "end"] / B.loc[j, "end"]).median()),
                             nodes_ratio_med=float((G.loc[j, "nodes"] / B.loc[j, "nodes"]).median()),
                             sgm_pi=sg(G.loc[j, "pi"], 1), med_t_first=float(G.loc[j, "t_first"].median()),
                             med_t_opt=float(G.loc[j, "t_opt"].median())))
    T = pd.DataFrame(rows)
    L.to_csv(log.replace(".csv", "_scored.csv"), index=False)
    print("\n[node comparison - per base setting, vs 'scip' (SCIP default node selection) of the same batch]")
    print(T.round(3).to_string(index=False))
    print("  sgm_time shift 10 (unsolved = TL), sgm_nodes shift 1, sgm_pi shift 1; t_first/t_opt: median time to the first/best solution")
    print("=== done ===")


if __name__ == "__main__":
    main()
