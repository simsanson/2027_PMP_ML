# -*- coding: utf-8 -*-
"""
02_tune_gurobi.py - parameter search for the "Gurobi tuned" baseline.

Principle: the evaluation instances (the 467 experiments of index_runs.csv) are never used -> no information leak.
Tuning instances (34 in total)
  - generated Gap: 6 per class from <data>/gap_train/valid (A/B/C, n=100)                     18
  - random Euclidean: coordinates U{0..10000}^2, EUC_2D (nint), n=300 p in {5,10,30,100},
                      n=600 p in {5,10,60,200}, two instance seeds                              16
Method (the pip build of gurobipy has no multi-model grbtune, so the search is done here)
  phase 1: default + N random settings (default 40) on every tuning instance (Seed 0)
  phase 2: the top K of phase 1 (default 5) and default again with Seed 1 and 2 -> lowest 3-seed SGM wins
  criterion: SGM of solve time (shift 10 s, unsolved = TL), ties broken by number solved
  common: Threads=1, MIPGap 0, MIPGapAbs 0.999 (same stopping rule as the main runs), TL 600 s per instance
Output
  results/tune/tune_log.csv
  results/tune/tune_configs.csv (parameters per setting and phase-1/2 SGM)
  tuned_params.prm               (read by 03_run_exact.py --methods gurobi_tuned; empty if default wins)
Usage
  python 02_tune_gurobi.py --smoke              # 2 settings x 4 instances, functional check (~2 min)
  python 02_tune_gurobi.py --jobs 12            # full tuning (several hours)
  an interrupted run resumes: finished rows of tune_log.csv are skipped
Tuning per instance family: re-uses the same tune_log.csv, ranks and re-evaluates on that family only
  python 02_tune_gurobi.py --family gap --jobs 12   -> tuned_params_gap.prm (used for the original Gap set)
  python 02_tune_gurobi.py --family euc --jobs 12   -> tuned_params_euc.prm (ORLIB / TSPLIB / WORLDTSP)
"""
import argparse
import glob
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
GEN = paths.GEN
OUT = os.path.join(HERE, "results", "tune")
LOG = os.path.join(OUT, "tune_log.csv")
CFG = os.path.join(OUT, "tune_configs.csv")
PRM = os.path.join(HERE, "tuned_params.prm")

# search space (-1 = Gurobi automatic)
SPACE = {
    "MIPFocus": [0, 1, 2, 3],
    "Cuts": [-1, 0, 1, 2, 3],
    "Presolve": [-1, 0, 1, 2],
    "Heuristics": [0.0, 0.025, 0.05, 0.2],
    "Method": [-1, 0, 1, 2],
    "NodeMethod": [-1, 0, 1, 2],
    "Symmetry": [-1, 0, 2],
    "VarBranch": [-1, 0, 1, 2, 3],
    "PreDual": [-1, 0, 1],
}
DEFAULT = {"MIPFocus": 0, "Cuts": -1, "Presolve": -1, "Heuristics": 0.05, "Method": -1,
           "NodeMethod": -1, "Symmetry": -1, "VarBranch": -1, "PreDual": -1}


def make_configs(n_rand, seed=2027):
    rng = random.Random(seed)
    cfgs, seen = [dict(DEFAULT)], {tuple(DEFAULT.values())}
    while len(cfgs) < n_rand + 1:
        c = {k: rng.choice(v) for k, v in SPACE.items()}
        if tuple(c.values()) not in seen:
            seen.add(tuple(c.values()))
            cfgs.append(c)
    return cfgs


def tuning_instances(smoke=False):
    """List of (name, recipe). The instances themselves are built inside the worker."""
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    out = []
    for cls in ("A", "B", "C"):
        v = idx[(idx.split == "valid") & (idx.cls == cls)].sort_values("seed").head(2 if smoke else 6)
        out += [(f"gen{cls.lower()}_{int(r.seed)}", ("gap", r.file, int(r.p))) for r in v.itertuples()]
    if smoke:
        return out[:2] + [("euc300_s0_p10", ("euc", 300, 10, 0)), ("euc300_s0_p30", ("euc", 300, 30, 0))]
    for n, ps in ((300, (5, 10, 30, 100)), (600, (5, 10, 60, 200))):
        for s in (0, 1):
            out += [(f"euc{n}_s{s}_p{p}", ("euc", n, p, s)) for p in ps]
    return out


def build_inst(spec):
    from pmp_io import load_pmp, tsplib_dist
    if spec[0] == "gap":
        inst = load_pmp(os.path.join(GEN, spec[1]))
        return inst, spec[2]
    _, n, p, s = spec
    rng = np.random.default_rng(900000 + 1000 * n + s)        # range disjoint from training/evaluation seeds
    xy = rng.integers(0, 10001, size=(n, 2)).astype(float)
    return dict(type="COORD", n=n, dist=tsplib_dist(xy, "EUC_2D")), p


def solve_one(task):
    """(cid, cfg, seed, name, spec, tl) -> result dict. Runs in a child process."""
    cid, cfg, seed, name, spec, tl = task
    import gurobipy as gp
    from pilot_exact import pmp_matrix
    try:
        inst, p = build_inst(spec)
        n, m, A, lo, hi, c = pmp_matrix(inst, p)
        md = gp.Model()
        for k, v in dict(OutputFlag=0, Threads=1, TimeLimit=tl, Seed=seed, MIPGap=0.0, MIPGapAbs=0.999).items():
            md.setParam(k, v)
        for k, v in cfg.items():
            md.setParam(k, v)
        x = md.addMVar(m + n, lb=0.0, ub=1.0, vtype=np.array(["C"] * m + ["B"] * n))
        md.addMConstr(A, x, np.array(["="] * n + ["<"] * m + ["="]), np.concatenate([np.ones(n), np.zeros(m), [p]]))
        x.Obj = c
        t0 = time.perf_counter()
        md.optimize()
        wall = time.perf_counter() - t0
        st = md.Status
        ok = st == 2
        res = dict(status=st, time=wall if ok else tl, obj=md.ObjVal if md.SolCount else np.nan,
                   bound=md.ObjBound, nodes=md.NodeCount)
        md.dispose()
    except Exception as e:  # noqa
        res = dict(status="error", time=tl, obj=np.nan, bound=np.nan, nodes=np.nan, error=str(e)[:200])
    res.update(config=cid, seed=seed, inst=name)
    return res


def sgm(x, shift=10.0):
    x = np.asarray(x, float)
    return float(np.exp(np.mean(np.log(x + shift))) - shift)


def run_tasks(tasks, jobs, done):
    todo = [t for t in tasks if (t[0], t[2], t[3]) not in done]
    print(f"  running {len(todo)} (skipping {len(tasks) - len(todo)} finished), {jobs} parallel", flush=True)
    if not todo:
        return
    os.makedirs(OUT, exist_ok=True)
    with Pool(jobs, maxtasksperchild=20) as pool:
        for k, r in enumerate(pool.imap_unordered(solve_one, todo), 1):
            pd.DataFrame([r]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
            if k % 20 == 0 or k == len(todo):
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rand", type=int, default=40)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--tl", type=float, default=600)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--family", choices=["all", "gap", "euc"], default="all")
    a = ap.parse_args()
    global LOG, CFG, PRM
    if a.family != "all":
        CFG = os.path.join(OUT, f"tune_configs_{a.family}.csv")
        PRM = os.path.join(HERE, f"tuned_params_{a.family}.prm")
    if a.smoke:
        a.n_rand, a.top, a.tl = 1, 1, 60
        LOG, CFG, PRM = (os.path.join(OUT, "smoke_log.csv"), os.path.join(OUT, "smoke_configs.csv"),
                         os.path.join(OUT, "smoke_params.prm"))
        if os.path.exists(LOG):
            os.remove(LOG)

    cfgs = make_configs(a.n_rand)
    insts = tuning_instances(a.smoke)
    if a.family != "all":
        insts = [t for t in insts if (t[0].startswith("euc") == (a.family == "euc"))]
    names = {nm for nm, _ in insts}
    print(f"{len(insts)} tuning instances, {len(cfgs)} settings (0 = default), TL {a.tl:.0f} s", flush=True)
    done = set()
    if os.path.exists(LOG):
        L = pd.read_csv(LOG)
        done = set(zip(L.config, L.seed, L.inst))

    # phase 1
    print("phase 1: all settings x seed 0", flush=True)
    run_tasks([(cid, c, 0, nm, sp, a.tl) for cid, c in enumerate(cfgs) for nm, sp in insts], a.jobs, done)
    L = pd.read_csv(LOG)
    L = L[L.inst.isin(names)]
    s1 = L[L.seed == 0].groupby("config").agg(sgm1=("time", sgm), solved1=("status", lambda s: (s.astype(str) == "2").sum()))
    top = [c for c in s1.sort_values(["sgm1", "solved1"], ascending=[True, False]).index if c != 0][:a.top]

    # phase 2
    print(f"phase 2: default + top {top} x seed 1, 2", flush=True)
    done = set(zip(L.config, L.seed, L.inst))
    run_tasks([(cid, cfgs[cid], s, nm, sp, a.tl) for cid in [0] + top for s in (1, 2) for nm, sp in insts],
              a.jobs, done)
    L = pd.read_csv(LOG)
    L = L[L.inst.isin(names)]
    s2 = L[L.config.isin([0] + top)].groupby("config").agg(
        sgm_all=("time", sgm), solved_all=("status", lambda s: (s.astype(str) == "2").sum()), runs=("time", "size"))

    C = pd.DataFrame(cfgs).rename_axis("config").join(s1).join(s2)
    C.to_csv(CFG)
    best = int(s2.sort_values(["sgm_all", "solved_all"], ascending=[True, False]).index[0])
    print(C.loc[[0] + top].to_string())
    with open(PRM, "w") as f:
        f.write(f"# tune_gurobi.py family={a.family}: config {best}, SGM(3 seeds) {s2.sgm_all[best]:.2f}s vs default {s2.sgm_all[0]:.2f}s\n")
        for k, v in cfgs[best].items():
            if v != DEFAULT[k]:
                f.write(f"{k} {v}\n")
    print(f"=== selected: config {best} (SGM vs default {s2.sgm_all[0]:.2f} -> {s2.sgm_all[best]:.2f} s) -> {PRM} ===")


if __name__ == "__main__":
    main()
