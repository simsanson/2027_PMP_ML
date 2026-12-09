"""
radius_benders.py - exact reference method for large instances (radius formulation solved by Benders).

The radius formulation family (Elloumi 2010; Garcia, Labbe, Marin 2011) solved in Benders fashion
(the same structure as the two-phase Benders of Duran-Mateluna, Ales, Elloumi 2023).
    variables: y_j in {0,1} (facilities), theta_i >= 0 (assignment cost of client i)
    min sum_i theta_i   s.t.  sum_j y_j = p,   radius cut:  theta_i >= L - sum_{j: d_ij < L} (L - d_ij) y_j
                                                            (L = a distance level of client i)
  - with the radius cuts of all distance levels the LP bound equals that of the strong formulation (x_ij <= y_j)
  - only 2n variables -> solvable for n = 3,000-4,663 where the n^2-variable formulation runs out of memory
  - phase 1: y continuous, cuts added repeatedly to compute the LP bound (Kelley cutting planes)
  - phase 2: y binary; violated cuts are added as lazy constraints at every integer solution (Gurobi callback)
  - integer distances -> MIPGapAbs = 0.999 stops at a proven optimum
Purpose: reference optima/bounds for large instances (basis of the primal gap), not an ML comparison. Gurobi, 1 thread.

Run through 01_exact_baselines/01_radius_benders.py:
    python 01_radius_benders.py --selftest                 # check against the strong formulation (pmed01-05, kroA100 p10, pr1002 p10)
    python 01_radius_benders.py --run tsplib_pcb3038_p304  # one experiment
    python 01_radius_benders.py --large                    # all experiments with n >= 2,392 where the strong formulation failed (3,600 s each)
Output: 01_exact_baselines/results/radius_benders.csv
Library function used elsewhere: solve (called by 04_collect_opt.py).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
RES = paths.results("exact")
WANG = paths.WANG_SOL
COLS = ["run_id", "n", "p", "status", "obj", "bound", "lp_bound", "gap", "phase1_sec", "phase1_rounds",
        "phase2_sec", "total_sec", "cuts", "lazy_cuts", "nodes", "start_obj", "time_limit"]


# ----------------------------------------------------------------------------- cut separation (solver independent)
def sort_rows(D):
    """Facilities sorted by distance for every client: order[i] = facility indices, Ds[i] = distances."""
    order = np.argsort(D, axis=1, kind="stable").astype(np.int32)
    Ds = np.take_along_axis(D, order, axis=1)
    return order, Ds


def radius_cuts(order, Ds, ybar, thbar, tol=1e-6, rows=None):
    """Violated radius cuts at (y_bar, theta_bar). For every client i the level L is the distance of the facility at which
    the cumulative sum of y_bar (nearest first) first reaches 1 (= LP dual of the assignment subproblem). Returns [(i, L, idx, coef)]."""
    rows = np.arange(len(order)) if rows is None else rows
    yo = ybar[order[rows]]
    cum = np.cumsum(yo, axis=1)
    t = np.argmax(cum >= 1.0 - 1e-9, axis=1)
    L = Ds[rows, t]
    k = (Ds[rows] < L[:, None]).sum(1)                   # number of facilities closer than L
    out = []
    for r, i in enumerate(rows):
        kk = int(k[r])
        idx = order[i, :kk]
        coef = (L[r] - Ds[i, :kk]).astype(np.float64)
        rhs = float(L[r]) - float(coef @ ybar[idx])
        if rhs - thbar[i] > tol * max(1.0, abs(rhs)):
            out.append((int(i), float(L[r]), idx, coef))
    return out


# ----------------------------------------------------------------------------- Gurobi two-phase Benders
def solve(D, p, time_limit=3600.0, mip_start=None, threads=1, log=print, max_rounds=10000):
    import gurobipy as gp
    from gurobipy import GRB
    t_all = time.perf_counter()
    n = D.shape[0]
    order, Ds = sort_rows(np.asarray(D, dtype=np.int64))
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    y = m.addVars(n, lb=0.0, ub=1.0, name="y")
    th = m.addVars(n, lb=0.0, name="th")
    m.addConstr(gp.quicksum(y.values()) == p)
    m.setObjective(gp.quicksum(th.values()), GRB.MINIMIZE)
    ylist = [y[j] for j in range(n)]

    def add_cut(i, L, idx, coef, lazy_model=None):
        expr = th[i] + gp.LinExpr(coef.tolist(), [ylist[j] for j in idx])
        if lazy_model is None:
            m.addConstr(expr >= L)
        else:
            lazy_model.cbLazy(expr >= L)

    # initial cuts: one level within the p nearest distances of each client (keeps theta away from 0)
    ybar0 = np.full(n, p / n)
    for (i, L, idx, coef) in radius_cuts(order, Ds, ybar0, np.zeros(n)):
        add_cut(i, L, idx, coef)
    cuts = m.NumConstrs - 1

    # phase 1: LP cutting planes
    t1 = time.perf_counter()
    rounds = 0
    while rounds < max_rounds and time.perf_counter() - t_all < time_limit:
        m.Params.TimeLimit = max(1.0, time_limit - (time.perf_counter() - t_all))
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            break
        ybar = np.array([v.X for v in ylist])
        thbar = np.array([th[i].X for i in range(n)])
        new = radius_cuts(order, Ds, ybar, thbar)
        rounds += 1
        if not new:
            break
        for c in new:
            add_cut(*c)
        cuts += len(new)
        if rounds % 10 == 0:
            log(f"  phase 1 round {rounds}: LP {m.ObjVal:.2f}, cuts so far {cuts}")
    lp_bound = m.ObjVal if m.Status == GRB.OPTIMAL else None
    p1 = time.perf_counter() - t1
    log(f"  phase 1 done: LP bound {lp_bound}, {rounds} rounds, {cuts} cuts, {p1:.1f} s")

    # phase 2: binary y + lazy radius cuts
    for v in ylist:
        v.VType = GRB.BINARY
    if mip_start is not None:
        for j in range(n):
            ylist[j].Start = 0.0
        for j in mip_start:
            ylist[int(j)].Start = 1.0
    m.Params.LazyConstraints = 1
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.999                         # integer distances -> stop at a proven optimum
    remaining = time_limit - (time.perf_counter() - t_all)
    m.Params.TimeLimit = max(1.0, remaining)
    lazy = [0]

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            yv = np.array(model.cbGetSolution(ylist))
            tv = np.array(model.cbGetSolution([th[i] for i in range(n)]))
            for c in radius_cuts(order, Ds, np.round(yv), tv):
                add_cut(*c, lazy_model=model)
                lazy[0] += 1

    t2 = time.perf_counter()
    if remaining > 1.0:
        m.optimize(cb)
    p2 = time.perf_counter() - t2
    has = m.SolCount > 0
    F = [j for j in range(n) if has and ylist[j].X > 0.5]
    obj = int(np.asarray(D)[:, F].min(axis=1).sum()) if F else None   # re-check with the true objective
    return dict(status=int(m.Status), obj=obj, bound=m.ObjBound if m.IsMIP else lp_bound, lp_bound=lp_bound,
                gap=(obj - m.ObjBound) / obj if obj else None, phase1_sec=round(p1, 2), phase1_rounds=rounds,
                phase2_sec=round(p2, 2), total_sec=round(time.perf_counter() - t_all, 2), cuts=cuts,
                lazy_cuts=lazy[0], nodes=m.NodeCount if m.IsMIP else 0, facilities=F)


# ----------------------------------------------------------------------------- run
def strong_opt_gurobi(D, p):
    """For the self-test: optimum of the strong formulation (n^2 variables)."""
    import gurobipy as gp
    n = D.shape[0]
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    m.Params.MIPGapAbs = 0.999
    x = m.addMVar((n, n), lb=0, ub=1)
    yy = m.addMVar(n, vtype="B")
    m.addConstr(x.sum(axis=1) == 1)
    for i in range(n):
        m.addConstr(x[i, :] <= yy)
    m.addConstr(yy.sum() == p)
    m.setObjective((np.asarray(D, dtype=float) * x).sum())
    m.optimize()
    return m.ObjVal


def wang_start(run_id):
    if not os.path.exists(WANG):
        return None
    w = pd.read_csv(WANG)
    r = w[w.run_id == run_id]
    return None if r.empty else [int(v) for v in str(r.iloc[0].facilities).split()]


def main():
    from pmp_io import load_pmp
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*")
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tl", type=float, default=3600)
    ap.add_argument("--no-start", action="store_true", help="do not use the Wang solution as MIP start")
    a = ap.parse_args()
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")

    if a.selftest:
        tests = ["orlib_pmed01_p5", "orlib_pmed02_p10", "orlib_pmed03_p10", "orlib_pmed04_p20", "orlib_pmed05_p33",
                 "tsplib_kroA100_p10", "tsplib_pr1002_p10"]
        ok = True
        for rid in tests:
            r = runs.loc[rid]
            D = load_pmp(os.path.join(CONV, r.file))["dist"]
            res = solve(D, int(r.p), time_limit=600, log=lambda s: None)
            ref = r.opt if str(r.opt) not in ("", "nan") else strong_opt_gurobi(D, int(r.p))
            same = res["obj"] is not None and abs(res["obj"] - float(ref)) < 0.5
            ok &= same
            print(f"{rid:22s} radius {res['obj']}  reference {ref}  {'match' if same else 'MISMATCH!'}  "
                  f"LP {res['lp_bound']:.1f}  {res['total_sec']} s  cuts {res['cuts']}+{res['lazy_cuts']}", flush=True)
        print("=== selftest", "passed" if ok else "FAILED", "===")
        return

    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "radius_benders.csv")
    if a.large:
        targets = [rid for rid, r in runs.iterrows() if r.source in ("TSPLIB", "WORLDTSP") and r.n >= 2392]
    else:
        targets = a.run or []
    done = set(pd.read_csv(out).run_id) if os.path.exists(out) else set()
    for rid in targets:
        if rid in done:
            continue
        r = runs.loc[rid]
        D = load_pmp(os.path.join(CONV, r.file))["dist"]
        start = None if a.no_start else wang_start(rid)
        start_obj = int(D[:, start].min(axis=1).sum()) if start else None
        print(f"{time.strftime('%m-%d %H:%M:%S')} {rid} (n={r.n}, p={r.p}) start {start_obj}", flush=True)
        res = solve(D, int(r.p), time_limit=a.tl, mip_start=start)
        res.update(run_id=rid, n=int(r.n), p=int(r.p), start_obj=start_obj, time_limit=a.tl)
        pd.DataFrame([res]).reindex(columns=COLS).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"   → status {res['status']} obj {res['obj']} bound {res['bound']:.1f} LP {res['lp_bound']} "
              f"{res['total_sec']} s", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
