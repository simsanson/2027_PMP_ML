# -*- coding: utf-8 -*-
"""
04_collect_opt.py - collects optimal (best) facility sets, used by the MIP-start oracle and the HDML oracles.

The exact runs store objective values only, not the solutions (facility sets) -> collect them once.
  - Gap (SPARSE, listed pairs only): strong formulation + Gurobi (tuned_params_gap.prm), 1 thread
  - coordinate instances (full matrix): radius formulation by Benders (radius_benders.solve), 1 thread,
    MIP start = the better of the Wang and AIAM solutions (works even for n = 4,663, where the n^2 formulation
    runs out of memory)
  - the objective is recomputed with pmp_io.objective and compared with the reference z* (ref.csv of
    09_evaluation/01_compute_metrics.py) -> column match
Usage (after the seed repetitions, on an idle machine):
    python 04_collect_opt.py --smoke                       # 3 runs (1 Gap, 2 TSPLIB)
    python 04_collect_opt.py --jobs 8                      # Gap 90 + TSPLIB + WORLDTSP, 427 runs (resumable)
Output: results/opt_solutions.csv (run_id, method, status, obj, bound, sec, z_ref, match, facilities)
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
OUT = os.path.join(HERE, "results", "opt_solutions.csv")
REF = paths.REF
DRL = {"wang": paths.WANG_SOL, "aiam": paths.AIAM_SOL}
COLS = ["run_id", "source", "n", "p", "method", "status", "proven", "obj", "bound", "sec", "z_ref", "match",
        "start_obj", "facilities"]


def drl_start(run_id, inst):
    """The better (lower objective) of the Wang and AIAM solutions."""
    from pmp_io import objective
    best = None
    for name, path in DRL.items():
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        col = "facilities"
        r = d[d.run_id == run_id]
        if r.empty or col not in r:
            continue
        F = [int(v) for v in str(r.iloc[-1][col]).split()]
        z = objective(inst, F)
        if z is not None and (best is None or z < best[0]):
            best = (z, F)
    return best


def solve_sparse_gurobi(inst, p, tl):
    import gurobipy as gp
    from pilot_exact import pmp_matrix
    n, m, A, lo, hi, c = pmp_matrix(inst, p)
    md = gp.Model()
    prm = os.path.join(HERE, "tuned_params_gap.prm")
    if os.path.exists(prm):
        md.read(prm)
    for k, v in dict(OutputFlag=0, Threads=1, TimeLimit=tl, MIPGap=0.0, MIPGapAbs=0.999).items():
        md.setParam(k, v)
    x = md.addMVar(m + n, lb=0.0, ub=1.0, vtype=np.array(["C"] * m + ["B"] * n))
    md.addMConstr(A, x, np.array(["="] * n + ["<"] * m + ["="]), np.concatenate([np.ones(n), np.zeros(m), [p]]))
    x.Obj = c
    md.optimize()
    F = [j for j in range(n) if md.SolCount and x.X[m + j] > 0.5]
    return dict(status=int(md.Status), bound=md.ObjBound, facilities=F, start_obj=None)


def task(args):
    run_id, tl = args
    from pmp_io import load_pmp, objective
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    r = runs.loc[run_id]
    t0 = time.perf_counter()
    try:
        inst = load_pmp(os.path.join(CONV, r.file))
        p = int(r.p)
        if inst["type"] == "SPARSE":
            res, method = solve_sparse_gurobi(inst, p, tl), "gurobi_strong"
        else:
            import radius_benders
            st = drl_start(run_id, inst)
            res = radius_benders.solve(inst["dist"], p, time_limit=tl, mip_start=st[1] if st else None,
                                       log=lambda s: None)
            res["start_obj"] = st[0] if st else None
            method = "radius"
        F = res["facilities"]
        obj = objective(inst, F) if F else None
        return dict(run_id=run_id, source=r.source, n=int(r.n), p=p, method=method, status=res["status"],
                    proven=bool(res["status"] == 2), obj=obj, bound=res["bound"], sec=round(time.perf_counter() - t0, 2),
                    start_obj=res.get("start_obj"), facilities=" ".join(map(str, sorted(F))))
    except Exception as e:  # noqa
        return dict(run_id=run_id, source=r.source, n=int(r.n), p=int(r.p), method="error", status=str(e)[:200],
                    proven=False, sec=round(time.perf_counter() - t0, 2), facilities="")


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["GAPA", "GAPB", "GAPC", "TSPLIB", "WORLDTSP"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--tl", type=float, default=3600)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    if a.smoke:
        sel = ["gapa_1032_p12", "tsplib_kroA100_p10", "tsplib_pr1002_p10"]
    elif a.runs:
        sel = a.runs
    else:
        sel = runs[runs.source.isin(a.sources)].sort_values("n", ascending=False).run_id.tolist()
    out = OUT.replace(".csv", "_smoke.csv") if a.smoke else OUT
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(d[d.method != "error"].run_id)
    todo = [rid for rid in sel if rid not in done]
    ref = pd.read_csv(REF).set_index("run_id").z_ref if os.path.exists(REF) else pd.Series(dtype=float)
    print(f"{len(sel)} targets, {len(sel) - len(todo)} done, running {len(todo)}, {a.jobs} parallel", flush=True)
    with Pool(a.jobs) as pool:
        for k, row in enumerate(pool.imap_unordered(task, [(rid, a.tl) for rid in todo]), 1):
            z = ref.get(row["run_id"], np.nan)
            row["z_ref"] = z
            row["match"] = bool(row.get("obj") is not None and not pd.isna(z) and abs(row["obj"] - z) < 0.5)
            pd.DataFrame([row]).reindex(columns=COLS).to_csv(out, mode="a", header=not os.path.exists(out),
                                                             index=False)
            print(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(todo)} {row['run_id']:28s} {row['method']:13s} "
                  f"status={row['status']} obj={row.get('obj')} z*={z} match={row['match']} {row['sec']}s", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
