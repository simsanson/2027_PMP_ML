# -*- coding: utf-8 -*-
"""
heur_start.py - learning-free realistic start solutions: greedy addition + fast swap local search + GRASP restarts
(run through 10_primal_heuristics_lns/01_heur_start.py).

Purpose: measure which share of the MIP-start oracle ceiling (optimal start: Gurobi -17% / root1nc -10% on Gap) such a
         solution captures - the learning-free baseline that any neural hybrid has to beat.
Algorithm (1 CPU thread, numpy)
  1. greedy addition: add the candidate with the largest objective decrease p times (Kuehn-Hamburger)
  2. fast swap (best improvement, decomposition of Whitaker 1983 / Resende-Werneck 2007):
       delta(insert j, remove r) = sum_i min(c_ij - d1_i, 0) + sum_{i: phi1(i) = r, c_ij >= d1_i} (min(c_ij, d2_i) - d1_i)
     all (j, r) evaluated at once, the best improving swap applied; stop at a local optimum or at the time limit
  Gap (SPARSE): disallowed pairs get a large cost. Because p of Gap equals the minimum set-cover size, greedy + 1-swap may
  leave clients uncovered -> 3. GRASP restarts (Resende-Werneck 2004): randomised greedy (uniform among the top 3) + fast swap
  repeated within a time budget (--restart-sec, default 2 s); the best feasible solution is kept.
  Recorded: heur_sec = total time used (conservative), t_best = time at which the final solution was found (optimistic).
Usage:
    python 01_heur_start.py                 # Gap 90 + TSPLIB + WORLDTSP, 427 experiments, limit 60 s per instance
Output: 10_primal_heuristics_lns/results/heur_solutions.csv
        (run_id, method, obj, z_ref, gap_pct, greedy_obj, swaps, local_opt, restarts, t_best, heur_sec, facilities)
Also imported by 11_hdml_factorial/02_ml_heur.py (cost_matrix, fast_swap, greedy, COLS).
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
OUT = paths.HEUR_SOL
REF = paths.REF
OPT = paths.OPT_SOL
COLS = ["run_id", "source", "n", "p", "method", "obj", "z_ref", "gap_pct", "greedy_obj", "greedy_gap_pct",
        "swaps", "local_opt", "restarts", "t_best", "greedy_sec", "heur_sec", "facilities"]


def cost_matrix(inst):
    """C[i, j] = cost of assigning client i to facility j (float64). Disallowed SPARSE pairs = BIG."""
    if inst["type"] != "SPARSE":
        return inst["dist"].astype(np.float64), None
    n = inst["n"]
    P = inst["pairs"]
    big = float(P[:, 2].max() + 1) * n
    C = np.full((n, n), big)
    C[P[:, 1], P[:, 0]] = P[:, 2]
    return C, big


def greedy(C, p, rng=None, rcl=3):
    """With rng: randomised greedy (uniform choice among the rcl candidates with the largest gain)."""
    n, m = C.shape
    cur = np.full(n, C.max() * 2 + 1.0)
    open_ = np.zeros(m, dtype=bool)
    for _ in range(p):
        gain = np.maximum(cur[:, None] - C, 0.0).sum(0)
        gain[open_] = -1.0
        if rng is None:
            j = int(np.argmax(gain))
        else:
            top = np.argpartition(-gain, min(rcl, m - 1))[:rcl]
            top = top[gain[top] >= 0]
            j = int(rng.choice(top))
        open_[j] = True
        cur = np.minimum(cur, C[:, j])
    return np.nonzero(open_)[0]


def fast_swap(C, F, tl, t0):
    n, m = C.shape
    open_ = np.zeros(m, dtype=bool)
    open_[F] = True
    swaps = 0
    rows = np.arange(n)
    while True:
        Fi = np.nonzero(open_)[0]
        sub = C[:, Fi]
        o = np.argsort(sub, axis=1)[:, :2]
        phi1 = Fi[o[:, 0]]
        d1 = sub[rows, o[:, 0]]
        d2 = sub[rows, o[:, 1]]
        A = np.minimum(C - d1[:, None], 0.0).sum(0)                                  # (m,)
        Mx = np.where(C >= d1[:, None], np.minimum(C, d2[:, None]) - d1[:, None], 0.0)  # (n, m)
        idx = np.searchsorted(Fi, phi1)                                              # position among the open facilities
        B = np.zeros((len(Fi), m))
        np.add.at(B, idx, Mx)                                                        # (p, m)
        delta = A[None, :] + B
        delta[:, open_] = np.inf
        k = int(np.argmin(delta))
        r, j = divmod(k, m)
        if delta[r, j] >= -1e-9:
            return np.nonzero(open_)[0], swaps, True
        open_[Fi[r]] = False
        open_[j] = True
        swaps += 1
        if time.perf_counter() - t0 > tl:
            return np.nonzero(open_)[0], swaps, False


def task(run_id, row, tl, ref, rs):
    from pmp_io import load_pmp, objective
    inst = load_pmp(os.path.join(CONV, row.file))
    p = int(row.p)
    t0 = time.perf_counter()
    C, _ = cost_matrix(inst)
    F0 = greedy(C, p)
    tg = time.perf_counter() - t0
    F, swaps, lo = fast_swap(C, F0, tl, t0)
    obj = objective(inst, F)
    t_best, restarts = time.perf_counter() - t0, 0
    rng = np.random.default_rng(0)
    while time.perf_counter() - t0 < rs:                       # GRASP restarts (within the time budget only)
        G, sw, lo2 = fast_swap(C, greedy(C, p, rng), tl, t0)
        restarts += 1
        og = objective(inst, G)
        if og is not None and (obj is None or og < obj):
            F, obj, swaps, lo, t_best = G, og, sw, lo2, time.perf_counter() - t0
    th = time.perf_counter() - t0
    obj0 = objective(inst, F0)
    z = ref.get(run_id, np.nan)
    return dict(run_id=run_id, source=row.source, n=int(row.n), p=p, method="greedy_fastswap", obj=obj, z_ref=z,
                gap_pct=100 * (obj / z - 1) if obj is not None else np.nan, greedy_obj=obj0,
                greedy_gap_pct=100 * (obj0 / z - 1) if obj0 is not None else np.nan, swaps=swaps, local_opt=lo,
                restarts=restarts, t_best=round(t_best, 3),
                greedy_sec=round(tg, 3), heur_sec=round(th, 3), facilities=" ".join(map(str, sorted(F.tolist()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["GAPA", "GAPB", "GAPC", "TSPLIB", "WORLDTSP"])
    ap.add_argument("--tl", type=float, default=60.0, help="heuristic time limit per instance (s)")
    ap.add_argument("--restart-sec", type=float, default=2.0, help="time budget of the GRASP restarts (s, elapsed time including the first solution)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    runs = runs[runs.source.isin(a.sources)]
    if a.smoke:
        runs = runs[runs.run_id.isin(["gapa_1032_p12", "gapc_333_p14", "tsplib_kroA100_p10", "tsplib_pr1002_p100"])]
    out = OUT.replace(".csv", "_smoke.csv") if a.smoke else OUT
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set(pd.read_csv(out).run_id) if os.path.exists(out) else set()
    # reference values: ref.csv (+ better solutions from opt_solutions)
    ref = pd.read_csv(REF).set_index("run_id").z_ref.to_dict() if os.path.exists(REF) else {}
    if os.path.exists(OPT):
        for r in pd.read_csv(OPT).itertuples():
            if r.obj == r.obj and (r.run_id not in ref or r.obj < ref[r.run_id]):
                ref[r.run_id] = float(r.obj)
    todo = runs[~runs.run_id.isin(done)].sort_values("n")
    print(f"{len(runs)} targets, {len(done & set(runs.run_id))} done, running {len(todo)}", flush=True)
    for k, row in enumerate(todo.itertuples(), 1):
        res = task(row.run_id, row, a.tl, ref, a.restart_sec)
        pd.DataFrame([res]).reindex(columns=COLS).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(todo)} {row.run_id:26s} obj={res['obj']} z*={res['z_ref']} "
              f"gap={res['gap_pct']:.3f}% (greedy {res['greedy_gap_pct']:.2f}%) swaps={res['swaps']} "
              f"local_opt={res['local_opt']} restarts={res['restarts']} best at {res['t_best']}s / total {res['heur_sec']}s",
              flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
