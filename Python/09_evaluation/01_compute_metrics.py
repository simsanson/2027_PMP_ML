# -*- coding: utf-8 -*-
"""
01_compute_metrics.py - metrics of the exact experiments.

Input
  01_exact_baselines/results/main/summary.csv              per-run results (03_run_exact.py)
  01_exact_baselines/results/main/traj/<method>/<run_id>_s<seed>.csv   (t, primal, dual)
  01_exact_baselines/results/radius_benders.csv            radius-formulation results for n > 2400 (reference values)
  <data>/converted/index_runs.csv                          pmedopt optima (opt)
  --extra CSV ...                              (optional) other results with run_id,obj columns (e.g. DRL) -> reference candidates only
  --drl NAME=CSV[,OBJCOL[,TIMECOL]] ...        (optional) DRL heuristic results -> reference candidates + DRL comparison tables
                                               default columns: obj_best, gpu_sec (format of benchmark_Wang_SA.csv)
  --summary CSV                                (optional) another batch, e.g. results/hdml/summary.csv

Output (results/)
  ref.csv        reference value z* per run_id, its source, best bound (rounded up), proven flag
  per_run.csv    per run: solved, time (TL if unsolved), final primal gap, primal integral, primal-dual integral
  table.csv      method x group: runs, solved, SGM time (shift 10 s), primal integral mean/SGM, PD integral mean
                 (only run_ids on which every selected method ran within the group - fair comparison)
  curves.csv     mean primal gap, mean PD gap and solved share per method x group on a log-time grid
  stability.csv  only with two or more seeds: Zhang (2026) eq. 7 on time and PD integral
  drl_per_run.csv  (--drl) DRL run x exact method: DRL gap, time at which the exact method reaches the DRL quality
                   (t_match), exact primal gap at the DRL time
  drl_table.csv    (--drl) DRL x exact method x group: mean/median DRL gap, optima, SGM DRL time, share reached,
                   SGM t_match (TL if never), mean exact gap at the DRL time, number of exact wins
Metric definitions
  primal gap      |z - z*| / max(|z|, |z*|), 1 without a solution
  primal integral integral of the primal gap over [0, T] (seconds)
  PD integral     integral of the primal-dual gap (z - bound)/max(|z|,|bound|) over [0, T], bound rounded up
  SGM             shifted geometric mean exp(mean(log(t + s))) - s, shift 10 s for times
  Stability       Zhang (2026) eq. 7 with seed 0 as the reference run

Examples
  python 01_compute_metrics.py                       # everything
  python 01_compute_metrics.py --methods gurobi highs scip --nmax 1433
  python 01_compute_metrics.py --extra ../01_exact_baselines/results/opt_solutions.csv
  python 01_compute_metrics.py --methods gurobi highs scip --sources TSPLIB WORLDTSP --out results/drl ^
      --drl wang=../02_wang2023_gat_rl/results/benchmark_Wang_SA.csv ^
            aiam3k=../03_liang2025_aiam/results/benchmark_AIAM.csv,obj_3k,time_3k
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402
EXACT_RES = paths.results("exact")
SUMMARY = os.path.join(EXACT_RES, "main", "summary.csv")
TRAJ = os.path.join(EXACT_RES, "main", "traj")
RADIUS = os.path.join(EXACT_RES, "radius_benders.csv")
INDEX = os.path.join(paths.CONV, "index_runs.csv")
OUT = os.path.join(HERE, "results")

EPS = 1e-6
SOLVED_STATUS = {"2", "optimal", "gaplimit"}          # Gurobi 2, HiGHS Optimal, SCIP optimal/gaplimit (absolute gap 0.999)
TIMEOUT_STATUS = {"9", "time limit reached", "timelimit"}


# ----------------------------------------------------------------------------- basic functions
def as_int_obj(v):
    """All objectives are integers: remove floating-point noise (126.99999999999997)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return np.nan
    r = round(v)
    return float(r) if abs(v - r) < 1e-4 else float(v)


def ceil_bound(b):
    """Integer objectives, so bounds are rounded up (126.008 -> 127)."""
    if b is None or (isinstance(b, float) and math.isnan(b)):
        return np.nan
    return float(math.ceil(b - 1e-6))


def primal_gap(z, zref):
    """Berthold(2013) primal gap."""
    if z is None or np.isnan(z):
        return 1.0
    if abs(z - zref) < EPS:
        return 0.0
    if z * zref < 0:
        return 1.0
    return abs(z - zref) / max(abs(z), abs(zref))


def pd_gap(z, d):
    """Primal-dual gap: 1 without a solution or bound."""
    if z is None or d is None or np.isnan(z) or np.isnan(d):
        return 1.0
    if abs(z - d) < EPS:
        return 0.0
    if z * d < 0:
        return 1.0
    return max(z - d, 0.0) / max(abs(z), abs(d))


def sgm(x, shift):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x + shift))) - shift) if len(x) else np.nan


def group_of(src):
    return src  # ORLIB, TSPLIB, WORLDTSP, GAPA, GAPB, GAPC


# ----------------------------------------------------------------------------- trajectory -> step function
def load_steps(method, run_id, seed, row):
    """(t, primal, dual) step function; the final result (summary) is appended as the last point."""
    path = os.path.join(TRAJ, method, f"{run_id}_s{seed}.csv")
    if os.path.exists(path):
        tr = pd.read_csv(path)
    else:
        tr = pd.DataFrame(columns=["t", "primal", "dual"])
    end = float(row.solve_sec) if not np.isnan(row.solve_sec) else float(row.time_limit)
    tr = pd.concat([tr, pd.DataFrame([{"t": end, "primal": row.obj, "dual": row.bound}])], ignore_index=True)
    tr = tr.sort_values("t", kind="stable")
    t = tr.t.to_numpy(float)
    # primal: running minimum, dual: running maximum - removes callback-order noise
    p = np.array([as_int_obj(v) for v in tr.primal], float)
    d = np.array([ceil_bound(v) for v in tr.dual], float)
    p = np.fmin.accumulate(np.where(np.isnan(p), np.inf, p))
    p[np.isinf(p)] = np.nan
    d = np.fmax.accumulate(np.where(np.isnan(d), -np.inf, d))
    d[np.isinf(d)] = np.nan
    return t, p, d, end


def integrals(t, p, d, end, zref, T, crashed):
    """Primal integral and PD integral on [0, T] (seconds). Gap 1 before the first solution."""
    knots = np.concatenate([[0.0], np.clip(t, 0, T), [T]])
    gp = np.concatenate([[1.0], [primal_gap(z, zref) for z in p]])
    gd = np.concatenate([[1.0], [pd_gap(z, b) for z, b in zip(p, d)]])
    if crashed:                       # after an abnormal end the solution is treated as unusable: 1
        knots = np.concatenate([knots[:-1], [min(end, T), T]])
        gp = np.concatenate([gp, [1.0]])
        gd = np.concatenate([gd, [1.0]])
    w = np.diff(knots)
    return float(np.sum(w * gp)), float(np.sum(w * gd))


def gap_at(t, vals, grid, zref, kind, d=None):
    """Gap values on a time grid (for curves)."""
    idx = np.searchsorted(t, grid, side="right") - 1
    out = np.ones(len(grid))
    for k, i in enumerate(idx):
        if i < 0:
            continue
        out[k] = primal_gap(vals[i], zref) if kind == "primal" else pd_gap(vals[i], d[i])
    return out


# ----------------------------------------------------------------------------- DRL comparison
def parse_drl(specs):
    """NAME=CSV[,OBJCOL[,TIMECOL]] -> {NAME: DataFrame(run_id, obj, time)}"""
    out = {}
    for s in specs:
        name, rest = s.split("=", 1)
        parts = rest.split(",")
        path = parts[0]
        oc = parts[1] if len(parts) > 1 else "obj_best"
        tc = parts[2] if len(parts) > 2 else "gpu_sec"
        E = pd.read_csv(path)
        miss = [c for c in ("run_id", oc, tc) if c not in E.columns]
        if miss:
            raise SystemExit(f"--drl {name}: columns {miss} missing in {path} (available: {list(E.columns)})")
        E = E.drop_duplicates("run_id", keep="last")
        out[name] = pd.DataFrame({"run_id": E.run_id, "obj": E[oc].map(as_int_obj),
                                  "time": E[tc].astype(float)})
    return out


def drl_compare(drl, P0, steps0, ref, methods, a):
    """When does the exact method reach the DRL quality (t_match), and what is its gap at the DRL time."""
    info = P0.drop_duplicates("run_id").set_index("run_id")[["source", "n", "p"]]
    rows = []
    for name, D in drl.items():
        lb = ref.bound_best.reindex(D.run_id).to_numpy(float)
        bad = D[D.obj.to_numpy(float) < lb - EPS]
        if len(bad):
            print(f"!! warning: {name} objective below a proven bound (suspect solution): {bad.run_id.tolist()[:10]}")
        for r in D.itertuples(index=False):
            if r.run_id not in info.index:
                continue
            zr = ref.z_ref.get(r.run_id, np.nan)
            g_drl = primal_gap(r.obj, zr)
            for m in methods:
                key = (m, r.run_id)
                if key not in steps0:
                    continue
                t, p, crashed, end = steps0[key]
                ok = np.where(~np.isnan(p) & (p <= r.obj + EPS) & (t <= a.tl))[0]
                if crashed:
                    ok = ok[t[ok] <= end]
                t_match = float(t[ok[0]]) if len(ok) else np.nan
                i = np.searchsorted(t, r.time, side="right") - 1
                g_ex = primal_gap(p[i], zr) if i >= 0 else 1.0
                rows.append(dict(drl=name, method=m, run_id=r.run_id, source=info.at[r.run_id, "source"],
                                 n=info.at[r.run_id, "n"], p=info.at[r.run_id, "p"],
                                 drl_obj=r.obj, drl_time=r.time, z_ref=zr, drl_gap=g_drl,
                                 drl_opt=bool(g_drl <= EPS), t_match=t_match,
                                 exact_gap_at_drl_time=g_ex, exact_better_at_drl_time=bool(g_ex < g_drl - EPS)))
    R = pd.DataFrame(rows)
    if R.empty:
        print("!! --drl: no run_id shared with the exact runs")
        return
    R.to_csv(os.path.join(a.out, "drl_per_run.csv"), index=False)
    trows = []
    for g in sorted(R.source.unique()) + ["ALL"]:
        G = R if g == "ALL" else R[R.source == g]
        # fair comparison: only run_ids with every DRL x every exact method
        common = set.intersection(*[set(G[(G.drl == d) & (G.method == m)].run_id)
                                    for d in drl for m in G.method.unique()])
        G = G[G.run_id.isin(common)]
        for (d, m), M in G.groupby(["drl", "method"]):
            tm = M.t_match.fillna(a.tl).clip(upper=a.tl)
            trows.append(dict(group=g, drl=d, method=m, runs=len(M),
                              drl_mean_gap=M.drl_gap.mean(), drl_median_gap=M.drl_gap.median(),
                              drl_opt=int(M.drl_opt.sum()), drl_sgm_time=sgm(M.drl_time, 1.0),
                              exact_matched=int(M.t_match.notna().sum()), sgm_t_match=sgm(tm, a.shift),
                              median_t_match=float(tm.median()),
                              exact_gap_at_drl_time=M.exact_gap_at_drl_time.mean(),
                              exact_better_at_drl_time=int(M.exact_better_at_drl_time.sum())))
    T = pd.DataFrame(trows)
    T.to_csv(os.path.join(a.out, "drl_table.csv"), index=False)
    show = T.copy()
    for c in ("drl_mean_gap", "drl_median_gap", "exact_gap_at_drl_time"):
        show[c] = show[c].map(lambda v: f"{100 * v:.3f}%")
    for c in ("drl_sgm_time", "sgm_t_match", "median_t_match"):
        show[c] = show[c].round(2)
    print("[DRL comparison] t_match: first time the exact method finds a solution <= the DRL objective (TL if never), "
          "drl_sgm_time shift 1 s")
    print(show.to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--methods", nargs="*", default=None, help="default: all methods in the summary")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--nmin", type=int, default=0)
    ap.add_argument("--nmax", type=int, default=10 ** 9)
    ap.add_argument("--tl", type=float, default=3600.0)
    ap.add_argument("--shift", type=float, default=10.0, help="shift of the time SGM (s)")
    ap.add_argument("--stab-min", type=float, default=1.0,
                    help="Stability: skip easy runs with max(I_R, I_D) below this value in s (0 = use all)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra result CSVs with run_id,obj columns (reference candidates)")
    ap.add_argument("--drl", nargs="*", default=[],
                    help="NAME=CSV[,OBJCOL[,TIMECOL]] - DRL results (reference candidates + DRL tables)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    S = pd.read_csv(a.summary)
    S["status_s"] = S.status.astype(str).str.strip().str.lower()
    S["obj"] = S.obj.map(as_int_obj)
    S["bound_c"] = S.bound.map(ceil_bound)
    idx = pd.read_csv(INDEX, encoding="utf-8-sig")

    # ---------------- reference z*: minimum of pmedopt, radius, best solution of all runs, extra results
    cand = [S[["run_id", "obj"]].assign(src="solver")]
    cand.append(idx[["run_id", "opt"]].rename(columns={"opt": "obj"}).assign(src="pmedopt"))
    bnd = [S[["run_id", "bound_c"]]]
    if os.path.exists(RADIUS):
        R = pd.read_csv(RADIUS)
        cand.append(R[["run_id", "obj"]].assign(src="radius"))
        bnd.append(R[["run_id"]].assign(bound_c=R.bound.map(ceil_bound)))
    for f in a.extra:
        E = pd.read_csv(f)
        cand.append(E[["run_id", "obj"]].assign(src=os.path.basename(f)))
    drl = parse_drl(a.drl)
    for name, D in drl.items():
        cand.append(D[["run_id", "obj"]].assign(src=name))
    C = pd.concat(cand, ignore_index=True).dropna(subset=["obj"])
    C["obj"] = C.obj.map(as_int_obj)
    best = C.sort_values(["run_id", "obj"]).groupby("run_id").first()
    ref = pd.DataFrame({"z_ref": best.obj, "z_ref_src": best.src})
    ref["bound_best"] = pd.concat(bnd).groupby("run_id").bound_c.max()
    ref["ref_proven"] = ref.bound_best >= ref.z_ref - EPS
    po = idx.set_index("run_id").opt.dropna()
    bad = [r for r in po.index if r in ref.index and ref.z_ref[r] < po[r] - EPS]
    if bad:
        print(f"!! warning: run_ids better than pmedopt {bad} - check the data")
    ref.to_csv(os.path.join(a.out, "ref.csv"))

    # ---------------- select runs
    if a.methods:
        S = S[S.method.isin(a.methods)]
    if a.sources:
        S = S[S.source.isin([s.upper() for s in a.sources])]
    S = S[(S.n >= a.nmin) & (S.n <= a.nmax)].copy()
    methods = sorted(S.method.unique())

    # ---------------- per-run metrics
    grid = np.unique(np.concatenate([[0.0], np.logspace(-2, np.log10(a.tl), 120)]))
    rows, curve_acc, steps0 = [], {}, {}
    for r in S.itertuples(index=False):
        zr = ref.z_ref.get(r.run_id, np.nan)
        solved_flag = (r.status_s in SOLVED_STATUS) and not np.isnan(r.obj) and r.bound_c >= r.obj - EPS
        crashed = r.status_s not in SOLVED_STATUS | TIMEOUT_STATUS
        t, p, d, end = load_steps(r.method, r.run_id, r.seed, r)
        pi, pdi = integrals(t, p, d, end, zr, a.tl, crashed)
        g_final = primal_gap(r.obj, zr)
        rows.append(dict(run_id=r.run_id, method=r.method, seed=r.seed, source=r.source, n=r.n, p=r.p,
                         status=r.status, solved=solved_flag,
                         time=min(r.solve_sec, a.tl) if solved_flag else a.tl,
                         obj=r.obj, bound=r.bound_c, z_ref=zr, final_primal_gap=g_final,
                         primal_integral=pi, pd_integral=pdi, nodes=r.nodes, peak_gb=r.peak_gb,
                         wrong_opt=bool(solved_flag and g_final > EPS)))
        if r.seed == 0:
            steps0[(r.method, r.run_id)] = (t, p, crashed, end)
            key = (r.method, group_of(r.source), r.run_id)
            curve_acc[key] = (gap_at(t, p, grid, zr, "primal"), gap_at(t, p, grid, zr, "pd", d),
                              (grid >= (r.solve_sec if solved_flag else np.inf)).astype(float))
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(a.out, "per_run.csv"), index=False)
    if P.wrong_opt.any():
        print("!! warning: runs reported optimal but different from the reference:")
        print(P[P.wrong_opt][["run_id", "method", "obj", "z_ref"]].to_string(index=False))

    # ---------------- table: method x group, common runs only (seed 0)
    P0 = P[P.seed == 0]
    groups = sorted(P0.source.unique()) + ["ALL"]
    trows, crows = [], []
    for g in groups:
        G = P0 if g == "ALL" else P0[P0.source == g]
        common = set.intersection(*[set(G[G.method == m].run_id) for m in methods]) if methods else set()
        G = G[G.run_id.isin(common)]
        for m in methods:
            M = G[G.method == m]
            if M.empty:
                continue
            trows.append(dict(group=g, method=m, runs=len(M), solved=int(M.solved.sum()),
                              sgm_time=sgm(M.time, a.shift), mean_time=M.time.mean(),
                              mean_primal_integral=M.primal_integral.mean(),
                              sgm_primal_integral=sgm(M.primal_integral, 1.0),
                              mean_pd_integral=M.pd_integral.mean(),
                              mean_final_gap=M.final_primal_gap.mean()))
            keys = [k for k in curve_acc if k[0] == m and k[2] in common and (g == "ALL" or k[1] == g)]
            if keys:
                arr = np.array([curve_acc[k] for k in keys])        # (runs, 3, grid)
                for j, tt in enumerate(grid):
                    crows.append(dict(group=g, method=m, t=tt, runs=len(keys),
                                      mean_primal_gap=arr[:, 0, j].mean(), mean_pd_gap=arr[:, 1, j].mean(),
                                      frac_solved=arr[:, 2, j].mean()))
    T = pd.DataFrame(trows)
    T.to_csv(os.path.join(a.out, "table.csv"), index=False)
    pd.DataFrame(crows).to_csv(os.path.join(a.out, "curves.csv"), index=False)

    # ---------------- Stability (Zhang 2026 eq. 7): seed 0 = I_D, other seeds = I_R
    srows = []
    for m in methods:
        M = P[P.method == m]
        if M.seed.nunique() < 2:
            continue
        D0 = M[M.seed == 0].set_index("run_id")
        for metric in ("time", "pd_integral"):
            vals = []
            for rr in M[M.seed != 0].itertuples(index=False):
                if rr.run_id not in D0.index:
                    continue
                iD, iR = D0.at[rr.run_id, metric], getattr(rr, metric)
                hi, lo = max(iD, iR), min(iD, iR)
                if hi < a.stab_min:
                    continue
                vals.append(hi / max(lo, 1e-9) - 1.0)
            srows.append(dict(method=m, metric=metric, pairs=len(vals),
                              stability=float(np.mean(vals)) if vals else np.nan))
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(a.out, "stability.csv"), index=False)

    # ---------------- DRL comparison
    if drl:
        drl_compare(drl, P0, steps0, ref, methods, a)

    # ---------------- console summary
    pd.set_option("display.width", 200)
    print(f"reference: {len(ref)} run_ids, {int(ref.ref_proven.sum())} proven optimal, "
          f"sources {ref.z_ref_src.value_counts().to_dict()}")
    print(f"{len(P)} runs, methods {methods}")
    if not T.empty:
        show = T.copy()
        for c in ("sgm_time", "mean_time", "mean_primal_integral", "sgm_primal_integral", "mean_pd_integral"):
            show[c] = show[c].round(2)
        show["mean_final_gap"] = show.mean_final_gap.map(lambda v: f"{v:.2e}")
        print(show.to_string(index=False))
    if srows:
        print(pd.DataFrame(srows).to_string(index=False))
    print(f"=== saved: {a.out} ===")


if __name__ == "__main__":
    main()
