"""
pilot_exact.py - pilot runs of the exact solvers (time and memory limits) and the shared model builder.

Run through 01_exact_baselines/00_pilot_exact.py:
    python 00_pilot_exact.py --smoke          # 1 min: pmed01 (p=5) with three solvers -> all three must give 5819
    python 00_pilot_exact.py                  # main pilot: 12 experiments x 3 solvers, 600 s each (up to ~7 h)
    python 00_pilot_exact.py --set gap        # Gap-A/B/C 6 experiments x 3 solvers, 600 s (up to ~3 h)

Common settings
  - formulation: min sum d_ij x_ij,  sum_j x_ij = 1,  x_ij <= y_j,  sum_j y_j = p,  x in [0,1], y in {0,1}
    (the same matrix for all three solvers)
  - Threads = 1, memory limit 48 GB (solver limit + a parent-process watchdog that kills the run -> 'memout')
  - every (experiment, solver) runs in its own process -> clean memory measurement, a crash does not stop the batch
  - times: build_sec (model construction), solve_sec (optimisation time measured with the same wall clock,
           perf_counter, for all solvers), solver_sec (time reported by the solver, for reference).
           SCIP uses timing/clocktype=2 (wall clock)
  - SCIP reads the same matrix written to an MPS file by HiGHS (building tens of millions of variables one by one
    in PySCIPOpt is too slow)
Output: 01_exact_baselines/results/pilot_exact.csv (existing (run_id, solver) rows are skipped)
Library functions used elsewhere: pmp_matrix (CSC matrix of the strong formulation), highs_lp.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
RES = paths.results("exact")
TMP = paths.step("exact", "tmp")
MEM_GB = 48
SOLVERS = ("gurobi", "highs", "scip")
PILOT = ["orlib_pmed15_p100", "orlib_pmed30_p200", "orlib_pmed40_p90",
         "tsplib_pr1002_p100", "tsplib_u1432_p143", "tsplib_rl1889_p189", "tsplib_pr2392_p239",
         "tsplib_pcb3038_p304", "tsplib_fnl4461_p10", "tsplib_fnl4461_p446",
         "worldtsp_ca4663_p10", "worldtsp_ca4663_p466"]
PILOT_GAP = ["gapa_1032_p12", "gapa_1132_p12", "gapb_1031_p14", "gapb_1131_p14", "gapc_1033_p14", "gapc_1133_p14"]
COLS = ["run_id", "solver", "n", "p", "opt_known", "status", "obj", "bound", "gap", "nodes", "build_sec",
        "solve_sec", "solver_sec", "peak_gb", "wall_sec", "time_limit", "seed", "error"]


# ----------------------------------------------------------------------------- shared matrix
def pmp_matrix(inst, p):
    """x_e for every assignable pair e=(j,i), y_j for every facility. Variable order x_0..x_(m-1), y_0..y_(n-1).
    Row order: assignment sum_{e in i} x_e = 1 (n rows), linking x_e - y_j(e) <= 0 (m rows), cardinality sum y = p (1 row).
    Full matrices (pmed, TSPLIB) have m = n^2; sparse Gap-A/B/C instances have m = number of listed pairs."""
    import scipy.sparse as sp
    from pmp_io import inst_pairs
    fac, cli, cost = inst_pairs(inst)
    n, m = inst["n"], len(fac)
    e = np.arange(m, dtype=np.int64)
    rows = np.concatenate([cli, n + e, n + e, np.full(n, n + m, dtype=np.int64)])
    cols = np.concatenate([e, e, m + fac, m + np.arange(n, dtype=np.int64)])
    vals = np.concatenate([np.ones(m), np.ones(m), -np.ones(m), np.ones(n)])
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n + m + 1, m + n))
    lo = np.concatenate([np.ones(n), np.full(m, -np.inf), [p]])
    hi = np.concatenate([np.ones(n), np.zeros(m), [p]])
    c = np.concatenate([cost.astype(np.float64), np.zeros(n)])
    return n, m, A, lo, hi, c


def highs_lp(n, N, A, lo, hi, c):
    import highspy
    Ac = A.tocsc()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = N + n, A.shape[0]
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(N + n)
    lp.col_upper_ = np.ones(N + n)
    lp.row_lower_ = lo
    lp.row_upper_ = hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = Ac.indptr
    lp.a_matrix_.index_ = Ac.indices
    lp.a_matrix_.value_ = Ac.data
    lp.integrality_ = [highspy.HighsVarType.kContinuous] * N + [highspy.HighsVarType.kInteger] * n
    return lp


# ----------------------------------------------------------------------------- per-solver run (child process)
def run_gurobi(inst, p, tl, seed):
    import gurobipy as gp
    t0 = time.perf_counter()
    n, N, A, lo, hi, c = pmp_matrix(inst, p)
    m = gp.Model()
    for k, v in dict(OutputFlag=0, Threads=1, TimeLimit=tl, MemLimit=MEM_GB, Seed=seed).items():
        m.setParam(k, v)
    vt = np.array(["C"] * N + ["B"] * n)
    x = m.addMVar(N + n, lb=0.0, ub=1.0, vtype=vt)
    sense = np.array(["="] * n + ["<"] * N + ["="])
    rhs = np.concatenate([np.ones(n), np.zeros(N), [p]])
    m.addMConstr(A, x, sense, rhs)
    x.Obj = c
    del A
    build = time.perf_counter() - t0
    t1 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t1
    has = m.SolCount > 0
    return dict(status=int(m.Status), obj=m.ObjVal if has else None, bound=m.ObjBound,
                gap=m.MIPGap if has else None, solve_sec=wall, solver_sec=m.Runtime, nodes=m.NodeCount,
                build_sec=build)


def run_highs(inst, p, tl, seed):
    import highspy
    t0 = time.perf_counter()
    lp = highs_lp(*pmp_matrix(inst, p))
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, time_limit=float(tl), random_seed=seed).items():
        h.setOptionValue(k, v)
    h.passModel(lp)
    del lp
    build = time.perf_counter() - t0
    t1 = time.perf_counter()
    h.run()
    wall = time.perf_counter() - t1
    info = h.getInfo()
    st = h.modelStatusToString(h.getModelStatus())
    has = info.primal_solution_status == 2
    return dict(status=st, obj=info.objective_function_value if has else None, bound=info.mip_dual_bound,
                gap=info.mip_gap if has else None, solve_sec=wall, solver_sec=h.getRunTime(),
                nodes=info.mip_node_count, build_sec=build)


def run_scip(inst, p, tl, seed, run_id):
    import highspy
    from pyscipopt import Model
    t0 = time.perf_counter()
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f"{run_id}.mps")
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(highs_lp(*pmp_matrix(inst, p)))
    h.writeModel(path)
    del h
    m = Model()
    m.hideOutput()
    m.readProblem(path)
    os.remove(path)
    for k, v in {"limits/time": float(tl), "limits/memory": MEM_GB * 1024.0, "lp/threads": 1,
                 "randomization/randomseedshift": seed, "timing/clocktype": 2}.items():   # 2 = wall clock
        m.setParam(k, v)
    build = time.perf_counter() - t0
    t1 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t1
    has = m.getNSols() > 0
    return dict(status=m.getStatus(), obj=m.getObjVal() if has else None, bound=m.getDualbound(),
                gap=m.getGap() if has else None, solve_sec=wall, solver_sec=m.getSolvingTime(),
                nodes=m.getNNodes(), build_sec=build)


def worker(solver, run_id, tl, seed):
    from pmp_io import load_pmp
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    r = runs.loc[run_id]
    inst = load_pmp(os.path.join(CONV, r.file))
    p = int(r.p)
    if solver == "gurobi":
        out = run_gurobi(inst, p, tl, seed)
    elif solver == "highs":
        out = run_highs(inst, p, tl, seed)
    else:
        out = run_scip(inst, p, tl, seed, run_id)
    print("RESULT " + json.dumps(out, default=str), flush=True)


# ----------------------------------------------------------------------------- parent: launch and watch
def launch(solver, run_id, tl, seed):
    import psutil
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", solver, "--run", run_id,
           "--tl", str(tl), "--seed", str(seed)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    ps = psutil.Process(proc.pid)
    peak, killed = 0, None
    hard = tl + 3600                                     # one extra hour for model construction
    while proc.poll() is None:
        try:
            mem = sum(q.memory_info().rss for q in [ps] + ps.children(recursive=True))
            peak = max(peak, mem)
        except psutil.Error:
            pass
        if peak > MEM_GB * 1024 ** 3:
            killed = "memout"
        elif time.time() - t0 > hard:
            killed = "wall_timeout"
        if killed:
            for q in ps.children(recursive=True) + [ps]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            break
        time.sleep(1.0)
    out_text = proc.communicate()[0] or ""
    res = dict(status=killed or "crash")
    for line in out_text.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    if res.get("status") == "crash":
        res["error"] = out_text[-500:]
    res.update(run_id=run_id, solver=solver, peak_gb=round(peak / 1024 ** 3, 2),
               wall_sec=round(time.time() - t0, 1), time_limit=tl, seed=seed)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--run")
    ap.add_argument("--tl", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", default="main", choices=["main", "gap"], help="gap: 6 Gap-A/B/C experiments")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.run, a.tl, a.seed)

    os.makedirs(RES, exist_ok=True)
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    if a.smoke:
        targets, tl, out = ["orlib_pmed01_p5", "gapa_1032_p12"], 60, os.path.join(RES, "pilot_smoke2.csv")
    elif a.set == "gap":
        targets, tl, out = PILOT_GAP, a.tl, os.path.join(RES, "pilot_gap.csv")
    else:
        targets, tl, out = PILOT, a.tl, os.path.join(RES, "pilot_exact.csv")
    done = set()
    if os.path.exists(out):
        old = pd.read_csv(out)
        done = set(zip(old.run_id, old.solver))
    for run_id in targets:
        for solver in SOLVERS:
            if (run_id, solver) in done:
                continue
            res = launch(solver, run_id, tl, a.seed)
            res.update(n=int(runs.loc[run_id].n), p=int(runs.loc[run_id].p), opt_known=runs.loc[run_id].opt)
            pd.DataFrame([res]).reindex(columns=COLS).to_csv(out, mode="a", header=not os.path.exists(out),
                                                             index=False)       # fixed column order
            print(f"{time.strftime('%m-%d %H:%M:%S')} {run_id:24s} {solver:6s} status={res.get('status')} "
                  f"obj={res.get('obj')} bound={res.get('bound')} build={res.get('build_sec')} "
                  f"solve={res.get('solve_sec')} peak={res['peak_gb']}GB", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
