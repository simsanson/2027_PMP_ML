# -*- coding: utf-8 -*-
"""
01_make_labels.py - training labels (variable bias) of Khalil et al. (2022) MIP-GNN.

Paper: the component-wise mean of the set of near-optimal solutions F_eps*(I) (within 10% of the optimum)
       = variable bias b(I) (eq. 2); up to 1000 solutions from the CPLEX solution pool, 60 min per instance.
Here: Gurobi solution pool instead of CPLEX (PoolSearchMode=2: systematic search for the best solutions,
      PoolSolutions=1000, PoolGap=0.10). The binary variables of PMP are the facility variables y (last n columns)
      -> bias_j = share of pool solutions with facility j open (assignment variables x are continuous, no bias).
      Time limit per instance --tl (default 900 s; 120 s is too short for Gap-C).
Instances: generated Gap (<data>/gap_train train / valid); never the 90 original evaluation instances.
Output: labels/<split>/<instance>.npz (bias[n], y_opt[n], obj_opt, pool_size, pool_obj_max), labels/label_log.csv
Usage
  python 01_make_labels.py --split train --per-class 10 --jobs 12      # stage 0 (K_small for the oracle experiments)
  python 01_make_labels.py --split train --jobs 12                     # all 900 (training of the bias GNN, 11_hdml_factorial)
  python 01_make_labels.py --split valid --jobs 12                     # 150 validation instances
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN  # noqa: E402

LAB = os.path.join(HERE, "labels")


def label_one(task):
    split, file, p, tl, pool_gap, pool_n = task
    import gurobipy as gp
    from pilot_exact import pmp_matrix
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    out = os.path.join(LAB, split, name + ".npz")
    t0 = time.perf_counter()
    try:
        inst = load_pmp(os.path.join(GEN, file))
        n, m, A, lo, hi, c = pmp_matrix(inst, p)
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        md = gp.Model(env=env)
        for k, v in dict(Threads=1, TimeLimit=tl, Seed=0, PoolSearchMode=2, PoolSolutions=pool_n,
                         PoolGap=pool_gap).items():
            md.setParam(k, v)
        x = md.addMVar(m + n, lb=0.0, ub=1.0, vtype=np.array(["C"] * m + ["B"] * n))
        md.addMConstr(A, x, np.array(["="] * n + ["<"] * m + ["="]), np.concatenate([np.ones(n), np.zeros(m), [p]]))
        x.Obj = c
        md.optimize()
        K = md.SolCount
        if K == 0:
            raise RuntimeError(f"no solution within {tl:.0f} s (status {md.Status}) - re-run with a larger --tl")
        Y, objs = [], []
        for k in range(K):
            md.setParam("SolutionNumber", k)
            Y.append(np.round(np.array(x.Xn[m:])))
            objs.append(md.PoolObjVal)
        Y = np.array(Y)
        objs = np.array(objs)
        best = float(md.ObjVal)
        keep = objs <= best + abs(best) * pool_gap + 1e-6          # near-optimal (paper: eps = 10%)
        bias = Y[keep].mean(axis=0)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, bias=bias.astype(np.float32), y_opt=Y[0].astype(np.int8), obj_opt=best,
                 pool_size=int(keep.sum()), pool_obj_max=float(objs[keep].max()), status=int(md.Status))
        res = dict(split=split, inst=name, status=int(md.Status), obj=best, bound=md.ObjBound, pool=int(keep.sum()),
                   frac_nontrivial=float(((bias > 0.01) & (bias < 0.99)).mean()), p=p,
                   sec=round(time.perf_counter() - t0, 1), error="")
        md.dispose()
        env.dispose()
        return res
    except Exception as e:  # noqa
        return dict(split=split, inst=name, status="error", obj=np.nan, bound=np.nan, pool=0, frac_nontrivial=np.nan,
                    p=p, sec=round(time.perf_counter() - t0, 1), error=str(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "valid"])
    ap.add_argument("--per-class", type=int, default=0, help="0 = all")
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--redo-incomplete", action="store_true",
                    help="re-label instances whose optimum was not proven (status != 2) in the log")
    ap.add_argument("--pool-gap", type=float, default=0.10)
    ap.add_argument("--pool-n", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    idx = idx[idx.split == a.split].sort_values("seed")
    if a.per_class:
        idx = idx.groupby("cls").head(a.per_class)
    os.makedirs(LAB, exist_ok=True)
    log = os.path.join(LAB, "label_log.csv")
    if a.redo_incomplete and os.path.exists(log):
        L0 = pd.read_csv(log)
        L0 = L0[L0.split == a.split].drop_duplicates("inst", keep="last")
        for nm in L0[L0.status.astype(str) != "2"].inst:
            f = os.path.join(LAB, a.split, nm + ".npz")
            if os.path.exists(f):
                os.remove(f)
        print(f"to re-run (incomplete): {list(L0[L0.status.astype(str) != '2'].inst)}")
    tasks = [(a.split, r.file, int(r.p), a.tl, a.pool_gap, a.pool_n) for r in idx.itertuples()
             if not os.path.exists(os.path.join(LAB, a.split, os.path.basename(r.file).replace(".pmp.gz", ".npz")))]
    print(f"labelling {len(tasks)} instances ({a.split}, pool gap {a.pool_gap}, at most {a.pool_n} solutions, TL {a.tl:.0f} s), {a.jobs} parallel",
          flush=True)
    with Pool(a.jobs, maxtasksperchild=10) as pool:
        for k, r in enumerate(pool.imap_unordered(label_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if k % 10 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['inst']} status {r['status']} "
                      f"obj {r['obj']} pool {r['pool']} non-trivial bias share {r['frac_nontrivial']} {r['sec']} s {r['error']}",
                      flush=True)
    L = pd.read_csv(log)
    L = L[L.split == a.split].drop_duplicates("inst", keep="last")
    L["cls"] = L.inst.str[3].str.upper()
    print(L.groupby("cls").agg(n=("inst", "size"), pool_med=("pool", "median"), pool_min=("pool", "min"),
                               nontrivial_med=("frac_nontrivial", "median"), sec_med=("sec", "median")).round(3))
    print("=== done ===")


if __name__ == "__main__":
    main()
