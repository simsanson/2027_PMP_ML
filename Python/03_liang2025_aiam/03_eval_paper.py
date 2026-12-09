# -*- coding: utf-8 -*-
"""
03_eval_paper.py - stage A: reproduction check of the Table 2 setting of the paper.
    python 03_eval_paper.py --cfg pmp50 --make            # 2,000 test instances + Gurobi optima (once)
    python 03_eval_paper.py --cfg pmp50 --make --smoke    # functional check with 20 instances
    python 03_eval_paper.py --cfg pmp50                   # evaluate checkpoints/aiam_pmp50.pt at 1k/2k/3k swaps
    python 03_eval_paper.py --cfg pmp50 --policy sample   # stochastic selection (checks whether greedy cycles)
    python 03_eval_paper.py --cfg pmp50 --policy uniform  # baseline: uniform random swaps without the network
Rules (Sec. 4.2): 2,000 test instances, metrics = mean objective (sum of user-median Euclidean distances), mean gap to the
                  Gurobi optimum, total solve time (sum over 2,000; here batched GPU time). Greedy policy, random start (A7).
Table 2 of the paper (AIAM 1k/2k/3k gap): PMP50 1.25/0.94/0.87 %, PMP100 5.77/5.01/3.58 %, PMP200 10.18/5.69/3.95 %
Output: data/test_<cfg>.npz, results/paper_eval2_<cfg>.csv (with a policy column)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
DATA = os.path.join(HERE, "data")
RES = os.path.join(HERE, "results")
CFGS = {"pmp50": (50, 20, 8), "pmp100": (100, 50, 15), "pmp200": (200, 100, 30)}
PAPER = {"pmp50": (1.25, 0.94, 0.87), "pmp100": (5.77, 5.01, 3.58), "pmp200": (10.18, 5.69, 3.95)}


def gurobi_opt(U, F, p):
    import gurobipy as gp
    D = np.sqrt(((U[:, None, :] - F[None, :, :]) ** 2).sum(-1))
    n, m = D.shape
    md = gp.Model()
    md.Params.OutputFlag, md.Params.Threads, md.Params.MIPGap = 0, 1, 1e-9
    y = md.addVars(m, vtype="B")
    x = md.addVars(n, m, lb=0.0)
    md.setObjective(gp.quicksum(D[i, j] * x[i, j] for i in range(n) for j in range(m)))
    md.addConstrs(x.sum(i, "*") == 1 for i in range(n))
    md.addConstrs(x[i, j] <= y[j] for i in range(n) for j in range(m))
    md.addConstr(y.sum() == p)
    md.optimize()
    assert md.Status == 2, md.Status
    return md.ObjVal


def make(cfg, num, seed):
    n, m, p = CFGS[cfg]
    rng = np.random.default_rng(seed)
    U = rng.random((num, n, 2))
    F = rng.random((num, m, 2))
    opt = np.zeros(num)
    t0 = time.perf_counter()
    for k in range(num):
        opt[k] = gurobi_opt(U[k], F[k], p)
        if (k + 1) % 100 == 0 or k + 1 == num:
            print(f"  {k + 1}/{num} mean optimum {opt[:k + 1].mean():.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"test_{cfg}.npz")
    np.savez(path, U=U, F=F, opt=opt, p=p)
    print(f"saved {path}: {num} instances, mean Gurobi optimum {opt.mean():.4f}, total {time.perf_counter() - t0:.0f}s")


def evaluate(cfg, ckpt, chunk, init, policy, cps):
    import torch
    from aiam import PMPEnv, load_model, solve
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(os.path.join(DATA, f"test_{cfg}.npz"))
    U, F, opt, p = z["U"], z["F"], z["opt"], int(z["p"])
    model, mcfg = load_model(ckpt, dev)
    objs = {c: [] for c in cps}
    secs = {c: 0.0 for c in cps}
    for s in range(0, len(opt), chunk):
        Ut = torch.tensor(U[s:s + chunk], dtype=torch.float32, device=dev)
        Ft = torch.tensor(F[s:s + chunk], dtype=torch.float32, device=dev)
        env = PMPEnv(Ut, Ft, p, knn=mcfg.get("knn", 20))
        res, _ = solve(model, env, steps=max(cps), checkpoints=cps, init=init, seed=s,
                       greedy=(policy == "greedy"), uniform=(policy == "uniform"))
        for c in cps:
            objs[c].append(res[c][1].double().cpu().numpy())
            secs[c] += res[c][2]
        print(f"  {min(s + chunk, len(opt))}/{len(opt)}", flush=True)
    rows = []
    paper = dict(zip((1000, 2000, 3000), PAPER[cfg]))
    for c in cps:
        pg = paper.get(c, np.nan)
        o = np.concatenate(objs[c])
        gap = 100 * (o / opt - 1)
        rows.append(dict(cfg=cfg, swaps=c, init=init, policy=policy, obj=o.mean(), opt=opt.mean(), gap_pct=gap.mean(),
                         gap_median_pct=float(np.median(gap)), n_opt=int((gap < 1e-4).sum()),
                         time_total_s=secs[c], paper_gap_pct=pg))
    import pandas as pd
    R = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, f"paper_eval2_{cfg}.csv")
    R.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(R.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices=list(CFGS), required=True)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--num", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--init", choices=["random", "greedy"], default="random")
    ap.add_argument("--policy", choices=["greedy", "sample", "uniform"], default="greedy")
    ap.add_argument("--cps", default="100,200,500,1000,2000,3000", help="swap counts at which results are recorded")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.make:
        make(a.cfg, 20 if a.smoke else a.num, a.seed)
        return
    cps = tuple(sorted(int(x) for x in a.cps.split(",")))
    evaluate(a.cfg, a.ckpt or os.path.join(HERE, "checkpoints", f"aiam_{a.cfg}.pt"), a.chunk, a.init, a.policy, cps)


if __name__ == "__main__":
    main()
