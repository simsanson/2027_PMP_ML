# -*- coding: utf-8 -*-
"""
04_infer_benchmark_aiam.py - stage B: solves the 337 coordinate benchmark experiments with AIAM.
    python 04_infer_benchmark_aiam.py --smoke              # 3 small experiments only
    python 04_infer_benchmark_aiam.py                      # 337 experiments (random start, A7)
    python 04_infer_benchmark_aiam.py --init greedy        # (optional) greedy start variant
Rules (same targets, coordinates and objective as 02_wang2023_gat_rl/03_infer_benchmark.py)
  - targets: the 337 TSPLIB + WORLDTSP experiments of index_runs.csv (no pmed, no Gap); users = candidate facilities = all nodes
  - model: one checkpoint, checkpoints/aiam_bench.pt (trained with n = 100, p in {5,10,20,33})
  - solution: stochastic (sample) policy for 3,000 swaps; the best solution at 1k/2k/3k swaps is recorded (AIAM(1k/2k/3k)).
              The paper uses greedy selection, but in our reproduction greedy cycles after ~200 swaps -> default sample,
              --policy greedy available
  - objective recomputed with the integer TSPLIB distance matrix (pmp_io.load_pmp) -> same basis as exact and Wang
  - time: GPU time (synchronised, including the initial solution), warm-up before the first run; resumable
Output: results/benchmark_AIAM.csv (init column; 09_evaluation/01_compute_metrics.py --drl uses obj_3k,time_3k)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from aiam import PMPEnv, load_model, normalize_coords, solve  # noqa: E402
from pmp_io import load_pmp  # noqa: E402

CONV = paths.CONV
RES = os.path.join(HERE, "results")
CPS = (1000, 2000, 3000)
SEED = 0


def pmp_objective(D, F):
    return int(np.asarray(D)[:, np.asarray(F)].min(axis=1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "aiam_bench.pt"))
    ap.add_argument("--init", choices=["random", "greedy"], default="random")
    ap.add_argument("--policy", choices=["sample", "greedy"], default="sample")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = os.path.join(RES, "benchmark_AIAM" + ("_smoke" if a.smoke else "") + ".csv")
    os.makedirs(RES, exist_ok=True)
    dev = torch.device("cuda")
    model, cfg = load_model(a.ckpt, dev)
    knn = cfg.get("knn", 20)

    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    runs = runs[runs.source.isin(["TSPLIB", "WORLDTSP"])].reset_index(drop=True)
    if a.smoke:
        runs = runs.sort_values("n").head(3)
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.run_id, d["init"] + "_" + d["policy"]))
    key = f"{a.init}_{a.policy}"
    print(f"{len(runs)} experiments, {sum((r, key) in done for r in runs.run_id)} done, init {a.init}, "
          f"policy {a.policy}", flush=True)

    xy = torch.rand(1, 200, 2, device=dev)                                  # warm-up
    solve(model, PMPEnv(xy, xy, 10, knn=knn), steps=50, checkpoints=(50,))

    cache = {}
    for _, r in runs.iterrows():
        if (r.run_id, key) in done:
            continue
        if r.file not in cache:
            cache.clear()
            cache[r.file] = load_pmp(os.path.join(CONV, r.file))
        inst = cache[r.file]
        n, p = inst["n"], int(r.p)
        c = torch.tensor(normalize_coords(inst["xy"]), dtype=torch.float32, device=dev).unsqueeze(0)
        env = PMPEnv(c, c, p, knn=knn)
        res, obj0 = solve(model, env, steps=max(CPS), checkpoints=CPS, init=a.init, seed=SEED,
                          greedy=(a.policy == "greedy"))
        row = dict(run_id=r.run_id, source=r.source, name=r["name"], n=n, p=p, init=a.init, policy=a.policy,
                   seed=SEED)
        F3 = None
        for k in CPS:
            F = res[k][0][0].nonzero().squeeze(1).cpu().numpy()
            row[f"obj_{k // 1000}k"] = pmp_objective(inst["dist"], F)
            row[f"time_{k // 1000}k"] = round(res[k][2], 4)
            F3 = F
        row["facilities"] = " ".join(map(str, sorted(F3.tolist())))
        del env
        torch.cuda.empty_cache()
        pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"{r.run_id:28s} n={n:5d} p={p:4d} obj 1k/2k/3k = {row['obj_1k']}/{row['obj_2k']}/{row['obj_3k']} "
              f"({row['time_3k']:.1f}s)", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
