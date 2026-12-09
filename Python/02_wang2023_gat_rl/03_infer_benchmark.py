"""
03_infer_benchmark.py - solves the 337 coordinate benchmark experiments with the stage-B Wang (state_aware) models.

Usage:
    python 03_infer_benchmark.py                 # GPU time only (fast)
    python 03_infer_benchmark.py --cpu           # GPU + single-thread CPU time (slow on large instances)
Rules
  - targets: the 337 experiments of the 74 TSPLIB + 8 WorldTSP instances in index_runs.csv (no pmed, no Gap)
  - model: p=5 -> M5, p=10 -> M10, p=round(n/10) -> M10, p=round(n/5) -> M20, p=round(n/3) -> M33 (all trained on n=100)
  - solution: best of greedy + 1,280 samples (Sec. 5.1.4); graph k% = 20 (as in training)
  - objective recomputed with the integer TSPLIB distance matrix (pmp_io.load_pmp) -> same basis as the exact results
  - time: GPU time (with synchronisation), optionally single-thread CPU time; GPU warm-up before the first run
  - resumable: run_ids already in the output are skipped
Output: results/benchmark_Wang_SA.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from wang_gat import load_model, solve_instance, pmp_objective  # noqa: E402
from pmp_io import load_pmp  # noqa: E402

CONV = paths.CONV
CKPT = os.path.join(HERE, "checkpoints")
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "benchmark_Wang_SA.csv")
K_PCT, N_SAMPLES, SEED = 20, 1280, 0


def pick_model(n, p):
    if p == 5:
        return 5
    if p == 10 or p == int(n / 10 + 0.5):
        return 10
    if p == int(n / 5 + 0.5):
        return 20
    if p == int(n / 3 + 0.5):
        return 33
    raise ValueError(f"p={p} does not follow the rule (5, 10, n/10, n/5, n/3) (n={n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="also measure single-thread CPU time")
    a = ap.parse_args()

    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    runs = runs[runs.source.isin(["TSPLIB", "WORLDTSP"])].reset_index(drop=True)   # coordinate instances only (no pmed, no Gap)
    done = set(pd.read_csv(OUT).run_id) if os.path.exists(OUT) else set()
    print(f"{len(runs)} experiments, {len(done)} done", flush=True)

    models_gpu = {m: load_model(os.path.join(CKPT, f"wang_B_n100_p{m}_SA.pt"), "cuda")[0] for m in (5, 10, 20, 33)}
    models_cpu = ({m: load_model(os.path.join(CKPT, f"wang_B_n100_p{m}_SA.pt"), "cpu")[0] for m in (5, 10, 20, 33)}
                  if a.cpu else {})
    if a.cpu:
        torch.set_num_threads(1)
    solve_instance(models_gpu[10], np.random.rand(200, 2), 10, K_PCT, n_samples=N_SAMPLES, device="cuda")  # warm-up

    cache = {}
    for _, r in runs.iterrows():
        if r.run_id in done:
            continue
        if r.file not in cache:
            cache.clear()
            cache[r.file] = load_pmp(os.path.join(CONV, r.file))
        inst = cache[r.file]
        n, p = inst["n"], int(r.p)
        m = pick_model(n, p)
        torch.manual_seed(SEED)
        F, _, t_gpu = solve_instance(models_gpu[m], inst["xy"], p, K_PCT, n_samples=N_SAMPLES, device="cuda")
        torch.manual_seed(SEED)
        Fg, _, t_gpu_g = solve_instance(models_gpu[m], inst["xy"], p, K_PCT, n_samples=0, device="cuda")
        row = dict(run_id=r.run_id, source=r.source, name=r["name"], n=n, p=p, model=f"M{m}",
                   obj_best=pmp_objective(inst["dist"], F), obj_greedy=pmp_objective(inst["dist"], Fg),
                   gpu_sec=round(t_gpu, 4), gpu_greedy_sec=round(t_gpu_g, 4), seed=SEED,
                   facilities=" ".join(map(str, sorted(F.tolist()))))
        if a.cpu:
            torch.manual_seed(SEED)
            Fc, _, t_cpu = solve_instance(models_cpu[m], inst["xy"], p, K_PCT, n_samples=N_SAMPLES, device="cpu")
            row.update(cpu1_sec=round(t_cpu, 3), obj_best_cpu=pmp_objective(inst["dist"], Fc))
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"{r.run_id:28s} n={n:5d} p={p:4d} M{m:<2d} obj={row['obj_best']:>12d} "
              f"(greedy {row['obj_greedy']}) {t_gpu:.2f}s", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
