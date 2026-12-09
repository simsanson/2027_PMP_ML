"""
train_all.py - trains the seven Wang (2023) models one after another (run through 02_wang2023_gat_rl/00_train_all.py).

Usage:
    python 00_train_all.py
Notes
- training budget: 100 epochs x 250 batches x 256 (10% of the paper's 500 x 500 x 256)
- model: state_aware decoder (see common/wang_gat.py), lr x 0.98 every 500 batches as in the paper
- checkpoint names end with _SA
- stage A (reproduction): (20,4), (50,8), (100,15) -> after training, 100 random test instances are compared with
  Gurobi optima
- stage B (benchmark models): (100,5), (100,10), (100,20), (100,33) -> training only (inference: 03_infer_benchmark.py)
- finished models are skipped -> an interrupted run resumes (the model in progress restarts)
- log: 02_wang2023_gat_rl/results/train_all.log, models: 02_wang2023_gat_rl/checkpoints/wang_<tag>.pt
Also imported by 01_quick_compare.py and 02_ablation_literal.py (evaluate_A, settings, log).
"""
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from wang_gat import train, solve_instance  # noqa: E402

EPOCHS, BATCHES, BATCH_SIZE = 100, 250, 256
MODEL_KWARGS = dict(state_aware=True)
DECAY_EVERY = 500          # paper: lr x 0.98 per epoch (= 500 batches)
SUFFIX = "_SA"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = paths.step("wang", "checkpoints")
RES = paths.results("wang")
os.makedirs(CKPT, exist_ok=True)
os.makedirs(RES, exist_ok=True)

JOBS = [  # (stage, n, p, k%)
    ("A", 20, 4, 75), ("A", 50, 8, 75), ("A", 100, 15, 20),
    ("B", 100, 5, 20), ("B", 100, 10, 20), ("B", 100, 20, 20), ("B", 100, 33, 20),
]
PAPER = {(20, 4): (2.97, 0.08), (50, 8): (5.32, 0.28), (100, 15): (7.68, 1.21)}

_log = open(os.path.join(RES, "train_all.log"), "a", encoding="utf-8")


def log(msg):
    msg = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(msg, flush=True)
    _log.write(msg + "\n")
    _log.flush()


def finished(tag):
    path = os.path.join(CKPT, f"wang_{tag}.pt")
    if not os.path.exists(path):
        return False
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tc = ck.get("train_config", {})
    return (tc.get("epochs") == EPOCHS and tc.get("batches_per_epoch") == BATCHES
            and len(ck.get("history", [])) >= EPOCHS
            and ck.get("model_config", {}).get("state_aware", False) == MODEL_KWARGS["state_aware"])


def gurobi_pmp(D, p, threads=1, time_limit=600):
    import gurobipy as gp
    n = D.shape[0]
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.TimeLimit = time_limit
    y = m.addVars(n, vtype=gp.GRB.BINARY)
    x = m.addVars(n, n, lb=0, ub=1)
    m.addConstrs(x.sum(i, "*") == 1 for i in range(n))
    m.addConstrs(x[i, j] <= y[j] for i in range(n) for j in range(n))
    m.addConstr(y.sum() == p)
    m.setObjective(gp.quicksum(float(D[i, j]) * x[i, j] for i in range(n) for j in range(n)))
    t = time.perf_counter()
    m.optimize()
    return m.ObjVal, time.perf_counter() - t


def evaluate_A(model, n, p, k_pct, num=100, n_samples=1280, seed=2023):
    from scipy.spatial.distance import cdist
    rows = []
    for i, xy in enumerate(np.random.default_rng(seed).random((num, n, 2))):
        D = cdist(xy, xy)
        opt, t_g = gurobi_pmp(D, p)
        Fg, _, t_gr = solve_instance(model, xy, p, k_pct, n_samples=0, device=DEVICE)
        Fs, _, t_s = solve_instance(model, xy, p, k_pct, n_samples=n_samples, device=DEVICE)
        og, os_ = D[:, Fg].min(1).sum(), D[:, Fs].min(1).sum()
        rg = np.random.default_rng(seed + i)                       # reference: random choice of p facilities
        rnd = np.mean([D[:, rg.choice(n, p, replace=False)].min(1).sum() for _ in range(20)])
        rows.append(dict(i=i, opt=opt, gurobi_sec=t_g, random=rnd, random_gap=(rnd - opt) / opt * 100,
                         greedy=og, greedy_gap=(og - opt) / opt * 100,
                         greedy_sec=t_gr, sample=os_, sample_gap=(os_ - opt) / opt * 100, sample_sec=t_s))
    return pd.DataFrame(rows)


def main():
    log(f"=== train_all start: {EPOCHS} epochs x {BATCHES} batches x {BATCH_SIZE}, {MODEL_KWARGS}, "
        f"lr decay every {DECAY_EVERY} batches, device={DEVICE} "
        f"({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}) ===")
    summary_path = os.path.join(RES, f"stageA_summary{SUFFIX}.csv")
    for stage, n, p, k in JOBS:
        tag = f"{stage}_n{n}_p{p}{SUFFIX}"
        if finished(tag):
            log(f"[{tag}] already done -> skipped")
            continue
        try:
            t0 = time.time()
            log(f"[{tag}] training started (k={k}%)")
            model, hist = train(n, p, k, epochs=EPOCHS, batches_per_epoch=BATCHES, batch_size=BATCH_SIZE,
                                device=DEVICE, ckpt_dir=CKPT, tag=tag, log=log,
                                model_kwargs=MODEL_KWARGS, decay_every_batches=DECAY_EVERY)
            pd.DataFrame(hist).to_csv(os.path.join(RES, f"train_{tag}.csv"), index=False)
            log(f"[{tag}] training done: {(time.time() - t0) / 60:.1f} min, final validation greedy cost {hist[-1]['baseline_val']:.4f}")
            if stage == "A":
                df = evaluate_A(model, n, p, k)
                df.to_csv(os.path.join(RES, f"eval_{tag}.csv"), index=False)
                s = dict(n=n, p=p, train_min=round(hist[-1]["elapsed_min"], 1),
                         gurobi_obj=round(df.opt.mean(), 3), paper_obj=PAPER[(n, p)][0],
                         random_gap=round(df.random_gap.mean(), 2), greedy_gap=round(df.greedy_gap.mean(), 2), sample_gap=round(df.sample_gap.mean(), 2),
                         paper_gap=PAPER[(n, p)][1], sample_sec=round(df.sample_sec.mean(), 3),
                         gurobi_sec=round(df.gurobi_sec.mean(), 3))
                old = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()
                if len(old):
                    old = old[~((old.n == n) & (old.p == p))]
                pd.concat([old, pd.DataFrame([s])]).to_csv(summary_path, index=False)
                log(f"[{tag}] evaluation: {s}")
        except Exception:
            log(f"[{tag}] error - continuing with the next model\n{traceback.format_exc()}")
    log("=== train_all finished ===")


if __name__ == "__main__":
    main()
