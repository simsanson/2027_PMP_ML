# -*- coding: utf-8 -*-
"""
02_ml_heur.py - ML-guided classical heuristic: a learned facility bias guides GRASP.

1) bias-prediction GNN (same learning target as Khalil et al. 2022 MIP-GNN)
   labels: bias_j of 07_khalil2022_mip_gnn/01_make_labels.py = share of the near-optimal pool (within +10% of the optimum)
           in which facility j is open (generated Gap train 900 / valid 150)
   model: the encoder of common/gap_gat.py (facility 100 + client 100 bipartite graph, 6 structural features,
          edge-cost-biased attention), K=3 layers + a linear output on the facility nodes
   loss: BCE on the bias (0-1, soft target); the model with the lowest validation BCE is kept
2) ML-guided GRASP - the same frame, time budget (2 s) and fast swap as the GRASP of common/heur_start.py; only two changes:
   - first solution: the p facilities with the highest predicted bias (Khalil-style rounding) -> fast swap
   - restarts: in the candidate list of the randomised greedy (top 3 by gain), probability proportional to
     (predicted bias + 0.05) instead of uniform
   Prediction on 1 CPU thread (included in heur_sec) - the same conditions as the classical GRASP.
Usage
  python 02_ml_heur.py --train                 # train the bias GNN (GPU, minutes)
  python 02_ml_heur.py --smoke                 # 3 Gap instances
  python 02_ml_heur.py                         # 90 original Gap -> results/mlheur_solutions.csv (same columns as heur_solutions.csv)
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gap_gat import CONV, INST, NF, Layer, gap_tensors  # noqa: E402
from heur_start import COLS, cost_matrix, fast_swap, greedy  # noqa: E402

LAB = paths.step("khalil", "labels")
GEN = paths.GEN
CKPT = os.path.join(HERE, "checkpoints", "bias_gnn.pt")
OUT = os.path.join(HERE, "results", "mlheur_solutions.csv")
OPT = paths.OPT_SOL


class BiasGNN(nn.Module):
    def __init__(self, d=128, M=4, K=3, ff=512, node_dim=6):
        super().__init__()
        self.config = dict(d=d, M=M, K=K, ff=ff, node_dim=node_dim)
        self.embed = nn.Linear(node_dim, d)
        self.layers = nn.ModuleList([Layer(d, M, ff) for _ in range(K)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, X, A, E):
        h = self.embed(X)
        for layer in self.layers:
            h = layer(h, A.unsqueeze(1), E)
        return self.head(h[:, :NF]).squeeze(-1)          # facility-node logits (B,NF)


def load_split(split):
    from pmp_io import load_pmp
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    idx = idx[idx.split == split]
    X, A, E, Y, Yo, P = [], [], [], [], [], []
    for r in idx.itertuples():
        f = os.path.join(LAB, split, os.path.basename(r.file).replace(".pmp.gz", ".npz"))
        if not os.path.exists(f):
            continue
        z = np.load(f)
        x, a, e, _ = gap_tensors(load_pmp(os.path.join(GEN, r.file)))
        X.append(x), A.append(a), E.append(e), Y.append(z["bias"]), Yo.append(z["y_opt"]), P.append(int(r.p))
    T = [torch.from_numpy(np.stack(v)) for v in (X, A, E)]
    return T + [torch.from_numpy(np.stack(Y)).float(), torch.from_numpy(np.stack(Yo)).float(), np.array(P)]


def topp_hit(logit, yo, P):
    """Share of optimal facilities among the predicted top p (validation metric)."""
    hits = []
    for k in range(len(P)):
        top = torch.topk(logit[k], int(P[k])).indices
        hits.append(float(yo[k, top].mean()))
    return float(np.mean(hits))


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    Xt, At, Et, Yt, _, _ = load_split("train")
    Xv, Av, Ev, Yv, Yov, Pv = load_split("valid")
    print(f"training {len(Xt)}, validation {len(Xv)}, {dev}", flush=True)
    Xt, At, Et, Yt = (z.to(dev) for z in (Xt, At, Et, Yt))
    Xv, Av, Ev, Yv = (z.to(dev) for z in (Xv, Av, Ev, Yv))
    model = BiasGNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    bce = nn.BCEWithLogitsLoss()
    best, hist = 1e9, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        tl = []
        for i in range(0, len(Xt), a.batch_size):
            b = perm[i:i + a.batch_size]
            loss = bce(model(Xt[b], At[b], Et[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        model.eval()
        with torch.no_grad():
            lv = model(Xv, Av, Ev)
            vl = bce(lv, Yv).item()
            hit = topp_hit(lv.cpu(), Yov, Pv)
        mark = vl < best
        if mark:
            best = vl
            os.makedirs(os.path.dirname(CKPT), exist_ok=True)
            torch.save(dict(model=model.state_dict(), config=model.config, epoch=ep + 1, val_bce=vl, val_hit=hit), CKPT)
        hist.append(dict(epoch=ep + 1, train_bce=float(np.mean(tl)), val_bce=vl, val_topp_hit=hit))
        print(f"ep {ep + 1:3d}/{a.epochs} train BCE {np.mean(tl):.4f} val BCE {vl:.4f} "
              f"top-p hit {hit:.1%}{' *' if mark else ''}", flush=True)
    pd.DataFrame(hist).to_csv(os.path.join(HERE, "results", "bias_gnn_train.csv"), index=False)


def ml_greedy(C, p, bias, rng, rcl=3, eps=0.05):
    """Randomised greedy, but the choice within the candidate list (top rcl by gain) has probability proportional to bias + eps."""
    n, m = C.shape
    cur = np.full(n, C.max() * 2 + 1.0)
    open_ = np.zeros(m, dtype=bool)
    for _ in range(p):
        gain = np.maximum(cur[:, None] - C, 0.0).sum(0)
        gain[open_] = -1.0
        top = np.argpartition(-gain, min(rcl, m - 1))[:rcl]
        top = top[gain[top] >= 0]
        w = bias[top] + eps
        j = int(rng.choice(top, p=w / w.sum()))
        open_[j] = True
        cur = np.minimum(cur, C[:, j])
    return np.nonzero(open_)[0]


def task(row, model, ref, rs, tl):
    from pmp_io import load_pmp, objective
    inst = load_pmp(os.path.join(CONV, row.file))
    p = int(row.p)
    t0 = time.perf_counter()
    with torch.no_grad():                                         # prediction (1 CPU thread, included in the time)
        X, A, E, _ = (torch.from_numpy(z).unsqueeze(0) for z in gap_tensors(inst))
        bias = torch.sigmoid(model(X, A, E))[0].numpy().astype(np.float64)
    tp = time.perf_counter() - t0
    C, _ = cost_matrix(inst)
    F0 = np.sort(np.argsort(-bias)[:p])                           # first solution: top-p bias
    F, swaps, lo = fast_swap(C, F0, tl, t0)
    obj = objective(inst, F)
    t_best, restarts = time.perf_counter() - t0, 0
    rng = np.random.default_rng(0)
    while time.perf_counter() - t0 < rs:
        G, sw, lo2 = fast_swap(C, ml_greedy(C, p, bias, rng), tl, t0)
        restarts += 1
        og = objective(inst, G)
        if og is not None and (obj is None or og < obj):
            F, obj, swaps, lo, t_best = G, og, sw, lo2, time.perf_counter() - t0
    th = time.perf_counter() - t0
    obj0 = objective(inst, F0)
    z = ref.get(row.run_id, np.nan)
    return dict(run_id=row.run_id, source=row.source, n=int(row.n), p=p, method="ml_grasp", obj=obj, z_ref=z,
                gap_pct=100 * (obj / z - 1) if obj is not None else np.nan, greedy_obj=obj0,
                greedy_gap_pct=100 * (obj0 / z - 1) if obj0 is not None else np.nan, swaps=swaps, local_opt=lo,
                restarts=restarts, t_best=round(t_best, 3), greedy_sec=round(tp, 3), heur_sec=round(th, 3),
                facilities=" ".join(map(str, sorted(F.tolist()))))


def run(a):
    torch.set_num_threads(1)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = BiasGNN(**ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"bias GNN: epoch {ck['epoch']}, validation BCE {ck['val_bce']:.4f}, top-p hit {ck['val_hit']:.1%}", flush=True)
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    runs = runs[runs.source.isin(["GAPA", "GAPB", "GAPC"])]
    if a.smoke:
        runs = runs[runs.run_id.isin(["gapa_1032_p12", "gapb_2231_p14", "gapc_333_p14"])]
    out = OUT.replace(".csv", "_smoke.csv") if a.smoke else OUT
    done = set(pd.read_csv(out).run_id) if os.path.exists(out) else set()
    ref = pd.read_csv(OPT).groupby("run_id")["obj"].min().to_dict()
    todo = runs[~runs.run_id.isin(done)]
    print(f"{len(runs)} targets, running {len(todo)}", flush=True)
    for k, row in enumerate(todo.itertuples(), 1):
        res = task(row, model, ref, a.restart_sec, a.tl)
        pd.DataFrame([res]).reindex(columns=COLS).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"{k}/{len(todo)} {row.run_id:16s} obj={res['obj']} z*={res['z_ref']} gap={res['gap_pct']:.3f}% "
              f"(top-p bias {res['greedy_gap_pct']:.2f}%) restarts={res['restarts']} best at {res['t_best']}s "
              f"(prediction {res['greedy_sec']}s)", flush=True)
    df = pd.read_csv(out)
    print(f"=== done: with a solution {df.obj.notna().sum()}/{len(df)}, mean gap {df.gap_pct.mean():.3f}%, "
          f"optimal {(df.gap_pct.abs() < 1e-9).sum()} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--restart-sec", type=float, default=2.0)
    ap.add_argument("--tl", type=float, default=60.0)
    a = ap.parse_args()
    if a.train:
        train(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
