# -*- coding: utf-8 -*-
"""
gap_gat.py - Wang (2023) GAT-RL with its structure adapted to the Gap (Kochetov-Ivanenko) instances
(run through 11_hdml_factorial/01_gap_gat.py).

Why: Wang's GAT-RL takes 2-D coordinates (cdist + k% nearest-neighbour graph) as input, whereas Gap instances are sparse
bipartite graphs without coordinates (1,000 assignable pairs among 100 facilities x 100 clients, costs 0-4, all other
assignments infeasible), and p equals the minimum set-cover size, so even producing a feasible solution (every client
linked to an open facility) is hard.

As in Wang: encoder = K Transformer modules (Multi-Talking-Heads attention + BN + FF + BN, d=128, M=4, K=5),
  decoder = context from the mean of the unselected nodes -> MTH glimpse -> u = C*tanh(-q^T k/sqrt(d)) (C=10) -> softmax,
  p selection steps; training = REINFORCE + greedy rollout baseline (exponential in the first epoch), Adam 1e-4,
  lr x 0.98 per epoch, baseline replaced after a validation t-test.
Changes (G1-G5)
  G1 graph: 200 nodes = 100 facilities + 100 clients; attention neighbours = assignable pairs (both directions) + self
     (instead of the k% nearest neighbours).
  G2 input features (instead of coordinates, 6-dim): [facility?, client?, degree/10, mean cost/4, min cost/4,
     facility: clients for which it is cheapest/10 | client: number of cheapest facilities/10]
  G3 edge costs: a learned per-head coefficient x (cost/4) is added to the attention logits (-w_h*c_ij).
  G4 decoder: candidates = unselected facility nodes only. The state-aware correction (same place as the SA decoder of
     the re-implementation): key: current improvement share of facility j, sum_i max(0, cur_i - c_ij) / sum_i cur_i;
     context: current cost/(BIG*n).
  G5 cost: sum_i min_{j in F} c_ij with infeasible pairs = BIG (=20) -> penalty 20 per uncovered client (5x the largest
     real cost). At inference only feasible solutions are used (none -> 'no solution', which is itself a result).
Training data: generated Gap (01_gen_gap.py rules), <data>/gap_train train 900 + <data>/gap_rl train 3,000 - never the 90
  original evaluation instances. Validation (baseline update, best model) = <data>/gap_train valid 150. Batches of equal p.
Usage
  python ../00_instances/01_gen_gap.py --train 1000 --valid 0 --workers 14 --out <data>/gap_rl --seed-offset 5000000
  python 01_gap_gat.py --smoke                                  # 2 epochs x 5 batches + inference on 3 instances (~2 min)
  python 01_gap_gat.py --train --epochs 100                     # GPU training (~30-60 min)
  python 01_gap_gat.py --infer                                  # 90 original Gap: greedy + 1,280 samples -> results/gat_gap_solutions.csv
Also imported by 02_ml_heur.py (graph tensors and encoder layers).
"""
import argparse
import copy
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from wang_gat import Norm, TalkingHeadsAttention  # noqa: E402

INST = paths.DATA
GEN_DIRS = [paths.GEN, paths.GEN_RL]
CONV = paths.CONV
CKPT = paths.step("hdml", "checkpoints")
RES = paths.results("hdml")
OUT_SOL = os.path.join(RES, "gat_gap_solutions.csv")
OPT = paths.OPT_SOL
NF = NC = 100
BIG = 20.0


# ----------------------------------------------------------------------------- data
def gap_tensors(inst):
    """Sparse Gap instance -> (X node features (200,6), A neighbours (200,200) bool, E edge cost/4 (200,200), W client x facility cost (100,100))."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)        # nanmean/nanmin of facilities without clients
    P = inst["pairs"]
    fac, cli, c = P[:, 0], P[:, 1], P[:, 2].astype(np.float32)
    W = np.full((NC, NF), BIG, dtype=np.float32)
    W[cli, fac] = c
    ok = W < BIG
    degf, degc = ok.sum(0), ok.sum(1)
    Wm = np.where(ok, W, np.nan)
    cheapest_f = np.bincount(np.nanargmin(Wm, 1), minlength=NF)             # number of clients for which facility j is cheapest
    cmin = np.nanmin(Wm, 1)
    ties_c = (Wm == cmin[:, None]).sum(1)                                     # number of cheapest facilities per client
    Xf = np.stack([np.ones(NF), np.zeros(NF), degf / 10, np.nanmean(np.where(ok, W, np.nan), 0) / 4,
                   np.nanmin(Wm, 0) / 4, cheapest_f / 10], 1)
    Xc = np.stack([np.zeros(NC), np.ones(NC), degc / 10, np.nanmean(Wm, 1) / 4, cmin / 4, ties_c / 10], 1)
    X = np.nan_to_num(np.concatenate([Xf, Xc]).astype(np.float32), nan=1.0)
    A = np.eye(NF + NC, dtype=bool)
    E = np.zeros((NF + NC, NF + NC), dtype=np.float32)
    A[fac, NF + cli] = A[NF + cli, fac] = True
    E[fac, NF + cli] = E[NF + cli, fac] = c / 4
    return X, A, E, W


def load_pool(splits):
    """Generated Gap instances grouped by p: {p: (X, A, E, W) tensors (Bp, ...)}."""
    from pmp_io import load_pmp
    buckets, seen = {}, set()
    for gd in GEN_DIRS:
        idx = os.path.join(gd, "index_gen.csv")
        if not os.path.exists(idx):
            continue
        df = pd.read_csv(idx)
        df = df[df.split.isin(splits)]
        for r in df.itertuples():
            fp = os.path.join(gd, r.file)
            if (r.cls, r.seed) in seen or not os.path.exists(fp):
                continue
            seen.add((r.cls, r.seed))
            buckets.setdefault(int(r.p), []).append(gap_tensors(load_pmp(fp)))
    return buckets


def stack(items, device):
    return [torch.from_numpy(np.stack(z)).to(device) for z in zip(*items)]


# ----------------------------------------------------------------------------- model
class EdgeMTH(TalkingHeadsAttention):
    """G3: adds -w_h*(cost/4) per head to the logits."""

    def __init__(self, d, M):
        super().__init__(d, M)
        self.w_edge = nn.Parameter(torch.zeros(M))

    def forward(self, h, mask, E):
        B, n, _ = h.shape
        K, V = self.project_kv(h)
        Q = self.Wq(h).view(B, n, self.M, self.dk).transpose(1, 2)
        logits = Q @ K.transpose(-1, -2) / math.sqrt(self.dk) - self.w_edge.view(1, -1, 1, 1) * E.unsqueeze(1)
        logits = logits.masked_fill(~mask, float("-inf"))
        heads = torch.softmax(logits, dim=-1) @ V
        heads = torch.einsum("ij,bjqd->biqd", self.T, heads)
        return self.Wo(heads.transpose(1, 2).reshape(B, n, self.d))


class Layer(nn.Module):
    def __init__(self, d, M, ff):
        super().__init__()
        self.att, self.n1 = EdgeMTH(d, M), Norm(d)
        self.ff, self.n2 = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d)), Norm(d)

    def forward(self, h, mask, E):
        h = self.n1(h + self.att(h, mask, E))
        return self.n2(h + self.ff(h))


class GapGAT(nn.Module):
    def __init__(self, d=128, M=4, K=5, ff=512, node_dim=6, C=10.0):
        super().__init__()
        self.d, self.C = d, C
        self.config = dict(d=d, M=M, K=K, ff=ff, node_dim=node_dim, C=C)
        self.embed = nn.Linear(node_dim, d)
        self.layers = nn.ModuleList([Layer(d, M, ff) for _ in range(K)])
        self.glimpse = TalkingHeadsAttention(d, M)
        self.Wq_c = nn.Linear(d, d, bias=False)
        self.Wk_c = nn.Linear(d, d, bias=False)
        self.w_r = nn.Parameter(torch.zeros(d))
        self.w_obj = nn.Parameter(torch.zeros(d))
        for name, prm in self.named_parameters():          # Wang Table 1: Uniform(-1/sqrt(d), 1/sqrt(d))
            if name.endswith(".T") or ".bn." in name or name in ("w_r", "w_obj") or name.endswith("w_edge"):
                continue
            stdv = 1.0 / math.sqrt(prm.size(-1))
            prm.data.uniform_(-stdv, stdv)

    def encode(self, X, A, E):
        h = self.embed(X)
        mask = A.unsqueeze(1)
        for layer in self.layers:
            h = layer(h, mask, E)
        return h

    def decode(self, h, W, p, n_samples=1, greedy=False):
        """Returns facilities (Bs,p), summed log-prob (Bs,), cost (Bs,), feasibility (Bs,)"""
        Bh, n, d = h.shape
        Bs = n_samples if n_samples > 1 else Bh
        if n_samples > 1:
            assert Bh == 1
        dev = h.device
        ar = torch.arange(Bs, device=dev)
        hb = h.expand(Bs, n, d) if Bh == 1 and Bs > 1 else h
        Wb = W.expand(Bs, NC, NF) if W.size(0) == 1 and Bs > 1 else W
        Kg, Vg = self.glimpse.project_kv(h)
        Kc = self.Wk_c(h).transpose(1, 2)                                  # (Bh,d,n)
        cand = torch.zeros(Bs, n, dtype=torch.bool, device=dev)
        cand[:, :NF] = True                                                # G4: candidates = facility nodes
        cur = torch.full((Bs, NC), BIG, device=dev)
        logp = torch.zeros(Bs, device=dev)
        facs = []
        for t in range(p):
            ctx = (hb * cand.unsqueeze(-1)).sum(1) / cand.sum(1, keepdim=True)
            ctx = ctx + (cur.mean(1, keepdim=True) / BIG) * self.w_obj
            g = self.glimpse.attend(ctx.unsqueeze(1), Kg, Vg, cand[:, None, None, :])
            q = self.Wq_c(g)                                               # (Bs,1,d)
            u = (q @ Kc).squeeze(1)                                        # (Bs,n)
            gain = torch.clamp(cur.unsqueeze(2) - Wb, min=0).sum(1)       # (Bs,NF)
            gnorm = gain / cur.sum(1, keepdim=True).clamp_min(1e-6)
            r = torch.zeros(Bs, n, device=dev)
            r[:, :NF] = gnorm
            u = u + (q.squeeze(1) @ self.w_r).unsqueeze(1) * r
            u = (self.C * torch.tanh(-u / math.sqrt(d))).masked_fill(~cand, float("-inf"))
            lp = torch.log_softmax(u, dim=-1)
            f = lp.argmax(-1) if greedy else torch.multinomial(lp.exp(), 1).squeeze(1)
            logp = logp + lp[ar, f]
            facs.append(f)
            cand = cand & ~F.one_hot(f, n).bool()
            cur = torch.minimum(cur, Wb[ar, :, f])
        return torch.stack(facs, 1), logp, cur.sum(1), (cur < BIG).all(1)


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def greedy_eval(model, pool, chunk=256):
    """Greedy cost over the whole validation pool (concatenated over p) and the feasible share."""
    model.eval()
    cs, fs = [], []
    for p, T in sorted(pool.items()):
        for i in range(0, T[0].size(0), chunk):
            X, A, E, W = (z[i:i + chunk] for z in T)
            _, _, c, ok = model.decode(model.encode(X, A, E), W, p, greedy=True)
            cs.append(c)
            fs.append(ok)
    return torch.cat(cs), torch.cat(fs).float().mean().item()


def train(a, log=print):
    from scipy.stats import ttest_rel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr = {p: stack(v, dev) for p, v in load_pool(["train"]).items()}
    va = {p: stack(v, dev) for p, v in load_pool(["valid"]).items()}
    if a.smoke:
        va = {p: [z[:16] for z in T] for p, T in list(va.items())[:2]}
    ps = sorted(tr)
    w = np.array([tr[p][0].size(0) for p in ps], dtype=float)
    log(f"training {int(w.sum())} (per p {dict(zip(ps, w.astype(int)))}), validation {sum(T[0].size(0) for T in va.values())}, {dev}")
    model = GapGAT().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: a.lr_decay ** e)
    bl_model = bl_val = ema = None
    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        te, costs, feas = time.time(), [], []
        for _ in range(a.batches):
            p = int(rng.choice(ps, p=w / w.sum()))
            T = tr[p]
            idx = torch.from_numpy(rng.integers(T[0].size(0), size=a.batch_size)).to(dev)
            X, A, E, W = (z[idx] for z in T)
            _, logp, cost, ok = model.decode(model.encode(X, A, E), W, p)
            if bl_model is None:
                m = cost.mean().detach()
                ema = m if ema is None else a.exp_beta * ema + (1 - a.exp_beta) * m
                bl = ema
            else:
                with torch.no_grad():
                    bl_model.eval()
                    bl = bl_model.decode(bl_model.encode(X, A, E), W, p, greedy=True)[2]
            loss = ((cost - bl) * logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            costs.append(cost.mean().item())
            feas.append(ok.float().mean().item())
        sched.step()
        cv, vfeas = greedy_eval(model, va)
        if bl_model is None:
            bl_model, bl_val, upd, pv = copy.deepcopy(model), cv, True, float("nan")
        else:
            _, pv = ttest_rel(cv.cpu().numpy(), bl_val.cpu().numpy())
            pv = float(pv) / 2
            upd = bool(cv.mean() < bl_val.mean()) and pv < 0.05
            if upd:
                bl_model, bl_val = copy.deepcopy(model), cv
        rec = dict(epoch=ep + 1, train_cost=float(np.mean(costs)), train_feasible=float(np.mean(feas)),
                   val_greedy=float(cv.mean()), val_feasible=vfeas, baseline_val=float(bl_val.mean()),
                   updated=upd, p_value=pv, epoch_sec=time.time() - te)
        hist.append(rec)
        eta = (time.time() - t0) / (ep + 1) * (a.epochs - ep - 1) / 60
        log(f"ep {ep + 1:3d}/{a.epochs} train {rec['train_cost']:.2f} (feasible {rec['train_feasible']:.0%}) "
            f"val {rec['val_greedy']:.2f} (feasible {vfeas:.0%}) best {rec['baseline_val']:.2f}{' *' if upd else '  '} "
            f"{rec['epoch_sec']:.1f}s/ep about {eta:.0f} min left")
        os.makedirs(CKPT, exist_ok=True)
        torch.save(dict(model=bl_model.state_dict(), model_config=bl_model.config, train_config=vars(a), history=hist),
                   os.path.join(CKPT, "gap_gat_smoke.pt" if a.smoke else "gap_gat.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(RES, "gap_gat_train_smoke.csv" if a.smoke else "gap_gat_train.csv"), index=False)


# ----------------------------------------------------------------------------- inference (90 original Gap instances)
@torch.no_grad()
def infer(a, log=print):
    from pmp_io import load_pmp, objective
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(CKPT, "gap_gat_smoke.pt" if a.smoke else "gap_gat.pt"), map_location=dev,
                    weights_only=False)
    model = GapGAT(**ck["model_config"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    runs = runs[runs.source.isin(["GAPA", "GAPB", "GAPC"])]
    if a.smoke:
        runs = runs.groupby("source").head(1)
    zref = pd.read_csv(OPT).groupby("run_id")["obj"].min().to_dict() if os.path.exists(OPT) else {}
    out = OUT_SOL.replace(".csv", "_smoke.csv") if a.smoke else OUT_SOL
    done = set(pd.read_csv(out).run_id) if os.path.exists(out) else set()
    os.makedirs(RES, exist_ok=True)
    for r in runs.itertuples():
        if r.run_id in done:
            continue
        inst = load_pmp(os.path.join(CONV, r.file))
        p = int(r.p)
        X, A, E, W = (torch.from_numpy(z).unsqueeze(0).to(dev) for z in gap_tensors(inst))
        torch.manual_seed(0)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = model.encode(X, A, E)
        Fg, _, cg, okg = model.decode(h, W, p, greedy=True)
        Fs, _, cs, oks = model.decode(h, W, p, n_samples=a.samples)
        if dev == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        Fa = torch.cat([Fg, Fs]).cpu().numpy()
        ca = torch.cat([cg, cs]).cpu().numpy()
        oka = torch.cat([okg, oks]).cpu().numpy()
        best, fac = None, ""
        if oka.any():
            i = int(np.where(oka, ca, np.inf).argmin())
            fac = " ".join(map(str, sorted(Fa[i].tolist())))
            best = objective(inst, Fa[i])
            assert best is not None and abs(best - ca[i]) < 1e-6, (best, ca[i])
        z = zref.get(r.run_id)
        row = dict(run_id=r.run_id, source=r.source, n=int(r.n), p=p, obj=best, z_ref=z,
                   gap_pct=None if best is None or not z else 100 * (best / z - 1),
                   greedy_obj=float(cg[0]) if bool(okg[0]) else None, feasible_frac=float(oka.mean()),
                   samples=a.samples, sec=round(sec, 4), facilities=fac)
        pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        log(f"{r.run_id:16s} p={p:3d} obj={best} z*={z} feasible {row['feasible_frac']:.1%} {sec:.2f}s")
    df = pd.read_csv(out)
    log(f"=== done: {len(df)}, with a solution {df.obj.notna().sum()}, mean gap {df.gap_pct.mean():.2f}% ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batches", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-decay", type=float, default=0.98)
    ap.add_argument("--exp-beta", type=float, default=0.8)
    ap.add_argument("--samples", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.batches, a.batch_size, a.samples = 2, 5, 32, 64
        train(a)
        infer(a)
        return
    if a.train:
        train(a)
    if a.infer:
        infer(a)


if __name__ == "__main__":
    main()
