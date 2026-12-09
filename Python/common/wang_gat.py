"""
wang_gat.py - re-implementation of Wang et al. (2023), "Solving uncapacitated P-Median problem with
reinforcement learning assisted by graph attention networks", Applied Intelligence 53, 2010-2025.
(No public code; built from Sec. 4, Algorithm 1, Table 1 and Appendix A of the paper.)

Structure
  - Encoder : coordinate embedding -> K Transformer modules (Multi-Talking-Heads attention on the k% nearest-neighbour
              graph + BN + FF + BN)
  - Decoder : context = mean embedding of the nodes not yet selected (eq. 11) -> MTH glimpse -> single-head compatibility
              u = C*tanh(-q^T k/sqrt(d)) (eq. 14, C=10) -> softmax (eq. 15); p facilities selected in p steps
  - Training: REINFORCE + greedy rollout baseline (exponential baseline in the first epoch, Sec. 5.1.3)
  - Settings: d=128, M=4, K=5, Adam lr=1e-4, lr x 0.98 per epoch, parameters Uniform(-1/sqrt(d), 1/sqrt(d)) (Table 1)

Choices that differ from (or clarify) the paper where the description is ambiguous or a formula does not hold
  1) cost: the final objective OBJ_p (sum of distances to the nearest open facility) is minimised.
     The sum |OBJ_t - OBJ_{t+1}| of eq. (17) differs from the final objective when OBJ_1 = 0, so the standard
     (Kool et al. 2019) form is used.
  2) coordinate scaling: x and y are divided by the same factor (largest range). Scaling each axis separately
     as in eq. (18) does not preserve distance ratios (eq. 19 would not hold) and can change the optimum.
  3) encoding once per instance (line 5 of Algorithm 1); selected nodes are masked in the decoder.
  4) talking-heads mixing as in eq. (9): head outputs are multiplied by a learnable M x M matrix T (initialised to I).
  5) state_aware=True (used for all reported results): the decoder also sees the state s_t = (C_t, F_t, OBJ_t) through
     the distance of every node to its nearest open facility and the current objective; the literal decoder of
     eqs. (11)-(15) is kept as state_aware=False (see 02_wang2023_gat_rl/02_ablation_literal.py).
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- data
def random_instances(batch, n, device, generator=None):
    """Uniform coordinates on [0,1]^2 (Sec. 5.1.2, unweighted)."""
    return torch.rand(batch, n, 2, device=device, generator=generator)


def normalize_coords(xy):
    """Scale benchmark coordinates to [0,1] with one factor for both axes (distance order preserved)."""
    xy = np.asarray(xy, dtype=np.float64)
    mn = xy.min(0)
    rng = float((xy.max(0) - mn).max())
    return (xy - mn) / (rng if rng > 0 else 1.0)


def knn_adjacency(dist, k_pct):
    """Connect every node with its k% nearest nodes, itself included (graph sparsity, Sec. 4.2.1)."""
    n = dist.size(-1)
    k = max(1, min(n, int(math.ceil(k_pct / 100.0 * n))))
    idx = dist.topk(k, dim=-1, largest=False).indices
    adj = torch.zeros(dist.shape, dtype=torch.bool, device=dist.device)
    adj.scatter_(-1, idx, True)
    return adj


# ----------------------------------------------------------------------------- model
class TalkingHeadsAttention(nn.Module):
    """Multi-Talking-Heads attention (eqs. 4-10, Appendix A eqs. 21-25)."""

    def __init__(self, d=128, M=4):
        super().__init__()
        assert d % M == 0
        self.d, self.M, self.dk = d, M, d // M
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.T = nn.Parameter(torch.eye(M))          # head-mixing matrix of eq. (9)
        self.Wo = nn.Linear(d, d, bias=False)

    def project_kv(self, h):
        B, n, _ = h.shape
        K = self.Wk(h).view(B, n, self.M, self.dk).transpose(1, 2)
        V = self.Wv(h).view(B, n, self.M, self.dk).transpose(1, 2)
        return K, V

    def attend(self, hq, K, V, mask):
        """hq (Bq,nq,d); K,V (Bk,M,n,dk) - Bk = 1 broadcasts to Bq; mask True = allowed."""
        Bq, nq, _ = hq.shape
        Q = self.Wq(hq).view(Bq, nq, self.M, self.dk).transpose(1, 2)
        logits = Q @ K.transpose(-1, -2) / math.sqrt(self.dk)
        logits = logits.masked_fill(~mask, float("-inf"))
        A = torch.softmax(logits, dim=-1)
        heads = A @ V                                               # (Bq,M,nq,dk)
        heads = torch.einsum("ij,bjqd->biqd", self.T, heads)        # talking heads
        return self.Wo(heads.transpose(1, 2).reshape(Bq, nq, self.d))

    def forward(self, h, mask):
        K, V = self.project_kv(h)
        return self.attend(h, K, V, mask)


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, h):
        B, n, d = h.shape
        return self.bn(h.reshape(-1, d)).view(B, n, d)


class EncoderLayer(nn.Module):
    """Transformer module (Appendix A Fig. 10): MTH + skip + BN, FF + skip + BN."""

    def __init__(self, d, M, ff):
        super().__init__()
        self.att = TalkingHeadsAttention(d, M)
        self.n1 = Norm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.n2 = Norm(d)

    def forward(self, h, mask):
        h = self.n1(h + self.att(h, mask))
        return self.n2(h + self.ff(h))


class WangGAT(nn.Module):
    def __init__(self, d=128, M=4, K=5, ff=512, node_dim=2, C=10.0, state_aware=False):
        super().__init__()
        self.d, self.C, self.state_aware = d, C, state_aware
        self.config = dict(d=d, M=M, K=K, ff=ff, node_dim=node_dim, C=C, state_aware=state_aware)
        self.embed = nn.Linear(node_dim, d)
        self.layers = nn.ModuleList([EncoderLayer(d, M, ff) for _ in range(K)])
        self.glimpse = TalkingHeadsAttention(d, M)
        self.Wq_c = nn.Linear(d, d, bias=False)
        self.Wk_c = nn.Linear(d, d, bias=False)
        if state_aware:   # state s_t=(C_t,F_t,OBJ_t): nearest-facility distance r_i of every node, current objective OBJ_t
            self.w_r = nn.Parameter(torch.zeros(d))       # key correction: k_i' = W_K h_i + r_i*w_r
            self.w_obj = nn.Parameter(torch.zeros(d))     # context correction: ctx' = ctx + (OBJ_t/n)*w_obj
        for name, prm in self.named_parameters():          # Table 1: Uniform(-1/sqrt(d), 1/sqrt(d))
            if name.endswith(".T") or ".bn." in name or name in ("w_r", "w_obj"):
                continue
            stdv = 1.0 / math.sqrt(prm.size(-1))
            prm.data.uniform_(-stdv, stdv)

    def encode(self, coords, k_pct):
        dist = torch.cdist(coords, coords)
        adj = knn_adjacency(dist, k_pct).unsqueeze(1)          # (B,1,n,n)
        h = self.embed(coords)
        for layer in self.layers:
            h = layer(h, adj)
        return h, dist

    def decode(self, h, dist, p, n_samples=1, greedy=False):
        """Select p facilities. With n_samples>1 the batch of h must be 1 and n_samples solutions of that instance are sampled.
        Returns: facilities (Bs,p), summed log-prob (Bs,), cost (Bs,)"""
        Bh, n, d = h.shape
        if n_samples > 1:
            assert Bh == 1, "sampling works on one instance at a time"
            Bs = n_samples
        else:
            Bs = Bh
        dev = h.device
        ar = torch.arange(Bs, device=dev)
        Kg, Vg = self.glimpse.project_kv(h)                    # (Bh,M,n,dk)
        Kc = self.Wk_c(h).transpose(1, 2)                      # (Bh,d,n)
        h_sum = h.sum(1)                                       # (Bh,d)
        selected = torch.zeros(Bs, n, dtype=torch.bool, device=dev)
        sel_sum = torch.zeros(Bs, d, device=dev)
        mind = torch.full((Bs, n), float("inf"), device=dev)
        logp = torch.zeros(Bs, device=dev)
        facs = []
        for t in range(p):
            cand = ~selected
            ctx = (h_sum - sel_sum) / cand.sum(1, keepdim=True)                       # eq. (11)
            if self.state_aware:
                r = torch.where(torch.isinf(mind), torch.full_like(mind, math.sqrt(2.0)), mind)
                ctx = ctx + (r.mean(1, keepdim=True)) * self.w_obj
            g = self.glimpse.attend(ctx.unsqueeze(1), Kg, Vg, cand[:, None, None, :])  # MTH context
            q = self.Wq_c(g)                                                           # (Bs,1,d)
            u = (q @ Kc).squeeze(1)                                                    # eq. (13)
            if self.state_aware:
                u = u + (q.squeeze(1) @ self.w_r).unsqueeze(1) * r
            u = u / math.sqrt(d)
            u = (self.C * torch.tanh(-u)).masked_fill(selected, float("-inf"))         # eq. (14)
            lp = torch.log_softmax(u, dim=-1)                                          # eq. (15)
            f = lp.argmax(-1) if greedy else torch.multinomial(lp.exp(), 1).squeeze(1)
            logp = logp + lp[ar, f]
            facs.append(f)
            selected = selected | F.one_hot(f, n).bool()
            sel_sum = sel_sum + (h[0, f] if Bh == 1 else h[ar, f])
            mind = torch.minimum(mind, dist[0, f] if Bh == 1 else dist[ar, f])
        return torch.stack(facs, 1), logp, mind.sum(-1)


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def greedy_cost(model, coords, p, k_pct, chunk=1024):
    model.eval()
    out = []
    for i in range(0, coords.size(0), chunk):
        h, dist = model.encode(coords[i:i + chunk], k_pct)
        out.append(model.decode(h, dist, p, greedy=True)[2])
    return torch.cat(out)


def train(n, p, k_pct, epochs=50, batches_per_epoch=50, batch_size=256, lr=1e-4, lr_decay=0.98,
          val_size=5000, exp_beta=0.8, max_grad_norm=1.0, seed=1234, device="cuda",
          ckpt_dir=None, tag=None, log=print, model_kwargs=None, decay_every_batches=None, init_ckpt=None):
    """REINFORCE + greedy rollout baseline. Returns (final baseline model = best policy that passed validation, history).
    decay_every_batches: None -> lr x lr_decay per epoch. 500 -> per-batch decay as in the paper
                         (an epoch of the paper = 500 batches) -> lr = lr0 * lr_decay^(batches/500)
    init_ckpt: resume from a checkpoint (model and baseline loaded, lr continues from the batch count)"""
    from scipy.stats import ttest_rel

    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    val = random_instances(val_size, n, device, gen)          # fixed validation set for the baseline-update test
    bl_model, bl_val, ema = None, None, None
    history, start_batches = [], 0
    if init_ckpt:
        model, ck = load_model(init_ckpt, device)
        history = list(ck.get("history", []))
        tc = ck.get("train_config", {})
        start_batches = tc.get("total_batches", tc.get("epochs", 0) * tc.get("batches_per_epoch", 0))
        bl_model = copy.deepcopy(model)
        bl_val = greedy_cost(bl_model, val, p, k_pct)
        log(f"[resume] {init_ckpt} - {start_batches} batches so far, baseline validation cost {bl_val.mean():.4f}")
    else:
        model = WangGAT(**(model_kwargs or {})).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if decay_every_batches:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda b: lr_decay ** ((start_batches + b) / decay_every_batches))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_decay ** e)
    tag = tag or f"n{n}_p{p}"
    ep0 = len(history)
    t_start = time.time()
    for ep in range(epochs):
        model.train()
        t_ep = time.time()
        costs = []
        for _ in range(batches_per_epoch):
            coords = random_instances(batch_size, n, device)
            h, dist = model.encode(coords, k_pct)
            _, logp, cost = model.decode(h, dist, p)
            if bl_model is None:                                 # first epoch: exponential baseline
                m = cost.mean().detach()
                ema = m if ema is None else exp_beta * ema + (1 - exp_beta) * m
                bl = ema
            else:                                                # greedy rollout baseline
                bl = greedy_cost(bl_model, coords, p, k_pct)
            loss = ((cost - bl) * logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
            if decay_every_batches:
                sched.step()
            costs.append(cost.mean().item())
        if not decay_every_batches:
            sched.step()

        cand_val = greedy_cost(model, val, p, k_pct)
        if bl_model is None:
            bl_model, bl_val, updated, pval = copy.deepcopy(model), cand_val, True, float("nan")
        else:
            _, pv = ttest_rel(cand_val.cpu().numpy(), bl_val.cpu().numpy())
            pval = float(pv) / 2.0                               # one-sided test
            updated = bool(cand_val.mean() < bl_val.mean()) and pval < 0.05
            if updated:
                bl_model, bl_val = copy.deepcopy(model), cand_val
        rec = dict(epoch=ep0 + ep + 1, train_cost=float(np.mean(costs)), val_greedy=float(cand_val.mean()),
                   baseline_val=float(bl_val.mean()), baseline_updated=updated, p_value=pval,
                   epoch_sec=time.time() - t_ep, elapsed_min=(time.time() - t_start) / 60,
                   lr=sched.get_last_lr()[0])
        history.append(rec)
        eta = rec["elapsed_min"] / (ep + 1) * (epochs - ep - 1)
        log(f"[{tag}] ep {ep0 + ep + 1:3d}/{ep0 + epochs}  train {rec['train_cost']:.4f}  val {rec['val_greedy']:.4f}  "
            f"best {rec['baseline_val']:.4f}{' *' if updated else '  '}  {rec['epoch_sec']:.1f}s/ep  "
            f"about {eta:.1f} min left")
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(dict(model=bl_model.state_dict(), model_config=bl_model.config,
                            train_config=dict(n=n, p=p, k_pct=k_pct, epochs=ep0 + epochs,
                                              batches_per_epoch=batches_per_epoch, batch_size=batch_size,
                                              lr=lr, lr_decay=lr_decay, seed=seed,
                                              decay_every_batches=decay_every_batches,
                                              total_batches=start_batches + (ep + 1) * batches_per_epoch,
                                              resumed_from=init_ckpt),
                            history=history), os.path.join(ckpt_dir, f"wang_{tag}.pt"))
    return bl_model, history


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = WangGAT(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def solve_instance(model, xy, p, k_pct, n_samples=1280, sample_chunk=1280, device="cuda"):
    """Solve one benchmark instance: best of the greedy solution and n_samples samples (Sec. 5.1.4: 1280 samples).
    Returns (facility indices np.array, cost in normalised coordinates, run time [s])."""
    model.eval()
    c = torch.tensor(normalize_coords(xy), dtype=torch.float32, device=device).unsqueeze(0)
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    h, dist = model.encode(c, k_pct)
    F_best, _, c_best = model.decode(h, dist, p, greedy=True)
    F_best, c_best = F_best[0], c_best[0]
    done = 0
    while done < n_samples:
        m = min(sample_chunk, n_samples - done)
        Fs, _, cs = model.decode(h, dist, p, n_samples=m) if m > 1 else model.decode(h, dist, p)
        i = int(cs.argmin())
        if cs[i] < c_best:
            F_best, c_best = Fs[i], cs[i]
        done += m
    if cuda:
        torch.cuda.synchronize()
    return F_best.cpu().numpy(), float(c_best), time.perf_counter() - t0


def pmp_objective(D, facilities):
    """Objective with the integer distance matrix D: sum_i min_{j in F} D[i,j]."""
    return int(np.asarray(D)[:, np.asarray(facilities)].min(axis=1).sum())
