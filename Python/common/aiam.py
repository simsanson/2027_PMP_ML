# -*- coding: utf-8 -*-
"""
aiam.py - re-implementation of Liang et al. (2025) AIAM: model (IAE + NRD + NID + Critic), batched environment, solver.

Paper: H. Liang et al., "AIAM: Adaptive interactive attention model for solving p-Median problem via
       deep reinforcement learning", Int. J. Appl. Earth Obs. Geoinf. 138 (2025) 104454.

As in the paper
  - improvement-heuristic MDP: state = (node features, current median set P_t, recent removal history H(t,K), objective),
    action = one swap (node f_r removed from P_t, node f_i inserted from F minus P_t), deterministic transition (nearest reassignment)
  - Interactive Attention Encoder: user score lambda^user, facility score lambda^fac, interaction score lambda^Int (eqs. 2-4),
    Int^user = lambda^user + lambda^Int, Int^fac = lambda^fac + lambda^Int, lambda^final = Int^user * Int^fac (eqs. 5-7),
    aggregation of user and facility values (eqs. 8-11), 8 heads, hidden 128, 3 layers, no positional encoding
  - Decoder: max-pooled global features (eqs. 12-13), NRD scores alpha_k (eq. 14), NID scores beta_j (eq. 18),
    MLP (H+4, 32, 32, 1) with the history features [c(.), I_last(1..3)] (eqs. 15, 19), C*tanh (eqs. 16, 20), softmax
  - Critic: 3-layer multi-head attention -> (local + mean global) 64-dim -> [max, mean, max, mean, g(sigma*)] =
    257 -> MLP (257, 128, 64, 1) (eqs. 22-24)
  - n-step PPO-Clip (eqs. 25-26), Adam, actor lr 1e-5, critic lr 5e-4 (Table 1), greedy selection at test time

Assumptions where the paper is silent or ambiguous
  A1 dimensions of eqs. (5)-(7): lambda^user (user-user), lambda^fac (facility-facility) and lambda^Int (user-facility)
     cannot be added as written -> all three scores are computed on (user i, facility j) pairs:
     lambda^user = q_user(u_i)*k_user(f_j), lambda^fac = q_fac(f_j)*k_fac(u_i),
     lambda^Int = q_int(u_i)*k_int(f_j) + assignment-relation bias + distance bias
  A2 the assignment relation (paragraph before eq. 1: nearest phi1 and second-nearest phi2 median) enters lambda^Int
     as a learned bias b[rel] (rel in {other, phi1, phi2})
  A3 cost: user i interacts only with its K nearest facilities (K=20, as Wang's k%=20) and phi1(i), phi2(i) (sparse attention)
  A4 input features: user [x, y, d1, d2, d2-d1], facility [x, y, is_median, assignment load]; distances scaled by
     sqrt(n)/10 (density normalisation)
  A5 the sum over i in eqs. (14) and (18) is a user mean (1/n) for scale stability
  A6 reward = improvement of the best solution (N2S, Ma et al. 2022): r_t = 10*(best_{t-1} - best_t)*(sqrt(n)/10)/n
  A7 initial solution = p random facilities (not stated in the paper); optional --init greedy (greedy addition)
  A8 history window of c(.) T = 20; NID independent of the removal decision (as described in the paper)

Computation path: if n*m <= dense_max (default 2e6) the same edge set is evaluated as (B,H,n,m) matrix products (dense),
  otherwise with gather/scatter (sparse). Both paths are mathematically identical (checked in 00_test_aiam.py).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

NEG = -1e9


# ============================================================================ common
def normalize_coords(xy):
    """Scale benchmark coordinates to [0,1] (same rule as Wang: one factor for both axes)."""
    xy = np.asarray(xy, dtype=np.float64)
    mn = xy.min(0)
    rng = float((xy.max(0) - mn).max())
    return (xy - mn) / (rng if rng > 0 else 1.0)


def gather_nodes(x, idx):
    """x (B,m,D), idx (B,n,K) -> (B,n,K,D)"""
    B, n, K = idx.shape
    D = x.size(-1)
    return x.gather(1, idx.reshape(B, n * K, 1).expand(-1, -1, D)).view(B, n, K, D)


# ============================================================================ environment
class PMPEnv:
    """Batched PMP environment. Users U (B,n,2), candidate facilities Fc (B,m,2). same=True: users = facilities (benchmark).
    State (dict): sol (B,m) bool, hist (B,T) long (recently removed nodes, -1 = none), best (B,), best_sol (B,m) bool"""

    def __init__(self, U, Fc, p, knn=20, hist=20, D=None, dense_max=2_000_000):
        self.U, self.Fc, self.p, self.T = U, Fc, int(p), hist
        self.D = torch.cdist(U, Fc) if D is None else D               # (B,n,m) distances in normalised coordinates
        self.B, self.n, self.m = self.D.shape
        self.ds = math.sqrt(self.n) / 10.0                             # A4 density normalisation
        self.K = min(self.m, knn)
        self.nbr = self.D.topk(self.K, dim=2, largest=False).indices  # (B,n,K) fixed neighbours
        self.ar = torch.arange(self.m, device=self.D.device)
        self.dense = self.n * self.m <= dense_max
        if self.dense:
            self.allow0 = torch.zeros(self.B, self.n, self.m, dtype=torch.bool, device=self.D.device).scatter_(
                2, self.nbr, True)
        assert 2 <= self.p < self.m

    # ---------------------------------------------------------------- initial solution
    def init_random(self, gen=None):
        r = torch.rand(self.B, self.m, device=self.D.device, generator=gen)
        idx = r.topk(self.p, dim=1).indices
        return self._make_state(torch.zeros(self.B, self.m, dtype=torch.bool, device=self.D.device)
                                .scatter_(1, idx, True))

    def init_greedy(self):
        """Greedy addition: add the facility with the largest objective decrease p times."""
        D = self.D
        cur = torch.full((self.B, self.n), float(D.max()) * 2 + 1, device=D.device)
        sol = torch.zeros(self.B, self.m, dtype=torch.bool, device=D.device)
        for _ in range(self.p):
            gain = (cur.unsqueeze(2) - D).clamp_min(0).sum(1).masked_fill(sol, -1.0)   # (B,m)
            j = gain.argmax(1)
            sol[torch.arange(self.B), j] = True
            cur = torch.minimum(cur, D[torch.arange(self.B), :, j])
        return self._make_state(sol)

    def _make_state(self, sol):
        obj = self.objective(sol)
        return dict(sol=sol, hist=torch.full((self.B, self.T), -1, dtype=torch.long, device=sol.device),
                    best=obj.clone(), best_sol=sol.clone(), obj=obj)

    # ---------------------------------------------------------------- assignment
    def assign(self, sol):
        Dm = self.D.masked_fill(~sol.unsqueeze(1), float("inf"))
        v, idx = Dm.topk(2, dim=2, largest=False)                     # (B,n,2) nearest and second-nearest median
        return v, idx

    def objective(self, sol):
        return self.assign(sol)[0][..., 0].sum(1)

    # ---------------------------------------------------------------- network inputs
    def inputs(self, st):
        sol, hist = st["sol"], st["hist"]
        v, idx = self.assign(sol)
        ds = self.ds
        d1, d2 = v[..., 0] * ds, v[..., 1] * ds
        xu = torch.cat([self.U, d1.unsqueeze(-1), d2.unsqueeze(-1), (d2 - d1).unsqueeze(-1)], -1)   # (B,n,5)
        load = torch.zeros(self.B, self.m, device=sol.device).scatter_add_(
            1, idx[..., 0], torch.ones_like(d1)) * (self.p / self.n)
        xf = torch.cat([self.Fc, sol.float().unsqueeze(-1), load.unsqueeze(-1)], -1)               # (B,m,4)
        # sparse interaction edges: K nearest facilities + phi1, phi2 (A2, A3)
        dup = (self.nbr == idx[..., 0:1]) | (self.nbr == idx[..., 1:2])
        nbr = torch.cat([self.nbr, idx], 2)                                                       # (B,n,K+2)
        z = torch.zeros(self.B, self.n, self.K, dtype=torch.long, device=sol.device)
        rel = torch.cat([z, torch.ones_like(idx[..., :1]), 2 * torch.ones_like(idx[..., :1])], 2)
        emask = torch.cat([dup, torch.zeros_like(idx, dtype=torch.bool)], 2)                      # True = excluded
        dist = self.D.gather(2, nbr) * ds
        # history features (A8): c(j) = removals of j in the last T steps / T, I_last(1..3) (cumulative)
        H = hist.unsqueeze(2) == self.ar.view(1, 1, -1)                                           # (B,T,m)
        c = H.float().sum(1) / self.T
        l1 = H[:, -1:].any(1).float()
        l2 = H[:, -2:].any(1).float()
        l3 = H[:, -3:].any(1).float()
        hf = torch.stack([c, l1, l2, l3], -1)                                                     # (B,m,4)
        if self.dense:
            reld = torch.zeros(self.B, self.n, self.m, dtype=torch.long, device=sol.device)
            reld.scatter_(2, idx[..., 0:1], 1)
            reld.scatter_(2, idx[..., 1:2], 2)
            allow = self.allow0 | (reld > 0)
            return dict(xu=xu, xf=xf, dense=True, allow=allow, reld=reld, distd=self.D * ds, hf=hf, sol=sol)
        return dict(xu=xu, xf=xf, dense=False, nbr=nbr, rel=rel, emask=emask, dist=dist, hf=hf, sol=sol)

    # ---------------------------------------------------------------- transition
    def step(self, st, r, i):
        """r: removed node (B,), i: inserted node (B,) -> new state, reward (A6)"""
        b = torch.arange(self.B, device=r.device)
        sol = st["sol"].clone()
        sol[b, r] = False
        sol[b, i] = True
        hist = torch.cat([st["hist"][:, 1:], r.unsqueeze(1)], 1)
        obj = self.objective(sol)
        better = obj < st["best"]
        best = torch.where(better, obj, st["best"])
        best_sol = torch.where(better.unsqueeze(1), sol, st["best_sol"])
        rew = 10.0 * (st["best"] - best) * self.ds / self.n
        return dict(sol=sol, hist=hist, best=best, best_sol=best_sol, obj=obj), rew


# ============================================================================ model
class IALayer(nn.Module):
    """One Interactive Attention Encoder layer (eqs. 2-11, assumptions A1-A3)."""

    def __init__(self, d=128, H=8, ff=512):
        super().__init__()
        self.H, self.dk = H, d // H

        def L():
            return nn.Linear(d, d, bias=False)

        self.q_user, self.k_user, self.q_fac, self.k_fac = L(), L(), L(), L()
        self.q_int, self.k_int, self.v_user, self.v_fac = L(), L(), L(), L()
        self.o_user, self.o_fac = nn.Linear(d, d), nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(3, H))
        self.dist_w = nn.Parameter(torch.zeros(H))
        self.n1u, self.n2u, self.n1f, self.n2f = (nn.LayerNorm(d) for _ in range(4))
        self.ffu = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.fff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def rel_term(self, rel):
        """Assignment-relation bias b[rel] (..., H). Indexing (rel_bias[rel]) makes the backward pass very slow because all
        atomic accumulations hit 3 rows (dense backward = 19x the forward) -> the same values are computed with mask products."""
        b = self.rel_bias
        r1 = (rel == 1).unsqueeze(-1).to(b.dtype)
        r2 = (rel == 2).unsqueeze(-1).to(b.dtype)
        return b[0] + r1 * (b[1] - b[0]) + r2 * (b[2] - b[0])

    def _post(self, u, f, hu, hf):
        u = self.n1u(u + self.o_user(hu))
        u = self.n2u(u + self.ffu(u))
        f = self.n1f(f + self.o_fac(hf))
        f = self.n2f(f + self.fff(f))
        return u, f

    def forward(self, u, f, g):
        return self.forward_dense(u, f, g) if g["dense"] else self.forward_sparse(u, f, g)

    def forward_dense(self, u, f, g):
        """Same edge set evaluated as (B,H,n,m) matrices (training, small and medium instances)."""
        B, n, d = u.shape
        m = f.size(1)
        H, dk = self.H, self.dk
        sc = 1.0 / math.sqrt(dk)

        def pu(lin):
            return lin(u).view(B, n, H, dk).transpose(1, 2)          # (B,H,n,dk)

        def pf(lin):
            return lin(f).view(B, m, H, dk).transpose(1, 2)          # (B,H,m,dk)

        lu = pu(self.q_user) @ pf(self.k_user).transpose(-1, -2) * sc                       # (B,H,n,m)
        lf = (pf(self.q_fac) @ pu(self.k_fac).transpose(-1, -2)).transpose(-1, -2) * sc
        li = (pu(self.q_int) @ pf(self.k_int).transpose(-1, -2) * sc
              + self.rel_term(g["reld"]).permute(0, 3, 1, 2)
              - g["distd"].unsqueeze(1) * self.dist_w.view(1, H, 1, 1))
        allow = g["allow"].unsqueeze(1)
        s = ((lu + li) * (lf + li)).clamp(-50.0, 50.0).masked_fill(~allow, NEG)
        a_u = torch.softmax(s, dim=-1)
        hu = (a_u @ pf(self.v_fac)).transpose(1, 2).reshape(B, n, d)
        a_f = torch.softmax(s, dim=-2) * allow
        has = g["allow"].any(1).to(u.dtype).view(B, m, 1)
        hf = (a_f.transpose(-1, -2) @ pu(self.v_user)).transpose(1, 2).reshape(B, m, d) * has
        return self._post(u, f, hu, hf)

    def forward_sparse(self, u, f, g):
        B, n, d = u.shape
        m = f.size(1)
        H, dk = self.H, self.dk
        nbr, rel, emask, dist = g["nbr"], g["rel"], g["emask"], g["dist"]
        K = nbr.size(2)
        sc = 1.0 / math.sqrt(dk)

        def fg(lin):                                   # gather facility-side projections onto edges (B,n,K,H,dk)
            return gather_nodes(lin(f), nbr).view(B, n, K, H, dk)

        def uq(lin):                                   # user-side projection (B,n,1,H,dk)
            return lin(u).view(B, n, 1, H, dk)

        lu = (uq(self.q_user) * fg(self.k_user)).sum(-1) * sc                      # lambda^user (B,n,K,H)
        lf = (fg(self.q_fac) * uq(self.k_fac)).sum(-1) * sc                         # lambda^fac
        li = ((uq(self.q_int) * fg(self.k_int)).sum(-1) * sc + self.rel_term(rel)
              - dist.unsqueeze(-1) * self.dist_w)                                    # lambda^Int (+ A2 bias)
        s = ((lu + li) * (lf + li)).clamp(-50.0, 50.0)                              # eqs. (5)-(7)
        s = s.masked_fill(emask.unsqueeze(-1), NEG)

        # user update: softmax over its own edges, aggregate facility values (eqs. 9, 11)
        a_u = torch.softmax(s, dim=2)
        hu = (a_u.unsqueeze(-1) * fg(self.v_fac)).sum(2).reshape(B, n, d)

        # facility update: softmax over incoming edges per facility (scatter), aggregate user values (eqs. 8, 10)
        gidx = (nbr + torch.arange(B, device=u.device).view(B, 1, 1) * m).reshape(-1)        # (E,)
        sf = s.reshape(-1, H)
        with torch.no_grad():
            mx = torch.full((B * m, H), NEG, device=u.device, dtype=sf.dtype).scatter_reduce(
                0, gidx.unsqueeze(1).expand(-1, H), sf, reduce="amax", include_self=True)
        keep = (~emask).reshape(-1, 1).to(sf.dtype)
        e = torch.exp(sf - mx[gidx]) * keep
        den = torch.zeros(B * m, H, device=u.device, dtype=sf.dtype).index_add_(0, gidx, e)
        w = e / (den[gidx] + 1e-12)
        vu = self.v_user(u).view(B, n, 1, H, dk).expand(B, n, K, H, dk).reshape(-1, H, dk)
        hf = torch.zeros(B * m, H, dk, device=u.device, dtype=sf.dtype).index_add_(
            0, gidx, w.unsqueeze(-1) * vu).reshape(B, m, d)
        return self._post(u, f, hu, hf)


class SwapDecoder(nn.Module):
    """Common structure of NRD / NID (eqs. 12-21). mask: selectable nodes."""

    def __init__(self, d=128, H=8):
        super().__init__()
        self.H, self.dk = H, d // H
        self.u_loc, self.u_glb = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.f_loc, self.f_glb = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.q_u, self.k_f = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.q_f, self.k_u = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(H + 4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                 nn.Linear(32, 1))

    def forward(self, u, f, hf, mask, C):
        B, m, d = f.shape
        H, dk = self.H, self.dk
        uh = self.u_loc(u) + self.u_glb(u.max(1, keepdim=True).values)             # eq. (12)
        fh = self.f_loc(f) + self.f_glb(f.max(1, keepdim=True).values)             # eq. (13)
        ub = uh.mean(1)                                                              # A5
        a = ((self.q_u(ub).view(B, 1, H, dk) * self.k_f(fh).view(B, m, H, dk)).sum(-1)
             + (self.q_f(fh).view(B, m, H, dk) * self.k_u(ub).view(B, 1, H, dk)).sum(-1)) / math.sqrt(dk)
        x = self.mlp(torch.cat([a, hf], -1)).squeeze(-1)                            # eqs. (15)/(19)
        return (C * torch.tanh(x)).masked_fill(~mask, NEG)                          # eqs. (16)/(20)


class Critic(nn.Module):
    """Value function (eqs. 22-24)."""

    def __init__(self, d=128, H=8, layers=3):
        super().__init__()
        self.att_u = nn.ModuleList(nn.MultiheadAttention(d, H, batch_first=True) for _ in range(layers))
        self.att_f = nn.ModuleList(nn.MultiheadAttention(d, H, batch_first=True) for _ in range(layers))
        self.nu = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.nf = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.yl, self.yg = nn.Linear(d, 64), nn.Linear(d, 64, bias=False)
        self.zl, self.zg = nn.Linear(d, 64), nn.Linear(d, 64, bias=False)
        self.mlp = nn.Sequential(nn.Linear(257, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, u, f, best):
        for a, nrm in zip(self.att_u, self.nu):
            u = nrm(u + a(u, u, u, need_weights=False)[0])
        for a, nrm in zip(self.att_f, self.nf):
            f = nrm(f + a(f, f, f, need_weights=False)[0])
        y = self.yl(u) + self.yg(u.mean(1, keepdim=True))
        z = self.zl(f) + self.zg(f.mean(1, keepdim=True))
        x = torch.cat([y.max(1).values, y.mean(1), z.max(1).values, z.mean(1), best.unsqueeze(1)], -1)
        return self.mlp(x).squeeze(-1)


class AIAM(nn.Module):
    def __init__(self, d=128, H=8, layers=3, ff=512, C=10.0):
        super().__init__()
        self.C = C
        self.emb_u = nn.Linear(5, d)
        self.emb_f = nn.Linear(4, d)
        self.med = nn.Parameter(torch.zeros(d))                     # median-feature embedding
        self.layers = nn.ModuleList(IALayer(d, H, ff) for _ in range(layers))
        self.nrd = SwapDecoder(d, H)
        self.nid = SwapDecoder(d, H)
        self.critic = Critic(d, H)

    def encode(self, g):
        u = self.emb_u(g["xu"])
        f = self.emb_f(g["xf"]) + g["sol"].float().unsqueeze(-1) * self.med
        for lay in self.layers:
            u, f = lay(u, f, g)
        return u, f

    def policy(self, g):
        u, f = self.encode(g)
        lr = self.nrd(u, f, g["hf"], g["sol"], self.C)        # removal: within P_t
        li = self.nid(u, f, g["hf"], ~g["sol"], self.C)       # insertion: within F \ P_t
        return u, f, lr, li

    def actor_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("critic.")]


# ============================================================================ solve (test: greedy)
@torch.no_grad()
def solve(model, env, steps=3000, checkpoints=(1000, 2000, 3000), init="random", seed=0, greedy=True,
          uniform=False):
    """uniform=True: uniform random swaps without the network (baseline).
    Returns {ckpt: (best_sol (B,m) bool, best (B,), elapsed s)}, initial objective (B,)"""
    model.eval()
    dev = env.D.device
    cuda = dev.type == "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = env.init_greedy() if init == "greedy" else env.init_random(gen)
    obj0 = st["obj"].clone()
    out = {}
    cps = set(checkpoints)
    for t in range(1, steps + 1):
        if uniform:
            lr = torch.zeros(env.B, env.m, device=dev).masked_fill(~st["sol"], NEG)
            li = torch.zeros(env.B, env.m, device=dev).masked_fill(st["sol"], NEG)
        else:
            _, _, lr, li = model.policy(env.inputs(st))
        if greedy and not uniform:
            r, i = lr.argmax(1), li.argmax(1)
        else:
            r = torch.multinomial(torch.softmax(lr, 1), 1, generator=gen).squeeze(1)
            i = torch.multinomial(torch.softmax(li, 1), 1, generator=gen).squeeze(1)
        st, _ = env.step(st, r, i)
        if t in cps:
            if cuda:
                torch.cuda.synchronize()
            out[t] = (st["best_sol"].clone(), st["best"].clone(), time.perf_counter() - t0)
    return out, obj0


def save_model(model, path, cfg):
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, path)


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["cfg"].get("arch", {})
    model = AIAM(**a).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["cfg"]
