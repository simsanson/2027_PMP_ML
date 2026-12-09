# -*- coding: utf-8 -*-
"""
00_test_aiam.py - self-check of the AIAM implementation; run once before training.
    python 00_test_aiam.py        -> last line 'all checks passed'
Checks: (0) dense path = sparse path, (1) objective = numpy computation, (2) swap transition and reward,
        (3) facility-side scatter softmax sums to 1, (4) policy masks (removal in P_t, insertion in F minus P_t),
        (5) no NaN in the backward pass and gradients for every parameter, (6) greedy solve returns p facilities
        with a monotone best solution, (7) the same checks on the GPU if available
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from aiam import AIAM, PMPEnv, solve  # noqa: E402
from train_aiam import ppo_round  # noqa: E402


class A:
    n_step, k_epochs, clip, gamma, ent, max_grad = 2, 1, 0.1, 0.999, 0.0, 0.5


def check(dev):
    torch.manual_seed(0)
    B, n, m, p = 3, 30, 12, 4
    U = torch.rand(B, n, 2, device=dev)
    Fc = torch.rand(B, m, 2, device=dev)
    env = PMPEnv(U, Fc, p, knn=5, hist=6)
    st = env.init_random(torch.Generator(device=dev).manual_seed(1))
    assert (st["sol"].sum(1) == p).all()
    # (1) objective
    D = np.linalg.norm(U.cpu().numpy()[:, :, None] - Fc.cpu().numpy()[:, None], axis=-1)
    for b in range(B):
        ref = D[b][:, st["sol"][b].cpu().numpy()].min(1).sum()
        assert abs(ref - float(st["obj"][b])) < 1e-4, (ref, float(st["obj"][b]))
    # (2) transition
    r = st["sol"].float().argmax(1)
    i = (~st["sol"]).float().argmax(1)
    st2, rew = env.step(st, r, i)
    assert (st2["sol"].sum(1) == p).all() and not st2["sol"][torch.arange(B), r].any()
    assert st2["sol"][torch.arange(B), i].all() and (st2["hist"][:, -1] == r).all()
    assert (rew >= 0).all() and (st2["best"] <= st["best"] + 1e-6).all()
    # (0) dense path = sparse path (same edge set)
    envd = PMPEnv(U, Fc, p, knn=5, hist=6)                  # small n*m -> dense
    envs = PMPEnv(U, Fc, p, knn=5, hist=6, dense_max=0)     # forced sparse
    assert envd.dense and not envs.dense
    mt = AIAM(d=32, H=4, layers=2, ff=64).to(dev)
    with torch.no_grad():
        for q in mt.parameters():                           # make the bias terms non-zero too
            q.add_(0.1 * torch.randn_like(q))
        gd, gs = envd.inputs(st2), envs.inputs(st2)
        od, os_ = mt.policy(gd), mt.policy(gs)
    for x, y in zip(od, os_):
        assert torch.allclose(x, y, atol=1e-4, rtol=1e-4), float((x - y).abs().max())
    print(f"  [{dev}] dense = sparse (max difference {max(float((x - y).abs().max()) for x, y in zip(od, os_)):.2e})")
    # (3) scatter softmax: weights sum to 1 for every facility with incoming edges
    model = AIAM(d=32, H=4, layers=2, ff=64).to(dev)
    g = PMPEnv(U, Fc, p, knn=5, hist=6, dense_max=0).inputs(st2)
    lay = model.layers[0]
    u, f = model.emb_u(g["xu"]), model.emb_f(g["xf"])
    nbr = g["nbr"]
    K = nbr.size(2)
    gidx = (nbr + torch.arange(B, device=dev).view(B, 1, 1) * m).reshape(-1)
    keep = (~g["emask"]).reshape(-1)
    s = torch.randn(gidx.numel(), 4, device=dev).masked_fill(~keep.unsqueeze(1), -1e9)
    mx = torch.full((B * m, 4), -1e9, device=dev).scatter_reduce(
        0, gidx.unsqueeze(1).expand(-1, 4), s, reduce="amax", include_self=True)
    e = torch.exp(s - mx[gidx]) * keep.unsqueeze(1).float()
    den = torch.zeros(B * m, 4, device=dev).index_add_(0, gidx, e)
    w = e / (den[gidx] + 1e-12)
    tot = torch.zeros(B * m, 4, device=dev).index_add_(0, gidx, w)
    has = torch.zeros(B * m, device=dev).index_add_(0, gidx, keep.float()) > 0
    assert torch.allclose(tot[has], torch.ones_like(tot[has]), atol=1e-5)
    uu, ff = lay(u, f, g)
    assert uu.shape == (B, n, 32) and ff.shape == (B, m, 32) and torch.isfinite(uu).all() and torch.isfinite(ff).all()
    # edge layout: the last two edges = phi1, phi2
    v, idx = env.assign(st2["sol"])
    assert (nbr[..., K - 2:] == idx).all() and (g["rel"][..., K - 2] == 1).all() and (g["rel"][..., K - 1] == 2).all()
    # (4) masks
    _, _, lr, li = model.policy(g)
    pr, pi = torch.softmax(lr, 1), torch.softmax(li, 1)
    assert pr[~st2["sol"]].sum().item() < 1e-6 and pi[st2["sol"]].sum().item() < 1e-6
    # (5) backward pass (one PPO round)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = [q.detach().clone() for q in model.parameters()]
    st3, s_ = ppo_round(model, env, st2, opt, A)
    assert all(math.isfinite(x) for x in s_.values()), s_
    changed = sum(int(not torch.equal(b0, q.detach())) for b0, q in zip(before, model.parameters()))
    nparam = len(before)
    missing = [nm for nm, q in model.named_parameters() if q.grad is None]
    print(f"  [{dev}] PPO stats {s_}, updated parameters {changed}/{nparam}, parameters without gradient {missing}")
    assert not missing, missing
    # (6) greedy solve
    res, obj0 = solve(model, env, steps=30, checkpoints=(10, 20, 30))
    b10, b20, b30 = (res[k][1] for k in (10, 20, 30))
    assert (b20 <= b10 + 1e-6).all() and (b30 <= b20 + 1e-6).all() and (b10 <= obj0 + 1e-6).all()
    assert (res[30][0].sum(1) == p).all()
    for b in range(B):
        ref = D[b][:, res[30][0][b].cpu().numpy()].min(1).sum()
        assert abs(ref - float(b30[b])) < 1e-4
    # users = facilities (benchmark structure) + greedy initial solution
    U2 = torch.rand(2, 40, 2, device=dev)
    env2 = PMPEnv(U2, U2, 5, knn=20)
    sg = env2.init_greedy()
    sr = env2.init_random(torch.Generator(device=dev).manual_seed(3))
    assert (sg["sol"].sum(1) == 5).all() and (sg["obj"] < sr["obj"]).all()
    res2, _ = solve(model, env2, steps=20, checkpoints=(20,), init="greedy")
    assert (res2[20][0].sum(1) == 5).all()
    print(f"  [{dev}] passed: objective, transition, softmax, masks, backward, solve (greedy init {sg['obj'].tolist()} "
          f"< random {sr['obj'].tolist()})")


if __name__ == "__main__":
    check(torch.device("cpu"))
    if torch.cuda.is_available():
        check(torch.device("cuda"))
    print("all checks passed")
