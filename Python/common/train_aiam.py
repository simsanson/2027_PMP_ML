# -*- coding: utf-8 -*-
"""
train_aiam.py - n-step PPO training of AIAM (run through 03_liang2025_aiam/02_train_aiam.py).

Usage (GPU):
    python 02_train_aiam.py --cfg pmp50 --smoke        # functional check + estimated time per epoch
    python 02_train_aiam.py --cfg pmp50 --epochs 50    # stage A: PMP50 setting of the paper (compare with Table 2)
    python 02_train_aiam.py --cfg bench --epochs 40    # stage B: benchmark model (n = m = 100, users = facilities, p in {5,10,20,33})
    (resume after an interruption: the same command with --resume; --amp for bfloat16 mixed precision)
Settings (Sec. 4.1, Table 1)
    pmp50 : 50 users, 20 candidate facilities, p 8      pmp100: 100, 50, 15      pmp200: 200, 100, 30
    bench : 100 nodes (users = candidate facilities, as in the benchmarks), p drawn per batch from {5, 10, 20, 33}
            (same n = 100 and p range as Wang's stage-B models M5/M10/M20/M33; AIAM is a swap policy, so one model)
    12,800 instances per epoch (new instances in every batch), hidden 128, 3 encoder layers, 8 heads,
    Adam, actor lr 1e-5, critic lr 5e-4 (Table 1). Batch 640 -> default 128 (RTX 4060 8 GB)
    PPO (values not given in the paper follow N2S, Ma et al. 2022): T_train 100 steps, n_step 5, 3 PPO epochs, clip 0.1,
    gamma 0.999, gradient norm 0.5
Output: 03_liang2025_aiam/checkpoints/aiam_<cfg>.pt (best validation), aiam_<cfg>_last.pt, results/train_<cfg>.csv
Also imported by 00_test_aiam.py (ppo_round).
"""
import argparse
import csv
import math
import os
import sys
import time

import torch
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from aiam import AIAM, PMPEnv, solve, save_model, load_model  # noqa: E402

CKPT = paths.step("aiam", "checkpoints")
RES = paths.results("aiam")
CFGS = {  # n users, m candidate facilities, list of p, users = facilities
    "pmp50": (50, 20, [8], False),
    "pmp100": (100, 50, [15], False),
    "pmp200": (200, 100, [30], False),
    "bench": (100, 100, [5, 10, 20, 33], True),
}


def make_env(cfg, B, p, device, gen, knn):
    n, m, _, same = CFGS[cfg]
    U = torch.rand(B, n, 2, device=device, generator=gen)
    Fc = U if same else torch.rand(B, m, 2, device=device, generator=gen)
    return PMPEnv(U, Fc, p, knn=knn)


def value_input(env, st):
    return st["best"] * env.ds / env.n


def autocast(a):
    """--amp: network forward pass in bfloat16 mixed precision (softmax, loss and environment in float32)."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp)


def forward(model, env, st, a, critic_detach=False):
    g = env.inputs(st)
    with autocast(a):
        u, f, lr, li = model.policy(g)
        if critic_detach:
            u, f = u.detach(), f.detach()
        v = model.critic(u, f, value_input(env, st))
    return lr.float(), li.float(), v.float()


def ppo_round(model, env, st, opt, a):
    S, A, LP, V, R = [], [], [], [], []
    with torch.no_grad():
        for _ in range(a.n_step):
            lr, li, v = forward(model, env, st, a)
            dr, di = Categorical(logits=lr), Categorical(logits=li)
            r, i = dr.sample(), di.sample()
            S.append(st)
            A.append((r, i))
            LP.append(dr.log_prob(r) + di.log_prob(i))
            V.append(v)
            st, rew = env.step(st, r, i)
            R.append(rew)
        ret = forward(model, env, st, a)[2]
    rets = []
    for rew in reversed(R):
        ret = rew + a.gamma * ret
        rets.insert(0, ret)
    rets = torch.stack(rets)                                   # (n_step, B)
    vals = torch.stack(V)
    adv = rets - vals
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = dict(reward=float(torch.stack(R).sum(0).mean()), actor=0.0, value=0.0)
    for _ in range(a.k_epochs):
        opt.zero_grad(set_to_none=True)
        for k in range(a.n_step):
            lr, li, v = forward(model, env, S[k], a, critic_detach=True)
            dr, di = Categorical(logits=lr), Categorical(logits=li)
            r, i = A[k]
            lp = dr.log_prob(r) + di.log_prob(i)
            ratio = torch.exp(lp - LP[k])
            l_act = -torch.min(ratio * adv[k], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[k]).mean()
            vc = vals[k] + (v - vals[k]).clamp(-a.clip, a.clip)
            l_v = torch.max((v - rets[k]) ** 2, (vc - rets[k]) ** 2).mean()
            ent = (dr.entropy() + di.entropy()).mean()
            loss = (l_act + l_v - a.ent * ent) / a.n_step
            loss.backward()
            stats["actor"] += l_act.item() / (a.n_step * a.k_epochs)
            stats["value"] += l_v.item() / (a.n_step * a.k_epochs)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad)
        opt.step()
    return st, stats


def validate(model, val, steps):
    """Best objective after `steps` greedy swaps on the fixed validation set (mean distance per user, normalised coordinates)."""
    out = {}
    for p, env in val.items():
        res, obj0 = solve(model, env, steps=steps, checkpoints=(steps,), init="random", seed=0)
        out[p] = (float(res[steps][1].mean()) / env.n, float(obj0.mean()) / env.n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices=list(CFGS), required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--per-epoch", type=int, default=12800, help="instances per epoch (paper: 12,800)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--t-train", type=int, default=100, help="swaps per batch")
    ap.add_argument("--n-step", type=int, default=5)
    ap.add_argument("--k-epochs", type=int, default=3)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lr-actor", type=float, default=1e-5)
    ap.add_argument("--lr-critic", type=float, default=5e-4)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=20)
    ap.add_argument("--amp", action="store_true", help="bfloat16 mixed precision")
    ap.add_argument("--val-n", type=int, default=128, help="validation instances per p")
    ap.add_argument("--val-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    full_nb, full_t = max(1, a.per_epoch // a.batch), a.t_train        # for the estimated time of a full epoch
    if a.smoke:
        a.epochs, a.per_epoch, a.t_train, a.val_n, a.val_steps = 1, 2 * a.batch, 2 * a.n_step, 16, 20
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    tag = a.cfg + ("_smoke" if a.smoke else "")
    best_path = os.path.join(CKPT, f"aiam_{tag}.pt")
    last_path = os.path.join(CKPT, f"aiam_{tag}_last.pt")
    log_path = os.path.join(RES, f"train_{tag}.csv")
    ps = CFGS[a.cfg][2]

    cfg = dict(cfg=a.cfg, knn=a.knn, arch=dict(d=128, H=8, layers=3, ff=512, C=10.0), args=vars(a))
    start_ep, best_val = 0, math.inf
    if a.resume and os.path.exists(last_path):
        model, ck_cfg = load_model(last_path, dev)
        start_ep, best_val = ck_cfg.get("epoch", 0) + 1, ck_cfg.get("best_val", math.inf)
        print(f"resuming from epoch {start_ep} (best_val {best_val:.5f})")
    else:
        torch.manual_seed(a.seed)
        model = AIAM(**cfg["arch"]).to(dev)
        if os.path.exists(log_path):
            os.remove(log_path)
    opt = torch.optim.Adam([{"params": model.actor_parameters(), "lr": a.lr_actor},
                            {"params": model.critic.parameters(), "lr": a.lr_critic}])
    print(f"device {dev}, {sum(p.numel() for p in model.parameters()):,} parameters, cfg {a.cfg} {CFGS[a.cfg]}")

    vgen = torch.Generator(device=dev).manual_seed(12345)
    val = {p: make_env(a.cfg, a.val_n, p, dev, vgen, a.knn) for p in ps}
    gen = torch.Generator(device=dev).manual_seed(a.seed + 1000 * start_ep)
    pgen = torch.Generator().manual_seed(a.seed + 1000 * start_ep)
    nb = max(1, a.per_epoch // a.batch)

    for ep in range(start_ep, a.epochs):
        model.train()
        t0 = time.perf_counter()
        acc = dict(reward=0.0, actor=0.0, value=0.0)
        rounds = 0
        for b in range(nb):
            p = ps[int(torch.randint(len(ps), (1,), generator=pgen))]
            env = make_env(a.cfg, a.batch, p, dev, gen, a.knn)
            st = env.init_random(gen)
            for _ in range(a.t_train // a.n_step):
                st, s = ppo_round(model, env, st, opt, a)
                for k in acc:
                    acc[k] += s[k]
                rounds += 1
            if a.smoke or (b + 1) % 10 == 0:
                el = time.perf_counter() - t0
                est = el / (b + 1) * full_nb * full_t / a.t_train / 60
                print(f"  epoch {ep} batch {b + 1}/{nb} p={p} {el:.1f}s "
                      f"(estimated {est:.1f} min per full epoch)", flush=True)
        tr = time.perf_counter() - t0
        v = validate(model, val, a.val_steps)
        vm = sum(x[0] for x in v.values()) / len(v)
        row = dict(epoch=ep, train_sec=round(tr, 1), reward=acc["reward"] / rounds, actor=acc["actor"] / rounds,
                   value=acc["value"] / rounds, val=vm, **{f"val_p{p}": v[p][0] for p in ps},
                   **{f"init_p{p}": v[p][1] for p in ps})
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if fh.tell() == 0:
                w.writeheader()
            w.writerow(row)
        if vm < best_val:
            best_val = vm
            save_model(model, best_path, {**cfg, "epoch": ep, "best_val": best_val})
        save_model(model, last_path, {**cfg, "epoch": ep, "best_val": best_val})
        print(f"epoch {ep}: {tr / 60:.1f} min, reward {row['reward']:.4f}, actor {row['actor']:.4f}, "
              f"value {row['value']:.5f}, validation (distance per user, {a.val_steps} swaps) {vm:.5f} "
              + " ".join(f"p{p}:{v[p][0]:.4f}(init {v[p][1]:.4f})" for p in ps)
              + (" *" if vm <= best_val else ""), flush=True)
    print("=== done ===")


if __name__ == "__main__":
    main()
