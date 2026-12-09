# -*- coding: utf-8 -*-
"""
01_profile_aiam.py - finds the bottleneck of AIAM training speed.
Output: basic GPU throughput (matmul TFLOPS) and, per batch size x computation path (dense/sparse), the time (ms) of
        env.inputs / policy forward (no_grad) / forward+backward and the peak GPU memory
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from aiam import AIAM, PMPEnv  # noqa: E402
from torch.distributions import Categorical


def timeit(fn, rep=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / rep * 1000


def main():
    dev = torch.device("cuda")
    print(f"GPU {torch.cuda.get_device_name(0)}, memory {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB, "
          f"torch {torch.__version__}")
    a = torch.randn(4096, 4096, device=dev)
    ms = timeit(lambda: a @ a)
    print(f"matmul 4096^2: {ms:.1f} ms -> {2 * 4096**3 / ms / 1e9:.2f} TFLOPS (RTX 4060 laptop normal ~ 10-15)")
    del a
    model = AIAM().to(dev)
    for n, m, same in ((100, 100, True), (50, 20, False)):
        for B in (64, 128, 256):
            for dense_max, amp in ((2_000_000, False), (2_000_000, True)):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                U = torch.rand(B, n, 2, device=dev)
                Fc = U if same else torch.rand(B, m, 2, device=dev)
                env = PMPEnv(U, Fc, 10 if same else 8, knn=20, dense_max=dense_max)
                st = env.init_random()
                t_in = timeit(lambda: env.inputs(st))
                g = env.inputs(st)

                ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp)  # noqa: E731

                def fwd():
                    with torch.no_grad(), ac():
                        u, f, lr, li = model.policy(g)
                        model.critic(u, f, st["best"])

                def fb():
                    model.zero_grad(set_to_none=True)
                    with ac():
                        u, f, lr, li = model.policy(g)
                        v = model.critic(u.detach(), f.detach(), st["best"])
                    lr, li = lr.float(), li.float()
                    r = Categorical(logits=lr).sample()
                    lp = Categorical(logits=lr).log_prob(r) + Categorical(logits=li).log_prob(li.argmax(1))
                    (lp.mean() + v.float().mean()).backward()

                t_f = timeit(fwd)
                t_fb = timeit(fb)
                mem = torch.cuda.max_memory_allocated() / 2**30
                path = ("dense" if env.dense else "sparse") + ("+bf16" if amp else "")
                rnd = 5 * (t_in + t_f) + 15 * (t_in + t_fb)          # PPO 1 round (n_step 5, PPO epoch 3)
                ep = rnd * 20 * (12800 / B) / 60000                   # T_train 100 -> 20 rounds, 12,800 instances per epoch
                print(f"n={n:3d} m={m:3d} B={B:3d} {path:11s}: inputs {t_in:6.1f} ms, forward {t_f:6.1f} ms, "
                      f"forward+backward {t_fb:7.1f} ms, peak memory {mem:5.2f} GB -> {ep:6.1f} min per epoch", flush=True)


if __name__ == "__main__":
    main()
