"""
01_gen_gap.py - generator of training instances that follow the Gap-A/B/C rules (for the ML methods)

Rules verified on the original Kochetov-Ivanenko set (90 instances): same distribution, different random numbers.
  - n = 100 (100 facilities = 100 clients), 1,000 assignable (facility, client) pairs, no duplicate pair
  - Gap-A: every client has exactly 10 facilities (facility degree free)
  - Gap-B: every facility has exactly 10 clients (client degree free, but every client has at least one)
  - Gap-C: both sides exactly 10 (10-regular bipartite graph; start from a circulant graph and randomise
           with degree-preserving double swaps)
  - costs: uniform on {0,1,2,3,4}
  - p = minimum number of facilities covering all clients (minimum set cover). In the originals p equals the
        minimum cover in A 30/30 and B 27/30, and B 3/30 use +1 -> here B adds +1 with probability 0.1
        (a p below the minimum cover would make the instance infeasible). The minimum cover is computed with
        HiGHS (scipy.milp); if not proven within 20 s the cover found is used (still feasible).
Usage:
    python 01_gen_gap.py                          # 300 train + 50 valid per class (default), 8 processes
    python 01_gen_gap.py --train 1000 --valid 0 --workers 14 --out <data>/gap_rl --seed-offset 5000000
                                                  # extra training data for the Gap-adapted GAT-RL (11_hdml_factorial)
Output: <data>/gap_train/{train,valid}/gen{a,b,c}_<seed>.pmp.gz and <data>/gap_train/index_gen.csv
  - seeds: training from 0 (+ offset), validation from 1,000,000 (disjoint)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402

N, DEG = 100, 10
B_PLUS1 = 0.1


def min_cover(fac, cli, time_limit=20):
    """Minimum number of facilities covering all clients (set cover)."""
    import scipy.sparse as sp
    from scipy.optimize import Bounds, LinearConstraint, milp
    A = sp.csr_matrix((np.ones(len(fac)), (cli, fac)), shape=(N, N))
    r = milp(np.ones(N), constraints=[LinearConstraint(A, 1, np.inf)], integrality=np.ones(N),
             bounds=Bounds(0, 1), options={"time_limit": time_limit})
    return int(round(r.fun)), r.status == 0


def pairs_a(rng):
    fac = np.concatenate([rng.choice(N, DEG, replace=False) for _ in range(N)])
    cli = np.repeat(np.arange(N), DEG)
    return fac, cli


def pairs_b(rng):
    while True:
        cli = np.concatenate([rng.choice(N, DEG, replace=False) for _ in range(N)])
        if len(np.unique(cli)) == N:                     # every client is linked to at least one facility
            return np.repeat(np.arange(N), DEG), cli


def pairs_c(rng, swaps=20000):
    """10-regular bipartite graph: circulant layout (client i <-> facilities i..i+9), shuffled by random double swaps."""
    cli = np.repeat(np.arange(N), DEG)
    fac = (cli + np.tile(np.arange(DEG), N)) % N
    edges = set(zip(fac.tolist(), cli.tolist()))
    E = list(edges)
    for _ in range(swaps):
        a, b = rng.integers(len(E), size=2)
        (f1, c1), (f2, c2) = E[a], E[b]
        if f1 == f2 or c1 == c2 or (f1, c2) in edges or (f2, c1) in edges:
            continue
        edges -= {(f1, c1), (f2, c2)}
        edges |= {(f1, c2), (f2, c1)}
        E[a], E[b] = (f1, c2), (f2, c1)
    E = np.array(sorted(edges))
    return E[:, 0], E[:, 1]


def generate(cls, seed):
    rng = np.random.default_rng(seed)
    fac, cli = {"a": pairs_a, "b": pairs_b, "c": pairs_c}[cls](rng)
    cost = rng.integers(0, 5, size=len(fac))
    mc, proven = min_cover(fac, cli)
    p = mc + (1 if cls == "b" and rng.random() < B_PLUS1 else 0)
    order = np.lexsort((cli, fac))                       # sort by facility, then client, as in the originals
    return p, np.stack([fac[order], cli[order], cost[order]], axis=1).astype(np.int64), mc, proven


def check(cls, P):
    fac, cli = P[:, 0], P[:, 1]
    assert len(P) == N * DEG and len(set(zip(fac.tolist(), cli.tolist()))) == len(P)
    cd, fd = np.bincount(cli, minlength=N), np.bincount(fac, minlength=N)
    assert cd.min() >= 1
    if cls in "ac":
        assert (cd == DEG).all()
    if cls in "bc":
        assert (fd == DEG).all()


def make_one(job):
    import gzip
    split, cls, seed, out = job
    p, P, mc, proven = generate(cls, seed)
    check(cls, P)
    fn = f"gen{cls}_{seed}.pmp.gz"
    with gzip.open(os.path.join(out, split, fn), "wt", encoding="utf-8", newline="\n") as f:
        f.write(f"NAME gen{cls}_{seed}\nSOURCE GEN{cls.upper()}\nTYPE SPARSE\nN {N}\nN_ORIG {N}\nP {p}\n"
                f"M {len(P)}\nEDGE_WEIGHT_TYPE SPARSE\n"
                f"DISTANCE Gap-{cls.upper()} rule generator (01_gen_gap.py), seed {seed}\nDATA\n")
        for r in P:
            f.write(f"{r[0]} {r[1]} {r[2]}\n")
    return dict(split=split, file=os.path.join(split, fn), cls=cls.upper(), seed=seed, n=N, p=p,
                min_cover=mc, cover_proven=proven)


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--valid", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-offset", type=int, default=0, help="offset added to training seeds (keeps extra sets disjoint)")
    ap.add_argument("--out", default=paths.GEN)
    a = ap.parse_args()
    jobs = []
    for split, count, base in (("train", a.train, a.seed_offset), ("valid", a.valid, 1_000_000)):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        for ci, cls in enumerate("abc"):
            jobs += [(split, cls, base + ci * 100_000 + k, a.out) for k in range(count)]
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(make_one, jobs), 1):
            rows.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} generated", flush=True)
    df = pd.DataFrame(rows).sort_values(["split", "cls", "seed"])
    df.to_csv(os.path.join(a.out, "index_gen.csv"), index=False)
    print(df.groupby(["split", "cls"]).p.value_counts().to_string())
    print(f"=== done: {len(rows)} -> {a.out} ===")


if __name__ == "__main__":
    main()
