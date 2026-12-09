# -*- coding: utf-8 -*-
"""
02_lns_large.py - auxiliary experiment: classical vs neural large-neighbourhood search on large instances with large p.

Instances: the 26 coordinate experiments with n >= 1,000 and p = n/10 (where classical GRASP stops at local optima
           with 0.2-2.6% gap)
Common conditions: the same start (GRASP solution of heur_solutions.csv), the same budget (--tl, default 300 s, start time
  excluded), 1 CPU thread (only the network forward pass on the GPU). Each improvement is logged as (time, objective)
  -> gaps at 30/60/120/300 s.
Methods
  ils    classical iterated local search: perturb with k = 3 random swaps -> fast swap (best improvement) to a local
         optimum -> accept if better
  lns    classical LNS: pick an open facility s uniformly at random, remove (destroy) the k = 10 open facilities nearest to
         s, and re-choose k facilities among the candidates in the ball around s by solving the sub-problem with Gurobi
         (repair, limit 10 s, 1 thread); all other facilities stay fixed.
  lnsa   lns + adaptive neighbourhood: after p consecutive failures k = 10 -> 20 -> 40 (ball = 6k); back to k = 10
         after an improvement
  nlns   neural LNS: as lns, but the destroy centre s is sampled from the AIAM removal policy (NRD)
         (checkpoint 03_liang2025_aiam/checkpoints/aiam_bench.pt)
  nlnsa  nlns + the same adaptive neighbourhood
Sub-problem (exact): min sum_{i in I} min(dfix_i, min_{j in S} c_ij), S subset of F_c, |S| = k
  dfix_i = distance to the nearest fixed open facility; I = clients that F_c can improve (variables only for c_ij < dfix_i)
Usage:
    python 02_lns_large.py --smoke                                  # 2 experiments x 3 methods x 20 s
    python 02_lns_large.py --methods ils lns --jobs 8               # CPU methods (26 x 2 x 300 s / 8 ~ 35 min)
    python 02_lns_large.py --methods lnsa --seeds 0 1 2 --jobs 8    # adaptive LNS
    python 02_lns_large.py --methods nlns nlnsa --seeds 0 --jobs 4  # GPU methods (52 x 300 s / 4 ~ 65 min)
Output: results/lns_summary.csv (run_id, method, seed, gap at 30/60/120/300 s, final gap, iterations, improvements),
        results/lns_traj.csv
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # torch + numpy (MKL) in one process (nlns)
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
HEUR = paths.HEUR_SOL
OPT = paths.OPT_SOL
REF = paths.REF
AIAM_DIR = paths.step("aiam")
SUM = os.path.join(HERE, "results", "lns_summary.csv")
TRAJ = os.path.join(HERE, "results", "lns_traj.csv")
CPS = (30, 60, 120, 300)


# ----------------------------------------------------------------------------- common
class State:
    """Open facility set and, per client, the nearest (d1, phi1) and second-nearest (d2) distances."""

    def __init__(self, C, F):
        self.C = C
        self.n, self.m = C.shape
        self.open = np.zeros(self.m, dtype=bool)
        self.open[np.asarray(F)] = True
        self.refresh()

    def refresh(self):
        Fi = np.nonzero(self.open)[0]
        sub = self.C[:, Fi]
        part = np.argpartition(sub, 1, axis=1)[:, :2]
        a, b = sub[np.arange(self.n), part[:, 0]], sub[np.arange(self.n), part[:, 1]]
        sw = b < a
        self.d1 = np.where(sw, b, a)
        self.d2 = np.where(sw, a, b)
        self.phi1 = Fi[np.where(sw, part[:, 1], part[:, 0])]
        self.obj = float(self.d1.sum())

    def facilities(self):
        return np.nonzero(self.open)[0]


def fast_swap(C, open_, deadline):
    """Best-improvement swaps up to a local optimum (or the deadline); same decomposition as heur_start.py."""
    n, m = C.shape
    rows = np.arange(n)
    while time.perf_counter() < deadline:
        Fi = np.nonzero(open_)[0]
        sub = C[:, Fi]
        o = np.argpartition(sub, 1, axis=1)[:, :2]
        a, b = sub[rows, o[:, 0]], sub[rows, o[:, 1]]
        sw = b < a
        d1, d2 = np.where(sw, b, a), np.where(sw, a, b)
        k1 = np.where(sw, o[:, 1], o[:, 0])
        A = np.minimum(C - d1[:, None], 0.0).sum(0)
        Mx = np.where(C >= d1[:, None], np.minimum(C, d2[:, None]) - d1[:, None], 0.0)
        B = np.zeros((len(Fi), m))
        np.add.at(B, k1, Mx)
        delta = A[None, :] + B
        delta[:, open_] = np.inf
        k = int(np.argmin(delta))
        r, j = divmod(k, m)
        if delta[r, j] >= -1e-9:
            return open_, True
        open_[Fi[r]] = False
        open_[j] = True
    return open_, False


def solve_sub(C, st, R, cand, tl, rng):
    """Sub-problem: re-choose the k removed facilities R among cand (candidates, R included). Returns k new facilities or None."""
    import gurobipy as gp
    k = len(R)
    keep = st.open.copy()
    keep[R] = False
    fixed = np.nonzero(keep)[0]
    dfix = st.C[:, fixed].min(1)
    Cc = st.C[:, cand]                                        # (n, |cand|)
    I = np.nonzero((Cc < dfix[:, None]).any(1))[0]
    if len(I) == 0:
        return None
    md = gp.Model()
    md.Params.OutputFlag, md.Params.Threads, md.Params.TimeLimit, md.Params.MIPGap = 0, 1, tl, 1e-6
    y = md.addMVar(len(cand), vtype="B")
    ii, jj = np.nonzero(Cc[I] < dfix[I, None])
    x = md.addMVar(len(ii), lb=0.0, ub=1.0)
    z = md.addMVar(len(I), lb=0.0, ub=1.0)
    import scipy.sparse as sp
    Aa = sp.csr_matrix((np.ones(len(ii)), (ii, np.arange(len(ii)))), shape=(len(I), len(ii)))
    md.addConstr(Aa @ x + z == 1)
    Ab = sp.csr_matrix((np.ones(len(ii)), (np.arange(len(ii)), jj)), shape=(len(ii), len(cand)))
    md.addConstr(x - Ab @ y <= 0)
    md.addConstr(y.sum() == k)
    md.setObjective(Cc[I[ii], jj] @ x + dfix[I] @ z)
    y.Start = np.isin(cand, R).astype(float)
    md.optimize()
    if md.SolCount == 0:
        return None
    return cand[y.X > 0.5]


def neighborhood(C, st, s, k, ball):
    """The k open facilities nearest to s (R) and the non-fixed candidates among the `ball` nodes around s (cand contains R)."""
    Fi = st.facilities()
    R = Fi[np.argsort(C[s, Fi])[:k]]
    near = np.argsort(C[s])[:ball]
    cand = np.union1d(R, near[~st.open[near]])
    return R, cand


# ----------------------------------------------------------------------------- methods
def run_method(method, inst, C, F0, z, tl, seed, policy=None, log=None):
    rng = np.random.default_rng(seed)
    st = State(C, F0)
    t0 = time.perf_counter()
    deadline = t0 + tl
    traj = [(0.0, st.obj)]
    iters = impr = 0
    adaptive = method.endswith("a")                 # lnsa / nlnsa: enlarge the neighbourhood on stagnation
    K = (10, 20, 40) if adaptive else (10,)
    lev = fails = esc = 0
    while time.perf_counter() < deadline:
        iters += 1
        if method == "ils":
            op = st.open.copy()
            Fi = np.nonzero(op)[0]
            for r in rng.choice(Fi, size=min(3, len(Fi)), replace=False):
                near = np.argsort(C[r])[1:11]
                near = near[~op[near]]
                if len(near):
                    op[r] = False
                    op[rng.choice(near)] = True
            op, _ = fast_swap(C, op, deadline)
            new = float(C[:, op].min(1).sum())
            if new < st.obj - 1e-9:
                st.open = op
                st.refresh()
        else:
            k = K[lev]
            ball = 6 * k
            if method.startswith("nlns"):
                p_rm = policy(st)
                s = int(rng.choice(len(p_rm), p=p_rm))
            else:
                s = int(rng.choice(st.facilities()))
            R, cand = neighborhood(C, st, s, min(k, len(st.facilities())), ball)
            left = deadline - time.perf_counter()
            if left <= 0.5:
                break
            S = solve_sub(C, st, R, cand, min(10.0, left), rng)
            if S is not None and len(S) == len(R):
                op = st.open.copy()
                op[R] = False
                op[S] = True
                new = float(C[:, op].min(1).sum())
                if new < st.obj - 1e-9:
                    st.open = op
                    st.refresh()
            if st.obj < traj[-1][1] - 1e-9:
                fails, lev = 0, 0
            else:
                fails += 1
                if fails >= len(st.facilities()) and lev + 1 < len(K):   # p consecutive failures -> next level
                    fails, lev, esc = 0, lev + 1, esc + 1
                    if log:
                        log(f"    {method} {time.perf_counter() - t0:7.1f}s stagnation -> k = {K[lev]}")
        if st.obj < traj[-1][1] - 1e-9:
            impr += 1
            traj.append((time.perf_counter() - t0, st.obj))
            if log:
                log(f"    {method} {time.perf_counter() - t0:7.1f}s obj={st.obj:.0f} gap={100 * (st.obj / z - 1):.3f}%")
    from pmp_io import objective
    obj = objective(inst, st.facilities())
    assert abs(obj - st.obj) < 0.5, (obj, st.obj)
    return traj, iters, impr, st.facilities()


def make_policy(inst, p, device="cuda"):
    """AIAM removal policy: removal probability of every open facility in the current solution (NRD softmax)."""
    import torch
    from aiam import PMPEnv, load_model, normalize_coords
    model, cfg = load_model(os.path.join(AIAM_DIR, "checkpoints", "aiam_bench.pt"), device)
    xy = torch.tensor(normalize_coords(inst["xy"]), dtype=torch.float32, device=device).unsqueeze(0)

    def policy(st):
        with torch.no_grad():
            env = policy.env
            sol = torch.tensor(st.open, device=device).unsqueeze(0)
            g = env.inputs(env._make_state(sol))
            _, _, lr, _ = model.policy(g)
            pr = torch.softmax(lr[0].float(), 0).double().cpu().numpy()
        pr = np.where(st.open, pr, 0.0)
        return pr / pr.sum()

    policy.env = PMPEnv(xy, xy, p, knn=cfg.get("knn", 20))
    return policy


def task(args):
    run_id, method, tl, seed, verbose = args
    from pmp_io import load_pmp
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    r = runs.loc[run_id]
    inst = load_pmp(os.path.join(CONV, r.file))
    p = int(r.p)
    C = inst["dist"].astype(np.float64)
    H = pd.read_csv(HEUR).set_index("run_id")
    F0 = [int(v) for v in str(H.facilities[run_id]).split()]
    z = ref_values().get(run_id)
    policy = None
    if method.startswith("nlns"):
        policy = make_policy(inst, p)
    log = (lambda s: print(s, flush=True)) if verbose else None
    traj, iters, impr, F = run_method(method, inst, C, F0, z, tl, seed, policy, log)
    T = np.array(traj)
    row = dict(run_id=run_id, n=int(r.n), p=p, method=method, seed=seed, tl=tl, z_ref=z,
               start_gap=100 * (T[0, 1] / z - 1), final_obj=T[-1, 1], final_gap=100 * (T[-1, 1] / z - 1),
               iters=iters, improvements=impr, facilities=" ".join(map(str, F)))
    for c in CPS:
        if c <= tl:
            v = T[T[:, 0] <= c, 1].min()
            row[f"gap_{c}s"] = 100 * (v / z - 1)
    tr = pd.DataFrame(T, columns=["t", "obj"]).assign(run_id=run_id, method=method, seed=seed)
    return row, tr


def ref_values():
    ref = pd.read_csv(REF).set_index("run_id").z_ref.to_dict() if os.path.exists(REF) else {}
    if os.path.exists(OPT):
        for r in pd.read_csv(OPT).itertuples():
            if r.obj == r.obj and (r.run_id not in ref or r.obj < ref[r.run_id]):
                ref[r.run_id] = float(r.obj)
    return ref


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["ils", "lns", "nlns"])
    ap.add_argument("--tl", type=float, default=300.0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    sel = runs[runs.source.isin(["TSPLIB", "WORLDTSP"]) & (runs.n >= 1000) & (runs.p == (runs.n / 10 + 0.5).astype(int))]
    ids = sel.sort_values("n").run_id.tolist()
    out_s, out_t = SUM, TRAJ
    if a.smoke:
        ids, a.tl = ["tsplib_dsj1000_p100", "tsplib_u1060_p106"], 20.0
        out_s, out_t = SUM.replace(".csv", "_smoke.csv"), TRAJ.replace(".csv", "_smoke.csv")
    done = set()
    if os.path.exists(out_s):
        d = pd.read_csv(out_s)
        done = set(zip(d.run_id, d.method, d.seed))
    jobs = [(rid, m, a.tl, s, a.smoke) for s in a.seeds for m in a.methods for rid in ids if (rid, m, s) not in done]
    print(f"{len(ids)} experiments x {a.methods} x seed {a.seeds}: {len(jobs)} runs, budget {a.tl:.0f} s, {a.jobs} parallel",
          flush=True)

    def save(row, tr):
        cols = ["run_id", "n", "p", "method", "seed", "tl", "z_ref", "start_gap"] + [f"gap_{c}s" for c in CPS] + \
               ["final_obj", "final_gap", "iters", "improvements", "facilities"]
        pd.DataFrame([row]).reindex(columns=cols).to_csv(out_s, mode="a", header=not os.path.exists(out_s), index=False)
        tr.to_csv(out_t, mode="a", header=not os.path.exists(out_t), index=False)
        print(f"{time.strftime('%m-%d %H:%M:%S')} {row['run_id']:24s} {row['method']:5s} s{row['seed']} "
              f"gap {row['start_gap']:.3f}% -> {row['final_gap']:.3f}% (iterations {row['iters']}, improvements {row['improvements']})",
              flush=True)

    os.makedirs(os.path.dirname(out_s), exist_ok=True)
    if a.jobs > 1:
        with Pool(a.jobs) as pool:
            for row, tr in pool.imap_unordered(task, jobs):
                save(row, tr)
    else:
        for j in jobs:
            save(*task(j))
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
