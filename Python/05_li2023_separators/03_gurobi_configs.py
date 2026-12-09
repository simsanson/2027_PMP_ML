# -*- coding: utf-8 -*-
"""
03_gurobi_configs.py - Gurobi counterpart of the Li (2023) separator configuration.

As in Sec. 6.5 of Li et al. (2023), Gurobi is configured once before solving (k=1): every cut-family parameter on
(-1, automatic default) or off (0). Same procedure, instances (generated Gap train, first N per class by seed = K_small)
and stopping rule as on the SCIP side.
Modes (--mode)
  params  : list the cut parameters of this Gurobi version (names ...Cuts, GomoryPasses)
  profile : solve with defaults and count applied cuts per family from the 'Cutting planes:' section of the log
            -> families that matter
  screen  : default, Cuts=0 (all off), each family that produced cuts in profile turned off
  full    : the 2^M combinations of the M parameters given by --params (name = on 1 / off 0 in order) + Cuts0
  seeds   : control - the default configuration with Seed 0..16 (17 runs) -> size of the noise-only 'oracle' over the same
            number of 'configurations'
Reward: (tb - t)/tb against the default re-run time tb of the same batch, clipped at r_min = -1.5;
        run TL = min(cap, 2.5 x stage-0 time)
Output: results/grb_<mode>.csv (+ _scored.csv), summary on screen (oracle analysis for full)
Usage
  python 03_gurobi_configs.py --mode params
  python 03_gurobi_configs.py --mode profile --per-class 20 --jobs 12
  python 03_gurobi_configs.py --mode screen --per-class 6 --jobs 12
  python 03_gurobi_configs.py --mode full --params GomoryPasses ZeroHalfCuts MIRCuts ModKCuts --per-class 20 --jobs 12
  python 03_gurobi_configs.py --mode seeds --per-class 20 --jobs 12
The chosen configuration (Cuts0) is run on the original Gap set as gurobi_cuts0 in 03_run_exact.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import itertools
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN  # noqa: E402

OUT = os.path.join(HERE, "results")
TMP = os.path.join(HERE, "tmp")
R_MIN = -1.5


def cut_params():
    import gurobipy as gp
    names = [n for n in dir(gp.GRB.Param) if not n.startswith("_") and (n.endswith("Cuts") or n == "GomoryPasses")]
    return sorted(set(names) - {"Cuts"})


LOGNAME2PARAM = {"Gomory": "GomoryPasses", "Implied bound": "ImpliedCuts", "Projected implied bound": "ProjImpliedCuts",
                 "Zero half": "ZeroHalfCuts", "Mod-K": "ModKCuts", "Lift-and-project": "LiftProjectCuts",
                 "Relax-and-lift": "RelaxLiftCuts", "Inf proof": "InfProofCuts", "Flow cover": "FlowCoverCuts",
                 "Flow path": "FlowPathCuts", "GUB cover": "GUBCoverCuts", "StrongCG": "StrongCGCuts"}


def log2param(name, params):
    """Cut-family name in the log -> parameter name (table first, then without spaces/hyphens + Cuts)."""
    if name in LOGNAME2PARAM and LOGNAME2PARAM[name] in params:
        return LOGNAME2PARAM[name]
    cand = re.sub(r"[ \-]", "", name) + "Cuts"
    for p_ in params:
        if p_.lower() == cand.lower():
            return p_
    return None


def parse_cuts(log):
    """'Cutting planes:' section of the Gurobi log -> {family: count}"""
    out, on = {}, False
    for ln in log.splitlines():
        if ln.strip().startswith("Cutting planes:"):
            on, out = True, {}
            continue
        if on:
            m = re.match(r"^\s+([A-Za-z][A-Za-z \-]*?):\s+(\d+)\s*$", ln)
            if m:
                out[m.group(1).strip()] = int(m.group(2))
            else:
                on = False
    return out


def solve_one(task):
    cname, cfg, file, p, tl, want_log = task
    import gurobipy as gp
    from pilot_exact import pmp_matrix
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    os.makedirs(TMP, exist_ok=True)
    logf = os.path.join(TMP, f"grb_{name}_{cname}_{os.getpid()}.log")
    try:
        inst = load_pmp(os.path.join(GEN, file))
        n, m, A, lo, hi, c = pmp_matrix(inst, p)
        env = gp.Env(empty=True)                      # silence console output (license, Set parameter)
        env.setParam("LogToConsole", 0)
        env.setParam("OutputFlag", 0)
        env.start()
        md = gp.Model(env=env)
        base = dict(LogToConsole=0, OutputFlag=1 if want_log else 0, Threads=1, TimeLimit=tl, Seed=0,
                    MIPGap=0.0, MIPGapAbs=0.999)
        if want_log:
            base["LogFile"] = logf
        for k, v in {**base, **cfg}.items():
            md.setParam(k, v)
        x = md.addMVar(m + n, lb=0.0, ub=1.0, vtype=np.array(["C"] * m + ["B"] * n))
        md.addMConstr(A, x, np.array(["="] * n + ["<"] * m + ["="]), np.concatenate([np.ones(n), np.zeros(m), [p]]))
        x.Obj = c
        t = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t
        res = dict(config=cname, inst=name, cls=name[3].upper(), status=int(md.Status), time=sec,
                   nodes=md.NodeCount, obj=md.ObjVal if md.SolCount else np.nan, cuts="", error="")
        md.dispose()
        env.dispose()
        if want_log:
            with open(logf, encoding="utf-8", errors="replace") as f:
                cuts = parse_cuts(f.read())
            os.remove(logf)
            # families differ between runs, so extra columns would break the CSV -> one column "name=count;..."
            res["cuts"] = ";".join(f"{k}={v}" for k, v in cuts.items())
        return res
    except Exception as e:  # noqa
        return dict(config=cname, inst=name, cls=name[3].upper(), status="error", time=np.nan, nodes=np.nan,
                    obj=np.nan, cuts="", error=str(e)[:200])


def expand_cuts(L):
    """cuts column ("Gomory=12;MIR=40") -> cut_<name> columns."""
    rows = []
    for v in L.get("cuts", pd.Series([""] * len(L))).fillna(""):
        d = {}
        for kv in str(v).split(";"):
            if "=" in kv:
                k, x = kv.rsplit("=", 1)
                d["cut_" + k] = int(x)
        rows.append(d)
    return pd.concat([L.reset_index(drop=True), pd.DataFrame(rows).fillna(0)], axis=1)


def k_small(per_class, cls):
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    idx = idx[(idx.split == "train") & idx.cls.isin(cls)]
    return idx.sort_values("seed").groupby("cls").head(per_class)


def score(L, base):
    L = L.copy()
    L["config"] = L.config.astype(str)
    ok_st = L.status.astype(str) == "2"
    tb = L[L.config == base].set_index("inst").time
    okb = L.inst.map(L[L.config == base].set_index("inst").status.astype(str)) == "2"
    L["reward_b"] = np.where(ok_st & okb, np.maximum((L.inst.map(tb) - L.time) / L.inst.map(tb), R_MIN), R_MIN)
    L.loc[~okb, "reward_b"] = np.nan
    L["nodes_ratio"] = L.nodes / L.inst.map(L[L.config == base].set_index("inst").nodes)
    L["time_ratio"] = L.time / L.inst.map(tb)
    T = L.pivot_table(index="config", columns="cls", values="reward_b", aggfunc="median")
    T["median_all"] = L.groupby("config").reward_b.median()
    T["mean_all"] = L.groupby("config").reward_b.mean()
    T["nodes_ratio_med"] = L.groupby("config").nodes_ratio.median()
    T["time_ratio_med"] = L.groupby("config").time_ratio.median()
    T["solved"] = L.assign(s=ok_st).groupby("config").s.sum()
    print(f"\n[relative time improvement per configuration vs '{base}' of the same batch (median, positive = faster)]")
    print(T.sort_values("median_all", ascending=False).round(3).to_string())
    return L


def oracle(L):
    W = L.pivot_table(index=["cls", "inst"], columns="config", values="reward_b").dropna()
    for c, G in list(W.groupby(level=0)) + [("ALL", W)]:
        agn = G.mean().idxmax()
        print(f"  [{c}] {len(G)} instances: best single configuration {agn} mean {G[agn].mean():.3f} / median {G[agn].median():.3f}"
              f" | oracle mean {G.max(axis=1).mean():.3f} / median {G.max(axis=1).median():.3f}"
              f" | distribution of best configurations {G.idxmax(axis=1).value_counts().to_dict()}")


def run(tasks, log, jobs):
    with Pool(jobs, maxtasksperchild=5) as pool:
        for k, r in enumerate(pool.imap_unordered(solve_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if k % 20 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']} {r['inst']} "
                      f"status {r['status']} {r['time']:.1f} s nodes {r['nodes']} {r['error']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["params", "profile", "screen", "full", "seeds"], default="params")
    ap.add_argument("--n-seeds", type=int, default=17)
    ap.add_argument("--params", nargs="*", default=[])
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--cls", nargs="*", default=["A", "B", "C"])
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.mode == "params":
        import gurobipy as gp
        print(f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}, {len(cut_params())} cut parameters:")
        print(" ".join(cut_params()))
        return

    K = k_small(a.per_class, a.cls)
    log = os.path.join(OUT, f"grb_{a.mode}{'_' + '-'.join(a.params) if a.mode == 'full' else ''}.csv")
    if a.mode == "profile":
        C, base, want_log = [("default", {})], None, True
    elif a.mode == "screen":
        P = expand_cuts(pd.read_csv(os.path.join(OUT, "grb_profile.csv")))
        used = [c[4:] for c in P.columns if c.startswith("cut_") and P[c].fillna(0).sum() > 0]
        allp = cut_params()
        mp = {u: log2param(u, allp) for u in used}
        print(f"families with cuts in profile -> parameters: {mp}")
        if not a.params:
            a.params = sorted({v for v in mp.values() if v})
        C = [("default", {}), ("Cuts0", {"Cuts": 0})] + [(f"-{p_}", {p_: 0}) for p_ in a.params]
        base, want_log = "default", True
    elif a.mode == "seeds":
        # control: default configuration, only Gurobi Seed 0..n-1 varies -> share of the 'oracle' gain due to performance variability (noise)
        C = [(f"seed{k}", {"Seed": k}) for k in range(a.n_seeds)]
        base, want_log = "seed0", False
    else:
        C = [("".join(map(str, b)), {p_: (-1 if v else 0) for p_, v in zip(a.params, b)})
             for b in itertools.product([0, 1], repeat=len(a.params))]
        C.append(("Cuts0", {"Cuts": 0}))                 # reference: all cuts off (also removes separation attempts of the other families)
        base, want_log = "1" * len(a.params), False
        print(f"configuration name = on(1, default -1)/off(0) in the order {a.params}, + Cuts0")
    done = set()
    if os.path.exists(log):
        L0 = pd.read_csv(log, dtype={"config": str})
        done = set(zip(L0.config, L0.inst))
    tasks = [(cn, cf, r.file, int(r.p), a.tl, want_log) for cn, cf in C for r in K.itertuples()
             if (cn, os.path.basename(r.file).replace(".pmp.gz", "")) not in done]
    tasks.sort(key=lambda t: os.path.basename(t[2])[3] != "c")
    print(f"{len(C)} configurations x {len(K)} instances -> {len(tasks)} runs ({len(done)} done skipped), {a.jobs} parallel", flush=True)
    run(tasks, log, a.jobs)
    L = pd.read_csv(log, dtype={"config": str})
    if a.mode == "profile":
        L = expand_cuts(L)
        cc = [c for c in L.columns if c.startswith("cut_")]
        print("\n[default solve per class] median time / median nodes")
        print(L.groupby("cls").agg(n=("inst", "size"), time_med=("time", "median"), nodes_med=("nodes", "median"))
              .round(1).to_string())
        print("\n[applied cuts per family: total / instances with applied cuts]")
        S = pd.DataFrame({"sum": L.groupby("cls")[cc].sum().stack(), "inst>0": (L[cc] > 0).groupby(L.cls).sum().stack()})
        print(S[S["sum"] > 0].to_string())
    else:
        L = score(L, base)
        L.to_csv(log.replace(".csv", "_scored.csv"), index=False)
        if a.mode in ("full", "seeds"):
            oracle(L)
    print("=== done ===")


if __name__ == "__main__":
    main()
