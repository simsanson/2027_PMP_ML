# -*- coding: utf-8 -*-
"""
02_run_configs.py - evaluates separator configurations x instances (rewards and oracle analysis on a common batch).

L2Sep reward = relative time improvement r(s, x) = (t0(x) - t_s(x)) / t0(x), clipped at r_min = -1.5 (Li et al. 2023).
  t0 = time with SCIP defaults (sepa_runs.csv of 01_profile_separators.py); instances where the default times out (900 s)
  are excluded. Time limit of a run = min(--tl-cap, (1 - r_min) * t0) = 2.5 * t0 -> slower runs get r = -1.5.
Configuration: separator -> on/off. off = freq -1. on = default freq (separators off by default: freq 0 = root only).
  Separators outside the configuration keep SCIP defaults.
Configuration sets (--set)
  screen : default, all off (no_cuts), each of the three effective separators (gomory, zerohalf, aggregation) off,
           each default-off candidate (lagromory, cgmip, oddcycle, intobj) on  -> choice of M
  full   : all 2^M combinations of the separators given by --sepas (stage 2: candidate set S of the reduced space)
Rewards are recomputed against the default configuration re-run in the same batch (reward_b), and the per-instance
best configuration (oracle) is compared with the best single (instance-agnostic) configuration.
Instances: <data>/gap_train/train, only those solved by the default, --per-class per class in seed order (= K_small)
Output: results/cfg_<set>.csv (+ _scored.csv): configuration, instance, status, time, nodes, t0, reward
Usage
  python 02_run_configs.py --set screen --per-class 6 --jobs 12          # ~1 h
  python 02_run_configs.py --set full --sepas gomory zerohalf aggregation --per-class 20 --jobs 12
The chosen instance-agnostic configuration is run on the original Gap set as scip_sep<b1b2b3> in 03_run_exact.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import itertools
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN, base_params, build_scip  # noqa: E402

OUT = os.path.join(HERE, "results")
R_MIN = -1.5
EFFECTIVE = ["gomory", "zerohalf", "aggregation"]               # stage 0: separators that applied cuts on Gap
OFF_CANDIDATES = ["lagromory", "cgmip", "oddcycle", "intobj"]   # default-off (freq -1) candidates that may apply to PMP (linear)
DEFAULT_FREQ = None


def default_freqs():
    global DEFAULT_FREQ
    if DEFAULT_FREQ is None:
        P = pd.read_csv(os.path.join(OUT, "sepa_params.csv"))
        DEFAULT_FREQ = dict(zip(P.sepa, P.freq.astype(int)))
    return DEFAULT_FREQ


def on_freq(s):
    f = default_freqs()[s]
    return f if f >= 0 else 0


def make_configs(kind, sepas):
    """Returns [(name, {sepa: freq})]"""
    df = default_freqs()
    if kind == "screen":
        C = [("default", {})]
        C.append(("no_cuts", {s: -1 for s, f in df.items() if f >= 0}))
        C += [(f"-{s}", {s: -1}) for s in EFFECTIVE]
        C += [(f"+{s}", {s: on_freq(s)}) for s in OFF_CANDIDATES]
        return C
    C = []
    for bits in itertools.product([0, 1], repeat=len(sepas)):
        name = "".join(map(str, bits))                       # on(1)/off(0) in the order of sepas
        C.append((name, {s: (on_freq(s) if b else -1) for s, b in zip(sepas, bits)}))
    return C


def run_one(task):
    cname, cfg, file, p, t0, tl = task
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    try:
        md = build_scip(load_pmp(os.path.join(GEN, file)), p, tag=f"{name}_{os.getpid()}")
        base_params(md, tl, 0)
        for s, f in cfg.items():
            md.setParam(f"separating/{s}/freq", int(f))
        t = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t
        st = md.getStatus()
        solved = st in ("optimal", "gaplimit")
        r = max((t0 - sec) / t0, R_MIN) if solved else R_MIN
        return dict(config=cname, inst=name, cls=name[3].upper(), status=st, time=sec, nodes=md.getNNodes(),
                    t0=t0, tl=tl, reward=r, error="")
    except Exception as e:  # noqa
        return dict(config=cname, inst=name, cls=name[3].upper(), status="error", time=np.nan, nodes=np.nan,
                    t0=t0, tl=tl, reward=np.nan, error=str(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["screen", "full"], default="screen")
    ap.add_argument("--sepas", nargs="*", default=EFFECTIVE)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--cls", nargs="*", default=["A", "B", "C"])
    ap.add_argument("--tl-cap", type=float, default=1800)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    R = pd.read_csv(os.path.join(OUT, "sepa_runs.csv"))
    R = R[R.status.isin(["optimal", "gaplimit"]) & R.cls.isin(a.cls)].copy()
    R["seed"] = R.inst.str.split("_").str[1].astype(int)
    K = R.sort_values("seed").groupby("cls").head(a.per_class)
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    idx["inst"] = idx.file.map(lambda f: os.path.basename(f).replace(".pmp.gz", ""))
    K = K.merge(idx[["inst", "file", "p"]], on="inst")
    C = make_configs(a.set, a.sepas)
    tag = a.set if a.set == "screen" else "full_" + "-".join(a.sepas)
    log = os.path.join(OUT, f"cfg_{tag}.csv")
    done = set()
    if os.path.exists(log):
        L = pd.read_csv(log, dtype={"config": str})
        done = set(zip(L.config.astype(str), L.inst))
    tasks = [(cn, cf, r.file, int(r.p), float(r.time), min(a.tl_cap, (1 - R_MIN) * float(r.time)))
             for cn, cf in C for r in K.itertuples() if (cn, r.inst) not in done]
    tasks.sort(key=lambda t: -t[4])                          # slow instances first
    print(f"{len(C)} configurations x {len(K)} instances ({K.groupby('cls').size().to_dict()}) -> {len(tasks)} runs "
          f"({len(done)} done skipped), {a.jobs} parallel", flush=True)
    if a.set == "full":
        print(f"configuration name = on(1)/off(0) in the order {a.sepas}")
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if k % 20 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']} {r['inst']} {r['status']} "
                      f"{r['time']:.1f} s (t0 {r['t0']:.1f}) r={r['reward']:.2f} {r['error']}", flush=True)
    L = pd.read_csv(log, dtype={"config": str})
    L["config"] = L.config.astype(str)
    # reference: screen = default, full = configuration with every target separator at its default (default-off = 0)
    df = default_freqs()
    base = "default" if a.set == "screen" else "".join("1" if df[s] >= 0 else "0" for s in a.sepas)
    if base in set(L.config):
        # reward against the default time re-measured in the same batch (stage-0 t0 differs by ~9% under different load)
        tb = L[L.config == base].set_index("inst").time
        sb = L[L.config == base].set_index("inst").status
        ok = L.inst.map(sb).isin(["optimal", "gaplimit"])
        L["reward_b"] = np.where(L.status.isin(["optimal", "gaplimit"]) & ok,
                                 np.maximum((L.inst.map(tb) - L.time) / L.inst.map(tb), R_MIN), R_MIN)
        L.loc[~ok, "reward_b"] = np.nan
        d0 = L[L.config == base].set_index("inst").nodes
        L["nodes_ratio"] = L.nodes / L.inst.map(d0)
        L["time_ratio"] = L.time / L.inst.map(tb)
        L.to_csv(log.replace(".csv", "_scored.csv"), index=False)
        T = L.pivot_table(index="config", columns="cls", values="reward_b", aggfunc="median")
        T["median_all"] = L.groupby("config").reward_b.median()
        T["mean_all"] = L.groupby("config").reward_b.mean()
        T["nodes_ratio_med"] = L.groupby("config").nodes_ratio.median()
        T["time_ratio_med"] = L.groupby("config").time_ratio.median()
        print(f"\n[relative time improvement per configuration vs '{base}' of the same batch (median, positive = faster)]")
        print(T.sort_values("median_all", ascending=False).round(3).to_string())
        # per-instance best configuration (oracle) vs best single configuration (instance-agnostic) -> room for per-instance choice
        W = L.pivot_table(index=["cls", "inst"], columns="config", values="reward_b")
        W = W.dropna()
        for c, G in list(W.groupby(level=0)) + [("ALL", W)]:
            agn = G.mean().idxmax()
            print(f"  [{c}] {len(G)} instances: best single configuration {agn} mean {G[agn].mean():.3f} / median {G[agn].median():.3f}"
                  f" | oracle (best per instance) mean {G.max(axis=1).mean():.3f} / median {G.max(axis=1).median():.3f}"
                  f" | distribution of best configurations {G.idxmax(axis=1).value_counts().to_dict()}")
    else:
        T = L.pivot_table(index="config", columns="cls", values="reward", aggfunc="median")
        print(T.round(3).to_string())
    print("=== done ===")


if __name__ == "__main__":
    main()
