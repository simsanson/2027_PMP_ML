# -*- coding: utf-8 -*-
"""
01_cutsel_baselines.py - stage 0 of the Zhang et al. (2026) HGTSM re-implementation: room for cut selection on PMP (Gap).

Setting of Sec. 6.4 of Zhang (2026): cuts at the root only, one separation round (separating/maxroundsroot = 1,
separating/maxrounds = 0), otherwise SCIP defaults. The learned policy chooses (1) the selection ratio and (2) the
selection order from the candidate cuts at the root. Before any training this script evaluates heuristic selectors
(Table 5) and a grid of ratios in the same setting to measure the room for cut selection (oracle included),
following the same decision procedure as for Li (2023).
Configurations (Cutsel plug-in with priority above the SCIP default selector)
  root_default : Zhang setting + SCIP default cut selector (= Default in the paper, reward reference)
  root_nocuts  : Zhang setting + no cut selected (= No Cuts)
  root_rand20  : random 20%            root_nv20 : top 20% by normalised violation
  root_eff10 / root_eff20 / root_eff50 / root_eff100 : top 10/20/50/100% by efficacy
  for reference (outside the Zhang setting): full_default (all SCIP defaults), full_sep001 (Li result: gomory, zerohalf off)
Instances: generated Gap train, first --per-class per class by seed (same order as Li's K_small)
Reward: (tb - t)/tb against root_default of the same batch, clipped at r_min = -1.5; TL = --tl (default 900 s)
Control (--seeds): root_default with SCIP random seeds 0-7 only -> noise-only oracle
Output: results/cutsel_<tag>.csv (+ _scored.csv); screen: summary per configuration + ratio oracle analysis
Usage
  python 01_cutsel_baselines.py --smoke                    # one per class x 4 configurations, TL 120 s (minutes)
  python 01_cutsel_baselines.py --per-class 10 --jobs 12   # 30 instances x 10 configurations = 300 runs (~3-5 h)
The configurations scip_root1 and scip_root1_nocuts are run on the original Gap set by 03_run_exact.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import random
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
CONFIGS = {
    "root_default": ("root", None, None),
    "root_nocuts": ("root", "nocuts", 0.0),
    "root_rand20": ("root", "random", 0.2),
    "root_nv20": ("root", "nv", 0.2),
    "root_eff10": ("root", "eff", 0.1),
    "root_eff20": ("root", "eff", 0.2),
    "root_eff50": ("root", "eff", 0.5),
    "root_eff100": ("root", "eff", 1.0),
    "full_default": ("full", None, None),
    "full_sep001": ("full_sep001", None, None),
}
# control: root_default with only the SCIP random seed (randomization/randomseedshift) changed -> noise oracle
SEED_CONFIGS = {f"seed{k}": ("root", None, None) for k in range(8)}
CONFIGS.update(SEED_CONFIGS)


def make_cutsel(rule, ratio, seed, stats):
    from pyscipopt import SCIP_RESULT
    try:                                    # PySCIPOpt 6.2 does not export Cutsel at top level -> import from the scip module
        from pyscipopt import Cutsel
    except ImportError:
        from pyscipopt.scip import Cutsel

    class RatioCutsel(Cutsel):
        """Sort the candidate cuts by score and select the top `ratio` share (forced cuts are added by SCIP separately)."""
        def __init__(self):
            self.rng = random.Random(seed)

        def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
            m = self.model
            cuts = list(cuts)
            if rule == "random":
                self.rng.shuffle(cuts)
            elif rule == "eff":
                cuts.sort(key=lambda r: -m.getCutEfficacy(r))
            elif rule == "nv":
                def nv(r):
                    act = m.getRowLPActivity(r)
                    rhs = r.getRhs()
                    lhs = r.getLhs()
                    v = 0.0
                    if rhs < 1e19:
                        v = max(v, (act - rhs) / max(abs(rhs), 1.0))
                    if lhs > -1e19:
                        v = max(v, (lhs - act) / max(abs(lhs), 1.0))
                    return v
                cuts.sort(key=lambda r: -nv(r))
            k = 0 if rule == "nocuts" else int(round(ratio * len(cuts)))
            k = min(k, maxnselectedcuts, len(cuts))
            stats["calls"] += 1
            stats["cands"] += len(cuts)
            stats["selected"] += k
            return {"cuts": cuts, "nselectedcuts": k, "result": SCIP_RESULT.SUCCESS}

    return RatioCutsel()


def run_one(task):
    cname, file, p, tl = task
    from pmp_io import load_pmp
    mode, rule, ratio = CONFIGS[cname]
    name = os.path.basename(file).replace(".pmp.gz", "")
    stats = dict(calls=0, cands=0, selected=0)
    try:
        md = build_scip(load_pmp(os.path.join(GEN, file)), p, tag=f"{name}_{os.getpid()}")
        base_params(md, tl, int(cname[4:]) if cname.startswith("seed") else 0)
        if mode == "root":                                     # Zhang (2026) Sec. 6.4: root only, one round
            md.setParam("separating/maxroundsroot", 1)
            md.setParam("separating/maxrounds", 0)
        elif mode == "full_sep001":
            md.setParam("separating/gomory/freq", -1)
            md.setParam("separating/zerohalf/freq", -1)
        if rule is not None:
            md.includeCutsel(make_cutsel(rule, ratio, 0, stats), f"sel_{rule}", "ratio cut selector", 1000000)
        t = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t
        st = md.getStatus()
        return dict(config=cname, inst=name, cls=name[3].upper(), status=st, time=sec, nodes=md.getNNodes(),
                    obj=md.getObjVal() if md.getNSols() else np.nan, dual=md.getDualbound(),
                    root_lp=md.getFirstLpTime() if hasattr(md, "getFirstLpTime") else np.nan,
                    sel_calls=stats["calls"], cands=stats["cands"], selected=stats["selected"], error="")
    except Exception as e:  # noqa
        import traceback
        return dict(config=cname, inst=name, cls=name[3].upper(), status="error", time=np.nan, nodes=np.nan,
                    obj=np.nan, dual=np.nan, root_lp=np.nan, sel_calls=stats["calls"], cands=stats["cands"],
                    selected=stats["selected"], error=traceback.format_exc()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", action="store_true", help="control experiment: root_default x seed 0-7")
    a = ap.parse_args()
    if a.seeds:
        a.configs = list(SEED_CONFIGS)
    if a.smoke:
        a.per_class, a.tl = 1, 120
        a.configs = ["root_default", "root_nocuts", "root_eff20", "root_nv20"]
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, "cutsel_smoke.csv" if a.smoke else ("cutsel_seeds.csv" if a.seeds else "cutsel_main.csv"))
    if a.smoke and os.path.exists(log):
        os.remove(log)
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    K = idx[idx.split == "train"].sort_values("seed").groupby("cls").head(a.per_class)
    done = set()
    if os.path.exists(log):
        L0 = pd.read_csv(log)
        L0 = L0[L0.status != "error"]                       # error rows are run again
        done = set(zip(L0.config, L0.inst))
    tasks = [(c, r.file, int(r.p), a.tl) for c in a.configs for r in K.itertuples()
             if (c, os.path.basename(r.file).replace(".pmp.gz", "")) not in done]
    tasks.sort(key=lambda t: os.path.basename(t[1])[3] != "c")
    print(f"{len(a.configs)} configurations x {len(K)} instances -> {len(tasks)} runs ({len(done)} done skipped), "
          f"TL {a.tl:.0f} s, {a.jobs} parallel", flush=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if a.smoke or k % 20 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']:13s} {r['inst']} {r['status']} "
                      f"{r['time']:.1f} s nodes {r['nodes']} candidates {r['cands']} selected {r['selected']} {r['error']}", flush=True)

    L = pd.read_csv(log)
    L = L[L.status != "error"].drop_duplicates(["config", "inst"], keep="last")
    base = "seed0" if a.seeds else "root_default"
    ok = L.status.isin(["optimal", "gaplimit"])
    tb = L[L.config == base].set_index("inst").time
    L["reward_b"] = np.where(ok, np.maximum((L.inst.map(tb) - L.time) / L.inst.map(tb), R_MIN), R_MIN)
    okb = L.inst.map(L[L.config == base].set_index("inst").status).isin(["optimal", "gaplimit"])
    L.loc[~okb, "reward_b"] = np.nan          # instances where the reference configuration times out are excluded from rewards
    nb = L.loc[~okb, "inst"].nunique()
    if nb:
        print(f"({nb} instances where root_default times out are excluded from rewards and the oracle - see the solved column)")
    L["time_ratio"] = L.time / L.inst.map(tb)
    L["nodes_ratio"] = L.nodes / L.inst.map(L[L.config == base].set_index("inst").nodes)
    L.to_csv(log.replace(".csv", "_scored.csv"), index=False)
    T = L.pivot_table(index="config", columns="cls", values="reward_b", aggfunc="median")
    T["median_all"] = L.groupby("config").reward_b.median()
    T["mean_all"] = L.groupby("config").reward_b.mean()
    T["time_ratio_med"] = L.groupby("config").time_ratio.median()
    T["nodes_ratio_med"] = L.groupby("config").nodes_ratio.median()
    T["solved"] = L.assign(o=ok).groupby("config").o.sum()
    T["cands_mean"] = L.groupby("config").cands.mean()
    T["selected_mean"] = L.groupby("config").selected.mean()
    print(f"\n[relative time improvement per configuration vs '{base}' of the same batch (median, positive = faster)]")
    print(T.sort_values("median_all", ascending=False).round(3).to_string())
    root = [c for c in T.index if c.startswith("root_") or c.startswith("seed")]
    W = L[L.config.isin(root)].pivot_table(index=["cls", "inst"], columns="config", values="reward_b").dropna()
    if len(W) and W.shape[1] > 1:
        print("\n[oracle within the Zhang setting: best rule per instance vs best single rule (mean reward)]")
        for c, G in list(W.groupby(level=0)) + [("ALL", W)]:
            agn = G.mean().idxmax()
            print(f"  [{c}] {len(G)}: best single {agn} {G[agn].mean():.3f} | oracle {G.max(axis=1).mean():.3f} | "
                  f"distribution {G.idxmax(axis=1).value_counts().to_dict()}")
        print("  (note: the oracle includes timing noise - compare with the --seeds control)")
    print("=== done ===")


if __name__ == "__main__":
    main()
