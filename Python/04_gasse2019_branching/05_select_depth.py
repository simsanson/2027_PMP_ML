# -*- coding: utf-8 -*-
"""
05_select_depth.py - selects the depth d of the Gasse hybrid (GCNN at depth <= d, relpscost below).

Uses the generated Gap validation set (<data>/gap_train/valid), never the 90 original evaluation instances.
  configurations: scip (default branching), gcnn (all nodes), d0 (root only), d2, d3, d5, d10, d15, d20
  instances: 15 per class (A/B/C) from valid = 45, TL 900 s each, SCIP settings of the main runs, 1 thread
  criterion: minimum SGM of solve time (shift 10, unsolved = TL); ties broken by nodes.
Output: results/depth_log.csv (per configuration and instance); SGM time and nodes per configuration on screen
Usage
  python 05_select_depth.py --smoke          # one per class x 3 configurations, TL 120 s (~3 min)
  python 05_select_depth.py --jobs 12        # full selection (~1-2 h; finished runs are skipped on re-run)
The selected depth gives the evaluation method name scip_gasse2_d<d> of 01_exact_baselines/03_run_exact.py.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import CKPT, GEN, HERE, NumpyGCNN, base_params, build_scip, cand_positions, graph_state  # noqa: E402

CONFIGS = {"scip": None, "gcnn": -1, "d0": 0, "d2": 2, "d3": 3, "d5": 5, "d10": 10, "d15": 15, "d20": 20}
# d0/d2/d3 were added because the best of the first grid (5-20) was its boundary d5
OUT = os.path.join(HERE, "results")


def make_branchrule(npnet, norm):
    from pyscipopt import Branchrule, SCIP_RESULT

    class GcnnBranch(Branchrule):
        def branchexeclp(self, allowaddcons):
            m = self.model
            cands, _, _, nc, npc, _ = m.getLPBranchCands()
            cands = list(cands[:(npc if npc and npc > 0 else nc)])
            if not cands:
                return {"result": SCIP_RESULT.DIDNOTRUN}
            j = 0
            if len(cands) > 1:
                C, R, ei, ev = graph_state(m)
                j = int(np.argmax(npnet.cand_scores(norm, C, R, ei, ev, cand_positions(cands))))
            m.branchVar(cands[j])
            return {"result": SCIP_RESULT.BRANCHED}

    return GcnnBranch()


def run_one(task):
    cfg, file, p, tl = task
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    try:
        md = build_scip(load_pmp(os.path.join(GEN, file)), p, tag=name)
        base_params(md, tl, 0)
        d = CONFIGS[cfg]
        if d is not None:
            npnet, norm = NumpyGCNN.load_npz(os.path.join(CKPT, "gcnn_all.npz"))
            md.includeBranchrule(make_branchrule(npnet, norm), "gcnn", "GCNN", priority=999999,
                                 maxdepth=d, maxbounddist=1.0)
        t0 = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t0
        st = md.getStatus()
        solved = st in ("optimal", "gaplimit")
        return dict(config=cfg, inst=name, cls=name[3].upper(), status=st, time=sec if solved else tl,
                    nodes=md.getNNodes(), obj=md.getObjVal() if md.getNSols() else np.nan, error="")
    except Exception as e:  # noqa
        return dict(config=cfg, inst=name, cls=name[3].upper(), status="error", time=tl, nodes=np.nan,
                    obj=np.nan, error=str(e)[:200])


def sgm(x, s=10.0):
    x = np.asarray(x, float)
    return float(np.exp(np.mean(np.log(x + s))) - s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfgs = list(CONFIGS)
    if a.smoke:
        a.per_class, a.tl, cfgs = 1, 120, ["scip", "gcnn", "d10"]
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, "depth_smoke.csv" if a.smoke else "depth_log.csv")
    if a.smoke and os.path.exists(log):
        os.remove(log)
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    v = idx[idx.split == "valid"].sort_values("seed").groupby("cls").head(a.per_class)
    done = set()
    if os.path.exists(log):
        L = pd.read_csv(log)
        done = set(zip(L.config, L.inst))
    tasks = [(c, r.file, int(r.p), a.tl) for c in cfgs for r in v.itertuples()
             if (c, os.path.basename(r.file).replace(".pmp.gz", "")) not in done]
    # slow Gap-C first -> shorter parallel tail
    tasks.sort(key=lambda t: (os.path.basename(t[1])[3] != "c", t[0]))
    print(f"{len(v)} validation instances x {len(cfgs)} configurations -> {len(tasks)} runs ({len(done)} done skipped), "
          f"TL {a.tl:.0f} s, {a.jobs} parallel", flush=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([r]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if a.smoke or k % 15 == 0 or k == len(tasks) or r["status"] == "error":
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {r['config']:5s} {r['inst']} "
                      f"{r['status']} {r['time']:.1f} s nodes {r['nodes']} {r['error']}", flush=True)
    L = pd.read_csv(log)
    L = L[L.config.isin(cfgs)]
    T = L.groupby("config").agg(runs=("time", "size"), solved=("status", lambda s: s.isin(["optimal", "gaplimit"]).sum()),
                                sgm_time=("time", sgm), sgm_nodes=("nodes", lambda x: sgm(x, 1.0)))
    for c in ("A", "B", "C"):
        T[f"sgm_{c}"] = L[L.cls == c].groupby("config").time.apply(sgm)
    T = T.reindex([c for c in cfgs if c in T.index]).round(2)
    print(T.to_string())
    hyb = T.loc[[c for c in T.index if c.startswith("d")]]
    if len(hyb):
        best = hyb.sort_values(["sgm_time", "sgm_nodes"]).index[0]
        print(f"=== selected: {best} (SGM {T.sgm_time[best]:.2f} s; scip {T.sgm_time.get('scip', np.nan):.2f}, "
              f"gcnn {T.sgm_time.get('gcnn', np.nan):.2f}) -> evaluation method scip_gasse2_{best} ===")


if __name__ == "__main__":
    main()
