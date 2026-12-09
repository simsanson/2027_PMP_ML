# -*- coding: utf-8 -*-
"""
01_collect_samples.py - strong-branching imitation samples in the manner of Gasse (2019).

Procedure (Gasse et al. 2019, Sec. 2.3 and appendix, reproduced with PySCIPOpt)
  * PySCIPOpt 6.2 has no executeBranchRule, so full strong branching is computed with getVarStrongbranch
  - the generated Gap instances (<data>/gap_train train 900, valid 150) are solved with SCIP; at each branching node,
    with probability q (default 0.05), full strong branching (idempotent, SCIP product score) is called, the tuple
    (graph state, candidates, SB scores, best candidate) is recorded and the node is branched on that candidate.
    The other nodes use SCIP's default branching (relpscost) -> diverse states.
  - solving stops when the per-instance sample cap (train 60, valid 50) is reached; time limit 900 s per instance.
  - SCIP settings as in the main runs (Threads 1, relative gap 0 / absolute gap 0.999); only branching differs.
Output: samples/<split>/<instance>.pkl.gz (sample lists), samples/collect_log.csv
Usage
  python 01_collect_samples.py --inspect           # feature sizes and names at the root of one instance (seconds)
  python 01_collect_samples.py --smoke             # one instance per class x train, 5 samples each (~1-3 min)
  python 01_collect_samples.py --jobs 12           # full collection (finished instances are skipped on re-run)
"""
import argparse
import gzip
import os
import pickle
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN, SAMPLES, base_params, build_scip, cand_positions, graph_state, strong_branch_scores  # noqa: E402


def make_sampler(q, cap, seed):
    from pyscipopt import Branchrule, SCIP_RESULT

    class Sampler(Branchrule):
        def __init__(self):
            self.rng = random.Random(seed)
            self.samples = []
            self.calls = 0

        def branchexeclp(self, allowaddcons):
            m = self.model
            self.calls += 1
            if len(self.samples) >= cap:
                m.interruptSolve()
                return {"result": SCIP_RESULT.DIDNOTRUN}
            if self.rng.random() >= q:
                return {"result": SCIP_RESULT.DIDNOTRUN}          # relpscost branches
            cands, _, _, ncands, npriocands, _ = m.getLPBranchCands()
            k = npriocands if npriocands and npriocands > 0 else ncands
            cands = list(cands[:k])
            if not cands:
                return {"result": SCIP_RESULT.DIDNOTRUN}
            sc = strong_branch_scores(m, cands)
            if sc is None:
                return {"result": SCIP_RESULT.DIDNOTRUN}
            scores = sc.astype(np.float32)
            best = int(np.argmax(sc))
            C, R, ei, ev = graph_state(m)
            self.samples.append(dict(C=C, R=R, ei=ei, ev=ev, cand=cand_positions(cands),
                                     scores=scores, best=int(best), depth=m.getDepth()))
            m.branchVar(cands[best])
            return {"result": SCIP_RESULT.BRANCHED}

    return Sampler()


def set_sb_params(md):
    for k, v in {"branching/vanillafullstrong/idempotent": True,
                 "branching/vanillafullstrong/scoreall": True,
                 "branching/vanillafullstrong/collectscores": True,
                 "branching/vanillafullstrong/donotbranch": True,
                 "branching/vanillafullstrong/integralcands": False}.items():
        md.setParam(k, v)


def collect_one(task):
    split, file, p, seed, q, cap, tl, outdir = task
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    out = os.path.join(outdir, split, name + ".pkl.gz")
    t0 = time.perf_counter()
    try:
        inst = load_pmp(os.path.join(GEN, file))
        md = build_scip(inst, p, tag=name)
        base_params(md, tl, seed)
        set_sb_params(md)
        smp = make_sampler(q, cap, seed)
        md.includeBranchrule(smp, "gasse_sampler", "strong branching sampler", priority=999999,
                             maxdepth=-1, maxbounddist=1.0)
        md.optimize()
        S = smp.samples
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with gzip.open(out + ".tmp", "wb") as f:
            pickle.dump(S, f, protocol=4)
        os.replace(out + ".tmp", out)
        return dict(split=split, inst=name, samples=len(S), status=md.getStatus(), nodes=md.getNNodes(),
                    calls=smp.calls, sec=round(time.perf_counter() - t0, 1),
                    mean_cands=float(np.mean([len(s["cand"]) for s in S])) if S else 0.0, error="")
    except Exception as e:  # noqa
        import traceback
        return dict(split=split, inst=name, samples=0, status="error", nodes=0, calls=0,
                    sec=round(time.perf_counter() - t0, 1), mean_cands=0.0, error=traceback.format_exc()[-300:])


def inspect():
    from pmp_io import load_pmp
    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    r = idx[idx.cls == "C"].iloc[0]
    md = build_scip(load_pmp(os.path.join(GEN, r.file)), int(r.p), "inspect")
    base_params(md, 120, 0)
    set_sb_params(md)
    from pyscipopt import Branchrule, SCIP_RESULT

    class Peek(Branchrule):
        done = False

        def branchexeclp(self, allowaddcons):
            if not self.done:
                self.done = True
                m = self.model
                col, edge, row, maps = m.getBipartiteGraphRepresentation(suppress_warnings=True)
                print("feature maps:", maps)
                print("col", len(col), "x", len(col[0]), " row", len(row), "x", len(row[0]), " edge", len(edge),
                      "x", len(edge[0]))
                print("edge example:", edge[:3])
                C, R, ei, ev = graph_state(m)
                print("graph_state:", C.shape, R.shape, ei.shape, ev.shape, "row idx max", ei[0].max(),
                      "col idx max", ei[1].max())
                cands = m.getLPBranchCands()[0]
                print("LP candidates", len(cands), "column positions e.g.", cand_positions(cands)[:5])
                m.startStrongbranch()
                print("getVarStrongbranch returns e.g.:", m.getVarStrongbranch(cands[0], 2147483647, idempotent=True),
                      " LP obj", m.getLPObjVal())
                m.endStrongbranch()
                t = time.perf_counter()
                sc = strong_branch_scores(m, list(cands))
                print(f"strong branching: {len(cands)} candidates, best {int(sc.argmax())}, "
                      f"top-5 scores {np.round(np.sort(sc)[::-1][:5], 3).tolist()}, {time.perf_counter() - t:.2f} s")
                m.interruptSolve()
            return {"result": SCIP_RESULT.DIDNOTRUN}

    md.includeBranchrule(Peek(), "peek", "peek", priority=999999, maxdepth=-1, maxbounddist=1.0)
    md.optimize()
    print("=== inspect done ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, default=0.05, help="probability of calling strong branching at a node")
    ap.add_argument("--cap-train", type=int, default=60)
    ap.add_argument("--cap-valid", type=int, default=50)
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    if a.inspect:
        return inspect()

    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    outdir = os.path.join(SAMPLES, "smoke") if a.smoke else SAMPLES
    if a.smoke:
        idx = idx[idx.split == "train"].groupby("cls").head(1)
        a.cap_train, a.tl = 5, 300
    log = os.path.join(outdir, "collect_log.csv")
    tasks = []
    for r in idx.itertuples():
        cap = a.cap_train if r.split == "train" else a.cap_valid
        name = os.path.basename(r.file).replace(".pmp.gz", "")
        if os.path.exists(os.path.join(outdir, r.split, name + ".pkl.gz")):
            continue
        tasks.append((r.split, r.file, int(r.p), int(r.seed) % 100000, a.q, cap, a.tl, outdir))
    print(f"{len(tasks)} instances to collect (q={a.q}, cap train {a.cap_train}/valid {a.cap_valid}, TL {a.tl:.0f} s), "
          f"{a.jobs} parallel", flush=True)
    os.makedirs(outdir, exist_ok=True)
    tot, t0 = 0, time.time()
    with Pool(a.jobs, maxtasksperchild=10) as pool:
        for k, res in enumerate(pool.imap_unordered(collect_one, tasks), 1):
            tot += res["samples"]
            pd.DataFrame([res]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            if res["status"] == "error" or a.smoke or k % 25 == 0 or k == len(tasks):
                print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {res['split']} {res['inst']} "
                      f"samples {res['samples']} nodes {res['nodes']} {res['sec']} s {res['status']} "
                      f"(total samples {tot}) {res['error']}", flush=True)
    print(f"=== done: {tot} samples, {(time.time() - t0) / 60:.1f} min -> {outdir} ===")


if __name__ == "__main__":
    main()
