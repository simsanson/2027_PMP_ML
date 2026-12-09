# -*- coding: utf-8 -*-
"""
04_profile_gasse.py - cost breakdown of GCNN branching per node.

Solves one original Gap instance with SCIP + GCNN branching and measures at the first N branching nodes:
  (a) time of the full getBipartiteGraphRepresentation extraction
  (b) time of the fast inference on the candidate subgraph, and its score difference / argmax agreement with the full
      inference (re-using prev_* arguments fails in PySCIPOpt 6.2 -> not used)
  (c) normalisation + tensor conversion time, (d) GCNN inference time (1 CPU thread)
Usage
  python 04_profile_gasse.py                       # default: gapc_1033_p14, 300 nodes
"""
import os
# numpy (MKL) and torch load different OpenMP runtimes -> allowed in this check script only; the evaluation uses numpy only.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import (CKPT, Normalizer, _arr, _edge_cols, base_params, build_scip, cand_positions,
                          gcnn_cand_scores, make_gcnn, NumpyGCNN)

CONV = paths.CONV


def to_state(col, edge, row, maps):
    C, R = _arr(col), _arr(row)
    E = np.array(edge, dtype=np.float64)
    ci, ri, vi = _edge_cols(maps)
    return C, R, np.stack([E[:, ri].astype(np.int64), E[:, ci].astype(np.int64)]), E[:, vi].astype(np.float32)


def main():
    import torch
    from pyscipopt import Branchrule, SCIP_RESULT
    from pmp_io import load_pmp
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="gapc_1033_p14")
    ap.add_argument("--nodes", type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(os.path.join(CKPT, "gcnn_all.pt"), map_location="cpu", weights_only=False)
    net = make_gcnn(ck["fc"], ck["fr"])
    net.load_state_dict(ck["state"])
    net.eval()
    norm = Normalizer(ck["norm"])
    npnet = NumpyGCNN(net)

    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    r = runs.loc[a.run]
    md = build_scip(load_pmp(os.path.join(CONV, r.file)), int(r.p), "prof")
    base_params(md, 3600, 0)
    rec = []

    class Prof(Branchrule):
        prev = None

        def branchexeclp(self, allowaddcons):
            m = self.model
            cands, _, _, nc, npc, _ = m.getLPBranchCands()
            cands = list(cands[:(npc if npc > 0 else nc)])
            if len(rec) >= a.nodes:
                m.interruptSolve()
                return {"result": SCIP_RESULT.DIDNOTRUN}
            t0 = time.perf_counter()
            col, edge, row, maps = m.getBipartiteGraphRepresentation(suppress_warnings=True)
            t1 = time.perf_counter()
            t3 = time.perf_counter()
            C, R, ei, ev = to_state(col, edge, row, maps)
            C, R, ev = norm(C, R, ev)
            tC, tR, tE, tv = torch.from_numpy(C), torch.from_numpy(R), torch.from_numpy(ei), torch.from_numpy(ev)
            t4 = time.perf_counter()
            with torch.no_grad():
                out = net(tC, tR, tE, tv)
            j = int(torch.argmax(out[torch.from_numpy(cand_positions(cands))])) if len(cands) > 1 else 0
            t5 = time.perf_counter()
            pos = cand_positions(cands)
            C0, R0, ei0, ev0 = to_state(col, edge, row, maps)
            t6 = time.perf_counter()
            fs = gcnn_cand_scores(net, norm, C0, R0, ei0, ev0, pos)
            t7 = time.perf_counter()
            ns = npnet.cand_scores(norm, C0, R0, ei0, ev0, pos)
            t8 = time.perf_counter()
            full = out[torch.from_numpy(pos)].numpy()
            rec.append(dict(extract_ms=(t1 - t0) * 1e3, convert_ms=(t4 - t3) * 1e3, infer_ms=(t5 - t4) * 1e3,
                            fast_infer_ms=(t7 - t6) * 1e3, max_diff=float(np.abs(fs - full).max()),
                            same_argmax=float(len(cands) < 2 or int(fs.argmax()) == int(full.argmax())),
                            np_infer_ms=(t8 - t7) * 1e3, np_diff=float(np.abs(ns - full).max()),
                            np_same=float(len(cands) < 2 or int(ns.argmax()) == int(full.argmax())),
                            nrows=len(row), ncands=len(cands)))
            m.branchVar(cands[j])
            return {"result": SCIP_RESULT.BRANCHED}

    md.includeBranchrule(Prof(), "prof", "profile", priority=999999, maxdepth=-1, maxbounddist=1.0)
    t = time.perf_counter()
    md.optimize()
    tot = time.perf_counter() - t
    D = pd.DataFrame(rec)
    print(f"{a.run}: {len(D)} branching nodes, {md.getNNodes()} nodes processed, total {tot:.1f} s")
    print(D.describe().loc[["mean", "50%", "max"]].round(2).to_string())
    print(f"fast vs full inference: max score difference {D.max_diff.max():.2e}, argmax agreement {D.same_argmax.mean():.3f}")
    print(f"numpy vs full inference: max score difference {D.np_diff.max():.2e}, argmax agreement {D.np_same.mean():.3f}, "
          f"inference {D.np_infer_ms.mean():.1f} ms -> extra cost per node {D.extract_ms.mean() + D.convert_ms.mean() + D.np_infer_ms.mean():.1f} ms")
    m = D[["extract_ms", "convert_ms", "infer_ms", "fast_infer_ms"]].mean()
    print(f"mean extra cost per node: full {m.extract_ms + m.convert_ms + m.infer_ms:.1f} ms "
          f"(extraction {m.extract_ms:.1f} + conversion {m.convert_ms:.1f} + inference {m.infer_ms:.1f}) -> "
          f"fast inference {m.extract_ms + m.convert_ms + m.fast_infer_ms:.1f} ms (inference {m.fast_infer_ms:.1f})")

if __name__ == "__main__":
    main()
