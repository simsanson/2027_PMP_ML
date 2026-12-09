# -*- coding: utf-8 -*-
"""
01_profile_separators.py - stage 0 of the Li et al. (2023) L2Sep re-implementation: how SCIP separators are used on PMP (Gap).

Purpose
  1) list the separators of SCIP 10 and their default freq (the paper used the 17 separators of SCIP 7.0.2)
  2) solve generated Gap (training) instances with SCIP defaults and aggregate calls, time, cuts found and cuts applied
     per separator -> (a) keep only separators that actually produce cuts (reduce M), (b) obtain the information of
     the paper's Prune baseline, (c) judge from the separation share of the total time whether separator
     configuration can matter for PMP
  3) the default solve time of the same runs = reference t0 for the later reward (relative time improvement)
Instances: the first N per class (by seed, default 20) of <data>/gap_train/train - never the 90 original evaluation instances
SCIP settings: as in the main runs (TL 900 s, 1 thread, relative gap 0 / absolute gap 0.999)
Output: results/sepa_profile.csv (instance x separator), results/sepa_runs.csv (time, nodes, status per instance),
        results/sepa_params.csv (separators with default freq/priority/maxrounds)
Usage
  python 01_profile_separators.py --smoke       # one per class (minutes)
  python 01_profile_separators.py --jobs 12     # 20 per class = 60 (~20-40 min; finished instances skipped on re-run)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import GEN, base_params, build_scip  # noqa: E402  (same model-building path as the main runs)

OUT = os.path.join(HERE, "results")
TMP = os.path.join(HERE, "tmp")


def sepa_params(md):
    """Names with a separating/<name>/freq parameter = list of separators."""
    P = md.getParams()
    names = sorted({m.group(1) for k in P for m in [re.match(r"^separating/([^/]+)/freq$", k)] if m})
    rows = []
    for nm in names:
        r = dict(sepa=nm, freq=P.get(f"separating/{nm}/freq"), priority=P.get(f"separating/{nm}/priority"),
                 maxrounds=P.get(f"separating/{nm}/maxrounds"), maxroundsroot=P.get(f"separating/{nm}/maxroundsroot"))
        rows.append(r)
    return pd.DataFrame(rows)


def parse_sepa_stats(text):
    """'Separators' table of the SCIP statistics -> DataFrame; column names are read from the table header."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("Separators") and ":" in ln:
            cols = ln.split(":", 1)[1].split()
            rows = []
            for row in lines[i + 1:]:
                if not row.startswith("  ") or ":" not in row:
                    break
                name, vals = row.split(":", 1)
                v = vals.split()
                rec = {"sepa": name.strip()}
                for c, x in zip(cols, v):
                    try:
                        rec[c] = float(x)
                    except ValueError:
                        rec[c] = np.nan
                rows.append(rec)
            return pd.DataFrame(rows), cols
    return pd.DataFrame(), []


def run_one(task):
    file, p, tl, cls = task
    from pmp_io import load_pmp
    name = os.path.basename(file).replace(".pmp.gz", "")
    os.makedirs(TMP, exist_ok=True)
    stat = os.path.join(TMP, f"{name}_stats.txt")
    try:
        md = build_scip(load_pmp(os.path.join(GEN, file)), p, tag=name)
        base_params(md, tl, 0)
        t0 = time.perf_counter()
        md.optimize()
        sec = time.perf_counter() - t0
        md.writeStatistics(stat)
        with open(stat, encoding="utf-8", errors="replace") as f:
            text = f.read()
        S, cols = parse_sepa_stats(text)
        S.insert(0, "inst", name)
        S.insert(1, "cls", cls)
        run = dict(inst=name, cls=cls, status=md.getStatus(), time=sec, nodes=md.getNNodes(),
                   obj=md.getObjVal() if md.getNSols() else np.nan,
                   sepa_time=float(S.loc[~S.sepa.isin(["cut pool"]), "ExecTime"].sum()) if "ExecTime" in S else np.nan,
                   error="")
        os.remove(stat)
        return run, S
    except Exception as e:  # noqa
        import traceback
        return dict(inst=name, cls=cls, status="error", time=tl, nodes=np.nan, obj=np.nan,
                    sepa_time=np.nan, error=traceback.format_exc()[-300:]), pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--tl", type=float, default=900)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.per_class = 1
    os.makedirs(OUT, exist_ok=True)
    tag = "_smoke" if a.smoke else ""
    f_prof, f_runs = os.path.join(OUT, f"sepa_profile{tag}.csv"), os.path.join(OUT, f"sepa_runs{tag}.csv")
    if a.smoke:
        for f in (f_prof, f_runs):
            if os.path.exists(f):
                os.remove(f)

    # separator list (parameters read from an empty model)
    from pyscipopt import Model
    m0 = Model()
    m0.hideOutput()
    SP = sepa_params(m0)
    SP.to_csv(os.path.join(OUT, "sepa_params.csv"), index=False)
    print(f"{len(SP)} SCIP separators (freq < 0 = off by default):")
    print(SP.to_string(index=False))

    idx = pd.read_csv(os.path.join(GEN, "index_gen.csv"))
    sel = idx[idx.split == "train"].sort_values("seed").groupby("cls").head(a.per_class)
    done = set(pd.read_csv(f_runs).inst) if os.path.exists(f_runs) else set()
    tasks = [(r.file, int(r.p), a.tl, r.cls) for r in sel.itertuples()
             if os.path.basename(r.file).replace(".pmp.gz", "") not in done]
    tasks.sort(key=lambda t: t[3] != "C")          # slow class C first
    print(f"\n{len(sel)} targets ({len(done)} done skipped), TL {a.tl:.0f} s, {a.jobs} parallel", flush=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for k, (run, S) in enumerate(pool.imap_unordered(run_one, tasks), 1):
            pd.DataFrame([run]).to_csv(f_runs, mode="a", header=not os.path.exists(f_runs), index=False)
            if len(S):
                S.to_csv(f_prof, mode="a", header=not os.path.exists(f_prof), index=False)
            print(f"  {time.strftime('%m-%d %H:%M:%S')} {k}/{len(tasks)} {run['inst']} {run['status']} "
                  f"{run['time']:.1f} s nodes {run['nodes']} separation {run['sepa_time']:.1f} s {run['error']}", flush=True)

    R = pd.read_csv(f_runs)
    P = pd.read_csv(f_prof)
    print("\n[default solve per class] median time / median nodes / median separation share")
    R["sepa_share"] = R.sepa_time / R.time
    print(R.groupby("cls").agg(n=("inst", "size"), time_med=("time", "median"), nodes_med=("nodes", "median"),
                               sepa_share_med=("sepa_share", "median")).round(3).to_string())
    num = [c for c in ("ExecTime", "Calls", "RootCalls", "FoundCuts", "Applied") if c in P.columns]
    print(f"\n[totals per separator (per class)] columns: {num}")
    G = P[P.sepa != "cut pool"].groupby(["cls", "sepa"])[num].sum()
    G["inst_applied>0"] = P[P.sepa != "cut pool"].assign(pos=lambda d: d.get("Applied", 0) > 0) \
        .groupby(["cls", "sepa"]).pos.sum()
    G = G[(G.get("Calls", 0) > 0)]
    print(G.round(2).to_string())
    print("=== done ===")


if __name__ == "__main__":
    main()
