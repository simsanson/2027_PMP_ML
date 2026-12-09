"""
03_run_exact.py - main runner of the exact solvers and of the ML-augmented SCIP configurations.

Methods: gurobi (default), gurobi_tuned (tuned_params_gap.prm / tuned_params_euc.prm, else tuned_params.prm),
         gurobi_cuts0, highs, scip, scip_gasse / scip_gasse2 / scip_gasse2_d<d> (Gasse 2019 GCNN branching,
         checkpoint 04_gasse2019_branching/checkpoints/gcnn_all.pt), scip_sep<b1b2b3> (Li 2023 separator
         configuration), scip_root1 / scip_root1_nocuts (Zhang 2026 cut-selection baselines) -
         all on the same strong formulation (pilot_exact.pmp_matrix).
Common settings
  - time limit 3,600 s (--tl), Threads = 1, memory limit 48 GB (solver limit + parent watchdog)
  - unified stopping rule: relative gap 0, absolute gap 0.999 (integer objective -> stops at a proven optimum)
  - time: one wall clock (perf_counter) for all solvers. Changes of incumbent and bound are recorded through
    callbacks/events -> primal-gap curves and integrals
  - parallel runs: --jobs N (default 1); every job is pinned to its own physical core and the expected memory
    of concurrent jobs stays below 56 GB
Examples:
    python 03_run_exact.py --smoke                                   # 3 experiments x 3 solvers, checks the trajectories
    python 03_run_exact.py --sources GAPA GAPB GAPC --jobs 6         # 90 Gap instances x 3 solvers
    python 03_run_exact.py --sources ORLIB TSPLIB WORLDTSP --nmax 1433 --jobs 4
    python 03_run_exact.py --methods gurobi --nmin 1434              # large instances: Gurobi only
    python 03_run_exact.py --seeds 1 2 --sources GAPA GAPB GAPC      # extra seeds for the stability measure
    python 03_run_exact.py --methods highs scip --nmin 1434 --nmax 2400 --p 10   # one value of p only
    python 03_run_exact.py --methods scip_root1_nocuts_est --seeds 0 1 2 --sources GAPA GAPB GAPC --jobs 12
Suffixes that can be appended to the SCIP methods (and the start suffixes also to Gurobi):
  <method>[_g3][_nr][_lo|_est][_optstart|_hstart|_rlstart|_mlstart]
  _est      : Labassi (2022) ESTIMATE node comparison (smaller estimate first, ties by lower bound;
              same as the 'estimate' mode of 08_labassi2022_node_comparison/01_oracle_nodecomp.py)
  _lo       : Labassi (2022) diving oracle (oracle2: nodes containing y* first, ESTIMATE after two solutions);
              y* = optimal facility set from results/opt_solutions.csv
  _g3       : adds Gasse (2019) GCNN branching at depth <= 3 on top of the base setting (same rule as scip_gasse2_d3)
  _nr       : SCIP restarts off (presolving/maxrestarts = 0)
  _optstart : MIP-start oracle - the optimal (best) facility set of results/opt_solutions.csv as a complete MIP start
              (y + nearest assignment x): an upper bound on what any primal hybrid can give
  _hstart   : classical GRASP solution (10_primal_heuristics_lns/results/heur_solutions.csv); the heuristic time
              (heur_sec) is added in the analysis
  _rlstart  : GAT-RL solution - coordinate instances: Wang (2023) (02_wang2023_gat_rl/results/benchmark_Wang_SA.csv),
              Gap: the Gap-adapted GAT-RL (11_hdml_factorial/results/gat_gap_solutions.csv)
  _mlstart  : ML-guided GRASP solution (11_hdml_factorial/results/mlheur_solutions.csv)
  Experiments without a (feasible) start solution are dropped from the queue and their number is printed.
  Example: scip_root1_nocuts_g3_lo_optstart (cuts off + Gasse branching + Labassi oracle + optimal start = ML ceiling)
  --out hdml   : write to results/hdml/ (one batch per comparison); --interleave: run all configurations of an
                 experiment back to back
Output: results/main/summary.csv (one row per run), results/main/traj/<method>/<run_id>_s<seed>.csv (t, primal, dual)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # numpy also single-threaded
    os.environ.setdefault(_v, "1")
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
CONV = paths.CONV
OUT = os.path.join(HERE, "results", "main")
TMP = os.path.join(HERE, "tmp")
MEM_GB, MEM_BUDGET_GB = 48, 56
GB_PER_MPAIR = {"scip_gasse2_d": 7.0, "gurobi_cuts0": 2.8, "gurobi": 2.8, "gurobi_tuned": 2.8, "highs": 4.5, "scip": 6.5, "scip_gasse": 7.0, "scip_gasse2": 7.0}   # pilot measurement: GB per million pairs
COLS = ["run_id", "method", "seed", "source", "n", "p", "opt_known", "status", "obj", "bound", "gap", "nodes",
        "build_sec", "solve_sec", "solver_sec", "traj_points", "peak_gb", "wall_sec", "time_limit", "error"]
INF = 1e19


# ----------------------------------------------------------------------------- trajectory recording
class Traj:
    def __init__(self):
        self.t0 = None
        self.pts = []

    def start(self):
        self.t0 = time.perf_counter()

    def rec(self, primal, dual):
        if self.t0 is None:
            return
        primal = None if primal is None or abs(primal) >= INF else float(primal)
        dual = None if dual is None or abs(dual) >= INF else float(dual)
        if self.pts and self.pts[-1][1] == primal and self.pts[-1][2] == dual:
            return
        self.pts.append((time.perf_counter() - self.t0, primal, dual))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(self.pts, columns=["t", "primal", "dual"]).to_csv(path, index=False)


# ----------------------------------------------------------------------------- per solver (child process)
OPT_SOL = os.path.join(HERE, "results", "opt_solutions.csv")
HEUR_SOL = paths.HEUR_SOL
RL_SOL = paths.WANG_SOL
RL_GAP_SOL = paths.GAT_GAP_SOL     # Gap-adapted GAT-RL (11_hdml_factorial/01_gap_gat.py)
MLH_SOL = paths.MLH_SOL
STARTS = {"_optstart": OPT_SOL, "_hstart": HEUR_SOL, "_rlstart": [RL_SOL, RL_GAP_SOL], "_mlstart": MLH_SOL}


def _read_starts(path):
    """Reads and concatenates start-solution files (one or several); missing files are skipped."""
    paths = path if isinstance(path, (list, tuple)) else [path]
    dfs = []
    for q in paths:
        if os.path.exists(q):
            S = pd.read_csv(q)
            S["objv"] = S["obj"] if "obj" in S else S.get("obj_best", np.nan)    # the objective column is named differently per file
            dfs.append(S[["run_id", "facilities", "objv"]])
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["run_id", "facilities", "objv"])
TOKENS = ("_g3", "_nr", "_lo", "_est")                  # SCIP combination suffixes (peeled off from the end)


def split_method(method):
    """'scip_root1_nocuts_g3_lo_hstart' → ('scip_root1_nocuts', {'_g3', '_lo'}, '_hstart')."""
    start = next((k for k in STARTS if method.endswith(k)), None)
    if start:
        method = method[:-len(start)]
    toks = set()
    changed = True
    while changed:
        changed = False
        for t in TOKENS:
            if method.endswith(t):
                method, changed = method[:-len(t)], True
                toks.add(t)
    return method, toks, start


def valid_starts(path):
    """run_ids with a feasible solution (facilities present, obj/obj_best present) in the start file(s)."""
    S = _read_starts(path)
    if S.empty:
        return set()
    ok = S.facilities.notna() & S.objv.notna()      # objv unifies obj/obj_best across files
    return set(S[ok].run_id)


def load_opt_start(run_id, path=OPT_SOL):
    """Facility set written by 04_collect_opt.py (optimum) or a heuristic (error if absent)."""
    S = _read_starts(path)
    r = S[(S.run_id == run_id) & S.facilities.notna()]
    if r.empty:
        raise RuntimeError(f"{run_id}: no solution in {path}")
    return [int(v) for v in str(r.iloc[-1].facilities).split()]


def start_vector(inst, F, m, n):
    """Complete solution in pmp_matrix variable order (x_0..x_(m-1), y_0..y_(n-1)): y_F = 1, cheapest pair in F per client x_e = 1."""
    from pmp_io import inst_pairs
    fac, cli, cost = inst_pairs(inst)
    v = np.zeros(m + n)
    v[m + np.asarray(F, dtype=np.int64)] = 1.0
    ok = np.where(np.isin(fac, F))[0]
    order = ok[np.lexsort((cost[ok], cli[ok]))]          # per client, by increasing cost
    first = order[np.r_[True, cli[order][1:] != cli[order][:-1]]]
    assert len(first) == n, "some client cannot be served"
    v[first] = 1.0
    return v


def inst_pairs_fac(inst):
    from pmp_io import inst_pairs
    return inst_pairs(inst)[0]


def run_gurobi(inst, p, tl, seed, traj, tuned=False, extra=None, start=None):
    import gurobipy as gp
    from gurobipy import GRB
    from pilot_exact import pmp_matrix
    t0 = time.perf_counter()
    n, m, A, lo, hi, c = pmp_matrix(inst, p)
    md = gp.Model()
    if tuned:   # family-specific tuning first: Gap (sparse) -> tuned_params_gap.prm, otherwise -> tuned_params_euc.prm
        fam = "gap" if inst.get("type") == "SPARSE" else "euc"
        prm = os.path.join(HERE, f"tuned_params_{fam}.prm")
        if not os.path.exists(prm):
            prm = os.path.join(HERE, "tuned_params.prm")
        md.read(prm)
    for k, v in dict(OutputFlag=0, Threads=1, TimeLimit=tl, MemLimit=MEM_GB, Seed=seed,
                     MIPGap=0.0, MIPGapAbs=0.999).items():
        md.setParam(k, v)
    for k, v in (extra or {}).items():       # Gurobi counterpart of the Li (2023) cut configuration
        md.setParam(k, v)
    x = md.addMVar(m + n, lb=0.0, ub=1.0, vtype=np.array(["C"] * m + ["B"] * n))
    md.addMConstr(A, x, np.array(["="] * n + ["<"] * m + ["="]), np.concatenate([np.ones(n), np.zeros(m), [p]]))
    x.Obj = c
    if start is not None:
        x.Start = start_vector(inst, start, m, n)
    del A
    build = time.perf_counter() - t0

    def cb(model, where):
        if where == GRB.Callback.MIP:
            traj.rec(model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND))
        elif where == GRB.Callback.MIPSOL:
            traj.rec(model.cbGet(GRB.Callback.MIPSOL_OBJBST), model.cbGet(GRB.Callback.MIPSOL_OBJBND))

    traj.start()
    md.optimize(cb)
    wall = time.perf_counter() - traj.t0
    has = md.SolCount > 0
    out = dict(status=str(md.Status), obj=md.ObjVal if has else None, bound=md.ObjBound,
               gap=md.MIPGap if has else None, solve_sec=wall, solver_sec=md.Runtime, nodes=md.NodeCount,
               build_sec=build)
    traj.rec(out["obj"], out["bound"])
    return out


def run_highs(inst, p, tl, seed, traj):
    import highspy
    from pilot_exact import pmp_matrix, highs_lp
    t0 = time.perf_counter()
    lp = highs_lp(*pmp_matrix(inst, p))
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, time_limit=float(tl), random_seed=seed,
                     mip_rel_gap=0.0, mip_abs_gap=0.999).items():
        h.setOptionValue(k, v)
    h.passModel(lp)
    del lp
    build = time.perf_counter() - t0
    hooked = False
    try:                                                  # highspy >= 1.10: event subscription
        for ev in ("cbMipImprovingSolution", "cbMipInterrupt", "cbMipLogging"):
            getattr(h, ev).subscribe(lambda e: traj.rec(e.data_out.mip_primal_bound, e.data_out.mip_dual_bound))
        hooked = True
    except Exception:
        try:                                              # older API
            def cb(cb_type, msg, data_out, data_in, user):
                traj.rec(data_out.mip_primal_bound, data_out.mip_dual_bound)
            h.setCallback(cb, None)
            for t in ("kCallbackMipImprovingSolution", "kCallbackMipInterrupt", "kCallbackMipLogging"):
                h.startCallback(getattr(highspy.cb.HighsCallbackType, t))
            hooked = True
        except Exception:
            hooked = False
    traj.start()
    h.run()
    wall = time.perf_counter() - traj.t0
    info = h.getInfo()
    has = info.primal_solution_status == 2
    out = dict(status=h.modelStatusToString(h.getModelStatus()),
               obj=info.objective_function_value if has else None, bound=info.mip_dual_bound,
               gap=info.mip_gap if has else None, solve_sec=wall, solver_sec=h.getRunTime(),
               nodes=info.mip_node_count, build_sec=build)
    traj.rec(out["obj"], out["bound"])
    if not hooked:
        out["error"] = "HiGHS callback unavailable -> trajectory holds final values only"
    return out


GASSE_DIR = paths.step("gasse")
GASSE_CKPT = {"scip_gasse": os.path.join(GASSE_DIR, "checkpoints", "gcnn_all.pt"),
              "scip_gasse2": os.path.join(GASSE_DIR, "checkpoints", "gcnn_all.pt")}   # 2 = candidate subgraph + numpy inference (identical decisions)


def gasse_branchrule(ckpt, fast=False):
    """Gasse (2019) GCNN branching rule: branch on the candidate with the highest GCNN score at every LP node.
    fast=False: full-graph torch inference (1 CPU thread) - scip_gasse
    fast=True : candidate subgraph + numpy inference, no torch, identical decisions - scip_gasse2 (needs gcnn_all.npz)"""
    from pyscipopt import Branchrule, SCIP_RESULT
    from gasse_common import Normalizer, NumpyGCNN, cand_positions, graph_state, make_gcnn
    if fast:
        npnet, norm = NumpyGCNN.load_npz(ckpt.replace(".pt", ".npz"))
    else:
        import torch
        torch.set_num_threads(1)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = make_gcnn(ck["fc"], ck["fr"])
        net.load_state_dict(ck["state"])
        net.eval()
        norm = Normalizer(ck["norm"])

    class GcnnBranch(Branchrule):
        def __init__(self):
            self.calls = 0

        def branchexeclp(self, allowaddcons):
            m = self.model
            cands, _, _, ncands, npc, _ = m.getLPBranchCands()
            k = npc if npc and npc > 0 else ncands
            cands = list(cands[:k])
            if not cands:
                return {"result": SCIP_RESULT.DIDNOTRUN}
            self.calls += 1
            if len(cands) > 1 and fast:
                C, R, ei, ev = graph_state(m)
                j = int(np.argmax(npnet.cand_scores(norm, C, R, ei, ev, cand_positions(cands))))
            elif len(cands) > 1:
                C, R, ei, ev = graph_state(m)
                C, R, ev = norm(C, R, ev)
                with torch.no_grad():
                    out = net(torch.from_numpy(C), torch.from_numpy(R),
                              torch.from_numpy(ei.astype(np.int64)), torch.from_numpy(ev))
                j = int(torch.argmax(out[torch.from_numpy(cand_positions(cands))]))
            else:
                j = 0
            m.branchVar(cands[j])
            return {"result": SCIP_RESULT.BRANCHED}

    return GcnnBranch()


def estimate_nodesel():
    """Labassi (2022) ESTIMATE-NODECOMP: best estimate, ties by lower bound (same as the estimate mode of 01_oracle_nodecomp.py)."""
    try:
        from pyscipopt import Nodesel
    except ImportError:
        from pyscipopt.scip import Nodesel

    class Estimate(Nodesel):
        def nodeselect(self):
            return {"selnode": self.model.getBestNode()}

        def nodecomp(self, n1, n2):
            e1, e2 = n1.getEstimate(), n2.getEstimate()
            if e1 < e2:
                return -1
            if e1 > e2:
                return 1
            l1, l2 = n1.getLowerbound(), n2.getLowerbound()
            return -1 if l1 < l2 else (1 if l1 > l2 else 0)

    return Estimate()


def labassi_oracle_nodesel(ystar, m, switch_after=2):
    """Labassi (2022) diving oracle (oracle2): a node is preferred if all y branchings on its root path agree with y*;
    after switch_after solutions ESTIMATE. Same as make_nodesel('oracle2') in 08_labassi2022_node_comparison/01_oracle_nodecomp.py."""
    import re
    try:
        from pyscipopt import Nodesel
    except ImportError:
        from pyscipopt.scip import Nodesel

    def col_index(var):
        mm = re.search(r"(\d+)$", var.name)
        return int(mm.group(1)) if mm else -1

    class Oracle(Nodesel):
        def __init__(self):
            self.memo = {}

        def contains(self, node):
            if node is None:
                return True
            key = node.getNumber()
            if key in self.memo:
                return self.memo[key]
            ok = self.contains(node.getParent()) if node.getDepth() > 0 else True
            if ok:
                pb = node.getParentBranchings()
                if pb:
                    for v, bnd, btype in zip(*pb):
                        j = col_index(v) - m
                        if 0 <= j < len(ystar) and round(bnd) != ystar[j]:
                            ok = False
                            break
            self.memo[key] = ok
            return ok

        def nodeselect(self):
            return {"selnode": self.model.getBestNode()}

        def nodecomp(self, n1, n2):
            if self.model.getNSolsFound() < switch_after:
                c1, c2 = self.contains(n1), self.contains(n2)
                if c1 != c2:
                    return -1 if c1 else 1
            e1, e2 = n1.getEstimate(), n2.getEstimate()
            if e1 < e2:
                return -1
            if e1 > e2:
                return 1
            l1, l2 = n1.getLowerbound(), n2.getLowerbound()
            return -1 if l1 < l2 else (1 if l1 > l2 else 0)

    return Oracle()


def run_scip(inst, p, tl, seed, traj, run_id, ml=None, start=None):
    import highspy
    from pyscipopt import Eventhdlr, Model, SCIP_EVENTTYPE
    from pilot_exact import pmp_matrix, highs_lp
    base, toks, _ = split_method(ml or "scip")
    est, nr, g3, lo = "_est" in toks, "_nr" in toks, "_g3" in toks, "_lo" in toks
    assert not (est and lo), "_est and _lo cannot be combined"
    ml = None if base == "scip" else base

    class TrajHdlr(Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
            self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)

        def eventexit(self):
            self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
            self.model.dropEvent(SCIP_EVENTTYPE.NODESOLVED, self)

        def eventexec(self, event):
            traj.rec(self.model.getPrimalbound(), self.model.getDualbound())

    t0 = time.perf_counter()
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f"{run_id}_s{seed}_{os.getpid()}.mps")
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(highs_lp(*pmp_matrix(inst, p)))
    h.writeModel(path)
    del h
    md = Model()
    md.hideOutput()
    md.readProblem(path)
    os.remove(path)
    for k, v in {"limits/time": float(tl), "limits/memory": MEM_GB * 1024.0, "lp/threads": 1,
                 "randomization/randomseedshift": seed, "timing/clocktype": 2,
                 "limits/gap": 0.0, "limits/absgap": 0.999}.items():
        md.setParam(k, v)
    if nr:
        md.setParam("presolving/maxrestarts", 0)
    if start is not None:                       # MIP start: add the complete solution in the original problem space
        n_, m_ = inst["n"], len(inst_pairs_fac(inst))
        v = start_vector(inst, start, m_, n_)
        byname = {var.name: var for var in md.getVars()}
        sol = md.createSol()
        for k in np.nonzero(v)[0]:
            md.setSolVal(sol, byname[f"c{k}"], 1.0)
        assert md.addSol(sol, free=True), "MIP start rejected"
    md.includeEventhdlr(TrajHdlr(), "traj", "primal/dual trajectory")
    if ml in GASSE_CKPT:
        md.includeBranchrule(gasse_branchrule(GASSE_CKPT[ml], fast=(ml == "scip_gasse2")), "gcnn", "Gasse 2019 GCNN", priority=999999,
                             maxdepth=-1, maxbounddist=1.0)
    elif ml in ("scip_root1", "scip_root1_nocuts"):
        # Zhang (2026) setting: cuts at the root only, one separation round
        md.setParam("separating/maxroundsroot", 1)
        md.setParam("separating/maxrounds", 0)
        if ml == "scip_root1_nocuts":           # + a selector that selects no candidate cut (No Cuts in the paper)
            from pyscipopt import SCIP_RESULT
            try:
                from pyscipopt import Cutsel
            except ImportError:
                from pyscipopt.scip import Cutsel

            class NoCuts(Cutsel):
                def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
                    return {"cuts": list(cuts), "nselectedcuts": 0, "result": SCIP_RESULT.SUCCESS}
            md.includeCutsel(NoCuts(), "nocuts", "select no cuts", 1000000)
    elif ml and ml.startswith("scip_sep"):
        # Li (2023) style separator configuration: scip_sep<b1b2b3> = gomory, zerohalf, aggregation on(1)/off(0)
        # off = freq -1, on = SCIP default
        for s_, b_ in zip(("gomory", "zerohalf", "aggregation"), ml[len("scip_sep"):]):
            if b_ == "0":
                md.setParam(f"separating/{s_}/freq", -1)
    elif ml and ml.startswith("scip_gasse2_d"):
        # hybrid: GCNN at depth <= d only, SCIP default branching (relpscost) below
        d = int(ml.split("_d")[-1])
        md.includeBranchrule(gasse_branchrule(GASSE_CKPT["scip_gasse2"], fast=True), "gcnn", "Gasse 2019 GCNN hybrid",
                             priority=999999, maxdepth=d, maxbounddist=1.0)
    if g3:                                      # HDML: add Gasse hybrid branching (depth <= 3) on top of the base setting
        assert not (ml and "gasse" in ml), "_g3 duplicates a Gasse method"
        md.includeBranchrule(gasse_branchrule(GASSE_CKPT["scip_gasse2"], fast=True), "gcnn", "Gasse 2019 GCNN hybrid",
                             priority=999999, maxdepth=3, maxbounddist=1.0)
    if lo:                                      # HDML: Labassi diving-oracle node comparison (y* = optimal facility set)
        ystar = np.zeros(inst["n"], dtype=int)
        ystar[load_opt_start(run_id, OPT_SOL)] = 1
        md.includeNodesel(labassi_oracle_nodesel(ystar, len(inst_pairs_fac(inst))), "oracle_l2cn",
                          "Labassi 2022 diving oracle", 1000000, 1000000)
    if est:
        md.includeNodesel(estimate_nodesel(), "estimate_l2cn", "Labassi 2022 ESTIMATE node comparison",
                          1000000, 1000000)
    build = time.perf_counter() - t0
    traj.start()
    md.optimize()
    wall = time.perf_counter() - traj.t0
    has = md.getNSols() > 0
    out = dict(status=md.getStatus(), obj=md.getObjVal() if has else None, bound=md.getDualbound(),
               gap=md.getGap() if has else None, solve_sec=wall, solver_sec=md.getSolvingTime(),
               nodes=md.getNNodes(), build_sec=build)
    traj.rec(out["obj"], out["bound"])
    return out


def worker(method, run_id, tl, seed, out_dir=OUT):
    full = method
    start = None
    skey = next((k for k in STARTS if method.endswith(k)), None)
    if skey:
        method = method[:-len(skey)]
    from pmp_io import load_pmp
    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    r = runs.loc[run_id]
    inst = load_pmp(os.path.join(CONV, r.file))
    traj = Traj()
    p = int(r.p)
    if skey:
        start = load_opt_start(run_id, STARTS[skey])
        assert len(start) == p, (len(start), p)
    if method in ("gurobi", "gurobi_tuned"):
        out = run_gurobi(inst, p, tl, seed, traj, tuned=(method == "gurobi_tuned"), start=start)
    elif method == "gurobi_cuts0":
        out = run_gurobi(inst, p, tl, seed, traj, extra={"Cuts": 0}, start=start)
    elif method.startswith("gurobi_cut"):     # gurobi_cut<b1..b4> = GomoryPasses, ZeroHalfCuts, MIRCuts, ModKCuts on(1)/off(0)
        bits = method[len("gurobi_cut"):]
        out = run_gurobi(inst, p, tl, seed, traj,
                         extra={k: 0 for k, b in zip(("GomoryPasses", "ZeroHalfCuts", "MIRCuts", "ModKCuts"), bits) if b == "0"})
    elif method == "highs":
        assert start is None, "highs_optstart not supported"
        out = run_highs(inst, p, tl, seed, traj)
    else:
        out = run_scip(inst, p, tl, seed, traj, run_id, ml=None if method == "scip" else method, start=start)
    traj.save(os.path.join(out_dir, "traj", full, f"{run_id}_s{seed}.csv"))
    out["traj_points"] = len(traj.pts)
    print("RESULT " + json.dumps(out, default=str), flush=True)


# ----------------------------------------------------------------------------- parent: scheduling and watchdog
def physical_cores():
    import psutil
    k = psutil.cpu_count(logical=False) or 8
    step = max(1, (psutil.cpu_count(logical=True) or k) // k)   # SMT: logical CPUs 0,1 = physical core 0
    return [i * step for i in range(k)]


def append_row(summ, res):
    """Appends one row to summary.csv. If another program (e.g. Excel) locks the file, warn and retry every 10 s."""
    df = pd.DataFrame([res]).reindex(columns=COLS)
    warned = False
    while True:
        try:
            df.to_csv(summ, mode="a", header=not os.path.exists(summ), index=False)
            return
        except PermissionError:
            if not warned:
                print(f"!! {summ} is locked by another program (e.g. Excel). "
                      f"Writing resumes automatically once it is closed.", flush=True)
                warned = True
            time.sleep(10)


def main():

    import psutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--run")
    ap.add_argument("--tl", type=float, default=3600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--methods", nargs="*", default=["gurobi", "highs", "scip"])
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--nmin", type=int, default=0)
    ap.add_argument("--nmax", type=int, default=10 ** 9)
    ap.add_argument("--p", type=int, nargs="*", default=None, help="only experiments with these p values")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--interleave", action="store_true", help="run all configurations of an experiment back to back")
    ap.add_argument("--out", default="main", help="result sub-folder (results/<out>)")
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "results", a.out)
    if a.worker:
        return worker(a.worker, a.run, a.tl, a.seed, os.path.join(HERE, "results", a.out))

    runs = pd.read_csv(os.path.join(CONV, "index_runs.csv"), encoding="utf-8-sig")
    if a.smoke:
        runs = runs[runs.run_id.isin(["orlib_pmed01_p5", "gapa_1032_p12", "gapb_1031_p14"])]
        a.tl, a.jobs = 300, 1
    else:
        if a.runs:
            runs = runs[runs.run_id.isin(a.runs)]
        if a.sources:
            runs = runs[runs.source.isin(a.sources)]
        runs = runs[(runs.n >= a.nmin) & (runs.n <= a.nmax)]
        if a.p:
            runs = runs[runs.p.isin(a.p)]
    os.makedirs(out_dir, exist_ok=True)
    summ = os.path.join(out_dir, "summary_smoke.csv" if a.smoke else "summary.csv")
    done = set()
    if os.path.exists(summ):
        old = pd.read_csv(summ)
        done = set(zip(old.run_id, old.method, old.seed))
    pairs = lambda r: (r.n * r.n if r.source in ("ORLIB", "TSPLIB", "WORLDTSP") else 1000) / 1e6
    has_start = {}
    for mth in a.methods:
        sk = split_method(mth)[2]
        if sk:
            has_start[mth] = valid_starts(STARTS[sk])
            miss = sorted(set(runs.run_id) - has_start[mth])
            if miss:
                print(f"  {mth}: {len(miss)} without a feasible start, dropped - {', '.join(miss[:6])}"
                      f"{' …' if len(miss) > 6 else ''}", flush=True)
    if a.interleave:    # all configurations of an experiment back to back -> comparisons insensitive to drift (heat, load)
        order = [(r, mth, s) for s in a.seeds for _, r in runs.sort_values("n").iterrows() for mth in a.methods]
    else:
        order = [(r, mth, s) for s in a.seeds for mth in a.methods for _, r in runs.sort_values("n").iterrows()]
    queue = [(r, mth, s) for r, mth, s in order
             if (r.run_id, mth, s) not in done and (mth not in has_start or r.run_id in has_start[mth])]
    print(f"{len(queue)} runs queued ({len(done)} finished skipped), {a.jobs} parallel", flush=True)

    cores = physical_cores()
    active = []                                          # dict(proc, ps, core, mem, r, mth, s, t0, peak)
    power_log = os.path.join(os.path.dirname(summ), "power_events.csv")
    on_batt = False

    def check_power():
        """Laptop power watchdog: on battery the CPU power limit roughly doubles run times.
        The time of the change and the running jobs are logged to power_events.csv -> exclude and re-run them."""
        nonlocal on_batt
        try:
            bt = psutil.sensors_battery()
        except Exception:
            return
        if bt is None:
            return
        batt = not bt.power_plugged
        if batt != on_batt:
            on_batt = batt
            ev = "battery" if batt else "ac"
            msg = (f"!! power {'unplugged - running on battery (timings invalid)' if batt else 'restored'}: "
                   f"{len(active)} jobs running")
            print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)
            rows = [dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=ev, run_id=j["r"].run_id, method=j["mth"],
                         seed=j["s"]) for j in active] or [dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=ev)]
            pd.DataFrame(rows).to_csv(power_log, mode="a", header=not os.path.exists(power_log), index=False)

    while queue or active:
        check_power()
        free = [c for c in cores[:max(1, a.jobs)] if c not in {j["core"] for j in active}]
        used = sum(j["mem"] for j in active)
        while queue and free:
            r, mth, s = queue[0]
            key = split_method(mth)[0]
            key = key.split("_d")[0] if key.startswith("scip_gasse2_d") else key
            need = GB_PER_MPAIR.get(key, 2.8 if key.startswith("gurobi") else 6.5) * pairs(r) + 0.5
            if active and used + need > MEM_BUDGET_GB:
                break
            queue.pop(0)
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", mth, "--run", r.run_id,
                   "--tl", str(a.tl), "--seed", str(s), "--out", a.out]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            ps = psutil.Process(proc.pid)
            core = free.pop(0)
            try:
                ps.cpu_affinity([core])
            except Exception:
                pass
            active.append(dict(proc=proc, ps=ps, core=core, mem=need, r=r, mth=mth, s=s, t0=time.time(), peak=0,
                               killed=None))
            used += need
            if on_batt:
                pd.DataFrame([dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event="start_on_battery",
                                   run_id=r.run_id, method=mth, seed=s)]).to_csv(
                    power_log, mode="a", header=not os.path.exists(power_log), index=False)
        time.sleep(1.0)
        for j in list(active):
            try:
                mem = sum(q.memory_info().rss for q in [j["ps"]] + j["ps"].children(recursive=True))
                j["peak"] = max(j["peak"], mem)
            except psutil.Error:
                pass
            if j["proc"].poll() is None:
                if j["peak"] > MEM_GB * 1024 ** 3:
                    j["killed"] = "memout"
                elif time.time() - j["t0"] > a.tl + 3600:
                    j["killed"] = "wall_timeout"
                if not j["killed"]:
                    continue
                for q in j["ps"].children(recursive=True) + [j["ps"]]:
                    try:
                        q.kill()
                    except psutil.Error:
                        pass
            text = j["proc"].communicate()[0] or ""
            res = dict(status=j["killed"] or "crash")
            for line in text.splitlines():
                if line.startswith("RESULT "):
                    res = json.loads(line[7:])
            if res.get("status") == "crash":
                res["error"] = text[-400:]
            r = j["r"]
            res.update(run_id=r.run_id, method=j["mth"], seed=j["s"], source=r.source, n=int(r.n), p=int(r.p),
                       opt_known=r.opt, peak_gb=round(j["peak"] / 1024 ** 3, 2),
                       wall_sec=round(time.time() - j["t0"], 1), time_limit=a.tl)
            append_row(summ, res)
            print(f"{time.strftime('%m-%d %H:%M:%S')} {r.run_id:24s} {j['mth']:7s} s{j['s']} "
                  f"status={res.get('status')} obj={res.get('obj')} bound={res.get('bound')} "
                  f"solve={res.get('solve_sec')} nodes={res.get('nodes')} traj={res.get('traj_points')} "
                  f"peak={res['peak_gb']}GB", flush=True)
            active.remove(j)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
