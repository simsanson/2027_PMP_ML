# -*- coding: utf-8 -*-
"""
gasse_common.py - shared parts of the re-implementation of Gasse et al. (2019) GCNN branching.

- build_scip(inst, p): builds the SCIP model exactly as the main runs (pmp_matrix -> HiGHS MPS -> SCIP)
- graph_state(model): variable-constraint bipartite-graph features of the current node (PySCIPOpt
  getBipartiteGraphRepresentation, the PySCIPOpt counterpart of the Gasse 2019 / Ecole NodeBipartite features). No Ecole.
- GCNN: Gasse 2019 architecture (embedding 64, one variable->constraint and one constraint->variable half-convolution,
  variable output MLP) in plain torch, no PyG
- NumpyGCNN / gcnn_cand_scores: torch-free inference on the candidate subgraph (identical decisions, much faster)
- strong_branch_scores: full strong branching for the imitation-learning labels
Files: 04_gasse2019_branching/{samples, checkpoints, tmp}; also used by steps 05-08 (build_scip, base_params, GEN).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
GEN = paths.GEN
HERE = paths.step("gasse")
TMP = os.path.join(HERE, "tmp")
SAMPLES = os.path.join(HERE, "samples")
CKPT = os.path.join(HERE, "checkpoints")


# ----------------------------------------------------------------------------- SCIP model
def build_scip(inst, p, tag="m"):
    import highspy
    from pyscipopt import Model
    from pilot_exact import pmp_matrix, highs_lp
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f"{tag}_{os.getpid()}.mps")
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(highs_lp(*pmp_matrix(inst, p)))
    h.writeModel(path)
    del h
    md = Model()
    md.hideOutput()
    md.readProblem(path)
    os.remove(path)
    return md


def base_params(md, tl, seed, mem_gb=48):
    """Same SCIP settings as the main runs (only the branching rule differs)."""
    for k, v in {"limits/time": float(tl), "limits/memory": mem_gb * 1024.0, "lp/threads": 1,
                 "randomization/randomseedshift": seed, "timing/clocktype": 2,
                 "limits/gap": 0.0, "limits/absgap": 0.999}.items():
        md.setParam(k, v)


# ----------------------------------------------------------------------------- graph state
def _arr(rows):
    """List with None entries -> float32 array (None -> nan -> 0)."""
    a = np.array(rows, dtype=np.float32)          # numpy turns None into nan
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _edge_cols(maps):
    """Column order of the edge list (col, row, coef); follows the feature map if present."""
    em = None
    if isinstance(maps, dict):
        em = maps.get("edge") or maps.get("edges")
    if isinstance(em, dict):
        def pick(*names):
            for nm in names:
                if nm in em:
                    return em[nm]
            return None
        c, r, v = pick("col_idx", "col", "var_idx"), pick("row_idx", "row", "cons_idx"), pick("coef", "val", "value")
        if None not in (c, r, v):
            return c, r, v
    return 0, 1, 2


def graph_state(model):
    """Returns C (ncol, fc), R (nrow, fr), ei (2, nE) [row index, col index], ev (nE,)"""
    col, edge, row, maps = model.getBipartiteGraphRepresentation(suppress_warnings=True)
    C, R = _arr(col), _arr(row)
    E = np.array(edge, dtype=np.float64)
    ci, ri, vi = _edge_cols(maps)
    ei = np.stack([E[:, ri].astype(np.int32), E[:, ci].astype(np.int32)])
    ev = E[:, vi].astype(np.float32)
    return C, R, ei, ev


def cand_positions(cands):
    """Branching candidates -> column (LP column) indices of the graph."""
    return np.array([v.getCol().getLPPos() for v in cands], dtype=np.int64)


# ----------------------------------------------------------------------------- GCNN (torch)
def make_gcnn(fc, fr, emb=64):
    import torch
    import torch.nn as nn

    class Conv(nn.Module):
        """Gasse 2019 BipartiteGraphConvolution: message = MLP(W_l*left + W_e*edge + W_r*right), sum aggregation,
        output = MLP([aggregate, right])."""
        def __init__(self):
            super().__init__()
            self.fl = nn.Linear(emb, emb)
            self.fe = nn.Linear(1, emb, bias=False)
            self.fr = nn.Linear(emb, emb, bias=False)
            self.fin = nn.Sequential(nn.LayerNorm(emb), nn.ReLU(), nn.Linear(emb, emb))
            self.post = nn.LayerNorm(emb)
            self.out = nn.Sequential(nn.Linear(2 * emb, emb), nn.ReLU(), nn.Linear(emb, emb))

        def forward(self, left, src, edge, dst, right):
            msg = self.fin(self.fl(left[src]) + self.fe(edge) + self.fr(right[dst]))
            agg = torch.zeros_like(right).index_add_(0, dst, msg)
            return self.out(torch.cat([self.post(agg), right], dim=1))

    class GCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cemb = nn.Sequential(nn.LayerNorm(fr), nn.Linear(fr, emb), nn.ReLU(), nn.Linear(emb, emb), nn.ReLU())
            self.vemb = nn.Sequential(nn.LayerNorm(fc), nn.Linear(fc, emb), nn.ReLU(), nn.Linear(emb, emb), nn.ReLU())
            self.v2c = Conv()
            self.c2v = Conv()
            self.head = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(), nn.Linear(emb, 1, bias=False))

        def forward(self, C, R, ei, ev):
            # ei[0] = constraint (row) index, ei[1] = variable (col) index
            c = self.cemb(R)
            v = self.vemb(C)
            e = ev.unsqueeze(1)
            c = self.v2c(v, ei[1], e, ei[0], c)
            v = self.c2v(c, ei[0], e, ei[1], v)
            return self.head(v).squeeze(1)

    return GCNN()


class Normalizer:
    """Standardise with per-feature mean/std of the training samples (fixed statistics instead of Gasse's PreNorm)."""
    def __init__(self, stats):
        self.s = stats

    @staticmethod
    def fit(samples):
        def ms(xs):
            x = np.concatenate(xs, 0).astype(np.float64)
            return x.mean(0).astype(np.float32), np.maximum(x.std(0), 1e-6).astype(np.float32)
        cm, cs = ms([s["C"] for s in samples])
        rm, rs = ms([s["R"] for s in samples])
        em, es = ms([s["ev"][:, None] for s in samples])
        return Normalizer(dict(cm=cm, cs=cs, rm=rm, rs=rs, em=em[0], es=es[0]))

    def __call__(self, C, R, ev):
        s = self.s
        return (C - s["cm"]) / s["cs"], (R - s["rm"]) / s["rs"], (ev - s["em"]) / s["es"]


# ----------------------------------------------------------------------------- full strong branching
SB_EPS = 1e-6
SB_INF_GAIN = 1e9          # an infeasible child counts as a large gain


def strong_branch_scores(model, cands, itlim=2147483647):
    """PySCIPOpt 6.2 has no executeBranchRule, so full strong branching is done here (state unchanged, idempotent).
    Score = SCIP product score max(d_down, eps)*max(d_up, eps) (same formula as the vanillafullstrong default).
    None on an LP error."""
    lpobj = model.getLPObjVal()
    scores = np.zeros(len(cands), dtype=np.float64)
    model.startStrongbranch()
    try:
        for k, v in enumerate(cands):
            r = model.getVarStrongbranch(v, itlim, idempotent=True)
            down, up, downvalid, upvalid, downinf, upinf, downconf, upconf, lperror = r
            if lperror:
                return None
            gd = SB_INF_GAIN if downinf else max(down - lpobj, 0.0)
            gu = SB_INF_GAIN if upinf else max(up - lpobj, 0.0)
            scores[k] = max(gd, SB_EPS) * max(gu, SB_EPS)
    finally:
        model.endStrongbranch()
    return scores


# ----------------------------------------------------------------------------- fast inference (identical results)
def gcnn_cand_scores(net, norm, C, R, ei, ev, cand):
    """GCNN scores of the candidate variables only. A candidate output depends only on (1) the constraints R1 linked to the
    candidates and (2) the edges entering R1, so only that subgraph is evaluated -> mathematically identical to the
    full-graph computation. Input: un-normalised numpy arrays; output: numpy scores in candidate order."""
    import torch
    rows_e, cols_e = ei[0], ei[1]
    nC, nR = C.shape[0], R.shape[0]
    inc = np.zeros(nC, bool)
    inc[cand] = True
    e2 = inc[cols_e]                                   # edges entering the candidates (constraint -> variable)
    R1 = np.unique(rows_e[e2])
    inr = np.zeros(nR, bool)
    inr[R1] = True
    e1 = inr[rows_e]                                   # edges entering the R1 constraints (variable -> constraint)
    V1 = np.unique(np.concatenate([cols_e[e1], cand]))
    vmap = np.full(nC, -1, np.int64)
    vmap[V1] = np.arange(len(V1))
    rmap = np.full(nR, -1, np.int64)
    rmap[R1] = np.arange(len(R1))
    Cs, Rs, evn = norm(C[V1], R[R1], ev)
    T = torch.from_numpy
    with torch.no_grad():
        c = net.cemb(T(np.ascontiguousarray(Rs)))
        v = net.vemb(T(np.ascontiguousarray(Cs)))
        r1, c1 = T(rmap[rows_e[e1]]), T(vmap[cols_e[e1]])
        r2, c2 = T(rmap[rows_e[e2]]), T(vmap[cols_e[e2]])
        c = net.v2c(v, c1, T(evn[e1]).unsqueeze(1), r1, c)
        v = net.c2v(c, r2, T(evn[e2]).unsqueeze(1), c2, v)
        out = net.head(v[T(vmap[cand])]).squeeze(1)
    return out.numpy()


# ----------------------------------------------------------------------------- numpy inference
class NumpyGCNN:
    """Inference with the trained torch GCNN weights copied to numpy. On small subgraphs the fixed per-operation cost of
    torch dominates, so numpy is much faster. Same computation as make_gcnn (LayerNorm eps 1e-5)."""
    def __init__(self, net=None, weights=None):
        if weights is None:
            weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

    @staticmethod
    def save_npz(path, net, norm_stats):
        """Save weights + normalisation statistics to npz for torch-free evaluation (03_export_numpy.py)."""
        d = {"w__" + k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
        d.update({"n__" + k: np.asarray(v, dtype=np.float32) for k, v in norm_stats.items()})
        np.savez(path, **d)

    @staticmethod
    def load_npz(path):
        """Returns (NumpyGCNN, Normalizer). Does not import torch -> no duplicate-OpenMP problem."""
        z = np.load(path)
        w = {k[3:]: z[k] for k in z.files if k.startswith("w__")}
        ns = {k[3:]: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files if k.startswith("n__")}
        return NumpyGCNN(weights=w), Normalizer(ns)

    def _lin(self, x, p, bias=True):
        y = x @ self.w[p + ".weight"].T
        return y + self.w[p + ".bias"] if bias else y

    def _ln(self, x, p):
        mu = x.mean(1, keepdims=True)
        var = x.var(1, keepdims=True)
        return (x - mu) / np.sqrt(var + 1e-5) * self.w[p + ".weight"] + self.w[p + ".bias"]

    def _emb(self, x, p):
        x = self._ln(x, p + ".0")
        x = np.maximum(self._lin(x, p + ".1"), 0)
        return np.maximum(self._lin(x, p + ".3"), 0)

    def _conv(self, p, left, src, edge, dst, right):
        msg = self._lin(left, p + ".fl")[src] + edge[:, None] * self.w[p + ".fe.weight"][:, 0] \
            + self._lin(right, p + ".fr", bias=False)[dst]
        msg = self._lin(np.maximum(self._ln(msg, p + ".fin.0"), 0), p + ".fin.2")
        agg = np.zeros_like(right)
        np.add.at(agg, dst, msg)
        h = np.concatenate([self._ln(agg, p + ".post"), right], axis=1)
        return self._lin(np.maximum(self._lin(h, p + ".out.0"), 0), p + ".out.2")

    def cand_scores(self, norm, C, R, ei, ev, cand):
        rows_e, cols_e = ei[0], ei[1]
        nC, nR = C.shape[0], R.shape[0]
        inc = np.zeros(nC, bool)
        inc[cand] = True
        e2 = inc[cols_e]
        R1 = np.unique(rows_e[e2])
        inr = np.zeros(nR, bool)
        inr[R1] = True
        e1 = inr[rows_e]
        V1 = np.unique(np.concatenate([cols_e[e1], cand]))
        vmap = np.full(nC, -1, np.int64)
        vmap[V1] = np.arange(len(V1))
        rmap = np.full(nR, -1, np.int64)
        rmap[R1] = np.arange(len(R1))
        Cs, Rs, evn = norm(C[V1], R[R1], ev)
        c = self._emb(Rs.astype(np.float32), "cemb")
        v = self._emb(Cs.astype(np.float32), "vemb")
        c = self._conv("v2c", v, vmap[cols_e[e1]], evn[e1], rmap[rows_e[e1]], c)
        v = self._conv("c2v", c, rmap[rows_e[e2]], evn[e2], vmap[cols_e[e2]], v)
        h = np.maximum(self._lin(v[vmap[cand]], "head.0"), 0)
        return self._lin(h, "head.2", bias=False)[:, 0]
