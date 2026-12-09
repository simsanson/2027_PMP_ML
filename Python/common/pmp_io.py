"""
pmp_io.py - reader for the common PMP format (.pmp.gz) and distance matrices.

    from pmp_io import load_pmp
    inst = load_pmp(os.path.join(paths.CONV, "tsplib_kroA100.pmp.gz"))
    D = inst["dist"]              # (n, n) int64 distance matrix
    n, p = inst["n"], inst["p"]   # coordinate instances store p = -1; p comes from index_runs.csv

Distance rules (original TSPLIB95 rules, Reinelt 1995)
    EUC_2D : nint( sqrt(dx^2 + dy^2) )                 nint(x) = int(x + 0.5)
    CEIL_2D: ceil( sqrt(dx^2 + dy^2) )
    ATT    : r = sqrt((dx^2 + dy^2) / 10); t = nint(r); t + 1 if t < r else t
    MATRIX (pmed): integer Floyd-Warshall shortest-path distances stored in the file
    SPARSE (Kochetov Gap-A/B/C): only the listed (facility j, client i, cost) pairs exist; any other
                                 assignment is infeasible. inst["pairs"] = (m,3) int array [j, i, c] (0-based),
                                 inst["dist"] = None

inst_pairs(inst) -> (fac, cli, cost) arrays; for a full distance matrix all n^2 pairs are returned.
"""
import gzip
import numpy as np


def tsplib_dist(xy, ewt):
    dx = xy[:, 0][:, None] - xy[:, 0][None, :]
    dy = xy[:, 1][:, None] - xy[:, 1][None, :]
    sq = dx * dx + dy * dy
    if ewt == "EUC_2D":
        return np.floor(np.sqrt(sq) + 0.5).astype(np.int64)
    if ewt == "CEIL_2D":
        return np.ceil(np.sqrt(sq)).astype(np.int64)
    if ewt == "ATT":
        r = np.sqrt(sq / 10.0)
        t = np.floor(r + 0.5)
        return np.where(t < r, t + 1, t).astype(np.int64)
    raise ValueError(f"unsupported EDGE_WEIGHT_TYPE: {ewt}")


def load_pmp(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    k = lines.index("DATA")
    hdr = dict(l.split(" ", 1) for l in lines[:k] if l)
    n, typ = int(hdr["N"]), hdr["TYPE"]
    nb = int(hdr["M"]) if typ == "SPARSE" else n
    body = lines[k + 1:k + 1 + nb]
    out = dict(name=hdr["NAME"], source=hdr["SOURCE"], type=typ, n=n,
               n_orig=int(hdr["N_ORIG"]), p=int(hdr["P"]), ewt=hdr.get("EDGE_WEIGHT_TYPE", "GRAPH"))
    if typ == "MATRIX":
        out["dist"] = np.array([r.split() for r in body], dtype=np.int64)
    elif typ == "SPARSE":
        out["pairs"] = np.array([r.split() for r in body], dtype=np.int64)
        out["dist"] = None
    else:
        xy = np.array([r.split() for r in body], dtype=float)
        out["xy"] = xy
        out["dist"] = tsplib_dist(xy, out["ewt"])
    return out


def inst_pairs(inst):
    """Assignable (facility, client, cost) pairs. For a full matrix: the n^2 pairs in the order j = k % n, i = k // n."""
    if inst["type"] == "SPARSE":
        P = inst["pairs"]
        return P[:, 0], P[:, 1], P[:, 2]
    D = inst["dist"]
    n = D.shape[0]
    k = np.arange(n * n, dtype=np.int64)
    return k % n, k // n, D.ravel()


def objective(inst, facilities):
    """Objective of a facility set (sum over clients of the cheapest assignment). None if some client cannot be served."""
    F = np.asarray(facilities)
    if inst["type"] != "SPARSE":
        return int(inst["dist"][:, F].min(axis=1).sum())
    fac, cli, c = inst_pairs(inst)
    ok = np.isin(fac, F)
    best = np.full(inst["n"], np.iinfo(np.int64).max)
    np.minimum.at(best, cli[ok], c[ok])
    return None if (best == np.iinfo(np.int64).max).any() else int(best.sum())
