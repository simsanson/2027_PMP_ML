"""
00_convert_instances.py - OR-Library pmed / TSPLIB95 / Waterloo National TSP / Kochetov-Ivanenko Gap
                          -> common PMP format (.pmp.gz) + index.csv + index_runs.csv

Usage:
    python 00_convert_instances.py                 # reads <data>/raw, writes <data>/converted
    python 00_convert_instances.py --nmax 5000

Input (<data> = paths.DATA, default <repo>/data)
    <data>/raw/pmed/pmed_XX.txt                          (graph: n m p / i j cost ...)
    <data>/raw/TSPLIB95_raw/*.tsp(.gz)
    <data>/raw/WorldTSP_raw/*.tsp(.gz)
    <data>/raw/GapPM_raw/pm_gap-{a,b,c}.zip              (Kochetov-Ivanenko Gap-A/B/C, n=100)
Output
    <data>/converted/<source>_<name>.pmp.gz
    <data>/converted/index.csv, excluded.csv, index_runs.csv

Common PMP format (text, gzip)
    NAME <name>
    SOURCE ORLIB | TSPLIB | WORLDTSP | GAPA | GAPB | GAPC
    TYPE MATRIX | COORD | SPARSE
    N <n>                 # number of nodes after conversion (after removing duplicate coordinates)
    N_ORIG <n_orig>
    P <p>                 # fixed for pmed and Gap; -1 for coordinate instances (p set by the experiment)
    EDGE_WEIGHT_TYPE GRAPH | EUC_2D | CEIL_2D | ATT | SPARSE
    DISTANCE <description>
    DATA
    MATRIX: n rows x n integer distances / COORD: n rows "x y" (original coordinates) / SPARSE: "j i c" rows
    Coordinate distances are computed by pmp_io.load_pmp() with the original TSPLIB rules (EUC_2D = nint).

Rules
    - pmed: as instructed by Beasley, c(i,j)=inf, c(i,i)=0, read edges in order and set c(i,j)=c(j,i)=k
            (a repeated edge keeps the last value), then Floyd-Warshall.
    - coordinates: only files with NODE_COORD_SECTION and EDGE_WEIGHT_TYPE in {EUC_2D, CEIL_2D, ATT};
                   GEO (lat/long) and EXPLICIT (matrix only) are excluded.
    - duplicate coordinates: keep the first occurrence only.
    - after de-duplication, instances with n > nmax are excluded (memory limit of the n^2 formulation).
    - distances: original TSPLIB95 rules (EUC_2D nint, CEIL_2D ceil, ATT pseudo-Euclidean).
    - p (coordinate instances): Beasley (1985) pmed rule - n<700: {5,10,n/10,n/5,n/3}, 700s: without n/3,
                  n>=800: {5,10,n/10} -> index_runs.csv (instance x p experiment list)
"""
import argparse, csv, gzip, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402

# Optimal values from OR-Library pmedopt.txt (pmed1..pmed40).
# If <data>/raw/pmed/pmedopt.txt exists, its values take precedence.
PMED_OPT_FALLBACK = {
    1: 5819, 2: 4093, 3: 4250, 4: 3034, 5: 1355, 6: 7824, 7: 5631, 8: 4445, 9: 2734, 10: 1255,
    11: 7696, 12: 6634, 13: 4374, 14: 2968, 15: 1729, 16: 8162, 17: 6999, 18: 4809, 19: 2845, 20: 1789,
    21: 9138, 22: 8579, 23: 4619, 24: 2961, 25: 1828, 26: 9917, 27: 8307, 28: 4498, 29: 3033, 30: 1989,
    31: 10086, 32: 9297, 33: 4700, 34: 3013, 35: 10400, 36: 9934, 37: 5057, 38: 11060, 39: 9423, 40: 5128,
}
COORD_TYPES = {"EUC_2D", "CEIL_2D", "ATT"}
DIST_DESC = {"EUC_2D": "TSPLIB EUC_2D: nint(sqrt(dx^2+dy^2))",
             "CEIL_2D": "TSPLIB CEIL_2D: ceil(sqrt(dx^2+dy^2))",
             "ATT": "TSPLIB ATT: pseudo-Euclidean"}


def p_grid(n):
    """p rule of Beasley (1985) pmed1-40 (rounded):
       n < 700 : {5, 10, n/10, n/5, n/3}
       n in 700s: {5, 10, n/10, n/5}        (without n/3)
       n >= 800 : {5, 10, n/10}              (without n/5, n/3)"""
    ps = {5, 10, int(n / 10 + 0.5)}
    if n < 800:
        ps.add(int(n / 5 + 0.5))
    if n < 700:
        ps.add(int(n / 3 + 0.5))
    return sorted(p for p in ps if 1 <= p < n)


def open_text(path):
    return gzip.open(path, "rt", encoding="latin-1") if path.endswith(".gz") else open(path, encoding="latin-1")


# ---------------- OR-Library pmed ----------------
def read_pmed(path):
    with open_text(path) as f:
        tok = f.read().split()
    n, m, p = int(tok[0]), int(tok[1]), int(tok[2])
    INF = np.iinfo(np.int64).max // 4
    c = np.full((n, n), INF, dtype=np.int64)
    np.fill_diagonal(c, 0)
    vals = np.array(tok[3:3 + 3 * m], dtype=np.int64).reshape(m, 3)
    for i, j, k in vals:                      # in file order -> a repeated edge keeps the last value
        c[i - 1, j - 1] = k
        c[j - 1, i - 1] = k
    for k in range(n):                        # Floyd-Warshall (vectorised)
        c = np.minimum(c, c[:, k:k + 1] + c[k:k + 1, :])
    if (c >= INF).any():
        raise ValueError(f"{path}: graph is not connected")
    return n, m, p, c


def read_pmedopt(path):
    opt = {}
    if os.path.exists(path):
        with open_text(path) as f:
            for line in f:
                mm = re.match(r"\s*pmed\s*(\d+)\s+(\d+)", line, re.I)
                if mm:
                    opt[int(mm.group(1))] = int(mm.group(2))
    return opt


# ---------------- TSPLIB / Waterloo ----------------
def read_tsp(path):
    hdr, coords, sec = {}, [], None
    with open_text(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("EOF"):
                break
            if sec is None:
                if ":" in s and not s[0].isdigit():
                    k, v = s.split(":", 1)
                    hdr[k.strip().upper()] = v.strip()
                elif s.upper().startswith("NODE_COORD_SECTION"):
                    sec = "coord"
                elif s.upper().endswith("_SECTION"):
                    sec = "other"
            elif sec == "coord":
                parts = s.split()
                if not re.match(r"^[0-9]", parts[0]):
                    sec = "other" if parts[0].upper().endswith("_SECTION") else None
                    continue
                coords.append((float(parts[1]), float(parts[2])))
            elif sec == "other" and s.upper().startswith("NODE_COORD_SECTION"):
                sec = "coord"
    return hdr, np.array(coords, dtype=float)


def dedup(xy):
    _, first = np.unique(xy, axis=0, return_index=True)
    keep = np.sort(first)                     # keep original order, first occurrence only
    return xy[keep]


# ---------------- writer ----------------
def fmt_num(v):
    return repr(float(v)) if not float(v).is_integer() else str(int(v))


def write_pmp(path, name, source, typ, n, n_orig, p, ewt, dist_desc, data):
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        extra = f"M {len(data)}\n" if typ == "SPARSE" else ""
        f.write(f"NAME {name}\nSOURCE {source}\nTYPE {typ}\nN {n}\nN_ORIG {n_orig}\nP {p}\n{extra}"
                f"EDGE_WEIGHT_TYPE {ewt}\nDISTANCE {dist_desc}\nDATA\n")
        if typ in ("MATRIX", "SPARSE"):
            for row in data:
                f.write(" ".join(map(str, row.tolist())) + "\n")
        else:
            for x, y in data:
                f.write(f"{fmt_num(x)} {fmt_num(y)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=paths.RAW, help="folder with pmed/, TSPLIB95_raw/, WorldTSP_raw/, GapPM_raw/")
    ap.add_argument("--nmax", type=int, default=5000)
    ap.add_argument("--out", default=None, help="default: <data>/converted")
    a = ap.parse_args()
    inst = a.raw
    out = a.out or paths.CONV
    os.makedirs(out, exist_ok=True)
    rows, excl = [], []

    # pmed
    pdir = os.path.join(a.raw, "pmed")
    opt = dict(PMED_OPT_FALLBACK)
    file_opt = read_pmedopt(os.path.join(pdir, "pmedopt.txt"))
    opt.update(file_opt)
    opt_src = "pmedopt.txt" if file_opt else "fallback (pmedopt values)"
    for k in range(1, 41):
        fp = os.path.join(pdir, f"pmed_{k:02d}.txt")
        if not os.path.exists(fp):
            excl.append(dict(source="ORLIB", name=f"pmed{k:02d}", reason="file not found")); continue
        n, m, p, c = read_pmed(fp)
        name = f"pmed{k:02d}"
        fn = f"orlib_{name}.pmp.gz"
        write_pmp(os.path.join(out, fn), name, "ORLIB", "MATRIX", n, n, p, "GRAPH",
                  "shortest-path (Floyd-Warshall), integer", c)
        rows.append(dict(file=fn, source="ORLIB", name=name, type="MATRIX", edge_weight_type="GRAPH",
                         n_orig=n, n=n, dup_removed=0, p=p, opt=opt.get(k, ""), opt_source=opt_src))
        print(f"[ORLIB]   {name}: n={n} m={m} p={p}")

    # Kochetov-Ivanenko large duality gap instances (Gap-A/B/C), Sobolev Institute benchmark library
    import zipfile
    gdir = os.path.join(inst, "GapPM_raw")
    for cls in ("a", "b", "c"):
        zp = os.path.join(gdir, f"pm_gap-{cls}.zip")
        if not os.path.exists(zp):
            continue
        with zipfile.ZipFile(zp) as z:
            for nm in sorted(z.namelist()):
                if not nm.lower().endswith(".txt"):
                    continue
                t = z.read(nm).decode("latin-1").split("\n")
                n, p = map(int, t[2].split())
                R = np.array([list(map(int, l.split())) for l in t[4:] if l.strip()], dtype=np.int64)
                R[:, :2] -= 1                                # 0-based indices
                code = re.match(r"(\d+)", os.path.basename(nm)).group(1)
                name = code                                   # run_id = gapa_1032_p12
                src = f"GAP{cls.upper()}"
                fn = f"{src.lower()}_{code}.pmp.gz"
                write_pmp(os.path.join(out, fn), name, src, "SPARSE", n, n, p, "SPARSE",
                          "Kochetov-Ivanenko large duality gap; listed (facility, client, cost) pairs only", R)
                rows.append(dict(file=fn, source=src, name=name, type="SPARSE", edge_weight_type="SPARSE",
                                 n_orig=n, n=n, dup_removed=0, p=p, opt="", opt_source=""))
        print(f"[GAP-{cls.upper()}] converted")

    # TSPLIB, Waterloo
    for source, sub in (("TSPLIB", "TSPLIB95_raw"), ("WORLDTSP", "WorldTSP_raw")):
        d = os.path.join(inst, sub)
        if not os.path.isdir(d):
            continue
        for fn_in in sorted(os.listdir(d)):
            if not re.search(r"\.tsp(\.gz)?$", fn_in):
                continue
            name = re.sub(r"\.tsp(\.gz)?$", "", fn_in)
            hdr, xy = read_tsp(os.path.join(d, fn_in))
            ewt = hdr.get("EDGE_WEIGHT_TYPE", "?").upper()
            n_orig = int(hdr.get("DIMENSION", len(xy)))
            if ewt not in COORD_TYPES or len(xy) == 0:
                excl.append(dict(source=source, name=name, n_orig=n_orig,
                                 reason=f"EDGE_WEIGHT_TYPE={ewt} (not 2D Euclidean coordinates)")); continue
            if len(xy) != n_orig:
                excl.append(dict(source=source, name=name, n_orig=n_orig,
                                 reason=f"number of coordinates {len(xy)} != DIMENSION")); continue
            u = dedup(xy)
            if len(u) > a.nmax:
                excl.append(dict(source=source, name=name, n_orig=n_orig,
                                 reason=f"n={len(u)} after de-duplication > nmax={a.nmax}")); continue
            fn = f"{source.lower()}_{name}.pmp.gz"
            write_pmp(os.path.join(out, fn), name, source, "COORD", len(u), n_orig, -1, ewt,
                      DIST_DESC[ewt], u)
            rows.append(dict(file=fn, source=source, name=name, type="COORD", edge_weight_type=ewt,
                             n_orig=n_orig, n=len(u), dup_removed=n_orig - len(u), p=-1, opt="", opt_source=""))
            print(f"[{source}] {name}: n={len(u)} (orig {n_orig}, dup -{n_orig - len(u)}) {ewt}")

    cols = ["file", "source", "name", "type", "edge_weight_type", "n_orig", "n", "dup_removed", "p", "opt", "opt_source"]
    with open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "excluded.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["source", "name", "n_orig", "reason"]); w.writeheader(); w.writerows(excl)
    runs = []
    for r in rows:
        for p in ([r["p"]] if r["type"] in ("MATRIX", "SPARSE") else p_grid(r["n"])):
            runs.append(dict(run_id=f'{r["source"].lower()}_{r["name"]}_p{p}', file=r["file"], source=r["source"],
                             name=r["name"], n=r["n"], p=p, opt=r["opt"]))
    with open(os.path.join(out, "index_runs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["run_id", "file", "source", "name", "n", "p", "opt"]); w.writeheader(); w.writerows(runs)
    print(f"experiment list (instance x p): {len(runs)} -> index_runs.csv")
    print(f"\nconverted {len(rows)}, excluded {len(excl)} -> {out}")


if __name__ == "__main__":
    main()
