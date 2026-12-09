"""
paths.py - repository-relative locations shared by every script.

Layout
    <repo>/Python/paths.py          this file
    <repo>/Python/common/           library modules imported by the numbered scripts
    <repo>/Python/NN_<step>/        numbered scripts of each step; each step writes to its own results/
    <repo>/data/                    instances (override with the environment variable PMP_DATA)
        raw/pmed/                   OR-Library pmed_01..40.txt (+ pmedopt.txt)
        raw/TSPLIB95_raw/           TSPLIB95 *.tsp(.gz)
        raw/WorldTSP_raw/           Waterloo National TSP *.tsp(.gz)
        raw/GapPM_raw/              Kochetov-Ivanenko pm_gap-{a,b,c}.zip
        converted/                  common .pmp.gz format + index_runs.csv  (00_instances/00_convert_instances.py)
        gap_train/, gap_rl/         generated Gap instances               (00_instances/01_gen_gap.py)

Every numbered script starts with
    sys.path.insert(0, <Python/>); import paths
which also puts Python/common on sys.path.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))                      # <repo>/Python
REPO = os.path.dirname(ROOT)
DATA = os.environ.get("PMP_DATA", os.path.join(REPO, "data"))
RAW = os.path.join(DATA, "raw")
CONV = os.path.join(DATA, "converted")
GEN = os.path.join(DATA, "gap_train")
GEN_RL = os.path.join(DATA, "gap_rl")
COMMON = os.path.join(ROOT, "common")

STEPS = {
    "instances": "00_instances",
    "exact": "01_exact_baselines",
    "wang": "02_wang2023_gat_rl",
    "aiam": "03_liang2025_aiam",
    "gasse": "04_gasse2019_branching",
    "li": "05_li2023_separators",
    "zhang": "06_zhang2026_cut_selection",
    "khalil": "07_khalil2022_mip_gnn",
    "labassi": "08_labassi2022_node_comparison",
    "evaluation": "09_evaluation",
    "primal": "10_primal_heuristics_lns",
    "hdml": "11_hdml_factorial",
    "figures": "12_figures",
}


def step(key, *parts):
    """Folder of a step (key from STEPS), optionally joined with sub-paths."""
    return os.path.join(ROOT, STEPS[key], *parts)


def results(key, *parts):
    """<step>/results/... of a step."""
    return step(key, "results", *parts)


# shared result files read by several steps
OPT_SOL = results("exact", "opt_solutions.csv")            # 01_exact_baselines/04_collect_opt.py
REF = results("evaluation", "ref.csv")                     # 09_evaluation/01_compute_metrics.py
WANG_SOL = results("wang", "benchmark_Wang_SA.csv")         # 02_wang2023_gat_rl/03_infer_benchmark.py
AIAM_SOL = results("aiam", "benchmark_AIAM.csv")            # 03_liang2025_aiam/04_infer_benchmark_aiam.py
HEUR_SOL = results("primal", "heur_solutions.csv")          # 10_primal_heuristics_lns/01_heur_start.py
GAT_GAP_SOL = results("hdml", "gat_gap_solutions.csv")      # 11_hdml_factorial/01_gap_gat.py
MLH_SOL = results("hdml", "mlheur_solutions.csv")           # 11_hdml_factorial/02_ml_heur.py

if COMMON not in sys.path:
    sys.path.insert(0, COMMON)
