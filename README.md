# 2027_PMP_ML — ML-augmented exact solvers vs. classical baselines for the p-median problem

Code for the paper **"Do ML-Augmented Solvers Pay Off? Oracle Bounds and Classical Baselines for the p-Median Problem"**.

The scripts re-implement two non-exact deep-reinforcement-learning (DRL) heuristics for the p-median problem (PMP):
Wang et al. 2023 (GAT-RL) and Liang et al. 2025 (AIAM). They also re-implement five ML modules for exact
branch-and-cut in SCIP: Gasse et al. 2019 (branching), Li et al. 2023 (separator configuration), Zhang et al. 2026
(cut selection), Khalil et al. 2022 (MIP-GNN node selection) and Labassi et al. 2022 (node comparison). All methods are
measured against Gurobi (default and tuned), HiGHS and SCIP under one stopping rule. Each ML module is first bounded
with an oracle (perfect prediction) before any training. A factorial experiment then combines the oracles with
classical and learned start solutions (HDML stage 0).

## Layout

```
Python/
  paths.py                      repository-relative paths (data via the PMP_DATA environment variable)
  common/                       library modules (unnumbered: Python cannot import names that start with a digit)
  00_instances/                 data preparation
  01_exact_baselines/           Gurobi / HiGHS / SCIP baselines, tuning, optimal solutions, oracle-composed runs
  02_wang2023_gat_rl/           Wang et al. (2023) GAT-RL
  03_liang2025_aiam/            Liang et al. (2025) AIAM
  04_gasse2019_branching/       Gasse et al. (2019) GCNN branching
  05_li2023_separators/         Li et al. (2023) separator configuration (stage 0: configuration oracle)
  06_zhang2026_cut_selection/   Zhang et al. (2026) cut selection (stage 0: selector oracle)
  07_khalil2022_mip_gnn/        Khalil et al. (2022) MIP-GNN bias labels and guided node selection
  08_labassi2022_node_comparison/ Labassi et al. (2022) oracle node comparison
  09_evaluation/                metrics (SGM, gaps, Wilcoxon tests)
  10_primal_heuristics_lns/     learning-free GRASP starts; classical vs neural LNS (auxiliary experiment)
  11_hdml_factorial/            Gap-adapted GAT-RL, ML-guided GRASP, HDML stage-0 factorial
  12_figures/                   solution maps
```

Within a folder, the number gives the order of execution (`00_` = preparation). Every step writes into its own
`results/` sub-folder.

## Pipeline

| order | script | purpose |
|---|---|---|
| 1 | `00_instances/00_convert_instances.py` | convert OR-Library pmed, TSPLIB, World TSP, Gap A/B/C to `data/converted` |
| 2 | `00_instances/01_gen_gap.py` | generate Gap training instances (`data/gap_train`; `--out gap_rl --seed-offset 5000000` for the GAT-RL set) |
| 3 | `01_exact_baselines/00_pilot_exact.py`, `01_radius_benders.py` | pilot runs, radius-formulation Benders reference |
| 4 | `01_exact_baselines/02_tune_gurobi.py` | Gurobi tuning on generated Gap (`tuned_params_gap.prm`) |
| 5 | `01_exact_baselines/03_run_exact.py` | all exact runs; method suffix grammar `<method>[_g3][_nr][_lo\|_est][_optstart\|_hstart\|_rlstart\|_mlstart]` |
| 6 | `01_exact_baselines/04_collect_opt.py` | best known / optimal solutions (`opt_solutions.csv`) |
| 7 | `02_wang2023_gat_rl/00..03`, `03_liang2025_aiam/00..04` | train and run the DRL heuristics |
| 8 | `04_gasse2019_branching/01..05` | samples, GCNN training, numpy export, profiling, depth selection |
| 9 | `05_li…`, `06_zhang…`, `07_khalil…`, `08_labassi…` | stage-0 oracle experiments of the B&C modules |
| 10 | `09_evaluation/01_compute_metrics.py` | reference values (`ref.csv`) and summary metrics |
| 11 | `10_primal_heuristics_lns/01_heur_start.py`, `02_lns_large.py` | GRASP start solutions; LNS on large instances |
| 12 | `11_hdml_factorial/01_gap_gat.py`, `02_ml_heur.py` | learned start solutions (needs step 9 labels for the bias GNN) |
| 13 | `11_hdml_factorial/03_hdml_stage0.bat`, `04_hdml_rl_batch.bat` | HDML stage-0 factorial (24 configurations x 3 seeds) |
| 14 | `12_figures/01_solution_maps.py` | 2-D solution maps |

Each script's docstring gives its exact usage, inputs and outputs; `--smoke` runs a few-minute check where available.

## Environment

Developed on Windows with Python 3 on a multi-core CPU and one NVIDIA GPU (used only to train and run the DRL models and GNNs).

* Gurobi 14.0 (`gurobipy`, a licence is required: an academic licence is free), SCIP via `pyscipopt`, HiGHS via `highspy`
* PyTorch (CUDA build for training); see `requirements.txt`

## Data

**Instances.** `data/instances.zip` holds every instance used in the paper. Unzip it in `data/` (or set `PMP_DATA` to
the folder that contains the unzipped sub-folders):

```
data/raw/pmed/            OR-Library pmed_01..40.txt and pmedopt.txt (Beasley)
data/raw/TSPLIB95_raw/    TSPLIB95 instances
data/raw/WorldTSP_raw/    Waterloo National TSP instances
data/raw/GapPM_raw/       Kochetov-Ivanenko Gap A/B/C (Sobolev Institute, Discrete Location Problems library)
data/converted/           the 212 benchmark instances in the common .pmp.gz format, index.csv, index_runs.csv
data/gap_train/           1,050 generated Gap instances (training/validation of the B&C modules)
data/gap_rl/              3,000 further generated Gap instances (Gap-adapted GAT-RL, Section 5)
```

The benchmark instances are public; please also cite their original sources. The generated instances can be
re-created with `00_instances/01_gen_gap.py`.

**Results.** The CSV files behind the tables and figures of the paper are stored in the `results/` sub-folder of the
step that produced them:

| paper | files |
|---|---|
| Table 1 | `data/converted/index_runs.csv` |
| Tables 3–4 (DRL vs exact) | `02_.../benchmark_Wang_SA.csv`, `03_.../benchmark_AIAM.csv`, `10_.../heur_solutions.csv`, `01_.../main/summary.csv`, `09_evaluation/results/drl_gurobi/`, `drl/` |
| Section 3.1 (re-implementation checks) | `02_.../eval_*.csv`, `stageA_summary*.csv`, `ablation_literal.csv`, `quick_compare.csv`; `03_.../paper_eval*.csv` |
| Table 5 (stage 0) | `05_li2023_separators/results/`, `06_zhang2026_cut_selection/results/`, `07_khalil2022_mip_gnn/results/`, `08_labassi2022_node_comparison/results/`, `04_.../depth_log.csv` |
| Table 6 (stage 1) | `01_.../main/summary.csv`, `09_evaluation/results/gap_seeds/`, `oracle_gap/` |
| Tables 7–9, Fig. 2 (factorial) | `01_.../hdml/summary.csv`, `01_.../hdml_rl/summary.csv`, `10_.../heur_solutions.csv`, `11_.../mlheur_solutions.csv`, `11_.../gat_gap_solutions.csv` |
| Table 10 (LNS) | `10_primal_heuristics_lns/results/lns_summary.csv` |
| references, tuning | `01_.../opt_solutions.csv`, `radius_benders.csv`, `tune/`; `09_evaluation/results/ref.csv` |

`summary.csv` files hold one row per run (instance, configuration, seed) with time, nodes and status. Incumbent
trajectories are not included; the time to target derived from them is stored in `09_evaluation/results/drl_gurobi/`
and `drl/` (`drl_per_run.csv`). Trained models (checkpoints) are not published.

## Measurement protocol (summary)

Strong PMP formulation written once to MPS for every solver; stopping rule gap 0 / absolute gap 0.999; one thread per
solver; 3 seeds; shifted geometric mean (shift 10) of the time, unsolved runs counted at the time limit; Wilcoxon
signed-rank tests on per-instance 3-seed means. Configurations of one comparison run interleaved in one batch.

## Citation

Please cite the paper (details will be added after publication).
