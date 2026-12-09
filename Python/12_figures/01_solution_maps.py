# -*- coding: utf-8 -*-
"""
01_solution_maps.py - two-dimensional solution maps in the style of Fig. 4 of Liang et al. (2025).

Six panels per instance: (a) instance, (b) Wang GAT-RL, (c) AIAM (3k swaps), (d) classical GRASP (2 s),
(e) optimum of exact branch-and-cut (identical with or without ML modules: coordinate instances are solved at the root),
(f) GRASP vs optimum overlay (common sites, GRASP only, optimum only).
Inputs: benchmark_Wang_SA.csv, benchmark_AIAM.csv, heur_solutions.csv, opt_solutions.csv
Usage:
    python 01_solution_maps.py                                   # the two instances of the paper
    python 01_solution_maps.py --runs tsplib_pr1002_p10          # any coordinate experiment
Output: results/map_<run_id>.png
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402
from pmp_io import load_pmp, objective  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TEAL, AMBER, MIST, GRAY, RED, GREEN, TXT = "#1F4E5F", "#D9822B", "#7FA7B5", "#9AA5AB", "#B23A48", "#3C8D7A", "#1B2A34"
LABEL = dict(w="(b) Wang GAT-RL (constructive DRL)", a="(c) AIAM (improvement DRL, 3k swaps)",
             g="(d) Classical GRASP (no learning, 2 s)", o="(e) Exact B&C optimum\n(same with or without ML modules)")


def facilities(s):
    return np.array([int(v) for v in str(s).split()])


def draw(run, file, sol, out):
    inst = load_pmp(os.path.join(paths.CONV, file))
    xy, D = inst["xy"], inst["dist"]
    Fopt = facilities(sol["o"].loc[run, "facilities"])
    z = objective(inst, Fopt)
    sols = [(k, facilities(sol[k].loc[run, "facilities"])) for k in ("w", "a", "g")] + [("o", Fopt)]
    n = inst["n"]
    xr, yr = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    fig, axs = plt.subplots(2, 3, figsize=(15, 2 * (5.0 * yr / xr) + 2.0))
    ms = 4 if n < 1100 else 3
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_color("#D5DEE2")
    ax = axs[0, 0]
    ax.scatter(xy[:, 0], xy[:, 1], s=ms, c=GRAY, lw=0)
    ax.set_title(f"(a) Instance: {run.split('_', 1)[1]}  (n = {n}, p = {len(Fopt)})", fontsize=13, color=TXT)
    pos = {"w": axs[0, 1], "a": axs[0, 2], "g": axs[1, 0], "o": axs[1, 1]}
    col = {"w": TEAL, "a": MIST, "g": AMBER, "o": GREEN}
    star = 160 if len(Fopt) <= 20 else 40
    for k, F in sols:
        ax = pos[k]
        asg = F[np.argmin(D[:, F], axis=1)]
        for j in F:
            m = asg == j
            ax.plot(np.c_[xy[m, 0], np.full(m.sum(), xy[j, 0])].T, np.c_[xy[m, 1], np.full(m.sum(), xy[j, 1])].T,
                    color=col[k], lw=0.35, alpha=0.35)
        ax.scatter(xy[:, 0], xy[:, 1], s=ms, c=GRAY, lw=0)
        ax.scatter(xy[F, 0], xy[F, 1], s=star, marker="*", c=RED if k != "o" else TXT, edgecolors="white",
                   linewidths=0.6, zorder=5)
        val = objective(inst, F)
        ax.set_title(f"{LABEL[k]}\nobj = {val:,.0f}   gap = {100 * (val / z - 1):.2f}%", fontsize=12.5, color=TXT)
    ax = axs[1, 2]
    G, O = set(sols[2][1].tolist()), set(Fopt.tolist())
    ax.scatter(xy[:, 0], xy[:, 1], s=ms, c="#D5DEE2", lw=0, label="demand points")
    for S, c, lab, mk in [(G & O, GRAY, "common", "*"), (G - O, AMBER, "GRASP only", "o"), (O - G, GREEN, "optimum only", "s")]:
        S = np.array(sorted(S), dtype=int)
        if len(S):
            ax.scatter(xy[S, 0], xy[S, 1], s=star if mk == "*" else star * 0.45, marker=mk, c=c, edgecolors="white",
                       linewidths=0.6, zorder=5, label=f"{lab} ({len(S)})")
    ax.legend(loc="lower left", fontsize=10, frameon=True, framealpha=0.9)
    ax.set_title("(f) GRASP vs optimum overlay", fontsize=12.5, color=TXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["tsplib_rl1304_p10", "tsplib_dsj1000_p100"])
    a = ap.parse_args()
    last = lambda f: pd.read_csv(f).drop_duplicates("run_id", keep="last").set_index("run_id")
    sol = dict(w=last(paths.WANG_SOL), a=last(paths.AIAM_SOL), g=last(paths.HEUR_SOL),
               o=pd.read_csv(paths.OPT_SOL).sort_values("obj").drop_duplicates("run_id").set_index("run_id"))
    runs = pd.read_csv(os.path.join(paths.CONV, "index_runs.csv"), encoding="utf-8-sig").set_index("run_id")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for run in a.runs:
        out = os.path.join(HERE, "results", f"map_{run}.png")
        draw(run, runs.loc[run, "file"], sol, out)
        print("saved", out)


if __name__ == "__main__":
    main()
