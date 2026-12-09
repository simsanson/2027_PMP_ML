@echo off
rem 04_hdml_rl_batch.bat - start level "Gap-adapted GAT-RL" in its own batch
rem   Only the Gap instances for which the Gap-adapted GAT-RL (01_gap_gat.py --infer) found a feasible solution
rem   (57 of 90 in our run); the comparison levels none / GRASP / optimum are re-run in the same batch.
rem   8 configurations = root1nc x {default, _g3} x start {none, _hstart, _rlstart, _optstart}, seeds 0 1 2
rem   Results: 01_exact_baselines\results\hdml_rl (about 1.5-2 hours with 12 jobs)
python -c "import pandas as pd; g=pd.read_csv(r'results\gat_gap_solutions.csv'); open('rl_runs.txt','w').write(' '.join(sorted(g[g.obj.notna()].run_id)))"
for /f "usebackq delims=" %%i in ("rl_runs.txt") do set RUNS=%%i
python ..\01_exact_baselines\03_run_exact.py --methods scip_root1_nocuts scip_root1_nocuts_g3 scip_root1_nocuts_hstart scip_root1_nocuts_g3_hstart scip_root1_nocuts_rlstart scip_root1_nocuts_g3_rlstart scip_root1_nocuts_optstart scip_root1_nocuts_g3_optstart --runs %RUNS% --seeds 0 1 2 --out hdml_rl --jobs 12 --interleave
