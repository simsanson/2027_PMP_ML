@echo off
rem 03_hdml_stage0.bat - HDML stage 0: oracle-composed factorial on the 90 original Gap instances
rem   24 configurations = 4 references (scip, scip_gasse2_d3, gurobi, gurobi_tuned)
rem     + root1nc x branching {default, _g3} x node selection {default, _lo}
rem       x start {none, _hstart GRASP, _mlstart ML-guided GRASP, _rlstart Gap-adapted GAT-RL, _optstart optimum}
rem   Experiments without a feasible start solution are dropped automatically by 03_run_exact.py.
rem   Results: 01_exact_baselines\results\hdml (smoke: results\hdml_smoke)
rem Usage:  03_hdml_stage0.bat smoke      (one Gap-A/B/C instance each, 300 s)
rem         03_hdml_stage0.bat 0          (seed 0, about 4-5 hours with 12 jobs)
rem         03_hdml_stage0.bat 1 2        (seeds 1 and 2, about 9 hours)
rem         03_hdml_stage0.bat clean      (drop crashed rows, then re-run the same seeds to fill them in)
set M=scip scip_gasse2_d3 gurobi gurobi_tuned scip_root1_nocuts scip_root1_nocuts_lo scip_root1_nocuts_g3 scip_root1_nocuts_g3_lo scip_root1_nocuts_hstart scip_root1_nocuts_lo_hstart scip_root1_nocuts_g3_hstart scip_root1_nocuts_g3_lo_hstart scip_root1_nocuts_mlstart scip_root1_nocuts_lo_mlstart scip_root1_nocuts_g3_mlstart scip_root1_nocuts_g3_lo_mlstart scip_root1_nocuts_rlstart scip_root1_nocuts_lo_rlstart scip_root1_nocuts_g3_rlstart scip_root1_nocuts_g3_lo_rlstart scip_root1_nocuts_optstart scip_root1_nocuts_lo_optstart scip_root1_nocuts_g3_optstart scip_root1_nocuts_g3_lo_optstart
set RUN=python ..\01_exact_baselines\03_run_exact.py
if "%1"=="smoke" goto SMOKE
if "%1"=="clean" goto CLEAN
%RUN% --methods %M% --sources GAPA GAPB GAPC --seeds %* --out hdml --jobs 12 --interleave
goto :EOF
:SMOKE
%RUN% --methods %M% --runs gapa_2832_p12 gapb_731_p15 gapc_833_p14 --tl 300 --out hdml_smoke --jobs 12 --interleave
goto :EOF
:CLEAN
python -c "import pandas as pd; f=r'..\01_exact_baselines\results\hdml\summary.csv'; d=pd.read_csv(f); print('crashed rows removed:', (d.status=='crash').sum()); d[d.status!='crash'].to_csv(f, index=False)"
