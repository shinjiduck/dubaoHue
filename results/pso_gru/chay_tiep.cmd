@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set BO_MODEL=GRU
set BO_EXOG=lich+sukien
set PSO_EVALS=60
set PSO_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\pso_gru
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=7
set PSO_PARALLEL=10
set PSO_THREADS=7
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\pso_tuning.py >> results\pso_gru\run.log 2>&1
echo PSO_GRU_XONG >> results\pso_gru\run.log
