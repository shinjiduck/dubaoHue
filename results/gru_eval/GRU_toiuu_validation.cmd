@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set SOTA_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\gru_eval\_parts\GRU_toiuu_validation
set ONLY=GRU
set EXOGS=lich+sukien
set PHASE=validation
set SEEDS=42,43,44,45,46
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=16
set MKL_NUM_THREADS=16
set BO_PARAMS=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\pso_gru\params.json
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\sota_baseline_colab.py > results\gru_eval\_parts\GRU_toiuu_validation.log 2>&1
echo GRU_EVAL_XONG >> results\gru_eval\_parts\GRU_toiuu_validation.log
