@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set TUNE_ALGO=ga
set GA_FROM=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\pso_lstm\LSTM__lich_sukien__pso_cv_expanding_v2.journal
set BO_MODEL=LSTM
set BO_EXOG=lich+sukien
set PSO_EVALS=60
set PSO_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\ga_lstm
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=7
set PSO_PARALLEL=10
set PSO_THREADS=7
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\pso_tuning.py >> results\ga_lstm\run.log 2>&1
echo GA_LSTM_XONG >> results\ga_lstm\run.log
