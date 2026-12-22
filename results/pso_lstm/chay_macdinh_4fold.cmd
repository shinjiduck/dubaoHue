@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=7
set BO_MODEL=LSTM
set BO_EXOG=lich+sukien
set PSO_EVALS=1
set PSO_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\pso_lstm
set PSO_PARALLEL=10
set PSO_THREADS=16
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\pso_tuning.py >> results\pso_lstm\run.log 2>&1
echo PSO_LSTM_XONG >> results\pso_lstm\run.log
