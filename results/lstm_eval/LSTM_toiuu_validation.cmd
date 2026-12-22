@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=16
set MKL_NUM_THREADS=16
set SOTA_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\lstm_eval\_parts\LSTM_toiuu_validation
set ONLY=LSTM
set EXOGS=lich+sukien
set PHASE=validation
set BO_PARAMS=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\pso_lstm\params.json
set SEEDS=42,43,44,45,46
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\sota_baseline_colab.py > results\lstm_eval\_parts\LSTM_toiuu_validation.log 2>&1
echo LSTM_EVAL_XONG >> results\lstm_eval\_parts\LSTM_toiuu_validation.log
