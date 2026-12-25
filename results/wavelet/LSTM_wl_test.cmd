@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=16
set MKL_NUM_THREADS=16
set SOTA_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\wavelet\_parts\LSTM_wl_test
set ONLY=LSTM
set EXOGS=lich+sukien+wl
set PHASE=test
set BO_PARAMS=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\wavelet\params_pso.json
set SEEDS=42,43,44,45,46
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\sota_baseline_colab.py > results\wavelet\_parts\LSTM_wl_test.log 2>&1
echo EVAL_XONG >> results\wavelet\_parts\LSTM_wl_test.log
