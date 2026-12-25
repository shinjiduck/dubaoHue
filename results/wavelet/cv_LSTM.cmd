@echo off
cd /d C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set DUBAOHUE_ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=32
set MKL_NUM_THREADS=32
set BO_MODEL=LSTM
set BO_EXOG=lich+sukien+wl
set BO_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\wavelet
set CV_PARAMS=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\wavelet\params_pso.json
set "CV_KEY=LSTM|lich+sukien+wl"
set CV_OUT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue\results\wavelet\cv_LSTM_pso_wl.json
C:\Users\Admin\venvs\sota\Scripts\python.exe notebooks\cv_co_dinh.py > results\wavelet\cv_LSTM.log 2>&1
echo CV_XONG >> results\wavelet\cv_LSTM.log
