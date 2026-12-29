@echo off
rem Mot lan chay cho 1 mo hinh: lan.cmd GRU  hoac  lan.cmd LSTM   (goi tu chay_tat_ca.cmd)
rem Phan nao da xong thi bo qua, nen bi tat may giua chung chi can chay lai chay_tat_ca.cmd
setlocal
set M=%1
if not defined ROOT set ROOT=C:\Users\Admin\Documents\KhoaLuan\dubaoHue
if not defined PY set PY=C:\Users\Admin\venvs\sota\Scripts\python.exe
cd /d %ROOT%
set DUBAOHUE_ROOT=%ROOT%
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
set OMP_NUM_THREADS=16
set MKL_NUM_THREADS=16
set B=%ROOT%\results\ba_buoc
if not exist %B%\_parts mkdir %B%\_parts
rem ---- cham test + validation, tham so mac dinh, 5 seed: goc = chi chuoi luot khach; lich = + bien lich
call :cham test goc,lich goc_lich
call :cham validation goc,lich goc_lich
rem ---- diem 4 fold, tham so mac dinh, 3 cau hinh cung so luong
call :fold goc
call :fold lich
call :fold lich+sukien
rem ---- doi chung: chay lai cau hinh da co, phai trung ket qua cu (results\*_eval\_parts\*_macdinh_test)
if "%M%"=="LSTM" call :cham test lich+sukien doichung
echo LAN_%M%_XONG
exit /b 0

:cham
rem %1 = tap cham, %2 %3 = cau hinh (dau phay cung tach tham so), tham so cuoi = ten thu muc
set PHASE=%1
if "%4"=="" (set EXOGS=%2& set TEN=%3) else (set EXOGS=%2,%3& set TEN=%4)
set D=%B%\_parts\%M%_%TEN%_%PHASE%
if exist %D%.xong (echo bo qua %M% %TEN% %PHASE%& exit /b 0)
set SOTA_OUT=%D%
set ONLY=%M%
set SEEDS=42,43,44,45,46
echo %TIME% cham %M% %EXOGS% %PHASE%
%PY% notebooks\sota_baseline_colab.py > %D%.log 2>&1
if errorlevel 1 (echo LOI: xem %D%.log) else (echo xong> %D%.xong)
exit /b 0

:fold
set BO_MODEL=%M%
set BO_EXOG=%1
set BO_SPACE=v2
set BO_OUT=%B%\_parts
set CV_PARAMS=%B%\params_macdinh.json
set "CV_KEY=%M%|lich+sukien"
set CV_OUT=%B%\cv_%M%_%1.json
if exist %CV_OUT% (echo bo qua 4 fold %M% %1& exit /b 0)
echo %TIME% 4 fold %M% %1
%PY% notebooks\cv_co_dinh.py > %B%\_parts\cv_%M%_%1.log 2>&1
if errorlevel 1 echo LOI: xem %B%\_parts\cv_%M%_%1.log
exit /b 0
