@echo off
rem Chay GRU va LSTM cung luc (2 cua so, moi cua so 16 luong). Bi ngat: bam dup lai file nay de chay tiep.
start "GRU 3 buoc" cmd /k "%~dp0lan.cmd" GRU
start "LSTM 3 buoc" cmd /k "%~dp0lan.cmd" LSTM
