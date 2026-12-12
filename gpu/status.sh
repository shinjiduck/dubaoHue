#!/usr/bin/env bash
# [CHẠY Ở MÁY GPU] Xem tiến độ BO: số lần thử xong / bài, thời gian trung vị, sMAPE tốt nhất; kèm GPU, CPU.
cd "$(dirname "$0")/.."
python - <<'EOF'
import glob, statistics as S, optuna
optuna.logging.set_verbosity(optuna.logging.ERROR)
from optuna.storages.journal import JournalStorage, JournalFileBackend, JournalFileOpenLock
print(f"{'bài':44s} {'xong':>5s} {'phút/lần':>9s} {'tốt nhất':>9s}")
for f in sorted(glob.glob("results/bo_*/*.journal")):
    st = JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f)))
    for s in optuna.get_all_study_summaries(st):
        t = [x for x in optuna.load_study(study_name=s.study_name, storage=st).trials if x.state.name == "COMPLETE"]
        d = [(x.datetime_complete - x.datetime_start).total_seconds() / 60 for x in t]
        print(f"{s.study_name:44s} {len(t):5d} {S.median(d) if d else 0:9.1f} {min((x.value for x in t), default=float('nan')):9.2f}")
EOF
echo; echo "Tiến trình BO đang chạy: $(pgrep -fc bo_tuning.py)   | notebook: $(pgrep -fc sota_baseline_colab.py)"
for d in results/bo_*/; do [ -f "$d/_ALL_DONE" ] && echo ">>> $d ĐÃ XONG HẾT"; done
grep -l "KIỂM TRA RÒ RỈ OK" results/bo_*/logs/*.log 2>/dev/null | wc -l | sed 's/^/Số bài đã qua kiểm tra rò rỉ: /'
grep -l "RÒ RỈ:" results/bo_*/logs/*.log 2>/dev/null | sed 's/^/!!! RÒ RỈ: /'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU (dùng %, VRAM): /'
echo "CPU tải 1 phút: $(cut -d' ' -f1 /proc/loadavg) / $(nproc) nhân"
