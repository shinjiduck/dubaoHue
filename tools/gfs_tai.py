"""Tải dự báo thời tiết NOAA GFS cho Huế, đủ mọi ngày gốc của dữ liệu (01/11/2022 → 24/08/2026).

Cài:  pip install eccodes        Chạy:  python tools/gfs_tai.py [--workers 24] [--tu 20221101 --den 20260824]

Với MỖI ngày gốc t: lấy bản dự báo phát hành 00Z ngày t (07:00 giờ VN, NOAA đưa lên khoảng 3,5 giờ sau
→ đã có trong buổi sáng ngày t, trước khi dự báo số khách). Chỉ dùng bản phát hành tại t → KHÔNG rò rỉ:
không bao giờ dùng thời tiết thực đo của ngày tương lai. Cách tính giống tools/gfs_thu.py
(xem docs/Du_lieu_du_bao_thoi_tiet.md):
  - mưa ngày t+k  = APCP tích luỹ 0–(24k+18)h − APCP 0–(24(k−1)+18)h   (cửa sổ 01:00–01:00 giờ VN)
  - nhiệt cao nhất ngày t+k = TMAX 6 giờ kết thúc lúc 24k+12h (13:00–19:00 giờ VN)
  - k = 1…15 (GFS chạy tới 384 giờ); ngày 16–30 không có dự báo.

Mỗi ngày gốc ghi 1 file nhỏ vào data/_gfs_cache/ → bị ngắt thì chạy lại lệnh cũ, ngày nào có rồi bỏ qua.
Cuối cùng gộp thành data/gfs_hue_du_bao.csv (bảng dài: ngay_goc, k, ngay_dich, mua_mm, tmax_c) và in danh sách
ngày gốc thiếu (NOAA đôi khi thiếu file) – ngày thiếu sẽ được xử lý như "không có dự báo" khi đưa vào mô hình.
"""
import argparse
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import eccodes
import pandas as pd

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
RES = "0p50"
LAT, LON = 16.46, 107.59          # Huế; ô lưới 0,5° gần nhất: 16,5°N 107,5°E
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "_gfs_cache"
OUT = ROOT / "data" / "gfs_hue_du_bao.csv"
LOCK = threading.Lock()            # eccodes (thư viện C) giải mã tuần tự cho an toàn; tải mạng vẫn song song


def get(url, rng=None, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dubaoHue-research"})
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1] if rng[1] is not None else ''}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(url) from e
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError(f"tải thất bại sau {tries} lần: {url}")


def value(day, fh, patterns):
    """Giá trị tại ô gần Huế của message đầu tiên khớp một trong các mẫu, trong file dự báo giờ fh."""
    url = f"{BASE}/gfs.{day}/00/atmos/gfs.t00z.pgrb2.{RES}.f{fh:03d}"
    lines = get(url + ".idx").decode().splitlines()
    for i, ln in enumerate(lines):
        if any(p in ln for p in patterns):
            start = int(ln.split(":")[1])
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
            for attempt in range(5):   # mạng đôi khi trả thiếu byte → kiểm tra độ dài + giải mã, lỗi thì tải lại
                raw = get(url, (start, end))
                if end is not None and len(raw) != end - start + 1:
                    time.sleep(2 ** attempt)
                    continue
                try:
                    with LOCK:
                        h = eccodes.codes_new_from_message(raw)
                        v = eccodes.codes_grib_find_nearest(h, LAT, LON)[0]["value"]
                        eccodes.codes_release(h)
                    return v
                except Exception:
                    time.sleep(2 ** attempt)
            raise RuntimeError(f"{day} f{fh:03d}: message hỏng sau 5 lần tải")
    raise KeyError(f"{day} f{fh:03d}: không thấy {patterns}")


def apcp(day, fh):
    return value(day, fh, [f":APCP:surface:0-{fh} hour acc"])


def one_day(day):
    f = CACHE / f"{day}.csv"
    if f.exists():
        return day, "có sẵn"
    t = pd.Timestamp(day)
    prev = apcp(day, 18)
    rows = []
    for k in range(1, 16):
        acc = apcp(day, 24 * k + 18)
        tmax = value(day, 24 * k + 12, [":TMAX:2 m above ground:"])
        rows.append((t.date(), k, (t + pd.Timedelta(days=k)).date(), round(max(acc - prev, 0.0), 2),
                     round(tmax - 273.15, 2)))
        prev = acc
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows, columns=["ngay_goc", "k", "ngay_dich", "mua_mm", "tmax_c"]).to_csv(tmp, index=False)
    tmp.replace(f)                 # ghi xong mới đổi tên → không bao giờ có file dở dang
    return day, "xong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tu", default="20221101")
    ap.add_argument("--den", default="20260824")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    days = [d.strftime("%Y%m%d") for d in pd.date_range(a.tu, a.den)]
    todo = [d for d in days if not (CACHE / f"{d}.csv").exists()]
    print(f"{len(days)} ngày gốc, cần tải {len(todo)}, {a.workers} luồng", flush=True)
    t0, done, missing = time.time(), 0, {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_day, d): d for d in todo}
        for fu in as_completed(futs):
            d = futs[fu]
            try:
                fu.result()
            except Exception as e:  # thiếu file trên NOAA hoặc lỗi mạng kéo dài → ghi lại, chạy lại sau
                missing[d] = f"{type(e).__name__}: {str(e)[:120]}"
            done += 1
            if done % 25 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{done}/{len(todo)}  {el / 60:.1f} phút, còn ~{el / done * (len(todo) - done) / 60:.0f} phút, "
                      f"lỗi {len(missing)}", flush=True)

    parts = sorted(CACHE.glob("*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values(["ngay_goc", "k"])
    df.to_csv(OUT, index=False)
    print(f"→ {OUT}: {df.ngay_goc.nunique()} ngày gốc × 15 = {len(df)} dòng")
    if missing:
        (ROOT / "data" / "_gfs_thieu.txt").write_text("\n".join(f"{d}\t{m}" for d, m in sorted(missing.items())),
                                                      encoding="utf-8")
        print(f"{len(missing)} ngày gốc lỗi (data/_gfs_thieu.txt) – chạy lại lệnh để thử lại.")


if __name__ == "__main__":
    main()
