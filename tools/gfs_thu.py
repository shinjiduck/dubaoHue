"""Cài: pip install eccodes (wheel đã kèm thư viện C, chạy được trên Windows).
Chạy: python tools/gfs_thu.py 20221110 [0p50 hoặc 0p25]

Thử lấy dự báo GFS (bản phát hành 00Z của ngày gốc t) cho Huế, chân trời 1..16 ngày.

Chỉ tải đúng các message GRIB cần (byte-range theo file .idx), không tải cả file.
- Mưa: APCP tích luỹ từ đầu lần chạy ("0-N hour acc"); mưa ngày k = acc(24k+18) - acc(24(k-1)+18)
  → cửa sổ 18Z..18Z = 01:00..01:00 giờ VN (UTC+7), gần đúng một ngày địa phương.
- Nhiệt: TMAX 6 giờ kết thúc lúc 12Z (06Z-12Z = 13h-19h giờ VN, khoảng nóng nhất ngày).
"""
import sys, time, urllib.request
import numpy as np
import eccodes

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
RES = sys.argv[2] if len(sys.argv) > 2 else "0p50"
LAT, LON = 16.46, 107.59  # Huế


def get(url, rng=None):
    req = urllib.request.Request(url)
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1] if rng[1] else ''}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def message(day, fh, pattern):
    url = f"{BASE}/gfs.{day}/00/atmos/gfs.t00z.pgrb2.{RES}.f{fh:03d}"
    lines = get(url + ".idx").decode().splitlines()
    for i, ln in enumerate(lines):
        if pattern in ln:
            start = int(ln.split(":")[1])
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
            raw = get(url, (start, end))
            h = eccodes.codes_new_from_message(raw)
            v = eccodes.codes_grib_find_nearest(h, LAT, LON)[0]
            eccodes.codes_release(h)
            return v["value"], v["lat"], v["lon"], len(raw)
    raise KeyError(f"{day} f{fh:03d}: không thấy '{pattern}'")


def forecast(day):
    prev, _, _, nbytes = message(day, 18, ":APCP:surface:0-18 hour acc")  # mốc đầu cửa sổ ngày t+1
    rows = []
    for k in range(1, 16):  # ngày t+1 .. t+15 (cửa sổ ngày 16 vượt 384 giờ)
        fh = 24 * k + 18
        acc, la, lo, b1 = message(day, fh, f":APCP:surface:0-{fh} hour acc") if fh % 24 else \
            message(day, fh, f":APCP:surface:0-{fh // 24} day acc")
        tfh = 24 * k + 12
        tmax, _, _, b2 = message(day, tfh, ":TMAX:2 m above ground:")
        rows.append((k, round(acc - prev, 1), round(tmax - 273.15, 1)))
        prev, nbytes = acc, nbytes + b1 + b2
    return rows, la, lo, nbytes


if __name__ == "__main__":
    day = sys.argv[1]
    t0 = time.time()
    rows, la, lo, nb = forecast(day)
    print(f"Bản chạy 00Z {day}, ô lưới gần Huế: {la}, {lo}; tải {nb/1e6:.1f} MB trong {time.time()-t0:.0f} s")
    print("k  mưa_mm  tmax_C")
    for r in rows:
        print(*r)
