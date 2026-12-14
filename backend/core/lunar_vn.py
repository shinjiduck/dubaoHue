"""Chuyển dương lịch → âm lịch Việt Nam (thuật toán của Hồ Ngọc Đức, múi giờ +7).

Âm lịch Việt Nam tính theo giờ Hà Nội (UTC+7), có năm lệch 1 ngày/1 tháng so với âm lịch Trung Quốc (UTC+8),
nên không dùng thư viện âm lịch Trung Quốc. Thuật toán: tìm ngày Sóc (trăng mới) bằng công thức thiên văn,
tháng 11 âm luôn chứa Đông chí, tháng nhuận = tháng đầu tiên không chứa trung khí.
Kiểm chứng: khớp bảng Tết và Giỗ Tổ 2022–2027 trong calendar_vn (xem test cuối file).
"""
from functools import lru_cache
from math import floor, pi, sin

TZ = 7.0


def _jd(dd, mm, yy):
    a = (14 - mm) // 12
    y = yy + 4800 - a
    m = mm + 12 * a - 3
    jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    if jd < 2299161:
        jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - 32083
    return jd


def _new_moon(k):
    T = k / 1236.85
    T2, T3 = T * T, T * T * T
    dr = pi / 180
    jd1 = 2415020.75933 + 29.53058868 * k + 0.0001178 * T2 - 0.000000155 * T3
    jd1 += 0.00033 * sin((166.56 + 132.87 * T - 0.009173 * T2) * dr)
    M = 359.2242 + 29.10535608 * k - 0.0000333 * T2 - 0.00000347 * T3
    Mpr = 306.0253 + 385.81691806 * k + 0.0107306 * T2 + 0.00001236 * T3
    F = 21.2964 + 390.67050646 * k - 0.0016528 * T2 - 0.00000239 * T3
    C1 = (0.1734 - 0.000393 * T) * sin(M * dr) + 0.0021 * sin(2 * dr * M)
    C1 += -0.4068 * sin(Mpr * dr) + 0.0161 * sin(dr * 2 * Mpr) - 0.0004 * sin(dr * 3 * Mpr)
    C1 += 0.0104 * sin(dr * 2 * F) - 0.0051 * sin(dr * (M + Mpr)) - 0.0074 * sin(dr * (M - Mpr))
    C1 += 0.0004 * sin(dr * (2 * F + M)) - 0.0004 * sin(dr * (2 * F - M)) - 0.0006 * sin(dr * (2 * F + Mpr))
    C1 += 0.0010 * sin(dr * (2 * F - Mpr)) + 0.0005 * sin(dr * (2 * Mpr + M))
    deltat = (0.001 + 0.000839 * T + 0.0002261 * T2 - 0.00000845 * T3 - 0.000000081 * T * T3) if T < -11 \
        else (-0.000278 + 0.000265 * T + 0.000262 * T2)
    return jd1 + C1 - deltat


def _sun_longitude(jdn):
    T = (jdn - 2451545.0) / 36525
    T2 = T * T
    dr = pi / 180
    M = 357.52910 + 35999.05030 * T - 0.0001559 * T2 - 0.00000048 * T * T2
    L0 = 280.46645 + 36000.76983 * T + 0.0003032 * T2
    DL = (1.914600 - 0.004817 * T - 0.000014 * T2) * sin(dr * M)
    DL += (0.019993 - 0.000101 * T) * sin(dr * 2 * M) + 0.000290 * sin(dr * 3 * M)
    L = (L0 + DL) * dr
    L -= pi * 2 * floor(L / (pi * 2))
    return L


def _new_moon_day(k):
    return floor(_new_moon(k) + 0.5 + TZ / 24)


def _sun_long_sector(jdn):
    return floor(_sun_longitude(jdn - 0.5 - TZ / 24) / pi * 6)


@lru_cache(maxsize=None)
def _month11(yy):
    off = _jd(31, 12, yy) - 2415021
    k = floor(off / 29.530588853)
    nm = _new_moon_day(k)
    if _sun_long_sector(nm) >= 9:
        nm = _new_moon_day(k - 1)
    return nm


def _leap_offset(a11):
    k = floor((a11 - 2415021.076998695) / 29.530588853 + 0.5)
    i, last = 1, 0
    arc = _sun_long_sector(_new_moon_day(k + i))
    while True:
        last = arc
        i += 1
        arc = _sun_long_sector(_new_moon_day(k + i))
        if not (arc != last and i < 14):
            break
    return i - 1


def solar_to_lunar(dd, mm, yy):
    """→ (ngày âm, tháng âm, năm âm, nhuận?)"""
    day = _jd(dd, mm, yy)
    k = floor((day - 2415021.076998695) / 29.530588853)
    month_start = _new_moon_day(k + 1)
    if month_start > day:
        month_start = _new_moon_day(k)
    a11 = _month11(yy)
    b11 = a11
    if a11 >= month_start:
        lyear = yy
        a11 = _month11(yy - 1)
    else:
        lyear = yy + 1
        b11 = _month11(yy + 1)
    lday = day - month_start + 1
    diff = floor((month_start - a11) / 29)
    leap = False
    lmonth = diff + 11
    if b11 - a11 > 365:
        leap_diff = _leap_offset(a11)
        if diff >= leap_diff:
            lmonth = diff + 10
            if diff == leap_diff:
                leap = True
    if lmonth > 12:
        lmonth -= 12
    if lmonth >= 11 and diff < 4:
        lyear -= 1
    return lday, lmonth, lyear, leap


if __name__ == "__main__":   # tự kiểm tra với bảng Tết / Giỗ Tổ của calendar_vn
    from calendar_vn import GIO_TO, TET
    for t in TET:
        assert solar_to_lunar(t.day, t.month, t.year)[:2] == (1, 1), t
    for g in GIO_TO:
        assert solar_to_lunar(g.day, g.month, g.year)[:2] == (10, 3), g
    print("OK: khớp", len(TET), "ngày Tết và", len(GIO_TO), "ngày Giỗ Tổ")
