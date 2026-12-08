"""Chỉ số (FR-22) trên thang số khách gốc và kiểm định Diebold-Mariano (FR-25)."""
import numpy as np
from scipy import stats


def scores(y, p, y_origin) -> dict:
    """y_origin = giá trị thực tại ngày gốc t = s-h, dùng cho DA."""
    y, p, o = (np.asarray(a, float) for a in (y, p, y_origin))
    e, den = y - p, np.abs(y) + np.abs(p)
    sm = np.divide(2 * np.abs(e), den, out=np.zeros_like(den), where=den > 0)
    pos = y > 0
    return {
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "sMAPE": 100 * sm.mean(),
        "MAPE": 100 * np.abs(e[pos] / y[pos]).mean(),
        "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "DA": 100 * np.mean(np.sign(y - o) == np.sign(p - o)),
    }


def dm_test(y, p1, p2, h: int, tol: float = 1.0) -> tuple[float, float]:
    """Sai số tuyệt đối; phương sai Newey-West, hiệu chỉnh HLN. Thống kê < 0: p1 tốt hơn p2.

    Hai dự báo lệch nhau không quá `tol` khách ở mọi ngày được coi là trùng nhau và trả về (nan, nan).
    Lý do: chênh lệch cỡ sai số làm tròn (vd. cùng mô hình chạy trên hai máy) có phương sai rất nhỏ,
    nên kiểm định có thể báo "có ý nghĩa" dù hai dự báo thực chất như nhau.
    """
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    if np.max(np.abs(p1 - p2)) <= tol:
        return np.nan, np.nan
    d = np.abs(np.asarray(y) - p1) - np.abs(np.asarray(y) - p2)
    n, db = len(d), d.mean()
    c = d - db
    v = (c @ c) / n
    for k in range(1, h):
        v += 2 * (1 - k / h) * (c[k:] @ c[:-k]) / n
    if v <= 0:
        return np.nan, np.nan
    stat = db / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), n - 1))
