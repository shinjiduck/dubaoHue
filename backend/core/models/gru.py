import numpy as np
import pandas as pd
import torch
from torch import nn

from ..calendar_vn import calendar
from ..events import event_features_known, event_features_origin
from ..features import long
from .base import Forecaster

SEQ, HOLDOUT = 28, 120


class _Net(nn.Module):
    def __init__(self, n_seq, n_stat, hidden):
        super().__init__()
        self.gru = nn.GRU(n_seq, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden + n_stat, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, xs, xc):
        _, hn = self.gru(xs)
        return self.head(torch.cat([hn[-1], xc], 1)).squeeze(1)


class GRU(Forecaster):
    """GRU chung 4 di tích: 28 ngày quá khứ tới ngày gốc + lịch ngày đích + mã di tích.

    Số epoch chọn bằng 120 ngày cuối CỦA tập huấn luyện (không đụng validation/test),
    rồi huấn luyện lại trên toàn bộ tập huấn luyện. Trung bình 3 seed.

    Nếu panel có thời tiết/sự kiện (B2): chuỗi 28 ngày (toàn ngày <= ngày gốc) thêm kênh thời tiết và cờ sự kiện
    không biết trước; vector ngày đích thêm cờ sự kiện biết trước.
    """

    name = "GRU"
    PAST_CAL = ["dow_sin", "dow_cos", "weekend"]

    def __init__(self, seeds=(42, 43, 44), hidden=48, max_epochs=80, patience=10):
        self.seeds, self.hidden, self.max_epochs, self.patience = seeds, hidden, max_epochs, patience

    def _arrays(self, panel, dates):
        idx = pd.date_range(panel.y.index.min(), max(dates.max(), panel.y.index.max()))
        z = ((np.log1p(panel.y) - self.mu) / self.sd).reindex(idx)
        past_all = calendar(idx)[self.PAST_CAL]
        if panel.weather is not None:
            past_all = past_all.join(((panel.weather.reindex(idx) - self.wmu) / self.wsd).fillna(0))
        stat_all = calendar(dates).drop(columns=["dow", "month"])
        pos = idx.get_indexer(dates) - self.h  # vị trí ngày gốc
        xs, xc, keys = [], [], []
        for j, dest in enumerate(panel.destinations):
            past, stat = past_all, stat_all
            if panel.events is not None:
                # chuỗi quá khứ: cờ không biết trước tại từng ngày trong cửa sổ (đều <= ngày gốc);
                # ngày đích: chỉ cờ biết trước
                past = past.join(event_features_origin(idx, idx, dest, panel.events))
                stat = stat.join(event_features_known(dates, dest, panel.events))
            past, stat = past.to_numpy(), stat.to_numpy()
            v, one = z[dest].to_numpy(), np.eye(len(panel.destinations))[j]
            for k, p in enumerate(pos):
                if p - SEQ + 1 < 0:
                    continue
                sl = slice(p - SEQ + 1, p + 1)
                xs.append(np.c_[v[sl], past[sl]])
                xc.append(np.r_[stat[k], one])
                keys.append((dates[k], dest))

        def f(a):
            return torch.tensor(np.asarray(a), dtype=torch.float32)

        return f(xs), f(xc), pd.MultiIndex.from_tuples(keys, names=["date", "destination"])

    def _run(self, seed, xs, xc, y, epochs, val=None):
        torch.manual_seed(seed)
        net = _Net(xs.shape[2], xc.shape[1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
        loss_fn, g = nn.L1Loss(), torch.Generator().manual_seed(seed)
        best, best_ep = np.inf, epochs
        for ep in range(1, epochs + 1):
            net.train()
            for b in torch.randperm(len(y), generator=g).split(64):
                opt.zero_grad()
                loss_fn(net(xs[b], xc[b]), y[b]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if val is not None:
                net.eval()
                with torch.no_grad():
                    loss = loss_fn(net(val[0], val[1]), val[2]).item()
                if loss < best:
                    best, best_ep = loss, ep
                elif ep - best_ep >= self.patience:
                    break
        return net.eval(), best_ep

    def fit(self, panel, h, train_end):
        self.h = h
        dates = panel.y.index[panel.y.index <= train_end]
        logy = np.log1p(panel.y)
        lg = logy.loc[dates].mask(panel.abnormal.loc[dates])
        self.mu, self.sd = lg.mean(), lg.std()  # chuẩn hóa chỉ trên tập huấn luyện
        if panel.weather is not None:
            w = panel.weather.reindex(dates)
            self.wmu, self.wsd = w.mean(), w.std()
        xs, xc, keys = self._arrays(panel, dates)
        y = torch.tensor(long((logy - self.mu) / self.sd, keys), dtype=torch.float32)
        keep = ~long(panel.abnormal, keys)
        d = keys.get_level_values("date")
        cut = train_end - pd.Timedelta(days=HOLDOUT)

        def ix(mask):
            return torch.tensor(np.flatnonzero(keep & np.asarray(mask)))

        tr = ix(d <= cut - pd.Timedelta(days=h - 1))  # đệm h-1 ngày trước phần giữ lại
        va, al = ix(d > cut), ix(d <= train_end)
        self.nets, self.epochs = [], []
        for s in self.seeds:
            _, ep = self._run(s, xs[tr], xc[tr], y[tr], self.max_epochs, (xs[va], xc[va], y[va]))
            net, _ = self._run(s, xs[al], xc[al], y[al], ep)
            self.nets.append(net)
            self.epochs.append(ep)
        return self

    def predict(self, panel, dates):
        xs, xc, keys = self._arrays(panel, dates)
        with torch.no_grad():
            z = torch.stack([n(xs, xc) for n in self.nets]).mean(0).numpy()
        p = pd.Series(z, index=keys).unstack()[panel.destinations]
        return np.expm1(p * self.sd + self.mu).clip(lower=0).reindex(dates)

    def get_params(self):
        return {"seeds": list(self.seeds), "hidden": self.hidden, "seq": SEQ, "loss": "MAE (log1p)",
                "epochs": getattr(self, "epochs", None), "mode": "global"}
