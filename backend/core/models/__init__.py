from .baseline import Naive, SeasonalNaive7
from .gru import GRU
from .ml import RF, XGB, RidgeM
from .statistical import ETS, Sarimax

REGISTRY = {m.name: m for m in (Naive, SeasonalNaive7, ETS, Sarimax, RidgeM, RF, XGB, GRU)}
