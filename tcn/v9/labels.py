"""V9 纯波动率/活跃度标签（向量化计算，适配 240 万+ 根 M1）。

决策：K 线 t 收盘后（入场参考 open[t+1]）；
预测窗口：t+1 ~ t+H（H=120 根 M1 = 2 小时）：
  1) label (0/1 二分类)：
     fut_excursion = max(max(high[t+1..t+H]) - open[t+1], open[t+1] - min(low[t+1..t+H]))
     active = 1 当且仅当 fut_excursion >= ACTIVE_ATR * atr_price[t]（表示未来 2 小时存在大波动/突破空间）
  2) vol_target (连续回归)：
     fut_rv = sqrt(mean(log_ret_1[t+1..t+H]^2))
     vol_target = clip(log(fut_rv / cur_rv[t]), -AUX_CLIP, AUX_CLIP)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

import config

EPS = 1e-12


def _future_high_low(h: np.ndarray, l: np.ndarray, m: int, H: int):
    """分块用 sliding_window_view 计算未来 H 根的最高价与最低价，内存开销低且 0.2s 完成。"""
    fh = np.empty(m, dtype=np.float64)
    fl = np.empty(m, dtype=np.float64)
    hw = sliding_window_view(h[1:m + H], H)
    lw = sliding_window_view(l[1:m + H], H)
    chunk = 200_000
    for s in range(0, m, chunk):
        fh[s:s + chunk] = hw[s:s + chunk].max(axis=1)
        fl[s:s + chunk] = lw[s:s + chunk].min(axis=1)
    return fh, fl


def make_labels(d: pd.DataFrame) -> pd.DataFrame:
    H = config.HORIZON
    o = d["open"].astype(float).to_numpy()
    h = d["high"].astype(float).to_numpy()
    l = d["low"].astype(float).to_numpy()
    r1 = d["log_ret_1"].to_numpy(dtype=np.float64)
    atr = d["atr_price"].to_numpy(dtype=np.float64)
    cur_rv = d["cur_rv"].to_numpy(dtype=np.float64)
    n = len(d)

    label = np.full(n, -1, dtype=np.int64)
    vol_target = np.full(n, np.nan, dtype=np.float64)
    fut_exc_atr = np.full(n, np.nan, dtype=np.float64)
    fut_rng_atr = np.full(n, np.nan, dtype=np.float64)
    fut_rv_arr = np.full(n, np.nan, dtype=np.float64)

    m = n - H - 1
    if m > 0:
        fh, fl = _future_high_low(h, l, m, H)
        entry = o[1:m + 1]
        exc = np.maximum(fh - entry, entry - fl)
        rng = fh - fl

        r1_clean = np.nan_to_num(r1, nan=0.0)
        cs = np.concatenate([[0.0], np.cumsum(r1_clean * r1_clean)])
        fut_rv = np.sqrt(np.maximum((cs[1 + H:1 + H + m] - cs[1:1 + m]) / float(H), 1e-18))

        a = atr[:m]
        rv0 = cur_rv[:m]
        valid = np.isfinite(a) & (a > 0) & np.isfinite(rv0) & (rv0 > 1e-12) & np.isfinite(r1[1:m + 1])

        exc_a = np.full(m, np.nan, dtype=np.float64)
        rng_a = np.full(m, np.nan, dtype=np.float64)
        exc_a[valid] = exc[valid] / a[valid]
        rng_a[valid] = rng[valid] / a[valid]

        lab_m = np.full(m, -1, dtype=np.int64)
        lab_m[valid] = (exc_a[valid] >= config.ACTIVE_ATR).astype(np.int64)

        vt_m = np.full(m, np.nan, dtype=np.float64)
        vt_m[valid] = np.clip(np.log((fut_rv[valid] + EPS) / (rv0[valid] + EPS)), -config.AUX_CLIP, config.AUX_CLIP)

        label[:m] = lab_m
        vol_target[:m] = vt_m
        fut_exc_atr[:m] = exc_a
        fut_rng_atr[:m] = rng_a
        fut_rv_arr[:m] = fut_rv

    d = d.copy()
    d["label"] = label
    d["vol_target"] = vol_target
    d["fut_exc_atr"] = fut_exc_atr
    d["fut_rng_atr"] = fut_rng_atr
    d["fut_rv"] = fut_rv_arr
    return d
