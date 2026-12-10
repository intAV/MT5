"""V9 M1 特征工程：66 个纯价格+时间因果特征（无交易量、无点差）。

同时输出非模型输入列供标签计算与基线对比：
  - atr_price: ATR(60) 美元波幅
  - cur_rv: 过去 RV_WINDOW(60) 根 M1 对数收益率的 RMS 已实现波动率
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

import config

BASE_FEATURES = [
    "open_rel", "high_rel", "low_rel", "body", "upper_shadow", "lower_shadow", "range_hl",
    "atr_pct", "rsi_norm", "macd_pct", "macd_signal_pct", "macd_hist_pct",
    "bb_width", "bb_pct", "adx_norm", "cci_norm", "willr_norm",
    "ema_5_rel", "ema_10_rel", "ema_20_rel", "ema_50_rel",
    "ema_5_slope", "ema_10_slope", "ema_20_slope", "ema_50_slope",
    "log_ret_1", "log_ret_2", "log_ret_4", "log_ret_8", "log_ret_16",
    "volatility_10", "volatility_30",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
]
V7_PRICE_FEATURES = [
    "log_ret_32", "log_ret_96", "volatility_96", "vol_regime", "atr_regime",
    "ema_100_rel", "ema_200_rel", "ema_200_slope",
    "dist_high_48", "dist_low_48", "dist_high_240", "dist_low_240",
    "range_z20", "gap_log",
]
M1_LONG_FEATURES = [
    "log_ret_360", "log_ret_1440", "volatility_360",
    "ema_720_rel", "dist_high_1440", "dist_low_1440",
]
M1_STRUCTURE_FEATURES = [
    "up_ratio_15", "up_ratio_60", "up_ratio_240",
    "eff_ratio_60", "eff_ratio_240",
    "rsi_60_norm", "rsi_240_norm", "ema_1440_rel",
]
FEATURE_COLUMNS = BASE_FEATURES + V7_PRICE_FEATURES + M1_LONG_FEATURES + M1_STRUCTURE_FEATURES
EPS = 1e-12


def _rolling_mad(arr: np.ndarray, window: int) -> np.ndarray:
    """向量化计算滚动平均绝对偏差。"""
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) < window:
        return out
    win = sliding_window_view(arr, window)
    chunk = 200_000
    for s in range(0, len(win), chunk):
        w = win[s:s + chunk]
        m = w.mean(axis=1, keepdims=True)
        out[s + window - 1:s + window - 1 + len(w)] = np.abs(w - m).mean(axis=1)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    o, h, l, c = [d[k].astype(float) for k in ("open", "high", "low", "close")]
    ac = c.abs() + EPS
    prev = c.shift(1)
    tr = pd.concat([(h - l), (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / config.ATR_PERIOD, adjust=False, min_periods=config.ATR_PERIOD).mean()
    d["atr_price"] = atr                      # 供标签与风控缩放使用（非模型输入）
    d["atr_pct"] = atr / ac

    delta = c.diff()
    for p, col in [(14, "rsi_norm"), (60, "rsi_60_norm"), (240, "rsi_240_norm")]:
        gain = delta.clip(lower=0).ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
        d[col] = (100 - 100 / (1 + gain / (loss + EPS))) / 100.0

    ema = {}
    for p in [5, 10, 20, 50, 100, 200, 720, 1440]:
        ema[p] = c.ewm(span=p, adjust=False, min_periods=p).mean()
        d[f"ema_{p}_rel"] = (c - ema[p]) / (ema[p].abs() + EPS)
    for p in [5, 10, 20, 50]:
        d[f"ema_{p}_slope"] = (ema[p] - ema[p].shift(3)) / (ema[p].shift(3).abs() + EPS)
    d["ema_200_slope"] = (ema[200] - ema[200].shift(12)) / (ema[200].shift(12).abs() + EPS)

    fast = c.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = fast - slow
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_pct"] = macd / ac
    d["macd_signal_pct"] = sig / ac
    d["macd_hist_pct"] = (macd - sig) / ac

    mid = c.rolling(20, min_periods=20).mean()
    std = c.rolling(20, min_periods=20).std()
    upper, lower = mid + 2 * std, mid - 2 * std
    d["bb_width"] = (upper - lower) / (mid.abs() + EPS)
    d["bb_pct"] = (c - lower) / (upper - lower + EPS)

    up = h.diff()
    down = -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / (atr14 + EPS)
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / (atr14 + EPS)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    d["adx_norm"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / 100

    tp = (h + l + c) / 3
    tp_mean = tp.rolling(20, min_periods=20).mean()
    tp_mad = pd.Series(_rolling_mad(tp.to_numpy(np.float64), 20), index=d.index)
    d["cci_norm"] = (tp - tp_mean) / (0.015 * tp_mad + EPS) / 100
    hh = h.rolling(14, min_periods=14).max()
    ll = l.rolling(14, min_periods=14).min()
    d["willr_norm"] = ((hh - c) / (hh - ll + EPS) * -100 + 100) / 100

    d["open_rel"] = (o - c) / ac
    d["high_rel"] = (h - c) / ac
    d["low_rel"] = (l - c) / ac
    d["body"] = (c - o) / ac
    d["upper_shadow"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / ac
    d["lower_shadow"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / ac
    rng = h - l
    d["range_hl"] = rng / ac

    for lag in [1, 2, 4, 8, 16, 32, 96, 360, 1440]:
        d[f"log_ret_{lag}"] = np.log(c / (c.shift(lag) + EPS))
    for w in [10, 30, 96, 360]:
        d[f"volatility_{w}"] = d["log_ret_1"].rolling(w, min_periods=w).std()
    d["vol_regime"] = d["volatility_10"] / (d["volatility_96"] + EPS)
    d["atr_regime"] = atr / (atr.rolling(96, min_periods=96).mean() + EPS)

    # 当前已实现波动率（1小时 M1 对数收益率 RMS，供波动率倍率目标使用）
    r1_sq = d["log_ret_1"] ** 2
    d["cur_rv"] = np.sqrt(r1_sq.rolling(config.RV_WINDOW, min_periods=config.RV_WINDOW).mean().clip(lower=1e-18))

    for w in [48, 240, 1440]:
        d[f"dist_high_{w}"] = (h.rolling(w, min_periods=w).max() - c) / ac
        d[f"dist_low_{w}"] = (c - l.rolling(w, min_periods=w).min()) / ac
    d["range_z20"] = rng / (rng.rolling(20, min_periods=20).mean() + EPS)

    is_up = (c > o).astype(float)
    for w in [15, 60, 240]:
        d[f"up_ratio_{w}"] = is_up.rolling(w, min_periods=w).mean()
    abs_diff = delta.abs()
    for w in [60, 240]:
        d[f"eff_ratio_{w}"] = (c - c.shift(w)) / (abs_diff.rolling(w, min_periods=w).sum() + EPS)

    dt = pd.to_datetime(d["time"])
    gap_bars = (dt.diff().dt.total_seconds() / float(config.BAR_SECONDS) - 1.0).clip(lower=0)
    d["gap_log"] = np.log1p(gap_bars)

    hour = dt.dt.hour + dt.dt.minute / 60
    dow = dt.dt.dayofweek
    month = dt.dt.month
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    d["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    d["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    d["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    d[FEATURE_COLUMNS] = d[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return d
