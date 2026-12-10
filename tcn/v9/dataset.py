"""V9 数据集（M1 纯波动率/活跃度预测，无成交量、无点差输入）。

特征用训练年份（2020-2024）拟合 RobustScaler（中位数/IQR）并裁剪；
训练/验证/测试集边界做严格 purge 隔离（决策在当年且预测窗口终点 t+H 也在当年）。
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from features import FEATURE_COLUMNS, add_features
from labels import make_labels


def load_years(years):
    frames = []
    for y in sorted(set(years)):
        p = config.DATA_DIR / config.SYMBOL_FILE_PATTERN.replace("{year}", str(y))
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_csv(p, usecols=lambda c: c in {"time", "open", "high", "low", "close"},
                         parse_dates=["time"])
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    return d.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)


@dataclass
class Prepared:
    frame: pd.DataFrame
    Xg: np.ndarray
    names: list
    scaler: tuple
    idx: dict


def fit_robust(x):
    center = np.array(np.nanmedian(x, axis=0), dtype=np.float64, copy=True)
    q75, q25 = np.nanpercentile(x, [75, 25], axis=0)
    scale = np.array(q75 - q25, dtype=np.float64, copy=True)
    bad = ~np.isfinite(scale) | (scale < 1e-12)
    scale[bad] = 1.0
    center[~np.isfinite(center)] = 0.0
    return center.astype(np.float64), scale.astype(np.float64)


def transform(x, center, scale):
    z = np.clip((x - center) / scale, -config.FEATURE_CLIP, config.FEATURE_CLIP)
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


def prepare(scaler=None, verbose=True) -> Prepared:
    years = config.TRAIN_YEARS + config.VAL_YEARS + config.TEST_YEARS
    if verbose:
        print(f"加载 M1 数据 {years}（目录: {config.DATA_DIR}）...")
    d = make_labels(add_features(load_years(years)))
    d["year"] = d["time"].dt.year

    raw_g = np.array(d[FEATURE_COLUMNS].to_numpy(np.float64), copy=True)
    row_ok = np.isfinite(raw_g).all(axis=1)

    L, H = config.SEQUENCE_LENGTH, config.HORIZON
    n = len(d)
    csum = np.concatenate([[0], np.cumsum(~row_ok)])
    t = np.arange(n)
    win_ok = np.zeros(n, dtype=bool)
    m = t >= L - 1
    win_ok[m] = (csum[t[m] + 1] - csum[t[m] + 1 - L]) == 0
    lab_ok = (d["label"].to_numpy() >= 0) & np.isfinite(d["vol_target"].to_numpy())
    year = d["year"].to_numpy()
    end_year = np.full(n, -1)
    end_year[: n - H - 1] = year[H + 1:]

    idx = {}
    for name, ys in [("train", config.TRAIN_YEARS), ("val", config.VAL_YEARS), ("test", config.TEST_YEARS)]:
        idx[name] = np.where(win_ok & lab_ok & np.isin(year, ys) & np.isin(end_year, ys))[0]

    if scaler is None:
        tr = np.isin(year, config.TRAIN_YEARS)
        scaler = fit_robust(raw_g[tr & row_ok])

    Xg = transform(raw_g, *scaler)
    Xg[~row_ok] = 0.0

    names = list(FEATURE_COLUMNS)
    if verbose:
        print(f"特征数: 金价 M1 纯价格特征 {len(names)} | 目标: ACTIVE(>= {config.ACTIVE_ATR}×ATR) & log(fut_rv/cur_rv)")
        for k, v in idx.items():
            act_rate = (d["label"].to_numpy()[v] == 1).mean() if len(v) else 0.0
            med_exc = np.nanmedian(d["fut_exc_atr"].to_numpy()[v]) if len(v) else 0.0
            print(f"[{k:5s}] 样本 {len(v):7d} | ACTIVE占比 {act_rate:.1%} | 中位最大波幅 {med_exc:.2f}×ATR")
    return Prepared(frame=d, Xg=Xg, names=names, scaler=scaler, idx=idx)


def save_scalers(path, prep: Prepared):
    c, s = prep.scaler
    obj = {
        "version": config.VERSION,
        "clip": config.FEATURE_CLIP,
        "gold": {
            "columns": prep.names,
            "center": [float(x) for x in c],
            "scale": [float(x) for x in s],
        },
    }
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def load_scalers(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    g = obj["gold"]
    return np.asarray(g["center"], np.float64), np.asarray(g["scale"], np.float64)
