r"""compare_mt5_v9.py —— 回测结束后运行：核对 MT5 输出的 active_prob / vol_mult 是否与 Python 一致，并汇总演示交易。
..\.venv\Scripts\python.exe compare_mt5_v9.py --tag vol
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import config

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="vol3")
args = ap.parse_args()

COMMON = Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal" / "Common" / "Files"
sig_f, trd_f = COMMON / "tcn_v9_vol_signals_2026.csv", COMMON / "tcn_v9_trades_2026.csv"
ref = pd.read_csv(config.OUTPUT_DIR / f"test_predictions_v9_{args.tag}.csv", parse_dates=["time"]).set_index("time")
if sig_f.exists():
    s = pd.read_csv(sig_f)
    s["time"] = pd.to_datetime(s["time"], format="%Y.%m.%d %H:%M")
    s = s.set_index("time")
    j = s.join(ref[["active_prob", "vol_mult"]].add_suffix("_py"), how="inner")
    d_act = np.abs(j["active_prob"].to_numpy() - j["active_prob_py"].to_numpy()).max()
    d_vol = np.abs(j["vol_mult"].to_numpy() - j["vol_mult_py"].to_numpy()).max()
    print(f"预测核对：MT5 {len(s):,} 根，与 Python 对上 {len(j):,} 根 | active_prob 最大误差 {d_act:.2e} | vol_mult 最大误差 {d_vol:.2e}",
          "✅" if max(d_act, d_vol) < 1e-3 else "❌")
    print("MT5 状态分布:", s["state"].value_counts().to_dict())
else:
    print("没找到", sig_f)
if trd_f.exists():
    t = pd.read_csv(trd_f)
    for c in ["open_time", "close_time"]:
        t[c] = pd.to_datetime(t[c], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    print(f"\nMT5 演示交易 {len(t)} 笔 | 胜率 {(t.net > 0).mean():.1%} | 净盈亏 {t.net.sum():.2f} | 隔夜费 {t.swap.sum():.2f}")
    print("出场方式:", t.reason.value_counts().to_dict(), "| 多单占比", f"{(t.side == 'BUY').mean():.1%}")
else:
    print("未生成交易日志（若为纯信号过滤模式属正常）:", trd_f)
