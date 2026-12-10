r"""live_monitor.py —— MT5 专用 TCN V9 实时监控 + 密码登录 Web 面板

仅使用本机 MT5 数据。Web 服务默认监听 127.0.0.1:3000；Cloudflare 不由本脚本启动，
请在另一个终端中手动运行：cf.exe tunnel --no-autoupdate run --token "你的 Tunnel Token"。

PowerShell 启动示例：
  $env:LIVE_MONITOR_WEB_PASSWORD = "请替换为至少 12 位的强密码"
  python live_monitor_v2.py --web

本机访问：http://127.0.0.1:3000/ （先显示独立登录页，验证成功才进入监控主页）
Cloudflare Tunnel 的 Public Hostname Service 指向 http://127.0.0.1:3000。

接口（均需先登录）：
  GET /api/output                         最新模型输出
  GET /api/candles?limit=300              最近 M1 K 线
  GET /api/snapshot?limit=300             模型输出 + 最近 M1 K 线
  GET /health                             服务健康检查（不返回行情数据）

本程序只读 MT5 行情，不包含下单、平仓或修改账户操作。
"""
import argparse
import logging
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import os
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import config
from dataset import load_scalers, transform
from features import FEATURE_COLUMNS, add_features

WARMUP_BARS = 2200                       # 需 > 1440（EMA1440/高低点）+ 128（窗口）
MODEL = BASE / "models" / "tcn_v9_xauusd_m1.onnx"
SCALER = BASE / "models" / "scalers_v9.json"
DEFAULT_INTERVAL = 5                     # MT5 每 5 秒检查一次；新 M1 K 线出现时计算
LOG_DIR = BASE / "logs"                   # 日志目录：logs/MM-DD.log（本地时间）
WEB_MAX_CANDLES = 1000

WEB_PASSWORD = "hashgo123456"
WEB_HOST = "127.0.0.1"
WEB_PORT = 3000

# Web 服务共享状态：仅保存当前最近的行情切片和最新一次模型输出。
_WEB_LOCK = threading.RLock()
_WEB_STATE = {
    "symbol": None,
    "timeframe": "M1",
    "market_updated_at": None,
    "output": None,
    "candles": [],
    "error": None,
}


# ────────────────────────────── 日志 ──────────────────────────────
logger = logging.getLogger("live_monitor")
logger.setLevel(logging.INFO)
logger.propagate = False

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _NoColorFormatter(logging.Formatter):
    """文件日志用：去掉终端颜色转义码，保持纯文本。"""

    def format(self, record):
        return _ANSI_RE.sub("", super().format(record))


class DailyFileHandler(logging.FileHandler):
    """按本地时间「月-日」命名的日志文件；跨天自动切换到新文件。"""

    def __init__(self, log_dir, encoding="utf-8"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._date = datetime.now().strftime("%m-%d")
        super().__init__(self._path(), mode="a", encoding=encoding, delay=False)

    def _path(self):
        return str(self.log_dir / f"{self._date}.log")

    def emit(self, record):
        cur = datetime.now().strftime("%m-%d")
        if cur != self._date:                     # 跨天 → 换文件
            self._date = cur
            if self.stream:
                try:
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
            self.baseFilename = os.path.abspath(self._path())
            self.stream = self._open()
        super().emit(record)


def setup_logging(log_dir=LOG_DIR):
    """终端彩色输出 + 文件纯文本日志（log/MM-DD.log，UTF-8，按本地时间滚动）。"""
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)

    # 终端：保持原有观感，不加前缀（面板本身已带时间信息）
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)

    # 文件：加时间戳，便于事后排查
    fh = DailyFileHandler(log_dir)
    fh.setLevel(logging.INFO)
    fh.setFormatter(_NoColorFormatter("%(asctime)s %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    logging.raiseExceptions = False           # 写日志失败不打断监控


# ────────────────────────────── 数据源 ──────────────────────────────
class Mt5Feed:
    name = "MT5"

    def __init__(self, symbol):
        try:
            import MetaTrader5 as mt5
        except ImportError:
            raise RuntimeError("缺少 MetaTrader5 包：pip install MetaTrader5")
        self.mt5 = mt5
        self.symbol = symbol
        if not mt5.initialize():
            raise RuntimeError(f"MT5 连接失败: {mt5.last_error()}。请先启动终端并登录。")
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"品种 {symbol} 无法选入报价，请检查名称。")
        info = mt5.account_info()
        self.desc = f"账户 {info.login} @ {info.server} | 余额 {info.balance:.2f} {info.currency}"

    def fetch(self, n):
        r = self.mt5.copy_rates_from_pos(self.symbol, self.mt5.TIMEFRAME_M1, 0, n)
        if r is None or len(r) < 200:
            raise RuntimeError("取行情失败（返回为空）")
        df = pd.DataFrame(r)
        df["time"] = pd.to_datetime(df["time"], unit="s")   # 保持原监控逻辑的 MT5 时间处理方式
        columns = ["time", "open", "high", "low", "close"]
        # 同时保留 MT5 原生的成交 tick 数、点差、真实成交量（模型特征仍由原特征模块处理）。
        columns.extend(c for c in ("tick_volume", "spread", "real_volume") if c in df.columns)
        return df[columns]

    def close(self):
        try:
            self.mt5.shutdown()
        except Exception:
            pass



def build_feed(args):
    """只连接本机 MT5，绝不回退到第三方行情 API。"""
    return Mt5Feed(args.symbol)


# ────────────────────────────── 展示 ──────────────────────────────
PANEL_W = 60
_TTY = bool(sys.stdout.isatty())           # 重定向到文件/管道时不玩 \r 覆盖
_ANSI = _TTY and os.environ.get("NO_COLOR") is None
_status_len = 0

if _ANSI and os.name == "nt":                 # 老版 cmd 需手动开启 VT，否则会看到 ←[1m 乱码
    try:
        import ctypes
        _h = ctypes.windll.kernel32.GetStdHandle(-11)
        _m = ctypes.c_uint32()
        _ANSI = bool(ctypes.windll.kernel32.GetConsoleMode(_h, ctypes.byref(_m))
                     and ctypes.windll.kernel32.SetConsoleMode(_h, _m.value | 0x0004))
    except Exception:
        _ANSI = False


def paint(text, code):
    """终端支持时着色；重定向到文件 / NO_COLOR 时保持纯文本。

    注意：文件日志由 _NoColorFormatter 再兜底剥一次 ANSI，保证 log 文件干净。
    """
    return f"\x1b[{code}m{text}\x1b[0m" if _ANSI else text


def disp_len(s):
    """按终端显示宽度算长度（中日韩全角字符占 2 列）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def clear_status():
    """抹掉上一行单行状态，避免和整块面板糊在一起。"""
    global _status_len
    if _status_len:
        sys.stdout.write("\r" + " " * _status_len + "\r")
        sys.stdout.flush()
        _status_len = 0


def show_status(text):
    """单行状态栏：用 \r 原地覆盖，高频刷新时始终能看到「现在几点」，且不会刷屏。

    状态栏属于交互式界面元素，不走 logging，直接写 stdout。
    """
    global _status_len
    cols = shutil.get_terminal_size((100, 24)).columns
    line = text
    while disp_len(line) > cols - 1 and len(line) > 10:
        line = line[:-1]
    sys.stdout.write("\r" + line + " " * max(0, _status_len - disp_len(line)))
    sys.stdout.flush()
    _status_len = disp_len(line)


def emit(text=""):
    """输出一条正式信息（面板 / 告警 / 启动信息）：先清掉状态行，再写入终端与日志文件。"""
    clear_status()
    logger.info(text)


def clock_str(dt=None):
    dt = dt or datetime.now().astimezone()
    off = dt.strftime("%z")
    return f"{dt:%Y-%m-%d %H:%M:%S} ({off[:3]}:{off[3:]})"


def hhmmss(dt=None):
    return f"{(dt or datetime.now()):%H:%M:%S}"


def bar_age(bar_time, now=None):
    """K 线收盘至今的距离。返回 (文本, 级别)。级别 0 正常 / 1 滞后 / 2 陈旧（多半休市）。

    数据源时区常与本机不同（MT5 服务器多为 GMT+2/+3），直接相减会算出几小时的假延迟，
    所以先试算整小时偏移：若残余不足 3 分钟，就认为那是时区差，只报真实延迟。
    """
    now = (now or datetime.now()).replace(tzinfo=None)
    bar = pd.Timestamp(bar_time).to_pydatetime()
    raw = (now - bar).total_seconds()
    tz_h = int(round(raw / 3600.0))
    delay, note = raw, ""
    if -12 <= tz_h <= 14 and abs(raw - tz_h * 3600) <= 180:
        delay = raw - tz_h * 3600
        if tz_h:
            note = f"，数据源比本机{'慢' if tz_h > 0 else '快'} {abs(tz_h)} 小时"
    if delay < -60:
        return f"距 K 线还有 {-delay:.0f}s（时区或系统时钟可能不一致）", 1
    delay = max(delay, 0.0)
    if delay > 7200:
        return f"距今 {delay / 3600:.1f} 小时{note}", 2
    if delay > 300:
        return f"距今 {delay:.0f}s{note}", 1
    return f"距今 {delay:.0f}s{note}", 0


def level_code(p, th):
    if p >= 0.80:
        return "1;31"        # 极活跃：红
    if p >= th:
        return "1;33"        # 达标：黄
    if p >= 0.45:
        return "0;37"        # 中性：白
    return "0;90"            # 安静：灰


def bar_str(p):
    filled = int(round(max(0.0, min(1.0, p)) * 20))
    return "█" * filled + "░" * (20 - filled)


def level_of(p, th):
    if p >= 0.80:
        return "极活跃", "历史上仅约 1.9% 的时间出现，波幅通常是平时的 2 倍以上"
    if p >= 0.70:
        return "高活跃", "强波动窗口，适合本身有方向逻辑的策略入场"
    if p >= th:
        return "偏活跃", "达到阈值，可交易；仍建议配合方向判断"
    if p >= 0.45:
        return "中性", "波动一般，没有明显优势"
    return "安静", "低效时段，建议空仓或只做管理"


def predict(df, sess, scaler):
    d = add_features(df)
    Xg = transform(d[FEATURE_COLUMNS].to_numpy(np.float64), *scaler)
    Xg = Xg[:-1]                                  # 丢弃未收盘的当前 bar
    if len(Xg) < config.SEQUENCE_LENGTH:
        return None
    win = Xg[-config.SEQUENCE_LENGTH:][None].astype(np.float32)
    if not np.isfinite(win).all():
        return None
    out = sess.run(None, {"xg": win})[0][0]
    atr = float(d["atr_price"].iloc[-2]) if len(d) >= 2 else np.nan

    recent = []
    for k in range(2, 14):                        # 最近 12 根的窗口概率
        s = len(Xg) - k + 1
        lo = s - config.SEQUENCE_LENGTH
        if lo < 0:
            break
        w = Xg[lo:s][None].astype(np.float32)
        if w.shape[1] == config.SEQUENCE_LENGTH and np.isfinite(w).all():
            recent.append(float(sess.run(None, {"xg": w})[0][0][0]))
    return dict(prob=float(out[0]), vol=float(out[1]), atr=atr, recent=np.array(recent),
                bar_time=d["time"].iloc[-2], price=float(d["close"].iloc[-2]))


def render(r, th, source, seq=1, now=None):
    now = now or datetime.now().astimezone()
    utc = now.astimezone(timezone.utc)
    p, v, atr = r["prob"], r["vol"], r["atr"]
    name, desc = level_of(p, th)
    exp_exc = 8.5 * atr if atr > 0 else float("nan")
    exp_band = atr * 8.5 * (v ** 0.5) if atr > 0 else float("nan")
    age, age_lv = bar_age(r["bar_time"], now)
    age_tag = {0: "",
               1: paint("  ⚠ 数据滞后", "1;33"),
               2: paint("  ⚠ 数据陈旧（休市？）", "1;31")}[age_lv]
    badge = paint(" ACTIVE " if p >= th else " QUIET  ",
                  "1;97;41" if p >= th else "0;30;47")

    lines = [
        "═" * PANEL_W,
        f" #{seq:<3d} 输出时刻 {clock_str(now)}   {badge} 源 {source}",
        f"      UTC 时间 {utc:%Y-%m-%d %H:%M:%S}",
        f" K线时间 {r['bar_time']:%Y-%m-%d %H:%M} 已收盘  |  {age}{age_tag}",
        "─" * PANEL_W,
        f" 价格 {r['price']:.2f}    ATR(60) {atr:.2f} 美元",
        "─" * PANEL_W,
        f" 活跃概率  {p:5.1%}  {bar_str(p)}  {paint(name, level_code(p, th))}",
        f" 波动倍率  {v:5.2f}x      未来2h 约为当前的 {v:.2f} 倍",
        f" 预计波幅  ≥ {exp_exc:5.1f} 美元(8.5×ATR)   波动调整后 ≈ {exp_band:5.1f} 美元",
    ]
    if r["recent"].size >= 3:
        tr = np.polyfit(np.arange(r["recent"].size), r["recent"], 1)[0]
        arrow = "↑ 升温" if tr > 0.01 else ("↓ 降温" if tr < -0.01 else "→ 平稳")
        lines.append(f" 近期趋势  最近 {r['recent'].size} 根均值 {r['recent'].mean():.2f}  {arrow}")
    lines.append("─" * PANEL_W)
    lines.append(f" 判读：{desc}")
    lines.append(" → 这是「可以交易」的时段，方向请自行决定（本模型不给方向）" if p >= th
                 else " → 建议观望：低效时段，做多做空都容易被噪声消耗")
    if age_lv == 2:
        lines.append(paint(" 注：最新 K 线离现在很远，可能是周末休市或终端未推送，结论仅供参照", "0;90"))
    return "\n".join(lines)


def status_line(res, th):
    """等待新 K 线期间的单行状态栏内容（尽量短，窄终端也放得下）。"""
    now = datetime.now().astimezone()
    off = now.strftime("%z")
    parts = [f"◷ {now:%H:%M:%S} ({off[:3]}:{off[3:]})"]
    if res is not None:
        p = res["prob"]
        parts.append(f"K线 {pd.Timestamp(res['bar_time']):%H:%M}")
        parts.append(f"概率 {p:.1%} {level_of(p, th)[0]}")
    parts.append("等待新K线…")
    return " | ".join(parts)



# ────────────────────────────── Web / JSON API ──────────────────────────────
def _json_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _time_text(value):
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(value)


def publish_market(df, symbol):
    """把最近 M1 原始行情复制到 Web 共享状态，不暴露账户余额等账户信息。"""
    cols = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
    rows = []
    for record in df.tail(WEB_MAX_CANDLES).to_dict(orient="records"):
        item = {"time": _time_text(record.get("time"))}
        for col in cols[1:]:
            if col in record:
                item[col] = _json_number(record.get(col))
        rows.append(item)
    with _WEB_LOCK:
        _WEB_STATE["symbol"] = symbol
        _WEB_STATE["timeframe"] = "M1"
        _WEB_STATE["market_updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        _WEB_STATE["candles"] = rows
        _WEB_STATE["error"] = None


def publish_output(result, threshold, sequence, symbol):
    p = float(result["prob"])
    v = float(result["vol"])
    atr = float(result["atr"])
    level, description = level_of(p, threshold)
    recent = result.get("recent", np.array([]))
    trend = "数据不足"
    if len(recent) >= 3:
        slope = float(np.polyfit(np.arange(len(recent)), recent, 1)[0])
        trend = "升温" if slope > 0.01 else ("降温" if slope < -0.01 else "平稳")
    output = {
        "sequence": int(sequence),
        "symbol": symbol,
        "model": MODEL.name,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "bar_time": _time_text(result["bar_time"]),
        "price": _json_number(result["price"]),
        "active_prob": _json_number(p),
        "vol_mult": _json_number(v),
        "atr_60": _json_number(atr),
        "expected_move_min": _json_number(8.5 * atr if atr > 0 else None),
        "expected_move_adjusted": _json_number(8.5 * atr * (v ** 0.5) if atr > 0 and v >= 0 else None),
        "threshold": float(threshold),
        "state": "ACTIVE" if p >= threshold else "QUIET",
        "level": level,
        "description": description,
        "recent_trend": trend,
    }
    # 去除可能存在的 ANSI 终端颜色序列，网页中显示纯文本。
    output["text"] = _ANSI_RE.sub("", render(result, threshold, "MT5", sequence))
    with _WEB_LOCK:
        _WEB_STATE["output"] = output
        _WEB_STATE["symbol"] = symbol
        _WEB_STATE["error"] = None


def publish_error(message):
    with _WEB_LOCK:
        _WEB_STATE["error"] = str(message)[:500]


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MT5 实时监控面板</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#111a2e;--line:#293752;--muted:#91a0b8;--text:#e8eef8;--red:#ed3346;--green:#21c58e;--yellow:#f5bd4f}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top,#17233b,#0b1020 60%);color:var(--text);font:14px/1.5 Segoe UI,Microsoft YaHei,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:18px 22px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#0b1020eF;backdrop-filter:blur(10px);z-index:2}
h1{font-size:18px;margin:0;font-weight:650}.sub{color:var(--muted);font-size:12px;margin-top:3px}.pill{padding:5px 10px;border:1px solid var(--line);border-radius:99px;color:var(--muted);font-size:12px}
main{max-width:1500px;margin:0 auto;padding:18px;display:grid;grid-template-columns:minmax(290px,0.85fr) minmax(480px,1.6fr);gap:16px}
.panel{background:linear-gradient(160deg,#131e34,#0f1729);border:1px solid #34445f;border-radius:24px;min-width:0;overflow:hidden;box-shadow:0 15px 50px #0003}
.panel-title{padding:17px 20px;border-bottom:1px solid var(--line);font-size:16px;font-weight:650;display:flex;justify-content:space-between;align-items:center}
.panel-body{padding:18px}.big{font-size:36px;font-weight:750;letter-spacing:-1px}.state{display:inline-block;padding:4px 9px;border-radius:8px;font-size:12px;font-weight:700;margin-left:8px}.active{background:#42202a;color:#ff8190}.quiet{background:#1b2d42;color:#9ab2ce}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:16px 0}.metric{background:#0b1426;border:1px solid #26354e;border-radius:13px;padding:12px}.metric .k{color:var(--muted);font-size:12px}.metric .v{font-size:19px;font-weight:650;margin-top:4px;overflow-wrap:anywhere}
.desc{padding:12px 14px;background:#0b1426;border-left:3px solid var(--red);border-radius:9px;color:#bdc9da;margin-top:10px}.muted{color:var(--muted)}
.chart-wrap{height:330px;background:#0b1426;border:1px solid #253550;border-radius:14px;overflow:hidden}canvas{width:100%;height:100%;display:block}
.table-wrap{overflow:auto;margin-top:14px;max-height:330px;border:1px solid #26354e;border-radius:12px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #243149;font-size:12px}th{position:sticky;top:0;background:#17233a;color:#aab8cd}th:first-child,td:first-child{text-align:left}.up{color:var(--green)}.down{color:#ff7482}
.footer{color:var(--muted);font-size:11px;padding:0 20px 16px}.toolbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}input{background:#0b1426;border:1px solid #3a4c69;color:var(--text);padding:8px 10px;border-radius:8px;width:220px}button{background:#263b5d;color:#fff;border:0;padding:8px 12px;border-radius:8px;cursor:pointer}button:hover{background:#36527e}#auth{display:none;position:fixed;inset:0;background:#050a15dd;z-index:5;align-items:center;justify-content:center;padding:20px}#auth .box{background:#142139;border:1px solid #3a4c69;border-radius:16px;padding:22px;max-width:420px;width:100%}#auth p{color:var(--muted)}
@media(max-width:850px){main{grid-template-columns:1fr;padding:10px}.chart-wrap{height:270px}header{padding:14px}}
</style></head>
<body>
<header><div><h1>MT5 · M1 实时监控</h1><div class="sub" id="headSub">正在等待本机 MT5 数据…</div></div><div class="toolbar"><span class="pill" id="conn">连接中</span><button onclick="refreshNow()">立即刷新</button><button onclick="logout()">退出登录</button></div></header>
<main>
<section class="panel"><div class="panel-title"><span>模型输出</span><span class="muted" id="modelName">TCN V9</span></div><div class="panel-body">
<div><span class="big" id="prob">--</span><span id="state" class="state quiet">等待数据</span></div>
<div class="metrics">
<div class="metric"><div class="k">波动倍率</div><div class="v" id="vol">--</div></div>
<div class="metric"><div class="k">ATR(60)</div><div class="v" id="atr">--</div></div>
<div class="metric"><div class="k">最新收盘价</div><div class="v" id="price">--</div></div>
<div class="metric"><div class="k">预计单边波幅</div><div class="v" id="move">--</div></div>
<div class="metric"><div class="k">模型状态</div><div class="v" id="level">--</div></div>
<div class="metric"><div class="k">近期趋势</div><div class="v" id="trend">--</div></div>
</div><div class="desc" id="desc">模型尚未输出。</div>
<p class="muted" id="barTime">参与计算的已收盘 K 线：--</p><p class="muted" id="generated">模型计算时间：--</p>
<details style="margin-top:14px"><summary class="muted" style="cursor:pointer">查看完整模型输出文本</summary><pre id="modelText" style="white-space:pre-wrap;overflow-wrap:anywhere;color:#aebbd0;font:12px/1.65 Consolas,monospace;margin-top:10px"></pre></details>
</div><div class="footer" id="error"></div></section>
<section class="panel"><div class="panel-title"><span>M1 K 线数据</span><span class="muted" id="symbol">--</span></div><div class="panel-body">
<div class="toolbar" style="justify-content:space-between;margin-bottom:10px"><span class="muted" id="candleInfo">最近 K 线</span><span class="muted" id="marketUpdated">--</span></div>
<div class="chart-wrap"><canvas id="chart"></canvas></div>
<div class="table-wrap"><table><thead><tr><th>时间</th><th>开盘</th><th>最高</th><th>最低</th><th>收盘</th><th>Tick量</th><th>点差</th></tr></thead><tbody id="rows"><tr><td colspan="7" class="muted">等待 MT5 行情…</td></tr></tbody></table></div>
</div><div class="footer">行情来自连接中的本地 MT5 终端；图表显示最近最多 120 根 M1 K 线，表格显示最近 30 根。</div></section>
</main>
<script>
let lastCandles = [];
const $ = id => document.getElementById(id);
function fmt(v,n=2){return v===null||v===undefined||!Number.isFinite(Number(v))?'--':Number(v).toFixed(n)}
async function api(path){const r=await fetch(path,{cache:'no-store',credentials:'same-origin'});if(r.status===401){location.replace('/login');throw new Error('登录已失效，请重新登录');}if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}
async function logout(){await fetch('/logout',{method:'POST',credentials:'same-origin'});location.replace('/login');}
function updateOutput(o){if(!o){$('prob').textContent='--';$('desc').textContent='等待模型首次计算。';return;}$('prob').textContent=fmt(o.active_prob*100,1)+'%';$('state').textContent=o.state==='ACTIVE'?'ACTIVE':'QUIET';$('state').className='state '+(o.state==='ACTIVE'?'active':'quiet');$('vol').textContent=fmt(o.vol_mult,2)+'x';$('atr').textContent=fmt(o.atr_60,2);$('price').textContent=fmt(o.price,2);$('move').textContent=fmt(o.expected_move_min,1)+' 美元';$('level').textContent=o.level||'--';$('trend').textContent=o.recent_trend||'--';$('desc').textContent=o.description||'--';$('barTime').textContent='参与计算的已收盘 K 线：'+(o.bar_time||'--');$('generated').textContent='模型计算时间：'+(o.generated_at||'--');$('modelName').textContent=o.model||'TCN';$('modelText').textContent=o.text||'';}
function drawChart(data){const c=$('chart'),rect=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;c.width=Math.max(1,Math.floor(rect.width*dpr));c.height=Math.max(1,Math.floor(rect.height*dpr));const ctx=c.getContext('2d');ctx.scale(dpr,dpr);const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);if(!data||!data.length){ctx.fillStyle='#91a0b8';ctx.fillText('暂无 M1 数据',20,30);return;}const a=data.slice(-120),min=Math.min(...a.map(x=>Number(x.low))),max=Math.max(...a.map(x=>Number(x.high))),span=Math.max(max-min,0.00001),pad={l:12,r:55,t:14,b:22},cw=w-pad.l-pad.r,ch=h-pad.t-pad.b;ctx.font='11px Segoe UI';ctx.strokeStyle='#24344d';ctx.fillStyle='#91a0b8';for(let i=0;i<=4;i++){const y=pad.t+ch*i/4;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText((max-span*i/4).toFixed(2),w-pad.r+6,y+4);}const slot=cw/a.length,body=Math.max(2,Math.min(9,slot*.62));a.forEach((x,i)=>{const op=Number(x.open),cl=Number(x.close),hi=Number(x.high),lo=Number(x.low),up=cl>=op,col=up?'#21c58e':'#ff6678',cx=pad.l+i*slot+slot/2,y=v=>pad.t+(max-v)/span*ch;ctx.strokeStyle=col;ctx.fillStyle=col;ctx.beginPath();ctx.moveTo(cx,y(hi));ctx.lineTo(cx,y(lo));ctx.stroke();const top=y(Math.max(op,cl)),height=Math.max(1,Math.abs(y(op)-y(cl)));ctx.fillRect(cx-body/2,top,body,height);});}
function updateCandles(data){lastCandles=data||[];$('candleInfo').textContent='共 '+lastCandles.length+' 根（含当前形成中的 K 线）';$('rows').innerHTML=lastCandles.slice(-30).reverse().map(x=>{const up=Number(x.close)>=Number(x.open);return `<tr><td>${x.time}</td><td>${fmt(x.open)}</td><td>${fmt(x.high)}</td><td>${fmt(x.low)}</td><td class="${up?'up':'down'}">${fmt(x.close)}</td><td>${fmt(x.tick_volume,0)}</td><td>${fmt(x.spread,0)}</td></tr>`;}).join('');drawChart(lastCandles);}
async function refreshNow(){try{const s=await api('/api/snapshot?limit=500');$('conn').textContent='在线';$('conn').style.color='#21c58e';$('headSub').textContent=(s.symbol||'MT5')+' · '+(s.timeframe||'M1')+' · 只读实时数据';$('symbol').textContent=s.symbol||'--';$('marketUpdated').textContent='行情更新：'+(s.market_updated_at||'--');$('error').textContent=s.error?'MT5 状态：'+s.error:'';updateOutput(s.output);updateCandles(s.candles||[]);}catch(e){$('conn').textContent='连接异常';$('conn').style.color='#ff7482';$('error').textContent=e.message;}}
refreshNow();setInterval(refreshNow,3000);window.addEventListener('resize',()=>drawChart(lastCandles));
</script></body></html>"""


LOGIN_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>登录 · MT5 实时监控</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:20px;background:radial-gradient(ellipse at top,#1b2b49,#080d19 65%);color:#e8eef8;font:15px/1.6 Segoe UI,Microsoft YaHei,sans-serif}
.card{width:min(420px,100%);padding:30px;border:1px solid #354968;border-radius:20px;background:#111c30;box-shadow:0 24px 80px #0007}
h1{font-size:22px;margin:0 0 6px}.muted{color:#91a0b8;font-size:13px;margin:0 0 22px}
input{width:100%;padding:13px 14px;border-radius:10px;border:1px solid #3a4c69;background:#0a1426;color:#fff;font-size:16px;outline:none}
input:focus{border-color:#6b9ce8}button{width:100%;margin-top:14px;padding:12px;border:0;border-radius:10px;background:#3566a8;color:white;font-size:15px;font-weight:650;cursor:pointer}
button:disabled{opacity:.6;cursor:wait}#msg{min-height:24px;color:#ff8190;font-size:13px;margin-top:12px}
</style></head><body><form class="card" id="loginForm">
<h1>MT5 实时监控</h1><p class="muted">请输入访问密码，验证成功后进入监控主页。</p>
<input id="password" type="password" placeholder="访问密码" autocomplete="current-password" required autofocus>
<button id="submit" type="submit">验证并进入</button><div id="msg" role="alert"></div>
</form><script>
const form=document.getElementById('loginForm'),pwd=document.getElementById('password'),msg=document.getElementById('msg'),btn=document.getElementById('submit');
form.addEventListener('submit',async e=>{e.preventDefault();msg.textContent='';btn.disabled=true;
try{const r=await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},credentials:'same-origin',body:JSON.stringify({password:pwd.value})});
const j=await r.json();if(!r.ok)throw new Error(j.error||'密码错误');location.replace('/');}
catch(err){msg.textContent=err.message;pwd.select();}finally{btn.disabled=false;}});
</script></body></html>"""

_AUTH_SESSIONS = {}
_AUTH_LOCK = threading.RLock()
_AUTH_SESSION_TTL = 12 * 60 * 60



class MonitorRequestHandler(BaseHTTPRequestHandler):
    server_version = "MT5LiveMonitor/2.0"
    web_password = None

    def log_message(self, fmt, *args):
        # 避免正常轮询刷屏；只记录客户端错误请求。
        if args and str(args[1]).startswith("4"):
            emit(f"[Web] {self.address_string()} {fmt % args}")

    def _session_id(self):
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            name, sep, value = part.strip().partition("=")
            if sep and name == "mt5_monitor_session":
                return value
        return ""

    def _authorized(self):
        if not self.web_password:
            return False
        sid = self._session_id()
        if not sid:
            return False
        now = time.time()
        with _AUTH_LOCK:
            expires = _AUTH_SESSIONS.get(sid)
            if expires is None:
                return False
            if expires <= now:
                _AUTH_SESSIONS.pop(sid, None)
                return False
            _AUTH_SESSIONS[sid] = now + _AUTH_SESSION_TTL
            return True

    def _send(self, status, body, content_type="application/json; charset=utf-8", extra_headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        if extra_headers:
            for key, value in extra_headers:
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location):
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _snapshot(self, limit):
        with _WEB_LOCK:
            state = dict(_WEB_STATE)
        candles = state.get("candles") or []
        state["candles"] = candles[-limit:]
        state["count"] = len(state["candles"])
        state["ok"] = True
        return state

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/login":
            if self._authorized():
                return self._redirect("/")
            return self._send(200, LOGIN_HTML, "text/html; charset=utf-8")
        if parsed.path == "/":
            if not self._authorized():
                return self._redirect("/login")
            return self._send(200, DASHBOARD_HTML, "text/html; charset=utf-8")
        if parsed.path == "/health":
            return self._send(200, json.dumps({"ok": True, "service": "mt5-live-monitor"}, ensure_ascii=False))
        if parsed.path not in ("/api/output", "/api/candles", "/api/snapshot"):
            return self._send(404, json.dumps({"ok": False, "error": "not found"}))
        if not self._authorized():
            return self._send(401, json.dumps({"ok": False, "error": "unauthorized"}))
        query = parse_qs(parsed.query)
        try:
            limit = int(query.get("limit", ["300"])[0])
        except (TypeError, ValueError):
            limit = 300
        limit = max(1, min(limit, WEB_MAX_CANDLES))
        snapshot = self._snapshot(limit)
        if parsed.path == "/api/output":
            payload = {"ok": True, "symbol": snapshot["symbol"], "output": snapshot["output"], "error": snapshot["error"]}
        elif parsed.path == "/api/candles":
            payload = {"ok": True, "symbol": snapshot["symbol"], "timeframe": "M1", "market_updated_at": snapshot["market_updated_at"], "count": snapshot["count"], "candles": snapshot["candles"], "error": snapshot["error"]}
        else:
            payload = snapshot
        return self._send(200, json.dumps(payload, ensure_ascii=False, allow_nan=False))

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/logout":
            sid = self._session_id()
            with _AUTH_LOCK:
                _AUTH_SESSIONS.pop(sid, None)
            return self._redirect_with_cookie("/login", "mt5_monitor_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0")
        if parsed.path != "/login":
            return self._send(404, json.dumps({"ok": False, "error": "not found"}))
        if not self.web_password:
            return self._send(503, json.dumps({"ok": False, "error": "password authentication is not configured"}))
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8192:
                raise ValueError("invalid content length")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            supplied = str(data.get("password", ""))
        except Exception:
            return self._send(400, json.dumps({"ok": False, "error": "invalid request"}))
        if not secrets.compare_digest(supplied, self.web_password):
            time.sleep(0.4)
            return self._send(401, json.dumps({"ok": False, "error": "密码错误，请重试"}, ensure_ascii=False))
        sid = secrets.token_urlsafe(32)
        with _AUTH_LOCK:
            _AUTH_SESSIONS[sid] = time.time() + _AUTH_SESSION_TTL
        # Cloudflare 代理到本地时会传递原始 HTTPS 协议；本地 HTTP 测试则不强制 Secure。
        forwarded_proto = self.headers.get("X-Forwarded-Proto", "").lower()
        cf_visitor = self.headers.get("CF-Visitor", "")
        secure = "; Secure" if forwarded_proto == "https" or '"scheme":"https"' in cf_visitor.replace(" ", "") else ""
        cookie = f"mt5_monitor_session={sid}; Path=/; HttpOnly; SameSite=Strict; Max-Age={_AUTH_SESSION_TTL}" + secure
        body = json.dumps({"ok": True, "redirect": "/"})
        return self._send(200, body, extra_headers=[("Set-Cookie", cookie)])

    def _redirect_with_cookie(self, location, cookie):
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Set-Cookie", cookie)
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", "0")
        self.end_headers()



def start_web_server(host, port, password):
    handler = type("PasswordProtectedMonitorHandler", (MonitorRequestHandler,), {"web_password": password})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="mt5-web-server", daemon=True)
    thread.start()
    return server


# ────────────────────────────── 主流程 ──────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="MT5-only TCN V9 live monitor with password-protected Web dashboard")
    ap.add_argument("--symbol", default="XAUUSDm", help="本地 MT5 品种名，例如 XAUUSDm")
    ap.add_argument("--th", type=float, default=0.55, help="活跃判定阈值")
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="检查 MT5 的间隔秒数，默认 5")
    ap.add_argument("--once", action="store_true", help="只计算一次后退出，不启动 Web")
    ap.add_argument("--no-heartbeat", action="store_true", help="等待新 M1 K 线时不显示单行状态栏")
    ap.add_argument("--web", action="store_true", help="启动带密码认证的本机 Web 面板和 JSON API")
    ap.add_argument("--web-host", default=WEB_HOST, help="Web 监听地址")
    ap.add_argument("--web-port", type=int, default=WEB_PORT, help="Web 端口")
    a = ap.parse_args()

    if a.interval < 1:
        ap.error("--interval 必须大于等于 1")
    if not (1 <= a.web_port <= 65535):
        ap.error("--web-port 必须在 1-65535 之间")
    if a.once and a.web:
        ap.error("--once 不能与 --web 同时使用")

    password = WEB_PASSWORD

    if a.web and (not isinstance(password, str) or len(password) < 12):
        ap.error("WEB_PASSWORD 必须设置至少 12 位的密码，请修改脚本顶部配置")

    setup_logging()
    if not MODEL.exists():
        raise SystemExit(f"缺少模型 {MODEL}，请先运行 export_mt5_v9.py")
    if not SCALER.exists():
        raise SystemExit(f"缺少 scaler {SCALER}")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    scaler = load_scalers(SCALER)
    feed = build_feed(a)

    web_server = None
    try:
        emit(f"[{hhmmss()}] 启动，本机时间 {clock_str()}")
        emit(f"[{hhmmss()}] 数据源 MT5 | {feed.desc} | 品种 {a.symbol} | M1")
        emit(f"[{hhmmss()}] 模型 {MODEL.name} | 阈值 {a.th:.2f} | 间隔 {a.interval}s | "
             f"{'单次模式' if a.once else '持续监控中，Ctrl+C 退出'}")
        log_name = datetime.now().strftime("%m-%d.log")
        emit(f"[{hhmmss()}] 日志文件 {LOG_DIR / log_name}")

        if a.web:
            web_server = start_web_server(a.web_host, a.web_port, password)
            local_url = f"http://127.0.0.1:{a.web_port}"
            emit(f"[{hhmmss()}] Web 面板已启动：{local_url}")
            print("\n" + "=" * 68)
            print(f"本机网页：{local_url}/login")
            print("网页登录密码：已配置（不在终端回显）")
            print("登录后可访问只读接口：/api/output  /api/candles?limit=300  /api/snapshot?limit=300")
            print("Cloudflare 请在另一个终端手动启动，Public Hostname Service 指向 http://127.0.0.1:3000")
            print("=" * 68 + "\n", flush=True)

        last_key = None
        last_state = None
        last_res = None
        seq = 0
        fails = 0
        while True:
            try:
                df = feed.fetch(WARMUP_BARS)
                fails = 0
                publish_market(df, a.symbol)
            except Exception as e:
                fails += 1
                publish_error(e)
                emit(f"[{hhmmss()}] ⚠ 取数失败（第 {fails} 次）：{e}")
                if fails >= 5:
                    raise SystemExit(f"[{hhmmss()}] 连续失败 5 次，停止。请检查 MT5 终端、品种和行情。")
                time.sleep(max(a.interval, 5))
                continue

            key = df["time"].iloc[-1]
            if a.once or key != last_key:
                last_key = key
                try:
                    res = predict(df, sess, scaler)
                except Exception as e:
                    emit(f"[{hhmmss()}] ⚠ 计算失败：{e}")
                    publish_error(f"模型计算失败：{e}")
                    res = None
                if res is None:
                    emit(f"[{hhmmss()}] ⚠ 数据不足或含 NaN（需要约 1600 根以上 M1），跳过")
                else:
                    seq += 1
                    emit(render(res, a.th, feed.name, seq))
                    last_res = res
                    publish_output(res, a.th, seq, a.symbol)
                    state = "ACTIVE" if res["prob"] >= a.th else "QUIET"
                    if last_state is not None and state != last_state:
                        emit(f"[{hhmmss()}] *** 状态切换：{last_state} → {state} ***")
                    last_state = state
                if a.once:
                    break
            elif not a.no_heartbeat and _TTY:
                show_status(status_line(last_res, a.th))
            time.sleep(a.interval)
    except KeyboardInterrupt:
        emit(f"\n[{hhmmss()}] 已停止监控。")
    finally:
        if web_server is not None:
            try:
                web_server.shutdown()
                web_server.server_close()
            except Exception:
                pass
        feed.close()


if __name__ == "__main__":
    main()
