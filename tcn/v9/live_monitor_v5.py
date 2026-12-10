r"""live_monitor_v5.py —— MT5 专用 TCN V9 实时监控 + 密码登录 Web 面板

仅使用本机 MT5 数据。Web 服务默认监听 127.0.0.1:3000；Cloudflare 不由本脚本启动，
请在另一个终端中手动运行：cf.exe tunnel --no-autoupdate run --token "你的 Tunnel Token"。

密码配置：修改下方 WEB_PASSWORD 常量（至少 12 位）。
PowerShell 启动示例：
  python live_monitor_v5.py --web

本机访问：http://127.0.0.1:3000/ （先显示独立登录页，验证成功才进入监控主页）
Cloudflare Tunnel 的 Public Hostname Service 指向 http://127.0.0.1:3000。

接口（均需先登录）：
  GET /api/output                         最新模型输出
  GET /api/candles?limit=120              最近 M1 K 线
  GET /api/snapshot?limit=120             模型输出 + 最近 M1 K 线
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
from copy import deepcopy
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
WEB_MAX_CANDLES = 120                    # Web 行情窗口；模型预热仍使用 WARMUP_BARS
ACTIVE_MIN_STREAK = 3                    # 连续达到此值展示；网页启用声音后，超过此值的每次新输出提示
WEB_ACTIVE_RECORD_LIMIT = 240             # 当前连续段保留最近 240 次明细；累计次数不截断
WEB_PASSWORD = "hashgo123456"  # 网页登录密码；请替换为你自己的强密码（至少 12 位）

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
    now = now or datetime.now().astimezone()
    bar = pd.Timestamp(bar_time).to_pydatetime()
    if bar.tzinfo is not None:
        raw = (now.astimezone() - bar).total_seconds()
    else:
        raw = (now.replace(tzinfo=None) - bar).total_seconds()
    tz_h = int(round(raw / 3600.0))
    delay, note = raw, ""
    if bar.tzinfo is None and -12 <= tz_h <= 14 and abs(raw - tz_h * 3600) <= 180:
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


def recent_trend_stats(recent):
    """predict 的 recent 按新到旧排列；趋势拟合需反转为旧到新。"""
    values = np.asarray(recent, dtype=float)
    count = int(values.size)
    if count < 3 or not np.isfinite(values).all():
        return "数据不足", None, count
    slope = float(np.polyfit(np.arange(count), values[::-1], 1)[0])
    trend = "升温" if slope > 0.01 else ("降温" if slope < -0.01 else "平稳")
    return trend, float(values.mean()), count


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
    trend, trend_avg, trend_count = recent_trend_stats(r["recent"])
    if trend_avg is not None:
        arrow = {"升温": "↑", "降温": "↓", "平稳": "→"}[trend]
        lines.append(f" 近期趋势  最近 {trend_count} 根均值 {trend_avg:.2f}  {arrow} {trend}")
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


def _bar_time_utc(value):
    """MT5 rates 的 epoch 按 UTC 解析；原有无时区的 bar_time 也按 UTC 标记。"""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("K 线时间为空")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


class ActiveStreakTracker:
    """跟踪相邻 M1 输出；QUIET、缺口或上下文变化立即清空旧段。"""

    def __init__(self, min_count=None, max_records=WEB_ACTIVE_RECORD_LIMIT):
        self.min_count = ACTIVE_MIN_STREAK if min_count is None else min_count
        if not isinstance(self.min_count, int) or isinstance(self.min_count, bool) or self.min_count < 1:
            raise ValueError("ACTIVE_MIN_STREAK 必须为大于等于 1 的整数")
        self.max_records = max_records
        self.streaks = []
        self.context = None
        self.last_bar = None
        self.next_id = 1
        self.restored_bar = None

    def _current(self):
        return self.streaks[-1] if self.streaks else None

    def observe(self, output):
        bar = _bar_time_utc(output["bar_time_utc"])
        context = (output["symbol"], output["model"], output["threshold"])
        if context != self.context:
            self.streaks.clear()
            self.context = context
            self.last_bar = None
            self.restored_bar = None
        replace_restored = bar == self.restored_bar
        self.restored_bar = None
        if self.last_bar is not None and bar <= self.last_bar:
            if not replace_restored or bar != self.last_bar:
                return False
            # 重启首个实时结果可刷新同一根恢复记录，但连续次数不增加。
            current = self._current()
            if output["state"] != "ACTIVE":
                self.streaks.clear()
                return True
            if current is not None:
                ordinal = current["count"]
                current["records"][-1] = self._record(output, ordinal)
                return True
            # 日志原为 QUIET，实时结果为 ACTIVE：仅以本根重新起段。
            self.last_bar = None
        if self.last_bar is not None and bar - self.last_bar != pd.Timedelta(minutes=1):
            self.streaks.clear()
        self.last_bar = bar
        if output["state"] != "ACTIVE":
            self.streaks.clear()
            return True
        current = self._current()
        if current is None:
            current = {
                "id": self.next_id,
                "symbol": output["symbol"],
                "threshold": output["threshold"],
                "count": 0,
                "start_bar_time_utc": output["bar_time_utc"],
                "last_bar_time_utc": output["bar_time_utc"],
                "is_current": True,
                "records": [],
            }
            self.next_id += 1
            self.streaks = [current]
        current["count"] += 1
        current["last_bar_time_utc"] = output["bar_time_utc"]
        current["records"].append(self._record(output, current["count"]))
        current["records"] = current["records"][-self.max_records:]
        return True

    @staticmethod
    def _record(output, ordinal):
        keys = ("sequence", "bar_time_utc", "active_prob", "vol_mult", "atr_60",
                "expected_move_min", "expected_move_adjusted", "recent_trend",
                "recent_trend_avg", "recent_trend_count")
        record = {key: output[key] for key in keys}
        record["ordinal"] = ordinal
        return record

    def snapshot(self):
        current = self._current()
        visible = current is not None and current["count"] >= self.min_count
        groups = []
        if visible:
            group = deepcopy(current)
            group["records"] = [record for record in group["records"] if record["ordinal"] >= self.min_count]
            groups.append(group)
        return {
            "current_count": current["count"] if current else 0,
            "current_start_bar_time_utc": current["start_bar_time_utc"] if current else None,
            "min_count": self.min_count,
            "max_records_per_streak": self.max_records,
            "streaks": groups,
        }


_ACTIVE_STREAKS = ActiveStreakTracker()


# Insert after ActiveStreakTracker and before publish_market.
LOG_OUTPUT_MARKER = "MODEL_OUTPUT_JSON "


def _logged_output(value):
    """Validate one precise or legacy observation without changing its logged state."""
    try:
        item = dict(value)
        item.pop("text", None)
        item.pop("active_streak", None)
        item["bar_time_utc"] = _bar_time_utc(item["bar_time_utc"]).isoformat(timespec="seconds")
        item["threshold"] = float(item["threshold"])
        if not np.isfinite(item["threshold"]) or not 0 <= item["threshold"] <= 1:
            return None
        if item["state"] not in ("ACTIVE", "QUIET") or not item.get("symbol") or not item.get("model"):
            return None
        for key in ("active_prob", "vol_mult", "atr_60", "expected_move_min", "expected_move_adjusted"):
            item[key] = _json_number(item.get(key))
            if item[key] is None:
                return None
        if not 0 <= item["active_prob"] <= 1 or item["vol_mult"] < 0:
            return None
        item["sequence"] = int(item.get("sequence", 0))
        item["recent_trend"] = item.get("recent_trend", "数据不足")
        item["recent_trend_avg"] = _json_number(item.get("recent_trend_avg"))
        item["recent_trend_count"] = int(item.get("recent_trend_count", 0))
        generated = pd.Timestamp(item.get("generated_at", item["bar_time_utc"]))
        if pd.isna(generated):
            return None
        generated = generated.tz_localize("UTC") if generated.tzinfo is None else generated.tz_convert("UTC")
        item["generated_at"] = generated.isoformat(timespec="seconds")
        return item
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _legacy_log_panel(text, symbol, model, threshold):
    try:
        head = re.search(r"#(\d+)\s+输出时刻\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+\(([+-]\d{2}:\d{2})\)\s+(ACTIVE|QUIET)\b", text)
        bar = re.search(r"K线时间\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2})", text)
        probability = re.search(r"活跃概率\s+([\d.]+)%", text)
        volatility = re.search(r"波动倍率\s+([\d.]+)x", text)
        atr = re.search(r"ATR\(60\)\s+([\d.]+)", text)
        move = re.search(r"预计波幅\s+≥\s*([\d.]+)\s*美元.*?波动调整后\s*≈\s*([\d.]+)", text)
        if not all((head, bar, probability, volatility, atr, move)) or model is None or threshold is None:
            return None
        trend = re.search(r"近期趋势\s+最近\s+(\d+)\s+根均值\s+([\d.]+)\s+[↑↓→]\s*(升温|降温|平稳)", text)
        return _logged_output({
            "sequence": int(head[1]), "symbol": symbol, "model": model, "threshold": threshold,
            "generated_at": head[2].replace(" ", "T") + head[3],
            "bar_time_utc": _bar_time_utc(bar[1]).isoformat(timespec="seconds"),
            "state": head[4], "active_prob": float(probability[1]) / 100,
            "vol_mult": float(volatility[1]), "atr_60": float(atr[1]),
            "expected_move_min": float(move[1]), "expected_move_adjusted": float(move[2]),
            "recent_trend": trend[3] if trend else "数据不足",
            "recent_trend_avg": float(trend[2]) if trend else None,
            "recent_trend_count": int(trend[1]) if trend else 0,
        })
    except (TypeError, ValueError, OverflowError):
        return None


def read_logged_outputs(log_dir):
    """Read daily logs by content timestamps; exact JSON wins over rounded panels."""
    events = []
    precise = []
    prefix = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+")
    panel_header = re.compile(r"#\d+\s+输出时刻\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
    try:
        paths = sorted(Path(log_dir).glob("[0-9][0-9]-[0-9][0-9].log"))
    except OSError:
        return []
    for file_index, path in enumerate(paths):
        try:
            lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError:
            # Do not include log contents or account details in diagnostics.
            report = globals().get("emit")
            if report:
                report(f"[日志恢复] 无法读取 {path.name}，已跳过")
            continue
        block = []
        block_time = None
        block_line = 0

        def finish_panel():
            if block_time is not None:
                events.append((block_time, 3, file_index, block_line, "panel", "\n".join(block)))

        for line_index, raw in enumerate(lines):
            line = _ANSI_RE.sub("", raw) if "_ANSI_RE" in globals() else re.sub(r"\x1b\[[0-9;]*m", "", raw)
            stamp = prefix.match(line)
            stamp_text = stamp[1] if stamp else None
            clean = prefix.sub("", line).strip()
            if LOG_OUTPUT_MARKER in clean:
                try:
                    item = _logged_output(json.loads(clean.split(LOG_OUTPUT_MARKER, 1)[1]))
                    if item:
                        precise.append((item, 1))
                except (ValueError, TypeError):
                    pass
                continue
            head = panel_header.search(clean)
            startup = "启动，本机时间" in clean
            model = re.search(r"模型\s+(\S+\.onnx)\s*\|\s*阈值\s+([\d.]+)", clean)
            symbol = re.search(r"(?:^|\|)\s*品种\s+(\S+)\s*\|", clean)
            if head or startup or model:
                finish_panel()
                block = []
                block_time = None
            if stamp_text:
                if startup:
                    events.append((stamp_text, 0, file_index, line_index, "start", None))
                if symbol:
                    events.append((stamp_text, 1, file_index, line_index, "symbol", symbol[1]))
                if model:
                    try:
                        model_context = (model[1], float(model[2]))
                    except ValueError:
                        model_context = (None, None)
                    events.append((stamp_text, 2, file_index, line_index, "model", model_context))
            if head:
                block_time, block_line = head[1], line_index
            if block_time is not None:
                block.append(clean)
        finish_panel()
    # Context events and panels share the local time printed by the same logger.
    # Sorting events (rather than whole files) handles midnight and same-name yearly append.
    symbol, model, threshold = "XAUUSDm", None, None
    candidates = []
    for _, _, _, _, kind, value in sorted(events, key=lambda entry: entry[:4]):
        if kind == "start":
            symbol, model, threshold = "XAUUSDm", None, None
        elif kind == "symbol":
            symbol = value
        elif kind == "model":
            model, threshold = value
        else:
            item = _legacy_log_panel(value, symbol, model, threshold)
            if item:
                candidates.append((item, 0))
    candidates.extend(precise)
    selected = {}
    for item, quality in candidates:
        key = (item["symbol"], item["model"], item["threshold"], item["bar_time_utc"])
        try:
            generated = pd.Timestamp(item["generated_at"])
            generated = generated.tz_localize("UTC") if generated.tzinfo is None else generated.tz_convert("UTC")
        except (ValueError, TypeError):
            generated = _bar_time_utc(item["bar_time_utc"])
        rank = (quality, generated)
        if key not in selected or rank >= selected[key][0]:
            selected[key] = (rank, item)
    outputs = [value[1] for value in selected.values()]
    return sorted(outputs, key=lambda item: (_bar_time_utc(item["bar_time_utc"]), pd.Timestamp(item["generated_at"])))


def restore_active_streaks(log_dir, symbol, threshold, latest_bar_time):
    """Restore all contexts so a foreign session cannot silently bridge a streak."""
    global _ACTIVE_STREAKS
    tracker = ActiveStreakTracker()
    last_allowed = _bar_time_utc(latest_bar_time)
    replayed = 0
    for output in read_logged_outputs(log_dir):
        if _bar_time_utc(output["bar_time_utc"]) <= last_allowed:
            if tracker.observe(output):
                replayed += 1
    requested = (symbol, MODEL.name, float(threshold))
    if tracker.context != requested:
        tracker = ActiveStreakTracker()
    tracker.restored_bar = tracker.last_bar
    with _WEB_LOCK:
        _ACTIVE_STREAKS = tracker
    return replayed


def publish_market(df, symbol):
    """把最近 M1 原始行情复制到 Web 共享状态，不暴露账户余额等账户信息。"""
    cols = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
    rows = []
    for record in df.tail(WEB_MAX_CANDLES).to_dict(orient="records"):
        item = {
            "time": _time_text(record.get("time")),
            "time_utc": _bar_time_utc(record.get("time")).isoformat(timespec="seconds"),
        }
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


def publish_output(result, threshold, sequence, symbol, now=None):
    now = now or datetime.now().astimezone()
    p = float(result["prob"])
    v = float(result["vol"])
    atr = float(result["atr"])
    level, description = level_of(p, threshold)
    trend, trend_avg, trend_count = recent_trend_stats(result.get("recent", []))
    output = {
        "sequence": int(sequence),
        "symbol": symbol,
        "model": MODEL.name,
        "generated_at": now.isoformat(timespec="seconds"),
        "bar_time": _time_text(result["bar_time"]),
        "bar_time_utc": _bar_time_utc(result["bar_time"]).isoformat(timespec="seconds"),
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
        "recent_trend_avg": _json_number(trend_avg),
        "recent_trend_count": trend_count,
    }
    # 去除可能存在的 ANSI 终端颜色序列，网页中显示纯文本。
    output["text"] = _ANSI_RE.sub("", render(result, threshold, "MT5", sequence, now=now))
    with _WEB_LOCK:
        if not _ACTIVE_STREAKS.observe(output):
            return False
        output["active_streak"] = _ACTIVE_STREAKS.snapshot()
        _WEB_STATE["output"] = output
        _WEB_STATE["symbol"] = symbol
        _WEB_STATE["error"] = None
    return True


def log_model_output(output):
    """精确记录只写日志文件；保留原终端面板，不在终端重复打印 JSON。"""
    payload = {key: value for key, value in output.items() if key not in ("text", "active_streak")}
    payload["log_schema"] = 1
    message = LOG_OUTPUT_MARKER + json.dumps(payload, ensure_ascii=False, allow_nan=False)
    record = logger.makeRecord(logger.name, logging.INFO, __file__, 0, message, (), None)
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and record.levelno >= handler.level:
            handler.handle(record)


def publish_error(message):
    with _WEB_LOCK:
        _WEB_STATE["error"] = str(message)[:500]


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MT5 实时监控面板 · v5</title>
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
.chart-wrap{position:relative;height:330px;background:#0b1426;border:1px solid #253550;border-radius:14px;overflow:hidden}canvas{width:100%;height:100%;display:block;cursor:crosshair}
.chart-tooltip{position:absolute;z-index:1;pointer-events:none;max-width:calc(100% - 16px);padding:10px 12px;border:1px solid #465b7c;border-radius:10px;background:#101b2ff5;box-shadow:0 6px 24px #0006;font-size:12px;font-variant-numeric:tabular-nums}.chart-tooltip[hidden]{display:none}.chart-tooltip-time{margin-bottom:6px;color:#e8eef8;font-weight:650;white-space:nowrap}.chart-tooltip-values{display:grid;grid-template-columns:auto auto;gap:3px 20px;margin:0}.chart-tooltip-values dt{color:var(--muted)}.chart-tooltip-values dd{margin:0;text-align:right}
.table-wrap{overflow:auto;margin-top:14px;max-height:330px;border:1px solid #26354e;border-radius:12px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #243149;font-size:12px}th{position:sticky;top:0;background:#17233a;color:#aab8cd}th:first-child,td:first-child{text-align:left}.up{color:var(--green)}.down{color:#ff7482}
.footer{color:var(--muted);font-size:11px;padding:0 20px 16px}.toolbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}input{background:#0b1426;border:1px solid #3a4c69;color:var(--text);padding:8px 10px;border-radius:8px;width:220px}button{background:#263b5d;color:#fff;border:0;padding:8px 12px;border-radius:8px;cursor:pointer}button:hover{background:#36527e}#auth{display:none;position:fixed;inset:0;background:#050a15dd;z-index:5;align-items:center;justify-content:center;padding:20px}#auth .box{background:#142139;border:1px solid #3a4c69;border-radius:16px;padding:22px;max-width:420px;width:100%}#auth p{color:var(--muted)}
.streak-section{margin-top:20px;padding-top:18px;border-top:1px solid var(--line)}.streak-heading{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}.streak-heading h2{margin:0;font-size:16px}.streak-now{padding:3px 9px;border-radius:8px;background:#1b2d42;color:#9ab2ce;font-size:12px;font-weight:650}.streak-now.running{background:#42202a;color:#ff8190}.streak-note,.streak-start{font-size:12px;line-height:1.65;overflow-wrap:anywhere}.streak-start{margin:9px 0 4px}.streak-note{color:var(--muted);margin:5px 0 12px}.streak-list{display:grid;gap:10px;max-height:720px;overflow:auto;scrollbar-gutter:stable}.streak-empty{padding:20px 14px;border:1px dashed #34445f;border-radius:12px;color:var(--muted);font-size:13px}.streak-group{border:1px solid #34445f;border-radius:14px;background:#0b1426;overflow:hidden}.streak-group[open]{border-color:#64503a}.streak-group summary{cursor:pointer;padding:12px;list-style:none}.streak-group summary::-webkit-details-marker{display:none}.streak-title{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:14px;font-weight:650}.streak-label{white-space:nowrap}.streak-summary-metrics{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-left:auto;font-size:12px;font-weight:400;font-variant-numeric:tabular-nums}.streak-summary-metric{white-space:nowrap;color:var(--muted)}.streak-summary-metric strong{margin-left:4px;color:var(--text);font-weight:650}.streak-title::after{content:'展开 ▾';color:var(--muted);font-size:11px;font-weight:400}.streak-group[open] .streak-title::after{content:'收起 ▴'}.streak-span,.streak-status{margin-top:5px;color:var(--muted);font-size:12px;overflow-wrap:anywhere}.streak-status.live{color:#ff8190}.streak-record{padding:0 12px 12px;overflow-wrap:anywhere}.streak-record-metrics{display:flex;align-items:baseline;gap:8px 16px;flex-wrap:wrap;margin:7px 0;font-size:12px;color:var(--muted)}.streak-record-metrics strong{font-size:20px;color:var(--text);margin-left:5px}.streak-record-line{font-size:12px;margin-top:5px;color:#bdc9da}.streak-limit{font-size:12px;color:var(--muted);margin:0;padding:0 12px 10px}
.sound-controls{margin-top:14px;font-size:12px}.sound-controls[hidden]{display:none}
@media(max-width:850px){main{grid-template-columns:1fr;padding:10px}.chart-wrap{height:270px}header{padding:14px}}
</style></head>
<body>
<header><div><h1>MT5 · M1 实时监控 · v5</h1><div class="sub" id="headSub">正在等待本机 MT5 数据…</div></div><div class="toolbar"><span class="pill" id="conn">连接中</span><button onclick="refreshNow()">立即刷新</button><button onclick="logout()">退出登录</button></div></header>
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
<details style="margin-top:14px"><summary class="muted" style="cursor:pointer">查看完整模型输出文本</summary><pre id="modelText" style="white-space:pre-wrap;overflow-wrap:anywhere;color:#aebbd0;font:12px/1.65 Consolas,monospace;margin-top:10px"></pre></details>
<div class="sound-controls" id="soundNotice" hidden><span class="muted" id="soundStatus" role="status"></span></div>
<section class="streak-section" id="activeSection" aria-labelledby="streakHeading" hidden>
<div class="streak-heading"><h2 id="streakHeading">连续 ACTIVE 记录</h2><span class="streak-now" id="streakNow" role="status"></span></div>
<p class="muted streak-start" id="streakStart"></p>
<div class="streak-list" id="streakList"></div>
</section>
</div><div class="footer" id="error"></div></section>
<section class="panel"><div class="panel-title"><span>M1 K 线数据</span><span class="muted" id="symbol">--</span></div><div class="panel-body">
<div class="toolbar" style="justify-content:space-between;margin-bottom:10px"><span class="muted" id="candleInfo">最近 K 线</span><span class="muted" id="marketUpdated">--</span></div>
<div class="chart-wrap"><canvas id="chart" aria-label="最近 120 根 M1 K 线，悬停查看 UTC 时间与行情"></canvas><div class="chart-tooltip" id="chartTooltip" role="tooltip" hidden><div class="chart-tooltip-time" id="chartTooltipTime"></div><dl class="chart-tooltip-values"><dt>开盘</dt><dd id="hoverOpen"></dd><dt>最高</dt><dd id="hoverHigh"></dd><dt>最低</dt><dd id="hoverLow"></dd><dt>收盘</dt><dd id="hoverClose"></dd><dt>Tick量</dt><dd id="hoverVolume"></dd></dl></div></div>
<div class="table-wrap"><table><thead><tr><th>时间（UTC）</th><th>开盘</th><th>最高</th><th>最低</th><th>收盘</th><th>Tick量</th><th>点差</th></tr></thead><tbody id="rows"><tr><td colspan="7" class="muted">等待 MT5 行情…</td></tr></tbody></table></div>
</div><div class="footer">行情来自连接中的本地 MT5 终端；图表显示最近最多 120 根 M1 K 线，表格显示最近 30 根。鼠标悬停 K 线可查看 UTC 时间、OHLC 和 Tick 量。</div></section>
</main>
<script>
const CHART_CANDLE_LIMIT = 120;
let lastCandles = [], chartPointer = null;
const $ = id => document.getElementById(id);
function fmt(v,n=2){return v===null||v===undefined||!Number.isFinite(Number(v))?'--':Number(v).toFixed(n)}
function pct(v){return v===null||v===undefined?'--':fmt(Number(v)*100,1)+'%';}
function utcTime(value){if(!value)return '--';const raw=String(value);const date=new Date(/(?:Z|[+-]\d{2}:?\d{2})$/.test(raw)?raw:raw.replace(' ','T')+'Z');return Number.isNaN(date.getTime())?'--':date.toISOString().slice(0,19).replace('T',' ')+' UTC';}
function trendText(o){const arrow={'升温':'↑','降温':'↓','平稳':'→'}[o.recent_trend]||'';return o.recent_trend_avg===null||o.recent_trend_avg===undefined?'数据不足':'最近 '+(o.recent_trend_count||12)+' 根均值 '+fmt(o.recent_trend_avg,2)+'  '+arrow+' '+(o.recent_trend||'--');}
function element(tag,className,text){const el=document.createElement(tag);if(className)el.className=className;if(text!==undefined)el.textContent=text;return el;}
// 默认尝试启用声音；Edge 拦截自动播放时，任意页面点击或按键会恢复。
let soundContext=null,soundEnabled=false,soundMinCount=3,lastSoundObservation=null;
let activeSoundNodes=[];
const activeSoundPattern={type:'triangle',peak:0.38,notes:[[880,0,0.28],[880,0.4,0.28],[1174,0.8,0.55]]};
function stopActiveTone(){
  activeSoundNodes.forEach(oscillator=>{try{oscillator.stop();}catch(error){}});
  activeSoundNodes=[];
}
function renderSoundControls(message){
  $('soundStatus').textContent=message||(soundEnabled?'声音提示已开启 · 醒目三连音 · 音量 100% · 连续第 '+(soundMinCount+1)+' 次起提示。':'声音等待浏览器允许 · 点击页面任意位置即可启用 · 醒目三连音 · 音量 100%');
}
function playActiveTone(){
  if(!soundEnabled||!soundContext)return;
  if(soundContext.state!=='running'){
    soundEnabled=false;renderSoundControls();return;
  }
  stopActiveTone();
  const pattern=activeSoundPattern,start=soundContext.currentTime+0.02;
  pattern.notes.forEach(([frequency,offset,duration])=>{
    const oscillator=soundContext.createOscillator(),gain=soundContext.createGain(),at=start+offset;
    oscillator.type=pattern.type;oscillator.frequency.setValueAtTime(frequency,at);
    gain.gain.setValueAtTime(0.0001,at);
    gain.gain.exponentialRampToValueAtTime(pattern.peak,at+0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001,at+duration);
    oscillator.connect(gain);gain.connect(soundContext.destination);
    oscillator.onended=()=>{oscillator.disconnect();gain.disconnect();activeSoundNodes=activeSoundNodes.filter(node=>node!==oscillator);};
    activeSoundNodes.push(oscillator);
    oscillator.start(at);oscillator.stop(at+duration+0.02);
  });
}
async function enableActiveSound(){
  const AudioContextClass=window.AudioContext||window.webkitAudioContext;
  if(!AudioContextClass){renderSoundControls('此浏览器不支持声音提示。');return;}
  try{
    if(!soundContext||soundContext.state==='closed'){
      soundContext=new AudioContextClass();
      soundContext.onstatechange=()=>{
        soundEnabled=soundContext.state==='running';
        if(!soundEnabled)stopActiveTone();
        renderSoundControls();
      };
    }
    if(soundContext.state==='running'){soundEnabled=true;renderSoundControls();return;}
    // 自动播放可能被 Edge 挂起；页面点击再次 resume，行情刷新不等待此 Promise。
    const resumed=soundContext.resume();
    soundEnabled=soundContext.state==='running';renderSoundControls();
    await resumed;
    soundEnabled=soundContext.state==='running';renderSoundControls();
  }catch(error){
    stopActiveTone();soundEnabled=false;
    renderSoundControls('声音暂不可用，请检查浏览器声音设置后点击页面重试。');
  }
}
function checkActiveSound(output){
  const history=output.active_streak;
  if(!history)return;
  const count=Number(history.current_count),minimum=Number(history.min_count),bar=Date.parse(output.bar_time_utc);
  if(!Number.isInteger(count)||count<0||!Number.isInteger(minimum)||minimum<1||!Number.isFinite(bar))return;
  if(soundMinCount!==minimum){soundMinCount=minimum;renderSoundControls();}
  // 段 ID 和输出序号在重启后会重用，以实际 K 线时间和段起点区分事件。
  const context=JSON.stringify([output.symbol,output.model,output.threshold,minimum]);
  const observation={context,bar,count,start:history.current_start_bar_time_utc};
  const previous=lastSoundObservation;
  if(previous&&previous.context===context&&bar<=previous.bar)return;
  lastSoundObservation=observation; // 先登记，静音期间也推进水位，避免重新启用时补响。
  const newRecord=previous&&previous.context===context&&bar>previous.bar&&(observation.start!==previous.start||count>previous.count);
  if(soundEnabled&&newRecord&&output.state==='ACTIVE'&&count>minimum){
    try{playActiveTone();}
    catch(error){stopActiveTone();soundEnabled=false;renderSoundControls('声音播放失败，请检查浏览器声音设置后点击页面重试。');}
  }
}
let lastStreakPayload='';
function updateStreaks(history){
  const data=history||{},count=data.current_count||0,minCount=data.min_count||3,list=$('streakList');
  const current=(data.streaks||[]).find(group=>group.is_current&&group.count>=minCount);
  const records=current?(current.records||[]).filter(record=>record.ordinal>=minCount).slice().reverse().map(record=>({group:current,record})):[];
  $('activeSection').hidden=!records.length;
  $('streakNow').textContent=records.length?'连续 '+count+' 次 ACTIVE':'';
  $('streakNow').className='streak-now'+(records.length?' running':'');
  $('streakStart').textContent=records.length?'本段开始 K 线：'+utcTime(data.current_start_bar_time_utc):'';
  const payload=JSON.stringify(history||null);if(payload===lastStreakPayload)return;lastStreakPayload=payload;
  const opened=new Map(Array.from(list.querySelectorAll('details[data-record-id]'),el=>[el.dataset.recordId,el.open])),scrollTop=list.scrollTop;
  const content=document.createDocumentFragment();
  records.forEach(({group,record},index)=>{
    const id=group.id+':'+record.ordinal,details=element('details','streak-group');
    details.dataset.recordId=id;details.dataset.streakId=String(group.id);details.dataset.ordinal=String(record.ordinal);
    details.open=opened.has(id)?opened.get(id):false;
    const summary=element('summary');
    const title=element('div','streak-title'),summaryMetrics=element('span','streak-summary-metrics');
    title.append(element('span','streak-label','第 '+record.ordinal+' 次 ACTIVE'));
    [['概率',pct(record.active_prob)],['倍率',fmt(record.vol_mult,2)+'x'],['趋势',fmt(record.recent_trend_avg,2)]].forEach(([label,value])=>{
      const metric=element('span','streak-summary-metric',label);
      metric.append(element('strong','',value));
      if(label==='趋势')metric.title=trendText(record);
      summaryMetrics.append(metric);
    });
    title.append(summaryMetrics);summary.append(title);
    summary.append(element('div','streak-span','K 线：'+utcTime(record.bar_time_utc)));
    summary.append(element('div','streak-span','本段开始：'+utcTime(group.start_bar_time_utc)));
    summary.append(element('div','streak-status live',group.symbol+' · 阈值 '+pct(group.threshold)));
    details.append(summary);
    const card=element('article','streak-record');
    const metrics=element('div','streak-record-metrics'),prob=element('span','','活跃概率'),vol=element('span','','波动倍率');
    prob.append(element('strong','',pct(record.active_prob)));vol.append(element('strong','',fmt(record.vol_mult,2)+'x'));metrics.append(prob,vol);card.append(metrics);
    card.append(element('div','streak-record-line','未来 2h 约为当前的 '+fmt(record.vol_mult,2)+' 倍'));
    card.append(element('div','streak-record-line','预计波幅 ≥ '+fmt(record.expected_move_min,1)+' 美元（8.5×ATR）；波动调整后 ≈ '+fmt(record.expected_move_adjusted,1)+' 美元'));
    card.append(element('div','streak-record-line','ATR(60) '+fmt(record.atr_60,2)+' 美元'));
    card.append(element('div','streak-record-line','近期趋势  '+trendText(record)));
    details.append(card);content.append(details);
  });
  list.replaceChildren(content);list.scrollTop=scrollTop;
}
async function api(path){
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),10000);
  try{
    const r=await fetch(path,{cache:'no-store',credentials:'same-origin',signal:controller.signal});
    if(r.status===401){location.replace('/login');throw new Error('登录已失效，请重新登录');}
    if(!r.ok)throw new Error('HTTP '+r.status);
    return await r.json();
  }catch(error){
    if(error.name==='AbortError')throw new Error('请求超时，请检查网络连接。');
    throw error;
  }finally{clearTimeout(timeout);}
}
async function logout(){await fetch('/logout',{method:'POST',credentials:'same-origin'});location.replace('/login');}
function updateOutput(o){
  if(!o){lastSoundObservation=null;$('prob').textContent='--';$('desc').textContent='等待模型首次计算。';updateStreaks(null);return;}
  checkActiveSound(o);
  $('prob').textContent=pct(o.active_prob);
  $('state').textContent=o.state==='ACTIVE'?'ACTIVE':'QUIET';$('state').className='state '+(o.state==='ACTIVE'?'active':'quiet');
  $('vol').textContent=fmt(o.vol_mult,2)+'x';$('atr').textContent=fmt(o.atr_60,2);$('price').textContent=fmt(o.price,2);
  $('move').textContent=fmt(o.expected_move_min,1)+' 美元';$('level').textContent=o.level||'--';
  $('trend').textContent='['+fmt(o.recent_trend_avg,2)+'] '+(o.recent_trend||'--');$('trend').title=trendText(o);
  $('desc').textContent=o.description||'--';$('modelName').textContent=o.model||'TCN';$('modelText').textContent=o.text||'';
  updateStreaks(o.active_streak);
}
function drawChart(data){
  const c=$('chart'),tooltip=$('chartTooltip'),rect=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
  const w=rect.width,h=rect.height;
  c.width=Math.max(1,Math.floor(w*dpr));c.height=Math.max(1,Math.floor(h*dpr));
  const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
  tooltip.hidden=true;
  const a=(Array.isArray(data)?data:[]).slice(-CHART_CANDLE_LIMIT);
  ctx.font='11px Segoe UI';
  if(!a.length){ctx.fillStyle='#91a0b8';ctx.fillText('暂无 M1 数据',20,30);return;}
  const min=Math.min(...a.map(x=>Number(x.low))),max=Math.max(...a.map(x=>Number(x.high)));
  const margin=Math.max((max-min)*0.05,0.01),topPrice=max+margin,bottomPrice=min-margin,span=topPrice-bottomPrice;
  const pad={l:12,r:62,t:14,b:30},cw=w-pad.l-pad.r,ch=h-pad.t-pad.b;
  if(cw<=0||ch<=0)return;
  const priceY=v=>pad.t+(topPrice-v)/span*ch;
  ctx.strokeStyle='#24344d';ctx.fillStyle='#91a0b8';
  for(let i=0;i<=4;i++){
    const y=pad.t+ch*i/4;
    ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();
    ctx.fillText((topPrice-span*i/4).toFixed(2),w-pad.r+6,y+4);
  }
  const slot=cw/a.length,body=Math.max(1,Math.min(9,slot*.62));
  a.forEach((x,i)=>{
    const op=Number(x.open),cl=Number(x.close),hi=Number(x.high),lo=Number(x.low);
    const col=cl>=op?'#21c58e':'#ff6678',cx=pad.l+(i+0.5)*slot;
    ctx.strokeStyle=col;ctx.fillStyle=col;
    ctx.beginPath();ctx.moveTo(cx,priceY(hi));ctx.lineTo(cx,priceY(lo));ctx.stroke();
    ctx.fillRect(cx-body/2,priceY(Math.max(op,cl)),body,Math.max(1,Math.abs(priceY(op)-priceY(cl))));
  });
  // 横轴与提示框都按 UTC 展示，不随浏览器所在时区改变。
  const tickIndices=[0,Math.floor((a.length-1)/2),a.length-1];
  ctx.fillStyle='#91a0b8';
  [...new Set(tickIndices)].forEach((index,position)=>{
    const text=utcTime(a[index].time_utc||a[index].time).slice(11,16)+' UTC';
    ctx.textAlign=position===0?'left':position===tickIndices.length-1?'right':'center';
    const x=position===0?pad.l:position===tickIndices.length-1?w-pad.r:pad.l+(index+0.5)*slot;
    ctx.fillText(text,x,h-8);
  });
  ctx.textAlign='left';
  if(!chartPointer)return;
  const px=chartPointer.x-rect.left,py=chartPointer.y-rect.top;
  if(px<pad.l||px>=w-pad.r||py<pad.t||py>h-pad.b)return;
  const index=Math.min(a.length-1,Math.floor((px-pad.l)/slot)),candle=a[index],cx=pad.l+(index+0.5)*slot;
  ctx.save();ctx.strokeStyle='#91a0b899';ctx.setLineDash([4,4]);
  ctx.beginPath();ctx.moveTo(cx,pad.t);ctx.lineTo(cx,h-pad.b);ctx.moveTo(pad.l,py);ctx.lineTo(w-pad.r,py);ctx.stroke();ctx.restore();
  $('chartTooltipTime').textContent=utcTime(candle.time_utc||candle.time);
  [['hoverOpen','open',2],['hoverHigh','high',2],['hoverLow','low',2],['hoverClose','close',2],['hoverVolume','tick_volume',0]].forEach(([id,key,digits])=>{$(id).textContent=fmt(candle[key],digits);});
  $('hoverClose').className=Number(candle.close)>=Number(candle.open)?'up':'down';
  tooltip.hidden=false;
  const tw=tooltip.offsetWidth,th=tooltip.offsetHeight;
  const left=px+16+tw<=w-8?px+16:px-tw-16;
  const top=py+16+th<=h-8?py+16:py-th-16;
  tooltip.style.left=Math.max(8,Math.min(left,w-tw-8))+'px';
  tooltip.style.top=Math.max(8,Math.min(top,h-th-8))+'px';
}
function updateCandles(data){
  lastCandles=(Array.isArray(data)?data:[]).slice(-CHART_CANDLE_LIMIT);
  $('candleInfo').textContent='共 '+lastCandles.length+' 根（含当前形成中的 K 线）';
  const rows=document.createDocumentFragment();
  lastCandles.slice(-30).reverse().forEach(candle=>{
    const row=element('tr'),up=Number(candle.close)>=Number(candle.open);
    row.append(element('td','',utcTime(candle.time_utc||candle.time)));
    ['open','high','low','close','tick_volume','spread'].forEach(key=>{
      row.append(element('td',key==='close'?(up?'up':'down'):'',fmt(candle[key],key==='tick_volume'||key==='spread'?0:2)));
    });
    rows.append(row);
  });
  if(!lastCandles.length){const row=element('tr'),cell=element('td','muted','等待 MT5 行情…');cell.colSpan=7;row.append(cell);rows.append(row);}
  $('rows').replaceChildren(rows);
  drawChart(lastCandles);
}
$('chart').addEventListener('pointermove',event=>{chartPointer={x:event.clientX,y:event.clientY};drawChart(lastCandles);});
function clearChartPointer(){chartPointer=null;drawChart(lastCandles);}
$('chart').addEventListener('pointerleave',clearChartPointer);
$('chart').addEventListener('pointercancel',clearChartPointer);
window.addEventListener('scroll',clearChartPointer,{passive:true});
let refreshInProgress=false;
async function refreshNow(){
  if(refreshInProgress)return;
  refreshInProgress=true;
  try{
    const s=await api('/api/snapshot?limit='+CHART_CANDLE_LIMIT);
    $('conn').textContent='在线';$('conn').style.color='#21c58e';
    $('headSub').textContent=(s.symbol||'MT5')+' · '+(s.timeframe||'M1')+' · 只读实时数据';
    $('symbol').textContent=s.symbol||'--';$('marketUpdated').textContent='行情更新：'+(s.market_updated_at||'--');
    $('error').textContent=s.error?'MT5 状态：'+s.error:'';
    updateOutput(s.output);updateCandles(s.candles||[]);
  }catch(e){
    $('conn').textContent='连接异常';$('conn').style.color='#ff7482';$('error').textContent=e.message;
  }finally{refreshInProgress=false;}
}
document.addEventListener('pointerdown',()=>{if(!soundEnabled)void enableActiveSound();});
document.addEventListener('keydown',()=>{if(!soundEnabled)void enableActiveSound();});
void enableActiveSound();
refreshNow();setInterval(refreshNow,3000);window.addEventListener('resize',clearChartPointer);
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
            limit = int(query.get("limit", [str(WEB_MAX_CANDLES)])[0])
        except (TypeError, ValueError):
            limit = WEB_MAX_CANDLES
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
    ap.add_argument("--web-host", default="127.0.0.1", help="Web 监听地址，默认仅监听本机")
    ap.add_argument("--web-port", type=int, default=3000, help="Web 端口，默认 3000（Cloudflare 指向此端口）")
    a = ap.parse_args()

    if a.interval < 1:
        ap.error("--interval 必须大于等于 1")
    if not (1 <= a.web_port <= 65535):
        ap.error("--web-port 必须在 1-65535 之间")
    if a.once and a.web:
        ap.error("--once 不能与 --web 同时使用")

    password = WEB_PASSWORD
    if a.web and (not isinstance(password, str) or len(password) < 12):
        ap.error("WEB_PASSWORD 必须设置至少 12 位，请修改脚本顶部的 WEB_PASSWORD 常量")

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
            print("登录后可访问只读接口：/api/output  /api/candles?limit=120  /api/snapshot?limit=120")
            print("Cloudflare 请在另一个终端手动启动，Public Hostname Service 指向 http://127.0.0.1:3000")
            print("=" * 68 + "\n", flush=True)

        last_key = None
        last_state = None
        last_res = None
        seq = 0
        fails = 0
        history_restored = False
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
                    if not history_restored:
                        restored = restore_active_streaks(LOG_DIR, a.symbol, a.th, res["bar_time"])
                        history_restored = True
                        if restored:
                            emit(f"[{hhmmss()}] 已读取 {restored} 条历史输出，恢复连续 ACTIVE 计数")
                    now = datetime.now().astimezone()
                    if publish_output(res, a.th, seq + 1, a.symbol, now=now):
                        seq += 1
                        emit(render(res, a.th, feed.name, seq, now=now))
                        with _WEB_LOCK:
                            output = _WEB_STATE["output"]
                        log_model_output(output)
                        last_res = res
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
