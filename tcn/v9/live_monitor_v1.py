r"""
live_monitor.py —— TCN V9 波动率/活跃度实时监控（交易辅助，不产生方向信号）

支持三种数据源：
  1) mt5        （默认）读本地 MT5 终端，数据质量最好，且与训练数据同源
  2) twelvedata 走网络 API，需要免费 apikey（800 次/天，建议 --interval 120）
  3) oanda      走网络 API，需要 OANDA 模拟账户 token（无额度限制，可用 --interval 30）

用法（在 D:\Code\MQL5\tcn\v9 下）：
  ..\.venv\Scripts\python.exe live_monitor.py                              # MT5，每根 M1 输出
  ..\.venv\Scripts\python.exe live_monitor.py --source twelvedata --apikey KEY
  ..\.venv\Scripts\python.exe live_monitor.py --source oanda --token TOKEN
  ..\.venv\Scripts\python.exe live_monitor.py --once                       # 只输出一次
  ..\.venv\Scripts\python.exe live_monitor.py --th 0.65 --proxy http://127.0.0.1:10808

密钥也可以通过环境变量提供，避免写进命令行历史：
  set TWELVEDATA_API_KEY=xxxx
  set OANDA_API_TOKEN=xxxx

输出含义：
  active_prob  ← 未来 120 根 M1（2 小时）出现「单边波幅 ≥ 8.5×ATR(60)」的概率
  vol_mult     ← 未来 2 小时波动率相对过去 1 小时的倍数（标准差之比）
  预计波幅     ← 若判定活跃，未来 2 小时至少可能的单边美元波幅

时间信息（每条面板都带，方便回看/多窗口对照）：
  输出时刻     ← 本机时间（含 UTC 偏移）+ UTC 时间，即这条记录的计算时刻
  K线时间      ← 参与计算的那根已收盘 M1 的开盘时间
  距今         ← K 线收盘到现在过了多久；会自动识别「数据源时区与本机不同」的整小时偏移，
                 只报告真实延迟。超过 300 秒会标 ⚠ 明显滞后
  等待时的单行状态栏会原地刷新（\r 覆盖），显示当前时间与最新概率，不会刷屏；
  该状态栏只在交互终端里启用，输出重定向到文件/管道时自动关闭（--no-heartbeat 可强制关）

日志：
  所有正式输出（启动信息、面板、告警、状态切换）同时写入 log/MM-DD.log（本地时间月-日），
  文件为 UTF-8 纯文本（自动去除终端颜色转义码），跨天自动切换到新文件。
"""
import argparse
import logging
import os
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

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
SERVER_TZ = ZoneInfo("UTC")              # 训练数据的时间戳是 UTC（已用收益率互相关验证：lag=0）
DEFAULT_INTERVAL = {"mt5": 5, "twelvedata": 120, "oanda": 30}
WEB_SYMBOL = {"twelvedata": "XAU/USD", "oanda": "XAU_USD"}
DEFAULT_PROXY = "http://127.0.0.1:10808"     # 本机代理；不需要时传 --proxy "" 关闭
LOG_DIR = BASE / "logs"                   # 日志目录：log/MM-DD.log（本地时间）

# ── OANDA 模拟账户 token ──
# 优先级：命令行 --token > 环境变量 OANDA_API_TOKEN > 同目录 oanda_token.txt > 下面的内置默认值
# ⚠ 内置默认值属于敏感凭据：分享本脚本或上传仓库前，请把这行清空、改用 token 文件或环境变量
FALLBACK_OANDA_TOKEN = "c76a3cba689972c060cb580bbfc39f1e-1741819f4c997a695f3dbf9f9ef2cd18"
_TOKEN_FILE = BASE / "oanda_token.txt"


def _default_oanda_token():
    env = os.environ.get("OANDA_API_TOKEN")
    if env:
        return env.strip()
    if _TOKEN_FILE.exists():
        txt = _TOKEN_FILE.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return FALLBACK_OANDA_TOKEN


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
        df["time"] = pd.to_datetime(df["time"], unit="s")   # MT5 已经是服务器时间
        return df[["time", "open", "high", "low", "close"]]

    def close(self):
        try:
            self.mt5.shutdown()
        except Exception:
            pass


class TwelveDataFeed:
    name = "TwelveData"

    def __init__(self, symbol, apikey, proxy):
        import requests
        self.requests = requests
        self.symbol = symbol
        self.key = apikey
        self.proxies = {"http": proxy, "https": proxy} if proxy else None
        self.desc = f"symbol {symbol} | 免费额度 800 次/天（建议 --interval 120）"

    def fetch(self, n):
        url = "https://api.twelvedata.com/time_series"
        params = {"symbol": self.symbol, "interval": "1min", "outputsize": min(n, 5000),
                  "timezone": "UTC", "apikey": self.key}
        r = self.requests.get(url, params=params, proxies=self.proxies, timeout=25)
        try:
            j = r.json()
        except Exception:
            raise RuntimeError(f"TwelveData 返回非 JSON（HTTP {r.status_code}）: {r.text[:120]}")
        if j.get("status") == "error" or "values" not in j:
            raise RuntimeError(f"TwelveData 错误: {j.get('message', r.text[:120])}")
        df = pd.DataFrame(j["values"])
        if df.empty:
            raise RuntimeError("TwelveData 返回空数据")
        df["time"] = (pd.to_datetime(df["datetime"], utc=True)
                      .dt.tz_convert(SERVER_TZ).dt.tz_localize(None))
        for c in ("open", "high", "low", "close"):
            df[c] = df[c].astype(float)
        return (df[["time", "open", "high", "low", "close"]]
                .sort_values("time").drop_duplicates("time").reset_index(drop=True))

    def close(self):
        pass


class OandaFeed:
    name = "OANDA"

    def __init__(self, symbol, token, proxy):
        import requests
        self.requests = requests
        self.symbol = symbol
        self.token = token
        self.proxies = {"http": proxy, "https": proxy} if proxy else None
        self.desc = f"instrument {symbol} | 无额度限制（建议 --interval 30）"

    def fetch(self, n):
        url = f"https://api-fxpractice.oanda.com/v3/instruments/{self.symbol}/candles"
        headers = {"Authorization": f"Bearer {self.token}"}
        params = {"granularity": "M1", "count": min(n, 5000), "price": "M"}
        r = self.requests.get(url, headers=headers, params=params,
                              proxies=self.proxies, timeout=25)
        if r.status_code != 200:
            raise RuntimeError(f"OANDA HTTP {r.status_code}: {r.text[:150]}")
        rows = []
        for c in r.json().get("candles", []):
            if not c.get("complete", True):
                continue
            m = c["mid"]
            rows.append((pd.Timestamp(c["time"]).tz_convert(SERVER_TZ).tz_localize(None),
                         float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"])))
        if not rows:
            raise RuntimeError("OANDA 返回空数据")
        return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])

    def close(self):
        pass


def build_feed(args):
    if args.source == "mt5":
        return Mt5Feed(args.symbol)
    if args.source == "twelvedata":
        key = args.apikey or os.environ.get("TWELVEDATA_API_KEY")
        if not key:
            raise SystemExit("TwelveData 需要 apikey：--apikey KEY 或设置环境变量 TWELVEDATA_API_KEY\n"
                             "免费申请：https://twelvedata.com/pricing")
        return TwelveDataFeed(WEB_SYMBOL["twelvedata"], key, args.proxy)
    if args.source == "oanda":
        tok = args.token or _default_oanda_token()
        if not tok:
            raise SystemExit("OANDA 需要 token：--token TOKEN、环境变量 OANDA_API_TOKEN，"
                             "或在脚本目录放 oanda_token.txt")
        return OandaFeed(WEB_SYMBOL["oanda"], tok, args.proxy)
    raise SystemExit(f"未知数据源 {args.source}")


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


# ────────────────────────────── 主流程 ──────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["mt5", "twelvedata", "oanda"], default="mt5")
    ap.add_argument("--symbol", default="XAUUSDm", help="MT5 品种名（web 源自动映射）")
    ap.add_argument("--apikey", default=None, help="TwelveData apikey")
    ap.add_argument("--token", default=None, help="OANDA API token")
    ap.add_argument("--proxy", default=DEFAULT_PROXY, help="HTTP 代理；传空字符串可禁用")
    ap.add_argument("--th", type=float, default=0.55, help="活跃判定阈值")
    ap.add_argument("--interval", type=int, default=None, help="检查间隔秒数（按数据源自动取值）")
    ap.add_argument("--once", action="store_true", help="只输出一次后退出")
    ap.add_argument("--no-heartbeat", action="store_true",
                    help="等待新 K 线时不显示单行状态栏（默认显示，含当前时间）")
    a = ap.parse_args()

    setup_logging()                          # 尽早配置，确保后续所有输出都进日志

    if a.interval is None:
        a.interval = DEFAULT_INTERVAL[a.source]

    if not MODEL.exists():
        raise SystemExit(f"缺少模型 {MODEL}，请先运行 export_mt5_v9.py")
    if not SCALER.exists():
        raise SystemExit(f"缺少 scaler {SCALER}")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    scaler = load_scalers(SCALER)

    feed = build_feed(a)
    emit(f"[{hhmmss()}] 启动，本机时间 {clock_str()}")
    emit(f"[{hhmmss()}] 数据源 {feed.name} | {feed.desc}")
    emit(f"[{hhmmss()}] 模型 {MODEL.name} | 阈值 {a.th:.2f} | 间隔 {a.interval}s | "
         f"{'单次模式' if a.once else '持续监控中，Ctrl+C 退出'}")
    log_name = datetime.now().strftime("%m-%d.log")          # 先算文件名，避免 f-string 格式说明符歧义
    emit(f"[{hhmmss()}] 日志文件 {LOG_DIR / log_name}\n")

    last_key = None
    last_state = None
    last_res = None
    seq = 0
    fails = 0
    try:
        while True:
            try:
                df = feed.fetch(WARMUP_BARS)
                fails = 0
            except Exception as e:
                fails += 1
                emit(f"[{hhmmss()}] ⚠ 取数失败（第 {fails} 次）：{e}")
                if fails >= 5:
                    raise SystemExit(f"[{hhmmss()}] 连续失败 5 次，停止。请检查网络/代理/密钥。")
                time.sleep(max(a.interval, 10))
                continue

            key = df["time"].iloc[-1]
            if a.once or key != last_key:
                last_key = key
                try:
                    res = predict(df, sess, scaler)
                except Exception as e:
                    emit(f"[{hhmmss()}] ⚠ 计算失败：{e}")
                    res = None
                if res is None:
                    emit(f"[{hhmmss()}] ⚠ 数据不足或含 NaN（需要约 1600 根以上 M1），跳过")
                else:
                    seq += 1
                    emit(render(res, a.th, feed.name, seq))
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
        feed.close()


if __name__ == "__main__":
    main()
