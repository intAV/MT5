"""XAUUSDm M1 TCN V9（纯波动率/活跃度预测器）：不猜涨跌方向，只预测未来波动爆发概率与波动率倍率。

数据源：D:/Code/MQL5/data/build/bk/XAUUSDm_{year}_M1.csv
  - 2020~2025 来自 HistData（tick_volume/spread 全 0）
  - 2026 来自 Dukascopy（有 tick_volume，spread 全 0）
  - 彻底移除成交量与点差特征，仅使用 66 维纯 OHLC + 时间因果特征。

双预测目标（未来 HORIZON=120 根 M1 = 2 小时）：
  1) 活跃度分类（active_prob）：未来 120 根内最大单边波幅 >= ACTIVE_ATR * ATR(60)（8.5 * ATR 约 50% 占比）；
  2) 波动率倍率回归（vol_mult）：预测 log(future_rv / cur_rv)，输出 exp(vol_pred) 表示未来 2h 相对当前 1h 波动率倍数。
"""
from pathlib import Path

VERSION = "V9_VOL"

BASE_DIR = Path(__file__).resolve().parent          # D:/Code/MQL5/tcn/v9
PROJECT_DIR = BASE_DIR.parent.parent                # D:/Code/MQL5
DATA_DIR = PROJECT_DIR / "data" / "build" / "bk"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
SYMBOL_FILE_PATTERN = "XAUUSDm_{year}_M1.csv"

# ---------------- 时间切分 ----------------
TRAIN_YEARS = [2020, 2021, 2022, 2023, 2024]
VAL_YEARS = [2025]
TEST_YEARS = [2026]

# ---------------- 波动率/活跃度目标 ----------------
BAR_SECONDS = 60
SEQUENCE_LENGTH = 128        # 128 根 M1 序列窗口
HORIZON = 120                # 预测未来 120 根 M1（2 小时）波动状态
ATR_PERIOD = 60              # 1 小时基准 ATR
RV_WINDOW = 60               # 1 小时当前已实现波动率窗口
ACTIVE_ATR = 8.5             # 未来单边最大波幅 >= 8.5 * ATR(60) 判为 ACTIVE（2020-2026 约 49%~51% 均衡）
AUX_CLIP = 3.0               # log(future_rv / cur_rv) 裁剪范围
VOL_LOSS_WEIGHT = 0.50       # 双任务损失权重：BCE + 0.5 * SmoothL1

# ---------------- 网络 ----------------
KERNEL_SIZE = 3
DILATIONS = [1, 2, 4, 8, 16]      # 感受野 125
GOLD_HIDDEN = 48
HEAD_HIDDEN = 64
DROPOUT = 0.40
INPUT_FEATURE_DROPOUT = 0.15
FEATURE_CLIP = 8.0

# ---------------- 训练 ----------------
SEEDS = [42, 1234, 2024]
SAMPLES_PER_EPOCH = 500000        # 每轮从 172 万高重叠样本中随机抽取 50 万条去重叠（覆盖 29%，轮间可比性优于 35 万）
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 2048
EPOCHS = 25                       # 与实测早停点对齐：让余弦退火在早停前降到接近 0，给回归头低 lr 精调窗口
WARMUP_EPOCHS = 5                 # 占 20% 步数
PATIENCE = 12
LEARNING_RATE = 2e-4              # 回到第一版：1.5e-4 实测导致 BCE 变差且 R2 退化（输出幅度收缩）
WEIGHT_DECAY = 1.5e-2             # 原 3e-2 过强，压制回归输出幅度；减半以解除 under-dispersion
LABEL_SMOOTHING = 0.03
EMA_DECAY = 0.995
NOISE_STD = 0.08
GRAD_CLIP = 1.0
SCORE_R2_WEIGHT = 0.20            # 选模综合分 = BCE - 0.2×R2（越小越好），避免只看 BCE 丢掉 R2 更好的轮次

DEVICE = "cuda:0"
REQUIRE_CUDA = False
CUDNN_BENCHMARK = True

# ---------------- 评估 ----------------
ACTIVE_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
