from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "build"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

TRAIN_YEARS = [2020, 2021, 2022, 2023, 2024]
VAL_YEARS = [2025]
TEST_YEARS = [2026]

SEQUENCE_LENGTH = 64
LOOKAHEAD = 4  # Decision at close[t], entry at open[t+1], exit at open[t+1+H].
ATR_PERIOD = 14
ATR_MULTIPLIER = 0.6  # 保持 V3 标签定义，不凭空改变交易目标。
ASSUMED_ROUND_TRIP_COST_RETURN = 0.0  # 必须核实真实成本后再修改。

NUM_CLASSES = 3
CHANNELS = [32, 64, 64]  # 保留纯 TCN 主体及参数形状。
KERNEL_SIZE = 3
DROPOUT = 0.25            # 加强正则化；不改变网络类型。
BATCH_SIZE = 64
EPOCHS = 150
PATIENCE = 12             # Macro F1 连续无改善的早停轮数。
MIN_F1_IMPROVEMENT = 0.0001
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.02
SEED = 42
NUM_WORKERS = 0
CONFIDENCE_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60]

DEVICE = "cuda:0"
REQUIRE_CUDA = True
PIN_MEMORY = True
CUDNN_BENCHMARK = False
# V4 默认采用验证集 Macro F1 最佳检查点；可在 predict.py 命令行覆盖。
PREDICT_CHECKPOINT = "best_macro_f1_model.pt"
