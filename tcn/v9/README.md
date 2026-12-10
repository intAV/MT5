# XAUUSDm M1 TCN V9 —— 纯波动率 / 活跃度预测器

基于 `D:\Code\MQL5\data\build\bk` 的 M1 纯价格数据（无成交量、无点差输入），不再预测涨跌方向，专注于预测未来 2 小时（120 根 M1）的**市场活跃度（大波幅爆发概率）**与**已实现波动率倍率**。

## 预测目标（未来 HORIZON = 120 根 M1）
1. **活跃度分类（`active_prob`）**：未来 120 根内单边最大偏离 `max(max_high - open[t+1], open[t+1] - min_low) >= 8.5 × ATR(60)` 记为 `1 (ACTIVE)`，否则为 `0 (QUIET)`（2020–2026 各年正样本稳定在 49%~51%）。
2. **波动率倍率回归（`vol_mult`）**：预测 `log(future_rv / cur_rv)`，输出 `exp(vol_pred)` 表示未来 2 小时 M1 已实现波动率相对过去 1 小时的放大/缩小倍数。

## 运行（PowerShell）
```powershell
cd D:\Code\MQL5\tcn\v9
..\.venv\Scripts\python.exe run.py --mode check                       # 自检：M1 数据、66 维特征、目标分布、CUDA
..\.venv\Scripts\python.exe run.py --mode all --seeds 42              # 单种子快速训练 + 评估（约 25~40 分钟）
..\.venv\Scripts\python.exe run.py --mode all                         # 完整 3 种子集成训练 + 2025/2026 基线对比评估（约 80~120 分钟）
..\.venv\Scripts\python.exe run.py --mode compare                     # 汇总对比各实验 tag
```
默认实验 tag 为 `vol2`（第二版超参：每轮采样 50 万、lr 1.5e-4、warmup 5 轮、patience 12、EPOCHS 50），
产物为 `models\tcn_v9_vol2_seed*.pt` 与 `outputs\*_v9_vol2.*`，与第一版 `vol` 的产物并存，便于对比种子方差。

## MT5 导出与回测核对
```powershell
..\.venv\Scripts\python.exe export_mt5_v9.py --tag vol                # 导出 ONNX out[1,2]=[active_prob, vol_mult] 与特征 bin
..\.venv\Scripts\python.exe compare_mt5_v9.py --tag vol               # 回测后核对 MT5 与 Python 端数值一致性
```
