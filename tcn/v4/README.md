# XAUUSDm M30 TCN V4

V4 基于 V3 双 checkpoint GPU 版本迭代。模型仍是**纯 TCN**，不含 GRU、Transformer 或 Attention；保留 40 项特征、64 根序列、4 根 bar 前瞻、next-open 标签/执行时点，以及 2020–2024 / 2025 / 2026 的时间切分。

## V4 相对 V3 的改动

1. **选模逻辑修正**：`best_model.pt` 仍保存 Val Loss 最佳模型；`best_macro_f1_model.pt` 保存 Macro F1 最佳模型。早停改为监控 Macro F1，学习率调度仍监控 Val Loss。
2. **加强正则化**：Dropout 由 0.15 提高到 0.25，Weight Decay 提高到 `5e-4`，学习率降为 `3e-4`，增加 `0.02` 标签平滑。网络类型和 TCN 通道结构不变。
3. **公平评估双模型**：`evaluate.py` 分别加载两个 checkpoint，分别输出分类指标、混淆矩阵、Brier、回测结果和预测 CSV。
4. **修正 Brier 基准**：基准概率来自训练集类别先验并写入 checkpoint，不再使用测试集类别分布构造事后基准。
5. **预测模型可选**：默认使用 Macro F1 最佳模型；也可命令行指定 Val Loss 最佳模型。
6. **预测 scaler 警告修复**：推理时传入 NumPy 数组，避免 RobustScaler 的 feature-name 警告。

## 数据和时间定义

- 训练：2020–2024；验证：2025；冻结测试：2026。
- 决策发生在当前 M30 K 线收盘后；进场价为下一根 K 线 open；持有 `LOOKAHEAD=4` 根 bar 后，在对应未来 open 平仓。
- `ATR_MULTIPLIER=0.6` 保持 V3，不因单次测试结果随意改变标签定义。
- Scaler 仅在训练数据 fit；验证和测试只 transform。
- `real_volume` 全零，不作为有效成交量；`tick_volume` 只是 tick 活跃度代理。
- spread 单位/报价侧尚未核实，不将其当成真实可执行成本。

## Windows / GTX 1060 使用

在项目根目录运行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r tcn_v3\requirements.txt
```

PyTorch 请按本机驱动和 Pascal / compute capability 6.1 支持情况单独安装。确认 CUDA 可用后：

```powershell
cd tcn_v3
python run.py --mode audit
python run.py --mode train
python run.py --mode evaluate
python run.py --mode predict
```

或执行全流程：

```powershell
python run.py --mode all
```

预测时可选模型：

```powershell
python predict.py --checkpoint best_macro_f1_model.pt
python predict.py --checkpoint best_model.pt
```

指定其它 CSV：

```powershell
python predict.py --csv ..\data\build\XAUUSDm_2026_M30.csv --checkpoint best_macro_f1_model.pt
```

## 输出文件

- `models/best_model.pt`：验证 Val Loss 最佳。
- `models/best_macro_f1_model.pt`：验证 Macro F1 最佳。
- `models/scaler.pkl`：训练集拟合的 scaler。
- `outputs/training_history.json`：逐 epoch 训练记录。
- `outputs/test_summary_v4.json`：双模型测试指标摘要。
- `outputs/test_predictions_*.csv`：逐样本概率和真实/预测标签。
- `outputs/backtest_comparison_v4.csv`：双模型各阈值回测汇总。

## 重要限制

V4 是实验流程和正则化改进版，不代表已证明预测能力或盈利能力提高。必须先训练，再比较两个 checkpoint 的 2025 验证表现；2026 只用于冻结后的样本外评估，不应反复据此调参。回测仍是 OHLC next-open 近似，默认成本为 0；在取得并核实 MT5 合约规格、历史 Bid/Ask、佣金、隔夜费和滑点前，不得把回测称为真实经纪商可执行回测，也不建议实盘使用。
