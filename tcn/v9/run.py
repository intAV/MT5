import argparse
import json


def compare():
    import config
    rows = []
    for p in sorted(config.OUTPUT_DIR.glob("eval_summary_v9_*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if "comparison" not in s:
            continue
        tcn_val = next((r for r in s["comparison"] if r["数据集"] == "2025 验证" and r["模型"] == "TCN_V9"), {})
        tcn_test = next((r for r in s["comparison"] if r["数据集"] == "2026 测试" and r["模型"] == "TCN_V9"), {})
        lin_test = next((r for r in s["comparison"] if r["数据集"] == "2026 测试" and "线性基线" in r["模型"]), {})
        rows.append({
            "tag": s["tag"],
            "val_BCE": tcn_val.get("bce", float("nan")),
            "val_AUC": tcn_val.get("active_auc", float("nan")),
            "val_rvR2": tcn_val.get("rv_log_r2", float("nan")),
            "test_BCE": tcn_test.get("bce", float("nan")),
            "test_AUC": tcn_test.get("active_auc", float("nan")),
            "基线_test_AUC": lin_test.get("active_auc", float("nan")),
            "test_rvR2": tcn_test.get("rv_log_r2", float("nan")),
            "test_vol_ρ": tcn_test.get("ratio_spearman", float("nan")),
        })
    if not rows:
        print("还没有波动率评估结果，先运行 --mode evaluate")
        return
    import pandas as pd
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="XAUUSDm M1 TCN V9（纯波动率/活跃度预测器）")
    ap.add_argument("--mode", choices=["check", "train", "evaluate", "compare", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default="vol3")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "check":
        import config
        import torch
        from dataset import prepare
        print("数据目录:", config.DATA_DIR)
        prepare()
        print("torch", torch.__version__, "| CUDA 可用:", torch.cuda.is_available())
        return
    if a.mode == "compare":
        compare()
        return
    if a.mode in ("train", "all"):
        from train import main as f
        f(a.seeds, a.tag, epochs=a.epochs, batch_size=a.batch_size)
    if a.mode in ("evaluate", "all"):
        from evaluate import main as f
        f(a.tag)


if __name__ == "__main__":
    main()
