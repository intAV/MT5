import json
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (classification_report, confusion_matrix,
    balanced_accuracy_score, f1_score)
import config
from dataset import build_arrays
from model import TCNClassifier
from device import get_device


def predict_probs(model, X, device):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.tensor(X[i:i+256], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def backtest(meta, probs, pred, checkpoint_name):
    cost = config.ASSUMED_ROUND_TRIP_COST_RETURN
    report = []
    for th in config.CONFIDENCE_THRESHOLDS:
        trades, next_free = [], 0
        for i, row in meta.iterrows():
            if i < next_free:
                continue
            side, conf = int(pred[i]), float(probs[i].max())
            if side == 2 or conf < th:
                continue
            entry, exitp = float(row.entry_open), float(row.exit_open)
            if not np.isfinite(entry + exitp) or entry <= 0:
                continue
            gross = (exitp-entry)/entry if side == 0 else (entry-exitp)/entry
            net = gross - cost
            trades.append({"time": row.time, "side": "BUY" if side == 0 else "SELL",
                "confidence": conf, "entry_open": entry, "exit_open": exitp,
                "gross_return": gross, "net_return": net})
            next_free = i + config.LOOKAHEAD
        t = pd.DataFrame(trades)
        if t.empty:
            report.append({"checkpoint": checkpoint_name, "threshold": th,
                           "trades": 0, "coverage": 0.0, "win_rate": np.nan,
                           "profit_factor": np.nan, "compounded_net": np.nan})
            print(f"{checkpoint_name} threshold={th:.2f}: no trades")
            continue
        wins = t.loc[t.net_return > 0, "net_return"]
        losses = t.loc[t.net_return <= 0, "net_return"]
        pf = float(wins.sum()/abs(losses.sum())) if abs(losses.sum()) > 0 else float("inf")
        compounded = float(np.prod(1+t.net_return)-1)
        win_rate = float((t.net_return > 0).mean())
        coverage = len(t)/len(meta)
        print(f"{checkpoint_name} threshold={th:.2f} trades={len(t)} coverage={coverage:.2%} "
              f"win_rate={win_rate:.2%} PF={pf:.3f} compounded_net={compounded:.3%} "
              f"cost_assumption={cost:.6f}")
        t.to_csv(config.OUTPUT_DIR/f"{checkpoint_name}_backtest_{th:.2f}.csv", index=False)
        report.append({"checkpoint": checkpoint_name, "threshold": th,
            "trades": len(t), "coverage": coverage, "win_rate": win_rate,
            "profit_factor": pf, "compounded_net": compounded})
    return report


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    with open(config.MODEL_DIR/"scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    X, y, _, meta = build_arrays(config.TEST_YEARS, scaler=scaler)
    if len(X) == 0:
        raise RuntimeError("测试集没有可用样本")

    summary, all_backtests = {}, []
    for filename, display in [("best_model.pt", "best_val_loss"),
                              ("best_macro_f1_model.pt", "best_macro_f1")]:
        path = config.MODEL_DIR/filename
        if not path.exists():
            print(f"SKIP: checkpoint 不存在: {path}")
            continue
        ck = torch.load(path, map_location=device, weights_only=False)
        model = TCNClassifier(ck["n_features"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        probs = predict_probs(model, X, device)
        pred = probs.argmax(axis=1)
        print(f"\n========== TEST: {display} | epoch={ck.get('epoch')} | "
              f"selected_by={ck.get('checkpoint_metric')} ==========")
        print(classification_report(y, pred, labels=[0,1,2],
            target_names=["BUY", "SELL", "HOLD"], digits=4, zero_division=0))
        macro = float(f1_score(y, pred, average="macro", zero_division=0))
        bal = float(balanced_accuracy_score(y, pred))
        brier = float(np.mean(np.sum((probs-np.eye(3)[y])**2, axis=1)))
        prior = np.asarray(ck.get("train_class_prior", []), dtype=float)
        if prior.shape == (3,) and np.isfinite(prior).all():
            baseline = float(1.0-np.sum(prior**2))
        else:
            baseline = float("nan")
        print("Macro F1:", macro, "Balanced accuracy:", bal)
        print("Multiclass Brier:", brier, "train-prior baseline:", baseline)
        print("Confusion matrix:\n", confusion_matrix(y, pred, labels=[0,1,2]))
        out = meta.copy()
        out["true_label"], out["pred_label"] = y, pred
        for c, name in enumerate(["buy_prob", "sell_prob", "hold_prob"]):
            out[name] = probs[:, c]
        out.to_csv(config.OUTPUT_DIR/f"test_predictions_{display}.csv", index=False)
        summary[display] = {"checkpoint": filename, "epoch": ck.get("epoch"),
            "val_loss": ck.get("val_loss"), "val_macro_f1": ck.get("val_macro_f1"),
            "test_macro_f1": macro, "test_balanced_accuracy": bal,
            "test_brier": brier, "train_prior_brier_baseline": baseline}
        all_backtests.extend(backtest(out, probs, pred, display))

    (config.OUTPUT_DIR/"test_summary_v4.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(all_backtests).to_csv(config.OUTPUT_DIR/"backtest_comparison_v4.csv", index=False)
    print("\nNOTE: 2026 是冻结样本外测试集。不要依据 2026 结果反复调参。")
    print("NOTE: 当前回测仍是 OHLC next-open 近似；点差、手续费、滑点、隔夜费未验证。")


if __name__ == "__main__":
    main()
