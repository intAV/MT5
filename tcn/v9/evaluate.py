"""V9 波动率/活跃度评估：温度校准 → 基线对比（当前波动率 + 日内时段线性基线）→ 分位数单调性 → 过滤门槛分析。
python evaluate.py --tag vol
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
from common import (auc, bce_loss, brier_score, fit_temperature_binary, pr_auc,
                    predict_outputs, r2_score, sigmoid, spearman_corr, to_tensors)
from dataset import load_scalers, prepare
from device import get_device
from model import TCNv9

BASELINE_COLS = [
    "atr_pct", "volatility_10", "volatility_30", "volatility_96", "volatility_360",
    "vol_regime", "atr_regime", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def load_models(tag, device):
    paths = sorted(config.MODEL_DIR.glob(f"tcn_v9_{tag}_seed*.pt"))
    if not paths:
        raise FileNotFoundError(f"{config.MODEL_DIR} 下没有 tcn_v9_{tag}_seed*.pt，请先训练。")
    models = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        m = TCNv9(ck["n_features"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
        print(f"加载 {p.name} | epoch {ck['epoch']} | val BCE {ck['val_bce']:.4f} | ACTIVE-AUC {ck['val_auc']:.4f} | vol ρ {ck['val_vol_spearman']:.4f}")
    return models, [p.name for p in paths]


def fit_linear_baselines(fr, tr_idx, va_idx, te_idx):
    """在训练集上拟合“当前波动率 + 日内时段”线性基线（无 sklearn 依赖），用于检验 TCN 是否学到额外结构。"""
    X_raw = fr[BASELINE_COLS].to_numpy(np.float64)
    mu = np.nanmean(X_raw[tr_idx], axis=0)
    sd = np.nanstd(X_raw[tr_idx], axis=0)
    sd[sd < 1e-12] = 1.0
    X = np.clip((X_raw - mu) / sd, -8.0, 8.0)
    X = np.nan_to_num(X, nan=0.0)

    y = fr["label"].to_numpy(np.float64)
    vt = fr["vol_target"].to_numpy(np.float64)

    # Ridge 闭式解拟合 log_vol_ratio
    Xtr_b = np.column_stack([X[tr_idx], np.ones(len(tr_idx))])
    reg = 1e-2 * np.eye(Xtr_b.shape[1])
    reg[-1, -1] = 0.0
    w_vol = np.linalg.solve(Xtr_b.T @ Xtr_b + reg, Xtr_b.T @ vt[tr_idx])

    # L-BFGS / Adam 拟合逻辑回归预测 ACTIVE（按每10步采样即可稳定收敛）
    sub = tr_idx[::5]
    xt = torch.tensor(X[sub], dtype=torch.float32)
    yt = torch.tensor(y[sub], dtype=torch.float32)
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(xt).squeeze(-1), yt) + 1e-3 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    res = {}
    with torch.no_grad():
        for nm, ix in [("val", va_idx), ("test", te_idx)]:
            xi = torch.tensor(X[ix], dtype=torch.float32)
            p_cls = torch.sigmoid(lin(xi).squeeze(-1)).numpy()
            Xi_b = np.column_stack([X[ix], np.ones(len(ix))])
            p_vol = Xi_b @ w_vol
            res[nm] = (p_cls, p_vol)
    return res


def eval_split(y, vt, fut_rv, cur_rv, p_act, vol_pred, prior_p):
    # 由预测的 log(fut_rv/cur_rv) 还原绝对波动率预测 pred_fut_rv = cur_rv * exp(vol_pred)
    pred_fut_rv = cur_rv * np.exp(np.clip(vol_pred, -config.AUX_CLIP, config.AUX_CLIP))
    return {
        "bce": bce_loss(p_act, y),
        "prior_bce": bce_loss(np.full(len(y), prior_p), y),
        "brier": brier_score(p_act, y),
        "active_auc": auc(p_act, y),
        "pr_auc": pr_auc(p_act, y),
        "ratio_r2": r2_score(vt, vol_pred),
        "ratio_spearman": spearman_corr(vt, vol_pred),
        "rv_log_r2": r2_score(np.log(fut_rv + 1e-12), np.log(pred_fut_rv + 1e-12)),
        "rv_spearman": spearman_corr(fut_rv, pred_fut_rv),
    }


def quintile_table(fr, ix, p_act, vol_pred):
    sub = pd.DataFrame({
        "p_act": p_act,
        "vol_mult": np.exp(np.clip(vol_pred, -config.AUX_CLIP, config.AUX_CLIP)),
        "actual_active": fr["label"].to_numpy()[ix],
        "actual_exc_atr": fr["fut_exc_atr"].to_numpy()[ix],
        "actual_rng_atr": fr["fut_rng_atr"].to_numpy()[ix],
        "actual_rv_ratio": np.exp(fr["vol_target"].to_numpy()[ix]),
    })
    sub["q"] = pd.qcut(sub["p_act"].rank(method="first"), 5, labels=["Q1(最安静)", "Q2", "Q3", "Q4", "Q5(最活跃)"])
    g = sub.groupby("q", observed=True).agg(
        样本数=("p_act", "size"),
        预测活跃概率=("p_act", "mean"),
        实际活跃比例=("actual_active", "mean"),
        实际波幅均值_ATR=("actual_exc_atr", "mean"),
        实际波幅中位_ATR=("actual_exc_atr", "median"),
        实际总振幅中位_ATR=("actual_rng_atr", "median"),
        预测波动倍率=("vol_mult", "median"),
        实际波动倍率=("actual_rv_ratio", "median"),
    ).reset_index()
    return g


def gate_scan(fr, ix, p_act):
    act = fr["label"].to_numpy()[ix]
    exc = fr["fut_exc_atr"].to_numpy()[ix]
    rows = []
    for th in config.ACTIVE_THRESHOLDS:
        m = p_act >= th
        if m.sum() == 0 or (~m).sum() == 0:
            continue
        rows.append({
            "threshold": th,
            "pass_share": float(m.mean()),
            "pass_active_rate": float(act[m].mean()),
            "drop_active_rate": float(act[~m].mean()),
            "pass_med_exc_ATR": float(np.median(exc[m])),
            "drop_med_exc_ATR": float(np.median(exc[~m])),
            "lift_ATR": float(np.median(exc[m]) - np.median(exc[~m])),
        })
    return pd.DataFrame(rows)


def main(tag="vol3"):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    prep = prepare(load_scalers(config.MODEL_DIR / "scalers_v9.json"))
    fr = prep.frame
    lab = fr["label"].to_numpy()
    vt = fr["vol_target"].to_numpy()
    fut_rv = fr["fut_rv"].to_numpy()
    cur_rv = fr["cur_rv"].to_numpy()

    models, names = load_models(tag, device)
    T_dev = to_tensors(prep, device)
    it_tr, iv, it = prep.idx["train"], prep.idx["val"], prep.idx["test"]
    prior_p = float(lab[it_tr].mean())

    lv, vpv = predict_outputs(models, T_dev, iv)
    lt, vpt = predict_outputs(models, T_dev, it)
    Temp, _ = fit_temperature_binary(lv, lab[iv])
    pv, pt = sigmoid(lv / Temp), sigmoid(lt / Temp)
    print(f"\n[{tag}] 纯波动率/活跃度预测器 | 集成 {len(models)} 个模型 | 校准温度 T = {Temp:.3f}")

    # ---- 基线对比：ATR + 日内时段线性基线 ----
    base_lin = fit_linear_baselines(fr, it_tr, iv, it)
    comp_rows = []
    for nm, ix, pa, vp in [("2025 验证", iv, pv, vpv), ("2026 测试", it, pt, vpt)]:
        m_tcn = eval_split(lab[ix], vt[ix], fut_rv[ix], cur_rv[ix], pa, vp, prior_p)
        b_cls, b_vol = base_lin["val" if nm.startswith("2025") else "test"]
        m_lin = eval_split(lab[ix], vt[ix], fut_rv[ix], cur_rv[ix], b_cls, b_vol, prior_p)
        m_atr_auc = auc(fr["atr_pct"].to_numpy()[ix], lab[ix])
        m_cur_rv_sp = spearman_corr(fut_rv[ix], cur_rv[ix])
        comp_rows.append({"数据集": nm, "模型": "TCN_V9", **m_tcn})
        comp_rows.append({"数据集": nm, "模型": "线性基线(波动+时段)", **m_lin})
        print(f"\n=== {nm} 对比 ===")
        print(f"  仅当前ATR(60)排序 AUC: {m_atr_auc:.4f} | 仅当前cur_rv对fut_rv秩相关: {m_cur_rv_sp:.4f}")
        print(f"  线性基线(波动+时段): BCE {m_lin['bce']:.4f} | ACTIVE-AUC {m_lin['active_auc']:.4f} | vol_ratio ρ {m_lin['ratio_spearman']:.4f} | rv_log R2 {m_lin['rv_log_r2']:.4f}")
        print(f"  TCN V9 集成模型    : BCE {m_tcn['bce']:.4f} | ACTIVE-AUC {m_tcn['active_auc']:.4f} | vol_ratio ρ {m_tcn['ratio_spearman']:.4f} | rv_log R2 {m_tcn['rv_log_r2']:.4f}")

    qv = quintile_table(fr, iv, pv, vpv)
    qt = quintile_table(fr, it, pt, vpt)
    print("\n=== 2025 验证集五分位校准（检查单调区分力）===")
    print(qv.round(4).to_string(index=False))
    print("\n=== 2026 测试集五分位校准（样本外验证）===")
    print(qt.round(4).to_string(index=False))

    gv = gate_scan(fr, iv, pv)
    gt = gate_scan(fr, it, pt)
    print("\n=== 2025 过滤阈值对比（放行区 vs 拦截区）===")
    print(gv.round(4).to_string(index=False))
    print("\n=== 2026 过滤阈值对比（样本外检验）===")
    print(gt.round(4).to_string(index=False))

    qv.to_csv(config.OUTPUT_DIR / f"val_quintiles_v9_{tag}.csv", index=False)
    qt.to_csv(config.OUTPUT_DIR / f"test_quintiles_v9_{tag}.csv", index=False)
    gv.to_csv(config.OUTPUT_DIR / f"val_gate_scan_v9_{tag}.csv", index=False)
    gt.to_csv(config.OUTPUT_DIR / f"test_gate_scan_v9_{tag}.csv", index=False)

    for nm, ix, pa, vp in [("val", iv, pv, vpv), ("test", it, pt, vpt)]:
        o = fr.iloc[ix][["time", "open", "close", "atr_price", "cur_rv", "label", "vol_target", "fut_exc_atr", "fut_rv"]].copy()
        o["active_prob"] = pa
        o["vol_mult"] = np.exp(np.clip(vp, -config.AUX_CLIP, config.AUX_CLIP))
        o.to_csv(config.OUTPUT_DIR / f"{nm}_predictions_v9_{tag}.csv", index=False)

    summ = {
        "version": config.VERSION,
        "tag": tag,
        "models": names,
        "temperature": Temp,
        "active_atr": config.ACTIVE_ATR,
        "horizon": config.HORIZON,
        "comparison": comp_rows,
        "val_quintiles": qv.to_dict("records"),
        "test_quintiles": qt.to_dict("records"),
    }
    (config.OUTPUT_DIR / f"eval_summary_v9_{tag}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已保存 {config.OUTPUT_DIR / ('eval_summary_v9_' + tag + '.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vol3")
    main(ap.parse_args().tag)
