"""V9 波动率/活跃度预测共用工具（无 sklearn 依赖）。"""
import numpy as np
import pandas as pd
import torch

import config


def to_tensors(prep, device):
    return {"Xg": torch.as_tensor(prep.Xg, device=device)}


def make_batch(T, rows, L=None):
    L = L or config.SEQUENCE_LENGTH
    offs = torch.arange(-L + 1, 1, device=rows.device)
    win = rows[:, None] + offs[None, :]
    return T["Xg"][win]


@torch.no_grad()
def predict_outputs(models, T, idx, batch=None):
    batch = batch or config.EVAL_BATCH_SIZE
    for m in models:
        m.eval()
    dev = T["Xg"].device
    lg_out, vp_out = [], []
    for s in range(0, len(idx), batch):
        rows = torch.as_tensor(idx[s:s + batch], device=dev, dtype=torch.long)
        xg = make_batch(T, rows)
        outs = [m(xg) for m in models]
        lg = torch.stack([o[0] for o in outs], 0).mean(0)
        vp = torch.stack([o[1] for o in outs], 0).mean(0)
        lg_out.append(lg.float().cpu().numpy())
        vp_out.append(vp.float().cpu().numpy())
    if not lg_out:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    return np.concatenate(lg_out, 0), np.concatenate(vp_out, 0)


def sigmoid(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(probs, y):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(probs, y):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def auc(score, y01):
    y01 = np.asarray(y01).astype(int)
    n1 = int(y01.sum())
    n0 = len(y01) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[y01 == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc(score, y01):
    y01 = np.asarray(y01).astype(int)
    n1 = int(y01.sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score), kind="mergesort")
    y_sorted = y01[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / n1)


def spearman_corr(y_true, y_pred):
    a = pd.Series(y_true).rank().to_numpy()
    b = pd.Series(y_pred).rank().to_numpy()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


def r2_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")


def fit_temperature_binary(logits, y):
    grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 300))
    losses = [bce_loss(sigmoid(logits / t), y) for t in grid]
    i = int(np.argmin(losses))
    return float(grid[i]), float(losses[i])
