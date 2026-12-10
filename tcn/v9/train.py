"""V9 训练（M1 纯波动率/活跃度预测器）
  python train.py                  # 3 个种子（42, 1234, 2024），tag=vol
  python train.py --seeds 42       # 只训练一个种子快速试跑
"""
import argparse
import copy
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import config
from common import (auc, bce_loss, brier_score, make_batch, predict_outputs, r2_score,
                    sigmoid, spearman_corr, to_tensors)
from dataset import prepare, save_scalers
from device import get_device
from model import TCNv9


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def lr_lambda_factory(total, warm):
    def f(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return f


def train_one(seed, prep, T, device, tag, epochs=None, batch_size=None):
    seed_all(seed)
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    fr = prep.frame
    lab = fr["label"].to_numpy()
    vt = fr["vol_target"].to_numpy()
    y_all = torch.as_tensor(lab.clip(min=0), device=device, dtype=torch.float32)
    vol_all = torch.as_tensor(np.nan_to_num(vt, nan=0.0), device=device, dtype=torch.float32)
    tr_idx = torch.as_tensor(prep.idx["train"], device=device, dtype=torch.long)
    va_idx = prep.idx["val"]
    yv = lab[va_idx].astype(np.float64)
    vtv = vt[va_idx]

    eps = config.LABEL_SMOOTHING
    model = TCNv9(prep.Xg.shape[1]).to(device)
    ema = EMA(model, config.EMA_DECAY)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    spe_n = len(tr_idx)
    if config.SAMPLES_PER_EPOCH and config.SAMPLES_PER_EPOCH < len(tr_idx):
        spe_n = int(config.SAMPLES_PER_EPOCH)
    spe = math.ceil(spe_n / batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(spe * epochs, spe * config.WARMUP_EPOCHS))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    print(f"\n===== [{tag}] 种子 {seed} | 波动率/活跃度 M1 | 特征 {prep.Xg.shape[1]} | 每轮样本 {spe_n:,}/{len(tr_idx):,} | 参数量 {sum(p.numel() for p in model.parameters()):,} =====")

    best = {"score": float("inf"), "bce": float("inf"), "epoch": 0}
    hist, bad = [], 0
    ck_path = config.MODEL_DIR / f"tcn_v9_{tag}_seed{seed}.pt"
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=gen)[:spe_n].to(device)]
        tot = tot_bce = tot_vol = 0.0
        seen = 0
        for s in range(0, len(perm), batch_size):
            rows = perm[s:s + batch_size]
            xg = make_batch(T, rows)
            if config.NOISE_STD > 0:
                xg = xg + config.NOISE_STD * torch.randn_like(xg)
            logit, vol_pred = model(xg)
            y_smooth = y_all[rows] * (1.0 - eps) + 0.5 * eps
            l_bce = F.binary_cross_entropy_with_logits(logit, y_smooth)
            l_vol = F.smooth_l1_loss(vol_pred, vol_all[rows])
            loss = l_bce + config.VOL_LOSS_WEIGHT * l_vol
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
            sched.step()
            ema.update(model)
            b = len(rows)
            tot += loss.item() * b
            tot_bce += l_bce.item() * b
            tot_vol += l_vol.item() * b
            seen += b

        lv, vpv = predict_outputs([ema.model], T, va_idx)
        pv = sigmoid(lv)
        v_bce = bce_loss(pv, yv)
        v_brier = brier_score(pv, yv)
        v_auc = auc(pv, yv)
        v_r2 = r2_score(vtv, vpv)
        v_sp = spearman_corr(vtv, vpv)
        lr = opt.param_groups[0]["lr"]
        score = v_bce - config.SCORE_R2_WEIGHT * v_r2
        hist.append({"epoch": epoch, "train_loss": tot / seen, "train_bce": tot_bce / seen, "train_vol": tot_vol / seen,
                     "val_bce": v_bce, "val_brier": v_brier, "val_auc": v_auc, "val_vol_r2": v_r2,
                     "val_vol_spearman": v_sp, "score": score, "lr": lr})
        flag = ""
        if score < best["score"] - 1e-5:
            best = {"score": score, "bce": v_bce, "epoch": epoch, "brier": v_brier, "auc": v_auc,
                    "vol_r2": v_r2, "vol_spearman": v_sp}
            bad = 0
            flag = "  ← 保存"
            torch.save({"version": config.VERSION, "tag": tag, "seed": seed, "task": "volatility",
                        "state_dict": ema.model.state_dict(),
                        "n_features": int(prep.Xg.shape[1]),
                        "names": prep.names, "epoch": epoch, "val_bce": v_bce, "val_auc": v_auc,
                        "val_vol_r2": v_r2, "val_vol_spearman": v_sp, "val_score": score,
                        "train_active_rate": float(lab[prep.idx["train"]].mean()),
                        "torch_version": torch.__version__, "device_used": str(device)}, ck_path)
        else:
            bad += 1
        print(f"[{tag} {seed}] Ep {epoch:03d} | loss {tot/seen:.4f} (bce {tot_bce/seen:.4f}) | "
              f"val BCE {v_bce:.4f} AUC {v_auc:.4f} | vol R2 {v_r2:.4f} ρ {v_sp:.4f} | s {score:.4f} | "
              f"lr {lr:.2e} | {time.time()-t0:.1f}s{flag}")
        if bad >= config.PATIENCE:
            print(f"[{tag} {seed}] 综合分（BCE − {config.SCORE_R2_WEIGHT}×R2）连续 {config.PATIENCE} 轮未改善，早停。")
            break
    (config.OUTPUT_DIR / f"training_history_v9_{tag}_seed{seed}.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{tag} {seed}] 最佳 epoch {best['epoch']} | val BCE {best['bce']:.4f} | "
          f"ACTIVE-AUC {best.get('auc', float('nan')):.4f} | vol R2 {best.get('vol_r2', float('nan')):.4f} | "
          f"vol ρ {best.get('vol_spearman', float('nan')):.4f} | 综合分 {best['score']:.4f}")
    return best


def main(seeds=None, tag="vol3", epochs=None, batch_size=None):
    seeds = seeds or config.SEEDS
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    prep = prepare()
    save_scalers(config.MODEL_DIR / "scalers_v9.json", prep)
    T = to_tensors(prep, device)
    lab = prep.frame["label"].to_numpy()
    yv = lab[prep.idx["val"]]
    prior_p = float(lab[prep.idx["train"]].mean())
    print(f"验证集『常数先验(p={prior_p:.3f})』BCE = {bce_loss(np.full(len(yv), prior_p), yv):.4f} | AUC 0.5 = 随机")
    res = {s: train_one(s, prep, T, device, tag, epochs=epochs, batch_size=batch_size) for s in seeds}
    (config.OUTPUT_DIR / f"train_summary_v9_{tag}.json").write_text(
        json.dumps({str(k): v for k, v in res.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n训练完成。下一步: python run.py --mode evaluate --tag {tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default="vol3")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()
    main(a.seeds, a.tag, epochs=a.epochs, batch_size=a.batch_size)
