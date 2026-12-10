import json
import random
import pickle
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, balanced_accuracy_score
import config
from dataset import build_arrays, FEATURE_COLUMNS
from model import TCNClassifier
from device import get_device


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, X, epoch, val_loss, macro_f1, balanced_acc,
                    class_prior, device, metric):
    torch.save({
        "state_dict": model.state_dict(),
        "n_features": X.shape[-1],
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_macro_f1": float(macro_f1),
        "val_balanced_accuracy": float(balanced_acc),
        "train_class_prior": class_prior.tolist(),
        "feature_columns": FEATURE_COLUMNS,
        "checkpoint_metric": metric,
        "config": {
            "sequence_length": config.SEQUENCE_LENGTH,
            "lookahead": config.LOOKAHEAD,
            "channels": config.CHANNELS,
            "kernel_size": config.KERNEL_SIZE,
            "dropout": config.DROPOUT,
            "atr_multiplier": config.ATR_MULTIPLIER,
        },
        "device_used": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }, path)


def main():
    seed_all(config.SEED)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    print("\nBuilding training arrays...")
    X, y, scaler, meta = build_arrays(config.TRAIN_YEARS, fit_scaler=True)
    Xv, yv, _, mv = build_arrays(config.VAL_YEARS, scaler=scaler)
    if len(X) == 0 or len(Xv) == 0:
        raise RuntimeError("训练集或验证集没有可用样本，请检查数据与年份配置。")
    print(f"Train samples: {len(X):,} | Validation samples: {len(Xv):,}")
    print(f"Features: {X.shape[-1]} | Sequence length: {X.shape[1]}")
    counts = np.bincount(y, minlength=config.NUM_CLASSES).astype(np.float64)
    val_counts = np.bincount(yv, minlength=config.NUM_CLASSES)
    class_prior = counts / counts.sum()
    print("Train label counts:", counts.astype(int).tolist())
    print("Validation label counts:", val_counts.tolist())
    print("Train class prior:", np.round(class_prior, 6).tolist())

    with open(config.MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    (config.MODEL_DIR / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(config.OUTPUT_DIR / "train_validation_indices.npz",
        train_time=meta.time.astype(str).to_numpy(), val_time=mv.time.astype(str).to_numpy())

    def loader(a, b, shuffle):
        ds = TensorDataset(torch.tensor(a, dtype=torch.float32),
                           torch.tensor(b, dtype=torch.long))
        return DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=shuffle,
            num_workers=config.NUM_WORKERS,
            pin_memory=(device.type == "cuda" and config.PIN_MEMORY), drop_last=False)

    train_loader, val_loader = loader(X, y, True), loader(Xv, yv, False)
    model = TCNClassifier(X.shape[-1]).to(device)
    # 仍使用训练集类别权重；标签平滑降低过度自信。
    weights = len(y) / (config.NUM_CLASSES * np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=config.LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    # 学习率调度仍根据 Val Loss；模型选优与早停改为 Macro F1。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)

    best_val_loss, best_val_loss_epoch = float("inf"), 0
    best_macro_f1, best_macro_f1_epoch = float("-inf"), 0
    f1_patience_count = 0
    history = []

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=(device.type == "cuda"))
            yb = yb.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * len(yb)

        model.eval()
        val_loss_sum = 0.0
        predictions, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=(device.type == "cuda"))
                yb = yb.to(device, non_blocking=(device.type == "cuda"))
                logits = model(xb)
                val_loss_sum += loss_fn(logits, yb).item() * len(yb)
                predictions.extend(logits.argmax(1).detach().cpu().numpy().tolist())
                targets.extend(yb.detach().cpu().numpy().tolist())

        train_loss = train_loss_sum / len(y)
        val_loss = val_loss_sum / len(yv)
        macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
        balanced_acc = balanced_accuracy_score(targets, predictions)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": float(train_loss),
            "val_loss": float(val_loss), "val_macro_f1": float(macro_f1),
            "val_balanced_accuracy": float(balanced_acc),
            "learning_rate": float(optimizer.param_groups[0]["lr"])})
        print(f"Epoch {epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
              f"macro_f1={macro_f1:.4f} bal_acc={balanced_acc:.4f}")
        if device.type == "cuda":
            print(f"  GPU memory: allocated={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB, "
                  f"reserved={torch.cuda.memory_reserved(device)/1024**3:.2f} GiB")

        if val_loss < best_val_loss:
            best_val_loss, best_val_loss_epoch = float(val_loss), epoch
            save_checkpoint(config.MODEL_DIR / "best_model.pt", model, X, epoch,
                val_loss, macro_f1, balanced_acc, class_prior, device, "val_loss")

        if macro_f1 > best_macro_f1 + config.MIN_F1_IMPROVEMENT:
            best_macro_f1, best_macro_f1_epoch = float(macro_f1), epoch
            f1_patience_count = 0
            save_checkpoint(config.MODEL_DIR / "best_macro_f1_model.pt", model, X,
                epoch, val_loss, macro_f1, balanced_acc, class_prior, device, "macro_f1")
        else:
            f1_patience_count += 1

        if f1_patience_count >= config.PATIENCE:
            print(f"Early stopping: Macro F1 未改善 {config.PATIENCE} 个 epoch")
            break

    (config.OUTPUT_DIR / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n========== V4 Training Summary ==========")
    print(f"Best Val Loss: {best_val_loss:.6f} | Epoch: {best_val_loss_epoch}")
    print(f"Best Macro F1: {best_macro_f1:.6f} | Epoch: {best_macro_f1_epoch}")
    print("Val Loss checkpoint:", config.MODEL_DIR / "best_model.pt")
    print("Macro F1 checkpoint:", config.MODEL_DIR / "best_macro_f1_model.pt")
    print("Early stopping metric: Macro F1 | Scheduler metric: Val Loss")
    print("Training device:", device)


if __name__ == "__main__":
    main()
