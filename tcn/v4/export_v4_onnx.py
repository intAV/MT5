# export_v4_onnx.py
# 用法：
# python export_v4_onnx.py --ckpt "models\best_macro_f1_model.pt" --out v4_model.onnx --seq-len 64 --n-features 40 --temperature 2.3150 --scaler "models\scaler.pkl"
import argparse
import json
import os
import pickle

import numpy as np
import torch
import torch.nn as nn

from model import TCNClassifier


class ExportWrapper(nn.Module):
    """输入 [B, seq_len*n_features] -> [B, seq_len, n_features] -> logits [B, 3]"""

    def __init__(self, model, seq_len, n_features):
        super().__init__()
        self.model = model
        self.seq_len = seq_len
        self.n_features = n_features

    def forward(self, x):
        x = x.view(x.size(0), self.seq_len, self.n_features)
        y = self.model(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        return y


def get_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("state_dict", "model_state_dict", "model"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


def load_center_scale(args, ckpt):
    center = None
    scale = None

    # 1) 独立 scaler 文件（train.py 会保存 models/scaler.pkl）
    if args.scaler:
        if not os.path.exists(args.scaler):
            raise FileNotFoundError(f"--scaler 文件不存在: {args.scaler}")
        if args.scaler.endswith(".pkl"):
            with open(args.scaler, "rb") as f:
                sc = pickle.load(f)
            center = np.asarray(sc.center_, dtype=float).ravel()
            scale = np.asarray(sc.scale_, dtype=float).ravel()
        elif args.scaler.endswith(".npz"):
            z = np.load(args.scaler)
            if "center_" not in z or "scale_" not in z:
                raise RuntimeError("npz 里必须有 center_ 和 scale_")
            center = np.asarray(z["center_"], dtype=float).ravel()
            scale = np.asarray(z["scale_"], dtype=float).ravel()
        else:
            raise RuntimeError("--scaler 只支持 .pkl 或 .npz")

    # 2) checkpoint 里自带的 scaler（当前 V4 checkpoint 没有，保留兼容）
    if center is None and isinstance(ckpt, dict):
        ck_c = next((ckpt[k] for k in ("scaler_center", "center_", "center") if k in ckpt), None)
        ck_s = next((ckpt[k] for k in ("scaler_scale", "scale_", "scale") if k in ckpt), None)
        if ck_c is not None and ck_s is not None:
            center = np.asarray(ck_c, dtype=float).ravel()
            scale = np.asarray(ck_s, dtype=float).ravel()

    if center is None or scale is None:
        raise RuntimeError(
            "找不到 RobustScaler 的 center_/scale_。\n"
            "train.py 会把 scaler 保存到 models/scaler.pkl，请用：\n"
            '  --scaler "C:\\Users\\jadmin\\Desktop\\MQL5\\tcn_v3\\models\\scaler.pkl"'
        )

    if len(center) != args.n_features or len(scale) != args.n_features:
        raise RuntimeError(
            f"center/scale 长度与 n_features 不一致: center={len(center)}, scale={len(scale)}, n_features={args.n_features}"
        )
    return center, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="v4_model.onnx")
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--n-features", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--scaler", default=None, help="train.py 保存的 scaler.pkl，或 v4_scaler.npz")
    ap.add_argument("--opset", type=int, default=14)
    args = ap.parse_args()

    print("=" * 70)
    print("Loading checkpoint:", args.ckpt)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    print("checkpoint type:", type(ckpt))
    if isinstance(ckpt, dict):
        print("checkpoint keys:", list(ckpt.keys()))

    state = get_state_dict(ckpt)
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint 不是 state_dict 或 dict，无法加载")

    model = TCNClassifier(n_features=args.n_features)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        print("\n[load_state_dict 失败] 常见原因：")
        print("- --n-features 与训练时 FEATURE_COLUMNS 数量不一致（应为 40）")
        print("- checkpoint 不是 TCNClassifier 的 state_dict")
        raise e
    model.eval()
    print("model.load_state_dict(strict=True) OK")

    wrapper = ExportWrapper(model, args.seq_len, args.n_features).eval()

    dummy = torch.randn(1, args.seq_len * args.n_features)
    with torch.no_grad():
        y_pt = wrapper(dummy)
    print("PyTorch output shape:", tuple(y_pt.shape))
    if tuple(y_pt.shape) != (1, 3):
        raise RuntimeError(f"模型输出应为 [1,3]，实际 {tuple(y_pt.shape)}")

    print("Exporting ONNX ->", os.path.abspath(args.out))
    torch.onnx.export(
        wrapper,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
    )
    print("ONNX saved:", os.path.abspath(args.out))

    # ONNX Runtime 数值校验
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        out = sess.get_outputs()[0].name
        y_onnx = sess.run([out], {inp: dummy.numpy()})[0]
        diff = np.max(np.abs(y_onnx - y_pt.numpy()))
        print(f"ONNX Runtime check: max_abs_diff={diff:.6e} (应接近 0)")
    except ImportError:
        print("未安装 onnxruntime，跳过 ONNX 数值校验。可 pip install onnxruntime 后再验。")

    center, scale = load_center_scale(args, ckpt)
    with open("v4_norm.csv", "w", encoding="utf-8") as f:
        f.write("index,center,scale\n")
        for i, (c, s) in enumerate(zip(center, scale)):
            f.write(f"{i},{c:.12g},{s:.12g}\n")
    print("v4_norm.csv saved")

    feature_columns = [
        "open_rel", "high_rel", "low_rel", "body", "upper_shadow", "lower_shadow", "range_hl",
        "atr_pct", "rsi_norm", "macd_pct", "macd_signal_pct", "macd_hist_pct",
        "bb_width", "bb_pct", "adx_norm", "cci_norm", "willr_norm",
        "ema_5_rel", "ema_10_rel", "ema_20_rel", "ema_50_rel",
        "ema_5_slope", "ema_10_slope", "ema_20_slope", "ema_50_slope",
        "tick_volume_log", "vol_ratio_20",
        "log_ret_1", "log_ret_2", "log_ret_4", "log_ret_8", "log_ret_16",
        "volatility_10", "volatility_30",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    ]
    if len(feature_columns) != args.n_features:
        raise RuntimeError(f"FEATURE_COLUMNS 数量 {len(feature_columns)} != n_features {args.n_features}")

    meta = {
        "seq_len": args.seq_len,
        "n_features": args.n_features,
        "feature_columns": feature_columns,
        "class_order": ["BUY", "SELL", "HOLD"],
        "input_layout": "flatten_TF",
        "output": "logits",
        "temperature": args.temperature,
        "normalization": "RobustScaler(center_, scale_)",
        "norm_file": "v4_norm.csv",
        "center": center.tolist(),
        "scale": scale.tolist(),
    }
    with open("v4_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("v4_meta.json saved")
    print("=" * 70)
    print("完成。请把 v4_model.onnx 和 v4_norm.csv 放到 MQL5\\Files\\")


if __name__ == "__main__":
    main()