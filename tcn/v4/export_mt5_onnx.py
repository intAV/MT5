# export_mt5_onnx.py —— 纯 CPU 导出 MT5 可用的 ONNX（不会初始化 CUDA）
# 用法（在 D:\Code\MQL5\tcn 下）：
#   python export_mt5_onnx.py                       # 默认 best_macro_f1_model.pt
#   python export_mt5_onnx.py --checkpoint best_model.pt
# 输出 models\tcn_xauusd_m30.onnx：
#   输入  input  float32 [1, 64, 40]   —— 原始(未缩放)特征，时间在前、特征在后，RobustScaler 已内置
#   输出  probs  float32 [1, 3]        —— softmax 概率，顺序 BUY / SELL / HOLD（与 evaluate.py 一致，未做温度缩放）
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # 必须在 import torch 之前：彻底屏蔽 GPU

import argparse
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from dataset import FEATURE_COLUMNS, build_arrays
from model import TCNClassifier

torch.set_default_dtype(torch.float32)


class MT5Wrapper(nn.Module):
    def __init__(self, model, center, scale):
        super().__init__()
        self.model = model
        self.register_buffer("center", torch.tensor(center, dtype=torch.float32).view(1, 1, -1))
        self.register_buffer("inv_scale", torch.tensor(1.0 / scale, dtype=torch.float32).view(1, 1, -1))

    def forward(self, x):                        # x: [1, 64, 40] float32
        x = (x - self.center) * self.inv_scale
        return torch.softmax(self.model(x), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="best_macro_f1_model.pt", choices=["best_macro_f1_model.pt", "best_model.pt"])
    ap.add_argument("--output", default="tcn_xauusd_m30.onnx")
    args = ap.parse_args()

    device = torch.device("cpu")
    ck = torch.load(config.MODEL_DIR / args.checkpoint, map_location=device, weights_only=False)
    n_features = int(ck.get("n_features", len(FEATURE_COLUMNS)))
    assert n_features == len(FEATURE_COLUMNS) == 40, n_features
    model = TCNClassifier(n_features)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    with open(config.MODEL_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    center = np.asarray(scaler.center_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)

    wrapper = MT5Wrapper(model, center, scale).eval()
    dummy = torch.zeros(1, config.SEQUENCE_LENGTH, n_features, dtype=torch.float32)
    out_path = config.MODEL_DIR / args.output
    torch.onnx.export(
        wrapper, dummy, str(out_path),
        input_names=["input"], output_names=["probs"],
        opset_version=13, do_constant_folding=True,
        dynamic_axes=None,                      # 固定形状，MT5 端 OnnxSetInputShape({1,64,40}) 即可
        dynamo=False,
    )
    print("ONNX saved:", out_path)

    # ---- 用 CPU onnxruntime 核对：2026 测试集与 PyTorch 概率逐条对比 ----
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    X_scaled, _, _, meta = build_arrays(config.TEST_YEARS, scaler=scaler)
    X_raw = (X_scaled.astype(np.float64) * scale + center).astype(np.float32)   # 还原成未缩放特征
    with torch.no_grad():
        p_pt = torch.softmax(model(torch.from_numpy(X_scaled)), dim=1).numpy()
    p_onnx = np.concatenate([sess.run(None, {"input": X_raw[i:i + 1]})[0] for i in range(len(X_raw))])
    print("providers:", sess.get_providers())
    print("samples:", len(p_onnx), "max_abs_diff:", float(np.abs(p_onnx - p_pt).max()),
          "argmax_agree:", float((p_onnx.argmax(1) == p_pt.argmax(1)).mean()))


if __name__ == "__main__":
    main()
