import joblib
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request

import config
from dataset import FEATURE_COLUMNS, add_features
from model import TCNClassifier

app = Flask(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = getattr(config, "MODEL_PATH", "best_model.pt")
SCALER_PATH = getattr(config, "SCALER_PATH", "scaler.joblib")


def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model = TCNClassifier(len(FEATURE_COLUMNS)).to(DEVICE)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.eval()
    return model, scaler


MODEL, SCALER = load_artifacts()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(DEVICE), "seq_len": config.SEQUENCE_LENGTH})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    bars = data.get("bars", [])
    seq_len = int(config.SEQUENCE_LENGTH)

    if len(bars) < seq_len:
        return jsonify({
            "action": 2,
            "prob_long": 0.0,
            "prob_short": 0.0,
            "prob_hold": 1.0,
            "reason": f"insufficient_bars ({len(bars)} < {seq_len})"
        })

    df = pd.DataFrame(bars)
    df["time"] = pd.to_datetime(df["time"])
    for col in ("open", "high", "low", "close", "tick_volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "open", "high", "low", "close", "tick_volume"])
    df = df.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    feat_df = add_features(df)
    x_raw = feat_df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    # 截取最后 seq_len 行进行推理；若尾部存在 NaN（如初始预热不足），回退为中性信号 2
    window_df = x_raw.tail(seq_len)
    if len(window_df) < seq_len or window_df.isna().any().any():
        return jsonify({
            "action": 2,
            "prob_long": 0.0,
            "prob_short": 0.0,
            "prob_hold": 1.0,
            "reason": "warmup_nan_in_features"
        })

    x_scaled = SCALER.transform(window_df.to_numpy(dtype=np.float32)).astype(np.float32)
    x_tensor = torch.from_numpy(x_scaled).unsqueeze(0).to(DEVICE)  # (1, L, n_features)

    with torch.no_grad():
        logits = MODEL(x_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    action = int(np.argmax(probs))
    return jsonify({
        "action": action,
        "prob_long": float(probs[0]),
        "prob_short": float(probs[1]),
        "prob_hold": float(probs[2]),
        "last_bar_time": str(df["time"].iloc[-1])
    })


if __name__ == "__main__":
    # threaded=True 避免多请求阻塞；回测时建议单线程或控制并发
    app.run(host="127.0.0.1", port=5000, threaded=True)