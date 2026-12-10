r"""
export_mt5_v9.py —— V9 波动率/活跃度预测器对接 MT5：纯 CPU 导出 ONNX + 预先计算 2026 逐根特征文件。

输出：
  models\tcn_v9_xauusd_m1.onnx     输入 xg[1,128,66]（已标准化）
                                   输出 out[1,2] = [active_prob, vol_mult]（多种子集成 + 温度校准）
  models\tcn_v9_features.bin       2026 逐根特征（含前 127 根预热）
  若存在 MT5 目录则复制到：MQL5\Experts\TCN\ 和 MQL5\Files\

用法（在 D:\Code\MQL5\tcn\v9 下）：
  ..\.venv\Scripts\python.exe export_mt5_v9.py --tag vol
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # 必须在 import torch 之前：全程只用 CPU

import argparse
import json
import shutil
import struct

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from dataset import load_scalers, prepare
from model import TCNv9

MT5_DIR = r"C:\Users\jadmin\AppData\Roaming\MetaQuotes\Terminal\8B052D0699A0083067EBF3A36123603B\MQL5"
ONNX_NAME = "tcn_v9_xauusd_m1.onnx"
FEAT_NAME = "tcn_v9_features.bin"
MAGIC = 20260009
FILE_VERSION = 1


class Ensemble(nn.Module):
    def __init__(self, models, temperature):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.inv_t = float(1.0 / temperature)
        self.inv_n = float(1.0 / len(models))
        self.clip = float(config.AUX_CLIP)

    def forward(self, xg):
        lg, vp = self.models[0](xg)
        for m in self.models[1:]:
            l_i, v_i = m(xg)
            lg = lg + l_i
            vp = vp + v_i
        active_prob = torch.sigmoid(lg * self.inv_n * self.inv_t)
        vol_mult = torch.exp(torch.clamp(vp * self.inv_n, -self.clip, self.clip))
        return torch.stack([active_prob, vol_mult], dim=-1)


def load_models(tag):
    paths = sorted(config.MODEL_DIR.glob(f"tcn_v9_{tag}_seed*.pt"))
    if not paths:
        raise FileNotFoundError(f"{config.MODEL_DIR} 下没有 tcn_v9_{tag}_seed*.pt")
    models = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = TCNv9(ck["n_features"])
        m.load_state_dict(ck["state_dict"], strict=True)
        m.gold.in_drop = nn.Identity()
        m.eval()
        models.append(m)
        print(f"  {p.name} | epoch {ck['epoch']} | val BCE {ck['val_bce']:.4f} | ACTIVE-AUC {ck['val_auc']:.4f}")
    return models


def export_features(prep, path):
    """写二进制：头(5×int32) + time(int64) + flag(int32) + atr(float64) + xg(float32)。"""
    L = config.SEQUENCE_LENGTH
    test = prep.idx["test"]
    start = max(0, int(test[0]) - L + 1)
    n = len(prep.frame) - start
    rows = np.arange(start, len(prep.frame))
    flag = np.isin(rows, test).astype("<i4")
    times = prep.frame["time"].to_numpy()[start:].astype("datetime64[s]").astype("<i8")
    atr = prep.frame["atr_price"].to_numpy(np.float64)[start:].astype("<f8")
    xg = np.ascontiguousarray(prep.Xg[start:], dtype="<f4")
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", MAGIC, FILE_VERSION, n, L, xg.shape[1]))
        for a in (times, flag, atr, xg):
            f.write(a.tobytes())
    first = pd.Timestamp(times[flag.argmax()], unit="s")
    last = pd.Timestamp(times[len(flag) - 1 - flag[::-1].argmax()], unit="s")
    print(f"特征文件 {path} | {n:,} 行（测试期 {int(flag.sum()):,} 根，{first} ~ {last}）| {os.path.getsize(path)/1e6:.1f} MB")
    return start


def read_features(path):
    with open(path, "rb") as f:
        magic, ver, n, L, ng = struct.unpack("<5i", f.read(20))
        assert magic == MAGIC and ver == FILE_VERSION
        times = np.frombuffer(f.read(8 * n), "<i8")
        flag = np.frombuffer(f.read(4 * n), "<i4")
        atr = np.frombuffer(f.read(8 * n), "<f8")
        xg = np.frombuffer(f.read(4 * n * ng), "<f4").reshape(n, ng)
        assert f.read() == b"", "文件末尾有多余字节"
    return dict(times=times, flag=flag, atr=atr, xg=xg, L=L)


def window(F, k):
    L = F["L"]
    return F["xg"][k - L + 1:k + 1][None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vol3")
    ap.add_argument("--mt5-dir", default=MT5_DIR, help="MT5 数据目录下的 MQL5 文件夹")
    ap.add_argument("--check-every", type=int, default=500, help="每隔几根抽样校验 ONNX")
    a = ap.parse_args()

    summ_path = config.OUTPUT_DIR / f"eval_summary_v9_{a.tag}.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    T = float(summ["temperature"])
    print(f"V9_VOL[{a.tag}] 校准温度 T = {T:.4f}")

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    print("加载模型（CPU）:")
    models = load_models(a.tag)
    ens = Ensemble(models, T).eval()

    print("计算特征（与 evaluate.py 相同的数据流程和已保存的 scaler）...")
    prep = prepare(load_scalers(config.MODEL_DIR / "scalers_v9.json"), verbose=False)
    L, ng = config.SEQUENCE_LENGTH, prep.Xg.shape[1]

    onnx_path = config.MODEL_DIR / ONNX_NAME
    dummy = torch.zeros(1, L, ng)
    torch.onnx.export(ens, dummy, str(onnx_path), input_names=["xg"], output_names=["out"],
                      opset_version=13, do_constant_folding=True, dynamic_axes=None, dynamo=False)
    print(f"ONNX 已导出: {onnx_path} ({onnx_path.stat().st_size/1e6:.1f} MB)")

    feat_path = config.MODEL_DIR / FEAT_NAME
    export_features(prep, feat_path)
    F = read_features(feat_path)

    ks = np.where(F["flag"] == 1)[0][::a.check_every]
    with torch.no_grad():
        p_pt = np.concatenate([ens(torch.from_numpy(np.array(window(F, k)))).numpy() for k in ks])
    ref = pd.read_csv(config.OUTPUT_DIR / f"test_predictions_v9_{a.tag}.csv", parse_dates=["time"]).set_index("time")
    tk = pd.to_datetime(F["times"][ks], unit="s")
    r = ref.reindex(tk)[["active_prob", "vol_mult"]].to_numpy()
    print(f"校验 {len(ks)} 根：PyTorch(CPU) vs evaluate.py 的 2026 预测，最大误差 {np.nanmax(np.abs(p_pt - r)):.2e}")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        print("ONNX 输入:", [(i.name, i.shape, i.type) for i in sess.get_inputs()], "| 输出:",
              [(o.name, o.shape, o.type) for o in sess.get_outputs()], "|", sess.get_providers())
        p_ox = np.concatenate([sess.run(None, {"xg": np.array(window(F, k), np.float32)})[0] for k in ks])
        d = float(np.abs(p_ox - p_pt).max())
        print(f"onnxruntime(CPU) vs PyTorch(CPU)：最大误差 {d:.2e}  " + ("✅" if d < 1e-4 else "❌ 误差过大"))
    except ImportError:
        print("未安装 onnxruntime，跳过 ONNX 校验（run_export_mt5.bat 会自动安装 CPU 版）")

    meta = {"version": config.VERSION, "tag": a.tag, "timeframe": "M1", "temperature": T,
            "inputs": ["xg"], "shapes": {"xg": [1, L, ng]}, "output": "out[1,2] [active_prob, vol_mult]",
            "horizon": config.HORIZON, "atr_period": config.ATR_PERIOD, "active_atr": config.ACTIVE_ATR,
            "feature_file": FEAT_NAME, "file_magic": MAGIC, "features": prep.names}
    (config.MODEL_DIR / "tcn_v9_mt5_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    if a.mt5_dir and os.path.isdir(a.mt5_dir):
        exp_dir = os.path.join(a.mt5_dir, "Experts", "TCN")
        files_dir = os.path.join(a.mt5_dir, "Files")
        os.makedirs(exp_dir, exist_ok=True)
        os.makedirs(files_dir, exist_ok=True)
        shutil.copy(onnx_path, os.path.join(exp_dir, ONNX_NAME))
        shutil.copy(feat_path, os.path.join(files_dir, FEAT_NAME))
        print(f"已复制 ONNX → {exp_dir}\n已复制特征 → {files_dir}")
        print(f"\n下一步：MetaEditor 打开 Experts\\TCN\\TCN_V9_XAUUSD_M1.mq5 按 F7 编译")
    else:
        print(f"未找到 MT5 目录 ({a.mt5_dir})，跳过自动复制；可手动复制 {onnx_path} 与 {feat_path}")


if __name__ == "__main__":
    main()
