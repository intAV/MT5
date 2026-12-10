import argparse, pickle, torch, pandas as pd
import config
from dataset import add_features,FEATURE_COLUMNS
from model import TCNClassifier
from device import get_device

def main(csv_path=None, checkpoint=None):
    csv_path=csv_path or config.DATA_DIR/"XAUUSDm_2026_M30.csv"
    checkpoint=checkpoint or config.PREDICT_CHECKPOINT
    device = get_device()
    ck=torch.load(config.MODEL_DIR/checkpoint,map_location=device,weights_only=False)
    with open(config.MODEL_DIR/"scaler.pkl","rb") as f: scaler=pickle.load(f)
    d=add_features(pd.read_csv(csv_path,parse_dates=["time"]))
    d=d.dropna(subset=FEATURE_COLUMNS)
    if len(d)<config.SEQUENCE_LENGTH: raise ValueError("可用特征行数不足")
    x=scaler.transform(d[FEATURE_COLUMNS].tail(config.SEQUENCE_LENGTH).to_numpy()).astype("float32")
    model=TCNClassifier(len(FEATURE_COLUMNS)).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
    with torch.no_grad(): p=torch.softmax(model(torch.tensor(x[None],device=device)),1)[0].cpu().numpy()
    names=["BUY","SELL","HOLD"]; k=int(p.argmax())
    print({"decision_bar_close_time":str(d.time.iloc[-1]),"signal":names[k],
           "buy_prob":float(p[0]),"sell_prob":float(p[1]),"hold_prob":float(p[2]),
           "execution":"next bar OPEN; not an order"})
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="待预测的 M30 CSV 文件")
    parser.add_argument("--checkpoint", default=None, choices=["best_macro_f1_model.pt", "best_model.pt"])
    args=parser.parse_args()
    main(args.csv, args.checkpoint)
