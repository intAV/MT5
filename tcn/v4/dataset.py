import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import config

FEATURE_COLUMNS = [
 "open_rel","high_rel","low_rel","body","upper_shadow","lower_shadow","range_hl",
 "atr_pct","rsi_norm","macd_pct","macd_signal_pct","macd_hist_pct",
 "bb_width","bb_pct","adx_norm","cci_norm","willr_norm",
 "ema_5_rel","ema_10_rel","ema_20_rel","ema_50_rel",
 "ema_5_slope","ema_10_slope","ema_20_slope","ema_50_slope",
 "tick_volume_log","vol_ratio_20",
 "log_ret_1","log_ret_2","log_ret_4","log_ret_8","log_ret_16",
 "volatility_10","volatility_30",
 "hour_sin","hour_cos","dow_sin","dow_cos","month_sin","month_cos"
]

def load_years(years):
    frames=[]
    for year in years:
        p=config.DATA_DIR/f"XAUUSDm_{year}_M30.csv"
        if not p.exists(): raise FileNotFoundError(p)
        d=pd.read_csv(p,parse_dates=["time"])
        d["_raw_index"]=np.arange(len(d),dtype=np.int64)
        d["_year"]=year
        frames.append(d)
    return pd.concat(frames,ignore_index=True).sort_values("time").reset_index(drop=True)

def add_features(df):
    d=df.copy()
    o,h,l,c=[d[k].astype(float) for k in ("open","high","low","close")]
    v=d["tick_volume"].astype(float).clip(lower=0)
    prev=c.shift(1)
    tr=pd.concat([(h-l),(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/config.ATR_PERIOD,adjust=False,min_periods=config.ATR_PERIOD).mean()
    d["atr_pct"]=atr/(c.abs()+1e-12)
    delta=c.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rs=gain/(loss+1e-12)
    d["rsi_norm"]=(100-100/(1+rs))/100.0
    ema={}
    for p in [5,10,20,50]:
        ema[p]=c.ewm(span=p,adjust=False,min_periods=p).mean()
        d[f"ema_{p}_rel"]=(c-ema[p])/(ema[p].abs()+1e-12)
        d[f"ema_{p}_slope"]=(ema[p]-ema[p].shift(3))/(ema[p].shift(3).abs()+1e-12)
    fast=c.ewm(span=12,adjust=False,min_periods=12).mean()
    slow=c.ewm(span=26,adjust=False,min_periods=26).mean()
    macd=fast-slow
    sig=macd.ewm(span=9,adjust=False,min_periods=9).mean()
    d["macd_pct"]=macd/(c.abs()+1e-12)
    d["macd_signal_pct"]=sig/(c.abs()+1e-12)
    d["macd_hist_pct"]=(macd-sig)/(c.abs()+1e-12)
    mid=c.rolling(20,min_periods=20).mean()
    std=c.rolling(20,min_periods=20).std()
    upper,lower=mid+2*std,mid-2*std
    d["bb_width"]=(upper-lower)/(mid.abs()+1e-12)
    d["bb_pct"]=(c-lower)/(upper-lower+1e-12)
    # ADX/CCI/Williams-R use rolling OHLC definitions
    up=h.diff(); down=-l.diff()
    plus_dm=up.where((up>down)&(up>0),0.0)
    minus_dm=down.where((down>up)&(down>0),0.0)
    atr14=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    plus_di=100*plus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/(atr14+1e-12)
    minus_di=100*minus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/(atr14+1e-12)
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-12)
    d["adx_norm"]=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/100
    tp=(h+l+c)/3
    tp_mean=tp.rolling(20,min_periods=20).mean()
    tp_mad=tp.rolling(20,min_periods=20).apply(lambda x: np.mean(np.abs(x-np.mean(x))),raw=True)
    d["cci_norm"]=(tp-tp_mean)/(0.015*tp_mad+1e-12)/100
    hh=h.rolling(14,min_periods=14).max(); ll=l.rolling(14,min_periods=14).min()
    d["willr_norm"]=((hh-c)/(hh-ll+1e-12)*-100+100)/100
    d["open_rel"]=(o-c)/(c.abs()+1e-12)
    d["high_rel"]=(h-c)/(c.abs()+1e-12)
    d["low_rel"]=(l-c)/(c.abs()+1e-12)
    d["body"]=(c-o)/(c.abs()+1e-12)
    d["upper_shadow"]=(h-pd.concat([o,c],axis=1).max(axis=1))/(c.abs()+1e-12)
    d["lower_shadow"]=(pd.concat([o,c],axis=1).min(axis=1)-l)/(c.abs()+1e-12)
    d["range_hl"]=(h-l)/(c.abs()+1e-12)
    d["tick_volume_log"]=np.log1p(v)
    d["vol_ratio_20"]=v/(v.rolling(20,min_periods=20).mean()+1e-9)
    for lag in [1,2,4,8,16]:
        d[f"log_ret_{lag}"]=np.log(c/(c.shift(lag)+1e-12))
    d["volatility_10"]=d["log_ret_1"].rolling(10,min_periods=10).std()
    d["volatility_30"]=d["log_ret_1"].rolling(30,min_periods=30).std()
    dt=pd.to_datetime(d.time)
    hour=dt.dt.hour+dt.dt.minute/60
    dow=dt.dt.dayofweek
    month=dt.dt.month
    d["hour_sin"]=np.sin(2*np.pi*hour/24); d["hour_cos"]=np.cos(2*np.pi*hour/24)
    d["dow_sin"]=np.sin(2*np.pi*dow/7); d["dow_cos"]=np.cos(2*np.pi*dow/7)
    d["month_sin"]=np.sin(2*np.pi*(month-1)/12); d["month_cos"]=np.cos(2*np.pi*(month-1)/12)
    return d

def make_labels(d):
    # Decision at close[t]. Entry at open[t+1]. Exit at open[t+1+H].
    entry=d.open.shift(-1)
    exitp=d.open.shift(-(1+config.LOOKAHEAD))
    ret=(exitp-entry)/(entry.abs()+1e-12)
    atrp=d.atr_pct
    threshold=config.ATR_MULTIPLIER*atrp
    y=np.full(len(d),2,dtype=np.int64)
    y[(ret>threshold).fillna(False).to_numpy()]=0
    y[(ret < -threshold).fillna(False).to_numpy()]=1
    d["label"]=y
    # Last H+1 rows do not have executable future entry+exit
    d.loc[d.index[-(config.LOOKAHEAD+1):],"label"]=np.nan
    d["future_return"]=ret
    return d

def build_arrays(years, scaler=None, fit_scaler=False):
    d=make_labels(add_features(load_years(years)))
    valid=d[FEATURE_COLUMNS].notna().all(axis=1)&d.label.notna()
    # Preserve exact raw time/index alignment; no implicit index reconstruction.
    d=d.loc[valid].reset_index(drop=True)
    x=d[FEATURE_COLUMNS].replace([np.inf,-np.inf],np.nan)
    good=x.notna().all(axis=1)
    d=d.loc[good].reset_index(drop=True); x=x.loc[good].to_numpy(np.float32)
    y=d.label.to_numpy(np.int64)
    if fit_scaler:
        scaler=RobustScaler()
        x=scaler.fit_transform(x).astype(np.float32)
    elif scaler is not None:
        x=scaler.transform(x).astype(np.float32)
    else:
        raise ValueError("必须提供训练集 scaler 或 fit_scaler=True")
    X=[]; Y=[]; meta=[]
    L=config.SEQUENCE_LENGTH
    for i in range(L-1,len(x)):
        X.append(x[i-L+1:i+1]); Y.append(y[i])
        meta.append({"time":str(d.time.iloc[i]),"raw_index":int(d._raw_index.iloc[i]),
                     "year":int(d._year.iloc[i]),"decision_close":float(d.close.iloc[i]),
                     "entry_open":float(d.open.iloc[i+1]) if i+1<len(d) else np.nan,
                     "exit_open":float(d.open.iloc[i+1+config.LOOKAHEAD]) if i+1+config.LOOKAHEAD<len(d) else np.nan,
                     "future_return":float(d.future_return.iloc[i])})
    return np.asarray(X,np.float32),np.asarray(Y,np.int64),scaler,pd.DataFrame(meta)
