import pandas as pd, numpy as np, json
import config
def main():
    out=[]
    for year in range(2020,2027):
        p=config.DATA_DIR/f"XAUUSDm_{year}_M30.csv"; d=pd.read_csv(p,parse_dates=["time"])
        dt=d.time; delta=dt.diff().dt.total_seconds()/60
        bad=((d.high<d.low)|(d.high<d[["open","close"]].max(axis=1))|(d.low>d[["open","close"]].min(axis=1)))
        out.append({"year":year,"rows":len(d),"duplicate_times":int(dt.duplicated().sum()),
         "time_sorted":bool(dt.is_monotonic_increasing),"invalid_ohlc":int(bad.sum()),
         "missing_values":int(d.isna().sum().sum()),"intervals_not_30m":int((delta.dropna()!=30).sum()),
         "spread_min":float(d.spread.min()),"spread_median":float(d.spread.median()),"spread_max":float(d.spread.max()),
         "real_volume_unique":int(d.real_volume.nunique()),"real_volume_all_zero":bool((d.real_volume==0).all())})
    config.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(out).to_csv(config.OUTPUT_DIR/"data_quality_report.csv",index=False)
    print(pd.DataFrame(out).to_string(index=False))
if __name__=="__main__": main()
