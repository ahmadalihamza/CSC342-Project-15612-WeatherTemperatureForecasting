"""Reproducible Jena hourly temperature forecasting experiment. Run from project root."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
import argparse, hashlib, json, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA_URL="https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
RAW_COLS={"T (degC)":"temperature","p (mbar)":"pressure","rh (%)":"humidity","wv (m/s)":"wind"}
FEATURES=["temperature","pressure","humidity","wind","hour_sin","hour_cos"]
WINDOW=24
SEED=15612
def download():
    raw=ROOT/"dataset/jena_climate_2009_2016.csv"
    if not raw.exists():
        archive=raw.with_suffix(".zip")
        urllib.request.urlretrieve(DATA_URL,archive)
        with zipfile.ZipFile(archive) as z:
            with z.open(raw.name) as f,raw.open("wb") as out:
                import shutil
                shutil.copyfileobj(f,out)
        archive.unlink()
    return raw

def prepare(raw):
    d=pd.read_csv(raw)
    stamp=pd.to_datetime(d["Date Time"],format="%d.%m.%Y %H:%M:%S")
    df=d[list(RAW_COLS)].rename(columns=RAW_COLS)
    df.index=stamp
    duplicates=int(df.index.duplicated().sum())
    df=df[~df.index.duplicated(keep="first")].sort_index()
    invalid=int((df.wind<0).sum())
    df.loc[df.wind<0,"wind"]=np.nan
    h=df.resample("1h",label="right",closed="right").mean()
    observed=h.temperature.notna()
    raw_hour=h.copy()
    # Causal imputation only, limited to 3 hours. Never score imputed temperature targets.
    h=h.ffill(limit=3)
    h["hour_sin"]=np.sin(2*np.pi*h.index.hour/24)
    h["hour_cos"]=np.cos(2*np.pi*h.index.hour/24)
    n=len(h); a=int(n*.70); b=int(n*.85)
    scale=StandardScaler().fit(h.iloc[:a][FEATURES].dropna())
    values=scale.transform(h[FEATURES]).astype("float32")
    # Each target belongs to exactly one partition; lookback may use earlier observed history.
    windows=np.lib.stride_tricks.sliding_window_view(values,WINDOW,axis=0).transpose(0,2,1)[:-1]
    y=values[WINDOW:,0]; idx=np.arange(WINDOW,n)
    good=np.isfinite(windows).all(axis=(1,2)) & observed.iloc[WINDOW:].to_numpy() & np.isfinite(y)
    x=windows[good].copy(); y=y[good].copy(); idx=idx[good]
    groups=[idx<a,(idx>=a)&(idx<b),idx>=b]
    sets=[(x[g],y[g],idx[g]) for g in groups]
    export=h[FEATURES].copy(); export["observed_temperature"]=observed; export["split"]=np.where(np.arange(n)<a,"train",np.where(np.arange(n)<b,"validation","test"))
    export.index.name="timestamp"
    export.to_csv(ROOT/"dataset/hourly_weather.csv.gz",compression="gzip",float_format="%.6f")
    stats={"raw_rows":len(d),"raw_columns":len(d.columns),"duplicate_timestamps_removed":duplicates,
           "invalid_wind_values":invalid,"hourly_rows":n,"missing_hourly_temperature":int(raw_hour.temperature.isna().sum()),
           "missing_hourly_wind":int(raw_hour.wind.isna().sum()),"start":str(h.index[0]),"end":str(h.index[-1]),
           "split_boundaries":{"train_end":str(h.index[a-1]),"validation_start":str(h.index[a]),"validation_end":str(h.index[b-1]),"test_start":str(h.index[b])},
           "window":WINDOW,"features":FEATURES,"sequence_counts":dict(zip(["train","validation","test"],[len(z[0]) for z in sets])),
           "source_sha256":hashlib.sha256(Path(raw).read_bytes()).hexdigest(),
           "scaler_fit_rows":int(h.iloc[:a][FEATURES].dropna().shape[0])}
    (ROOT/"dataset/dataset_stats.json").write_text(json.dumps(stats,indent=2))
    (ROOT/"models/scaler.json").write_text(json.dumps({"features":FEATURES,"mean":scale.mean_.tolist(),"scale":scale.scale_.tolist(),"window":WINDOW},indent=2))
    return h,sets,scale,stats

def build(name):
    layers=tf.keras.layers
    if name=="baseline":
        model=tf.keras.Sequential([layers.Input((WINDOW,len(FEATURES))),layers.LSTM(16),layers.Dense(1)],name=name)
    else:
        model=tf.keras.Sequential([layers.Input((WINDOW,len(FEATURES))),layers.LSTM(32,return_sequences=True),layers.Dropout(.15),layers.LSTM(16),layers.Dropout(.15),layers.Dense(1)],name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss="mse",metrics=["mae"])
    return model

def dataset(x,y,batch,shuffle=False):
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if shuffle: ds=ds.shuffle(min(len(x),10000),seed=SEED,reshuffle_each_iteration=True)
    opts=tf.data.Options(); opts.threading.private_threadpool_size=2; opts.threading.max_intra_op_parallelism=2
    return ds.batch(batch).with_options(opts).prefetch(1)

def metrics(y,p):
    mse=float(mean_squared_error(y,p))
    return {"MAE":float(mean_absolute_error(y,p)),"MSE":mse,"RMSE":mse**.5}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path); p.add_argument("--epochs",type=int,default=8); p.add_argument("--batch",type=int,default=256); p.add_argument("--train-stride",type=int,default=2,help="Use every Nth training sequence only (validation/test use all eligible sequences)")
    args=p.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    h,sets,s,stats=prepare(args.data or download())
    (xt,yt,it),(xv,yv,iv),(xe,ye,ie)=sets
    xt,yt=xt[::args.train_stride],yt[::args.train_stride]
    train=dataset(xt,yt,args.batch,True); val=dataset(xv,yv,args.batch); test=dataset(xe,ye,args.batch)
    unscale=lambda v: np.asarray(v).reshape(-1)*s.scale_[0]+s.mean_[0]
    actual=unscale(ye); actual_v=unscale(yv)
    pred=pd.DataFrame({"timestamp":h.index[ie],"actual":actual,"persistence":unscale(xe[:,-1,0])})
    comparison=[]; history={}; configs={}
    for name in ["baseline","improved"]:
        tf.keras.utils.set_random_seed(SEED)
        m=build(name); m.summary()
        path=ROOT/f"models/{name}_lstm.keras"
        callbacks=[tf.keras.callbacks.ModelCheckpoint(path,monitor="val_loss",save_best_only=True)]
        if name=="improved": callbacks += [tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True)]
        t=time.perf_counter()
        hist=m.fit(train,validation_data=val,epochs=args.epochs,callbacks=callbacks,verbose=2)
        sec=time.perf_counter()-t
        best=tf.keras.models.load_model(path,compile=False)
        v=unscale(best.predict(val,verbose=0)); yhat=unscale(best.predict(test,verbose=0))
        pred[name]=yhat
        row={"model":name,"parameters":m.count_params(),"epochs_ran":len(hist.history["loss"]),"best_epoch":int(np.argmin(hist.history["val_loss"])+1),"training_seconds":round(sec,2),**metrics(actual,yhat),**{"val_"+k:v for k,v in metrics(actual_v,v).items()}}
        comparison.append(row)
        history[name]=hist.history
        configs[name]=m.to_json()
        print(row,flush=True)
        (ROOT/"results/history.json").write_text(json.dumps(history,indent=2))
        pd.DataFrame(comparison).to_csv(ROOT/"results/model_comparison.csv",index=False)
        pred.to_csv(ROOT/"results/test_predictions.csv.gz",index=False,compression="gzip",float_format="%.6f")
    persistence={"model":"persistence","parameters":0,"epochs_ran":0,"best_epoch":0,"training_seconds":0,**metrics(actual,pred.persistence),**{"val_"+k:v for k,v in metrics(actual_v,unscale(xv[:,-1,0])).items()}}
    comparison.append(persistence)
    pd.DataFrame(comparison).to_csv(ROOT/"results/model_comparison.csv",index=False)
    preferred=min(comparison[:2],key=lambda r:r["val_RMSE"])["model"]
    (ROOT/"results/experiment.json").write_text(json.dumps({"selected_model":preferred,"selection":"lowest validation RMSE among LSTMs","seed":SEED,"batch":args.batch,"epochs_requested":args.epochs,"train_stride":args.train_stride,"training_sequences_used":len(xt),"validation_sequences":len(xv),"test_sequences":len(xe),"tensorflow":tf.__version__,"configuration":configs},indent=2))
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,(name,hi) in zip(axes,history.items()):
        ep=np.arange(1,len(hi["loss"])+1); ax.plot(ep,hi["loss"],label="Training",marker="o"); ax.plot(ep,hi["val_loss"],label="Validation",marker="o"); ax.set(title=name.title()+" LSTM",xlabel="Epoch",ylabel="MSE (standardized)"); ax.legend()
    fig.tight_layout(); fig.savefig(ROOT/"results/training_loss.png",dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4)); z=pred.iloc[:168]; ax.plot(z.timestamp,z.actual,label="Actual",color="#122f47",linewidth=2); ax.plot(z.timestamp,z[preferred],label=f"{preferred.title()} LSTM",color="#087f8c",linestyle="--"); ax.set(ylabel="Temperature (°C)",title="Held-out test: first 168 eligible forecasts"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(ROOT/"results/actual_vs_predicted.png",dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); rows=pd.DataFrame(comparison); ax.bar(rows.model,rows.RMSE,color=["#6494aa","#087f8c","#d19b36"]); ax.set(ylabel="RMSE (°C)",title="Held-out test RMSE • lower is better"); ax.bar_label(ax.containers[0],fmt="%.3f"); fig.tight_layout(); fig.savefig(ROOT/"results/model_comparison.png",dpi=170); plt.close(fig)

if __name__=="__main__": main()
