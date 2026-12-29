"""Inference contract shared by Streamlit and tests. No training inside the dashboard."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT=Path(__file__).resolve().parent
FEATURES=["temperature","pressure","humidity","wind","hour_sin","hour_cos"]
INPUT_COLUMNS=["timestamp","temperature","pressure","humidity","wind"]
WINDOW=24

def load_scaler(root=ROOT):
    obj=json.loads((root/"models/scaler.json").read_text())
    if obj["features"]!=FEATURES or obj["window"]!=WINDOW: raise ValueError("Model feature contract mismatch")
    return np.array(obj["mean"],dtype=np.float32),np.array(obj["scale"],dtype=np.float32)

def validate_history(data):
    if not set(INPUT_COLUMNS).issubset(data.columns):
        raise ValueError("Required columns: "+", ".join(INPUT_COLUMNS))
    if len(data)!=WINDOW: raise ValueError("Provide exactly 24 hourly observations.")
    df=data[INPUT_COLUMNS].copy()
    df["timestamp"]=pd.to_datetime(df["timestamp"],errors="coerce")
    if df.timestamp.isna().any(): raise ValueError("Every timestamp must be valid (YYYY-MM-DD HH:MM:SS).")
    if not df.timestamp.is_monotonic_increasing or not df.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Timestamps must be sorted, unique and exactly one hour apart.")
    for c in INPUT_COLUMNS[1:]: df[c]=pd.to_numeric(df[c],errors="coerce")
    if not np.isfinite(df[INPUT_COLUMNS[1:]].to_numpy()).all(): raise ValueError("All weather inputs must be finite numbers.")
    bounds={"temperature":(-90,65),"pressure":(300,1100),"humidity":(0,100),"wind":(0,100)}
    for c,(lo,hi) in bounds.items():
        if not df[c].between(lo,hi).all(): raise ValueError(f"{c} must be between {lo} and {hi}.")
    df["hour_sin"]=np.sin(2*np.pi*df.timestamp.dt.hour/24)
    df["hour_cos"]=np.cos(2*np.pi*df.timestamp.dt.hour/24)
    return df

def predict(model,history,root=ROOT):
    df=validate_history(history); mean,scale=load_scaler(root)
    x=(df[FEATURES].to_numpy(dtype=np.float32)-mean)/scale
    y=float(model(x[None],training=False).numpy().ravel()[0]*scale[0]+mean[0])
    if not np.isfinite(y): raise ValueError("Model produced a non-finite forecast.")
    return y
