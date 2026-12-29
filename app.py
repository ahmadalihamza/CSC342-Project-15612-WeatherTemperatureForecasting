"""WeatherScope | CSC-342(L) weather temperature forecasting."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
from pathlib import Path
import json, io
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import tensorflow as tf
from forecast import predict,INPUT_COLUMNS,WINDOW

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="WeatherScope | LSTM Forecasting",page_icon="🌤️",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container{max-width:1440px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#101e30;border-right:1px solid #25384c}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#eaf5ff}
[data-testid="stMetric"]{padding:18px 20px;background:#13253a;border:1px solid #284158;border-radius:14px;min-height:112px}
[data-testid="stMetricValue"]{font-weight:650;color:#eaf7ff}
[data-testid="stMetricLabel"]{color:#a8c0d6}
.hero{padding:28px 30px;border:1px solid #284b60;border-radius:18px;background:linear-gradient(110deg,#122f43,#163d46 70%,#165653);margin:0 0 24px}
.hero h1{font-size:2.4rem;line-height:1.1;margin:9px 0 12px;color:#fff}
.hero p{color:#c4dce8;max-width:765px;font-size:1rem;margin-bottom:0}
.eyebrow{letter-spacing:.12em;font-size:.72rem;font-weight:700;color:#74e2d6}
.stButton button{border-radius:10px;font-weight:650}
[data-testid="stDataFrame"]{border-radius:10px}
a{color:#70e0d5!important}
</style>""",unsafe_allow_html=True)

@st.cache_data
def data():
    d=pd.read_csv(ROOT/"dataset/hourly_weather.csv.gz",parse_dates=["timestamp"])
    p=pd.read_csv(ROOT/"results/test_predictions.csv.gz",parse_dates=["timestamp"])
    c=pd.read_csv(ROOT/"results/model_comparison.csv")
    s=json.loads((ROOT/"dataset/dataset_stats.json").read_text())
    e=json.loads((ROOT/"results/experiment.json").read_text())
    h=json.loads((ROOT/"results/history.json").read_text())
    return d,p,c,s,e,h

@st.cache_resource
def get_model(name):
    return tf.keras.models.load_model(ROOT/f"models/{name}_lstm.keras",compile=False)

try: d,p,c,s,e,h=data()
except Exception as exc:
    st.error("Trained project artifacts are missing or unreadable. Run train.py first."); st.exception(exc); st.stop()

selected=e["selected_model"]
palette={"actual":"#cdeaff","baseline":"#7faef2","improved":"#35dac2","persistence":"#e0b56b"}
units={"temperature":"°C","pressure":"mbar","humidity":"%","wind":"m/s"}
labels={"temperature":"Temperature","pressure":"Atmospheric pressure","humidity":"Relative humidity","wind":"Wind speed"}
def styled(fig,height=350):
    fig.update_layout(template="plotly_dark",paper_bgcolor="#0b1727",plot_bgcolor="#101e30",font=dict(color="#c6d9e9"),margin=dict(l=22,r=24,t=26,b=20),height=height,legend=dict(orientation="h",y=1.05,x=0),hovermode="x unified")
    fig.update_xaxes(gridcolor="#24394d"); fig.update_yaxes(gridcolor="#24394d")
    return fig
def line_chart(frame,columns,ysuffix="",height=350):
    f=go.Figure()
    for col in columns:
        f.add_trace(go.Scatter(x=frame.timestamp,y=frame[col],name=col.replace("_"," ").title(),mode="lines",line=dict(color=palette.get(col,"#35dac2"),width=2 if col=="actual" else 1.8)))
    f.update_yaxes(ticksuffix=ysuffix)
    return styled(f,height)
def title(kicker,heading,sub):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{heading}</h1><p>{sub}</p></div>',unsafe_allow_html=True)
def metrics(row):
    a,b,k=st.columns(3); a.metric("MAE",f"{row.MAE:.3f} °C"); b.metric("RMSE",f"{row.RMSE:.3f} °C"); k.metric("MSE",f"{row.MSE:.3f} °C²")

with st.sidebar:
    st.markdown("## ◈ WeatherScope")
    st.caption("LSTM forecasting lab  /  Jena Climate")
    page=st.radio("Navigate",["Overview","Forecast Studio","Dataset Explorer","Model Performance","Architecture"],label_visibility="collapsed")
    st.divider()
    st.markdown("**Ahmad Ali Hamza**")
    st.caption("15612 · CSC-342(L) · SEQ-01")
    st.caption("Artificial Neural Networks & Deep Learning")
    st.markdown("**Prediction task:** next-hour temperature")
    st.caption("Historical educational experiment — not a live weather service.")
    st.markdown("[Dataset source](https://www.kaggle.com/datasets/mnassrib/jena-climate)")
    st.markdown("[Original archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip)")

if page=="Overview":
    title("TIME-SERIES INTELLIGENCE","Weather temperature forecasting","Predict the next hour’s temperature from 24 hours of weather observations using two trained TensorFlow LSTM architectures.")
    r=c[c.model==selected].iloc[0]
    a,b,k,l=st.columns(4)
    a.metric("Raw observations",f"{s['raw_rows']:,}")
    b.metric("Forecast horizon","1 hour")
    k.metric("Lookback","24 hours")
    l.metric("Test RMSE",f"{r.RMSE:.3f} °C")
    left,right=st.columns([2.2,1])
    with left:
        st.subheader("Held-out test forecast")
        st.caption("First seven days of eligible test predictions · actual versus selected model")
        st.plotly_chart(line_chart(p.head(168),["actual",selected]," °C"),use_container_width=True)
    with right:
        st.subheader("Experiment summary")
        st.markdown(f"**Selected model:** {selected.title()} LSTM")
        st.write("Chosen using validation RMSE, never the test results.")
        st.write(f"**Training examples:** {e['training_sequences_used']:,}")
        st.write(f"**Validation examples:** {e['validation_sequences']:,}")
        st.write(f"**Test examples:** {e['test_sequences']:,}")
        st.write("**Data period:** 2009–2016 (historical)")
        st.download_button("Download evaluation table",c.to_csv(index=False),"model_comparison.csv","text/csv")
    st.subheader("How it works")
    q=st.columns(4)
    for col,step,body in zip(q,["01 · Observe","02 · Prepare","03 · Learn","04 · Forecast"],["Weather readings","Hourly means + train-only scaling","LSTM learns temporal patterns","Next-hour temperature in °C"]):
        with col:
            with st.container(border=True): st.markdown(f"**{step}**"); st.write(body)

elif page=="Forecast Studio":
    title("INFERENCE","Forecast studio","Choose a historical test hour or upload your own 24-hour sequence. The prediction is computed on demand by the trained neural network.")
    model=st.selectbox("Trained model",["baseline","improved"],index=["baseline","improved"].index(selected),format_func=lambda x:x.title()+" LSTM")
    mode=st.radio("Input source",["Historical test data","Upload 24 hourly readings"],horizontal=True)
    known_actual=None
    if mode=="Historical test data":
        date=st.date_input("Forecast date",value=p.timestamp.iloc[0].date(),min_value=p.timestamp.min().date(),max_value=p.timestamp.max().date())
        matches=p[p.timestamp.dt.date==date]
        if matches.empty: st.warning("No eligible test windows on this date. Choose another date."); st.stop()
        stamp=st.selectbox("Target hour",list(matches.timestamp),format_func=lambda x:x.strftime("%H:%M"))
        hist=d[(d.timestamp<stamp)&(d.timestamp>=stamp-pd.Timedelta(hours=24))][INPUT_COLUMNS].copy()
        known_actual=float(matches.loc[matches.timestamp==stamp,"actual"].iloc[0])
    else:
        st.caption("CSV columns: timestamp, temperature (°C), pressure (mbar), humidity (%), wind (m/s). Exactly 24 consecutive hourly rows.")
        sample=d.loc[(d.timestamp<p.timestamp.iloc[0])&(d.timestamp>=p.timestamp.iloc[0]-pd.Timedelta(hours=24)),INPUT_COLUMNS]
        st.download_button("Download CSV example",sample.to_csv(index=False),"example_24_hours.csv","text/csv")
        upload=st.file_uploader("Upload hourly observations",type="csv")
        if not upload: st.info("Upload a CSV file to see a forecast."); st.stop()
        if upload.size>1_000_000: st.error("CSV is too large; limit is 1 MB."); st.stop()
        try: hist=pd.read_csv(upload)
        except Exception as ex: st.error(f"Invalid CSV: {ex}"); st.stop()
        stamp=None
    try:
        from forecast import validate_history
        hist=validate_history(hist)
        stamp=hist.timestamp.iloc[-1]+pd.Timedelta(hours=1)
        prediction=predict(get_model(model),hist)
    except (ValueError,TypeError,KeyError) as ex: st.error(str(ex)); st.stop()
    a,b,k=st.columns(3)
    a.metric("Predicted next hour",f"{prediction:.2f} °C")
    b.metric("Last observed temperature",f"{hist.temperature.iloc[-1]:.2f} °C",f"{prediction-hist.temperature.iloc[-1]:+.2f} °C predicted change")
    if known_actual is not None:k.metric("Absolute forecast error",f"{abs(prediction-known_actual):.2f} °C")
    else:k.metric("Forecast time",stamp.strftime("%H:%M"))
    f=go.Figure()
    f.add_trace(go.Scatter(x=hist.timestamp,y=hist.temperature,name="Historical temperature",line=dict(color="#cdeaff",width=2)))
    f.add_trace(go.Scatter(x=[hist.timestamp.iloc[-1],stamp],y=[hist.temperature.iloc[-1],prediction],name="LSTM forecast",mode="lines+markers",line=dict(color="#35dac2",dash="dash"),marker=dict(size=11)))
    if known_actual is not None: f.add_trace(go.Scatter(x=[stamp],y=[known_actual],name="Actual target",mode="markers",marker=dict(color="#e0b56b",size=12,symbol="diamond")))
    f.update_yaxes(ticksuffix=" °C")
    st.plotly_chart(styled(f,430),use_container_width=True)
    st.caption(f"Forecast for {stamp:%Y-%m-%d %H:%M}; model uses past observations only. This is a historical/educational forecast.")
    st.download_button("Download forecast",pd.DataFrame([{"timestamp":stamp,"model":model,"predicted_temperature_c":prediction,"actual_temperature_c":known_actual}]).to_csv(index=False),"forecast.csv","text/csv")
    with st.expander("Inspect 24-hour input"): st.dataframe(hist[INPUT_COLUMNS],hide_index=True,use_container_width=True)

elif page=="Dataset Explorer":
    title("DATA EXPLORATION","Explore the Jena climate record","Investigate the historical observations, preprocessing and chronological train/validation/test partitions.")
    a,b,k,l=st.columns(4)
    a.metric("Raw rows",f"{s['raw_rows']:,}"); b.metric("Hourly bins",f"{s['hourly_rows']:,}"); k.metric("Duplicates removed",f"{s['duplicate_timestamps_removed']:,}"); l.metric("Invalid wind readings",s["invalid_wind_values"])
    f1,f2=st.columns([1,2])
    with f1: feature=st.selectbox("Weather variable",list(units),format_func=lambda x:labels[x])
    with f2: year=st.select_slider("Year",options=list(range(2009,2018)),value=2016)
    z=d[d.timestamp.dt.year==year]
    st.plotly_chart(line_chart(z,[feature]," "+units[feature],380),use_container_width=True)
    a,b=st.columns(2)
    with a:
        st.subheader("Chronological partition")
        count=d.groupby("split",sort=False).size().reset_index(name="hours")
        fig=px.bar(count,x="split",y="hours",color="split",color_discrete_sequence=["#35dac2","#7faef2","#e0b56b"])
        fig.update_layout(showlegend=False); st.plotly_chart(styled(fig,300),use_container_width=True)
    with b:
        st.subheader("Feature statistics")
        st.dataframe(z[list(units)].describe().round(2),use_container_width=True)
    st.subheader("Sample records")
    st.dataframe(z[INPUT_COLUMNS+["split"]].head(100),hide_index=True,use_container_width=True)
    st.caption("Hourly means, duplicates removed, negative wind sentinel treated as missing, causal forward fill limited to three hours; targets must be observed. Standardization fit on train only.")
    st.download_button("Download selected year CSV",z.to_csv(index=False),"weather_subset.csv","text/csv")

elif page=="Model Performance":
    title("EXPERIMENTAL EVIDENCE","Model performance","Compare baseline and improved LSTMs on the untouched test partition, alongside a simple persistence forecast.")
    model=st.selectbox("Inspect test model",["baseline","improved","persistence"],index=["baseline","improved","persistence"].index(selected),format_func=str.title)
    row=c[c.model==model].iloc[0]; metrics(row)
    left,right=st.columns(2)
    with left:
        st.subheader("Training and validation loss")
        f=go.Figure()
        for n,v in h.items():
            x=list(range(1,len(v["loss"])+1))
            f.add_trace(go.Scatter(x=x,y=v["loss"],name=n.title()+" train",mode="lines+markers",line=dict(color=palette[n])))
            f.add_trace(go.Scatter(x=x,y=v["val_loss"],name=n.title()+" validation",mode="lines+markers",line=dict(color=palette[n],dash="dash")))
        f.update_xaxes(title="Epoch",dtick=1); f.update_yaxes(title="Standardized MSE"); st.plotly_chart(styled(f,340),use_container_width=True)
    with right:
        st.subheader("Test model comparison")
        f=px.bar(c,x="model",y="RMSE",color="model",color_discrete_map=palette,text_auto=".3f")
        f.update_layout(showlegend=False); f.update_yaxes(title="RMSE (°C)"); st.plotly_chart(styled(f,340),use_container_width=True)
    st.subheader("Inspect predictions on the test period")
    start=st.slider("Start index",0,max(0,len(p)-24),0,step=1)
    days=st.slider("Display days",1,14,7)
    subset=p.iloc[start:start+days*24]
    st.plotly_chart(line_chart(subset,["actual",model]," °C",380),use_container_width=True)
    f=px.histogram(x=(p[model]-p.actual),nbins=55,labels={"x":"Prediction − actual (°C)"},color_discrete_sequence=[palette[model]])
    st.plotly_chart(styled(f,290),use_container_width=True)
    st.subheader("Full held-out evaluation")
    st.dataframe(c[["model","parameters","epochs_ran","best_epoch","training_seconds","MAE","MSE","RMSE","val_RMSE"]].round(4),hide_index=True,use_container_width=True)
    st.caption(f"Selection: {selected.title()} LSTM had lowest validation RMSE among neural configurations. Persistence is a non-neural benchmark. Test errors are measured in original temperature units.")
    st.download_button("Download all test predictions",p.to_csv(index=False),"test_predictions.csv","text/csv")

else:
    title("NEURAL NETWORK","Architecture and methodology","A compact and reproducible TensorFlow/Keras experiment designed for CPU training and Streamlit inference.")
    l,r=st.columns(2)
    with l:
        st.subheader("Baseline LSTM")
        st.code("Input (24 × 6)\n    ↓\nLSTM (16 units)\n    ↓\nDense (1, linear)",language=None)
        st.metric("Trainable parameters",f"{int(c.loc[c.model=='baseline','parameters'].iloc[0]):,}")
    with r:
        st.subheader("Improved LSTM")
        st.code("Input (24 × 6)\n    ↓\nLSTM (32, return_sequences)\n    ↓\nDropout (0.15)\n    ↓\nLSTM (16) → Dropout (0.15)\n    ↓\nDense (1, linear)",language=None)
        st.metric("Trainable parameters",f"{int(c.loc[c.model=='improved','parameters'].iloc[0]):,}")
    st.markdown("### Training design")
    st.table(pd.DataFrame({"Setting":["Input","Target","Optimizer","Loss","Batch size","Epoch limit","Training stride","Validation strategy","Selection"],"Value":["24 hourly observations × 6 features","Next hourly mean temperature","Adam, learning rate 0.001","Mean squared error",str(e["batch"]),str(e["epochs_requested"]),str(e["train_stride"]),"Chronological 70/15/15 target partition","Minimum validation RMSE; save best checkpoint"]}))
    st.markdown("### Why LSTM?")
    st.write("The input, forget and output gates regulate information stored in the recurrent cell state. The sequence can preserve previous temperature and weather context, rather than treating each hour independently. A linear output supports continuous temperature values.")
    st.markdown("### Limitations")
    st.write("Single weather station in Germany; not transferable to Peshawar without validation and local retraining. One-hour horizon only; no operational forecasts or calibrated uncertainty. Training uses every second eligible training window for CPU efficiency. Observations and errors may be correlated. Persistence is a crucial short-horizon benchmark.")
st.divider()
st.caption("WeatherScope  ·  Ahmad Ali Hamza (15612)  ·  CSC-342(L)  ·  Educational project")
