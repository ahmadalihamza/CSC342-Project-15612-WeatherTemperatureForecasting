"""Regenerate PDF after deployment; set GITHUB_URL and STREAMLIT_URL only to verified links."""
from pathlib import Path
import os,json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"Project_Report.pdf"
stats=json.loads((ROOT/"dataset/dataset_stats.json").read_text())
exp=json.loads((ROOT/"results/experiment.json").read_text())
cmp=pd.read_csv(ROOT/"results/model_comparison.csv")
hist=json.loads((ROOT/"results/history.json").read_text())
data=pd.read_csv(ROOT/"dataset/hourly_weather.csv.gz")
pred=pd.read_csv(ROOT/"results/test_predictions.csv.gz")
navy=colors.HexColor("#132f45"); teal=colors.HexColor("#087f8c"); slate=colors.HexColor("#526679"); light=colors.HexColor("#e9f1f5")
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverKicker",fontName="Helvetica-Bold",fontSize=12,textColor=teal,leading=16,spaceAfter=14))
styles.add(ParagraphStyle(name="CoverTitle",fontName="Helvetica-Bold",fontSize=34,leading=39,textColor=navy,spaceAfter=18))
styles.add(ParagraphStyle(name="CoverSub",fontName="Helvetica",fontSize=15,leading=22,textColor=slate,spaceAfter=18))
styles.add(ParagraphStyle(name="SectionHead",fontName="Helvetica-Bold",fontSize=20,leading=25,textColor=navy,spaceAfter=10,spaceBefore=12))
styles.add(ParagraphStyle(name="Subhead",fontName="Helvetica-Bold",fontSize=13,leading=17,textColor=teal,spaceBefore=10,spaceAfter=6))
styles.add(ParagraphStyle(name="BodyCustom",fontName="Helvetica",fontSize=10.5,leading=15.3,textColor=navy,spaceAfter=8))
styles.add(ParagraphStyle(name="SmallCustom",fontName="Helvetica",fontSize=8.5,leading=12,textColor=slate,spaceAfter=8))
styles.add(ParagraphStyle(name="TableCell",fontName="Helvetica",fontSize=8.7,leading=11.7,textColor=navy))
styles.add(ParagraphStyle(name="TableHeader",fontName="Helvetica-Bold",fontSize=8.5,leading=10.5,textColor=colors.white))
story=[]
def para(t,style="BodyCustom"): story.append(Paragraph(t,styles[style]))
def heading(n,t): para(f"{n}. {t}","SectionHead")
def sub(t): para(t,"Subhead")
def page(): story.append(PageBreak())
def space(n=10): story.append(Spacer(1,n))
def bullet(items):
    for s in items: para("• "+s)
def table(rows,widths=None):
    rr=[[Paragraph(escape(str(x)),styles["TableHeader" if i==0 else "TableCell"]) for x in row] for i,row in enumerate(rows)]
    tb=Table(rr,colWidths=widths,repeatRows=1,hAlign="LEFT")
    tb.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,light]),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("LINEBELOW",(0,0),(-1,0),1,teal)]))
    story.append(tb);space(6)
def fig(path,caption,maxw=490,maxh=255):
    if not path.exists():
        para("Screenshot unavailable: "+escape(path.name),"SmallCustom"); return
    im=Image(str(path)); ratio=min(maxw/im.imageWidth,maxh/im.imageHeight); im.drawWidth=im.imageWidth*ratio; im.drawHeight=im.imageHeight*ratio; im.hAlign="CENTER"; story.append(im); para(caption,"SmallCustom")
def urltext(label,key):
    u=os.getenv(key,"").strip()
    if u.startswith("https://"): para(f'{label}: <link href="{escape(u)}" color="#087f8c">{escape(u)}</link>')
    else: para(f"<b>{label}:</b> Pending - not yet published and verified. Complete the deployment steps before final submission.")

# 1 cover
space(60)
para("CITY UNIVERSITY OF SCIENCE & INFORMATION TECHNOLOGY","CoverKicker")
para("Department of Computer Science · BS Artificial Intelligence","CoverSub")
para("Weather Temperature<br/>Forecasting","CoverTitle")
para("WeatherScope | A comparative LSTM experiment on the Jena Climate dataset","CoverSub")
space(18)
table([["FINAL TERM PROJECT","CSC-342(L)"],
["Student","Ahmad Ali Hamza"],["Registration number","15612"],["Project ID","SEQ-01"],["Course","Artificial Neural Networks and Deep Learning"],["Instructor / Lab Engineer","Muhammad Salman"],["Presentation date","30 December 2026"]],[170,320])
space(30)
para("Technical report | Real trained models, reproducible pipeline and interactive Streamlit application","CoverKicker")
para("Educational historical forecast; not an operational meteorological service.","SmallCustom")
page()
heading(2,"Abstract")
para("This project predicts the next hourly mean air temperature from the preceding 24 hourly weather observations using TensorFlow/Keras Long Short-Term Memory (LSTM) neural networks. It uses the Jena Climate weather-station dataset, converts ten-minute readings into hourly means, and divides targets chronologically into training, validation and test sets. Two neural configurations are compared: a compact LSTM and a stacked, dropout-regularized LSTM. The baseline neural model achieves test MAE 0.6842 °C, MSE 0.8249 °C² and RMSE 0.9082 °C. The stacked variant achieves RMSE 1.1040 °C, while persistence achieves 0.9047 °C. Consequently, the simpler LSTM is selected using validation RMSE among neural models; the persistence benchmark remains slightly stronger overall. A Streamlit interface provides interactive exploration, model inference and performance visualization.")
heading(3,"Introduction")
para("Temperature forecasting supports planning for agriculture, energy demand and transportation. Weather observations exhibit temporal dependence and daily cycles. A recurrent network processes a sequence rather than unrelated rows, making LSTM a suitable course model for learning short-term temporal patterns. This experiment concerns a single station and one-hour horizon.")
heading(4,"Problem Statement")
para("Given the most recent 24 hourly records containing temperature, pressure, relative humidity and wind speed, plus time-of-day features, forecast the next hour's mean temperature. The expected input is a 24 × 6 numerical tensor; the output is one continuous temperature value in degrees Celsius. A separate non-neural persistence benchmark tests whether the trained models improve on the last observation.")
heading(5,"Project Objectives")
bullet(["Clean and transform the Jena data while preventing temporal leakage.","Implement two LSTM architectures and train them with Adam and mean squared error.","Evaluate MAE, MSE and RMSE on held-out data and compare against persistence.","Build an interactive Streamlit app that performs genuine prediction from saved weights.","Document the experiment, code, results, limitations and deployment procedure."])
page()
heading(6,"Dataset Description and Source")
para("Jena Climate is a meteorological time-series dataset recorded at a Max Planck Institute for Biogeochemistry weather station in Jena, Germany. The instructor recommends the Kaggle listing [1]. This implementation uses the CSV distributed in TensorFlow's time-series example archive [2]. The raw dataset contains 420,551 observations and 15 columns, including the timestamp and 14 weather measurements.")
table([["Property","Observed value"],["Raw observation count","420,551"],["Raw features","14 weather columns + timestamp"],["Date range","2009-01-01 00:10 to 2017-01-01 00:00"],["Hourly bins","70,128"],["Target","Next hourly mean temperature (°C)"],["Selected physical variables","Temperature, pressure, humidity, wind speed"],["Time features","Hour sine and cosine"]],[160,330])
sub("Example records from processed hourly data")
sample=data.iloc[:5]
rows=[["Timestamp","Temp °C","Pressure mbar","RH %","Wind m/s"]]
for _,r in sample.iterrows(): rows.append([r.timestamp,f"{r.temperature:.2f}",f"{r.pressure:.2f}",f"{r.humidity:.2f}",f"{r.wind:.2f}"])
table(rows,[135,80,95,85,95])
para("The weather variables provide meteorological context and the cyclical features represent the 24-hour periodicity without a discontinuity between hour 23 and hour 0. The dataset is historically relevant to sequential learning; it is not local Pakistani weather data.","BodyCustom")
page()
heading(7,"Data Preprocessing")
bullet(["Parse timestamps and sort chronologically. Remove 327 duplicated timestamps, retaining the first occurrence.","Replace 18 negative wind-speed sentinel readings with missing values. Compute hour-ending means using only readings available by the timestamp.","The hourly series has 88 missing temperature bins and 91 missing wind bins before filling. Forward-fill from past observations for at most three hours; leave longer missing periods unavailable.","Create hour_sin = sin(2 × pi × hour/24) and hour_cos = cos(2 × pi × hour/24).","Fit standardization only on the 49,089 complete training-hour feature rows. Transform later data using the same parameters. Save means and scale values in scaler.json.","Create sliding windows of 24 consecutive hourly records and a target at the following hour. Reject windows with remaining non-finite inputs and never score an imputed temperature target."])
sub("Chronological partition and training efficiency")
table([["Partition","Target time period","Eligible windows","Used"],
["Train","Up to 2014-08-08 09:00",f"{stats['sequence_counts']['train']:,}",f"{exp['training_sequences_used']:,}"],
["Validation","2014-08-08 10:00 to 2015-10-20 16:00",f"{exp['validation_sequences']:,}",f"{exp['validation_sequences']:,}"],
["Test","From 2015-10-20 17:00",f"{exp['test_sequences']:,}",f"{exp['test_sequences']:,}"]],[95,215,95,85])
para("The 70/15/15 split is based on hourly target timestamps; each target occurs in one partition only. Input windows can use past context preceding a boundary, which would be known at forecasting time. Training uses every second eligible window for CPU efficiency; validation and test retain all eligible windows. Training windows are shuffled only after partitioning.")
sub("Standardization and sequence shape")
para("z = (x - mean_train) / std_train; after inference, the target is converted back using temperature_train_mean and temperature_train_std. Input tensor batch shape is (batch, 24, 6) and output shape is (batch, 1). No future measurement is passed as input.")
page()
heading(8,"Proposed Model Architecture")
para("LSTM uses a recurrent cell state and gated transformations. The forget gate regulates prior state retention, the input gate controls the new information, and the output gate exposes part of the state. The candidate cell uses tanh; recurrent gates use sigmoid. A linear Dense layer outputs the continuous standardized temperature.")
table([["Layer / setting","Baseline LSTM","Stacked / improved configuration"],
["Input","24 hours × 6 features","24 hours × 6 features"],
["First recurrent layer","LSTM(16)","LSTM(32), return_sequences=True"],
["Intermediate","None","Dropout(0.15)"],
["Second recurrent layer","None","LSTM(16)"],
["Output regularization","None","Dropout(0.15)"],
["Prediction","Dense(1), linear","Dense(1), linear"],
["Trainable parameters","1,489","8,145"]],[153,157,180])
sub("Parameter count")
para("LSTM parameter count = 4 × units × (input dimension + units + 1). The baseline recurrent layer has 4 × 16 × (6 + 16 + 1) = 1,472 parameters; Dense(1) adds 17. The stacked model first LSTM has 4,992 parameters, second LSTM has 3,136, Dense adds 17. Dropout has no trainable parameters.")
heading(9,"Model Implementation")
para("The train.py script downloads the original archive, prepares data, builds and trains both models, and exports checkpoints and results. forecast.py implements the shared input validation and inference contract. app.py loads the Keras model, reconstructs the same feature order and inverse-transforms predicted temperature. The included notebook provides a reproducible walkthrough. Python 3.12, TensorFlow 2.18.1, Keras, pandas, NumPy, scikit-learn, Plotly and Streamlit are used.")
page()
heading(10,"Training and Configuration")
table([["Configuration","Value"],["Optimizer","Adam (learning rate 0.001)"],["Loss","Mean squared error (standardized temperature)"],["Metric during training","Mean absolute error (standardized)"],["Batch size","256"],["Epoch limit","8 per model"],["Random seed","15612"],["Training sequences used","24,533"],["Best checkpoint","Minimum validation loss"],["Validation sequences","10,480"],["Held-out test sequences","10,423"]],[170,320])
para("For each LSTM, train on training sequences and monitor validation loss; ModelCheckpoint preserves the best model. The stacked model also uses early stopping (patience 3) and dropout. Both models ran eight epochs; their best validation epoch was 8. Test predictions were generated only after the training configuration had been fixed.")
heading(11,"Model Improvement Techniques")
para("Dropout (15%) is applied after each recurrent layer in the stacked network to regularize learning. Early stopping monitors validation loss and would stop after three epochs without improvement. The higher-capacity architecture attempts to learn richer sequential relationships but is not guaranteed to improve results. In this run, its validation loss continued decreasing, so early stopping did not terminate early; the baseline nevertheless generalized better among the LSTMs.")
fig(ROOT/"results/training_loss.png","Figure 1. Training and validation MSE by epoch on the standardized target.",490,215)
page()
heading(12,"Experimental Results")
para("The saved models generate predictions for all 10,423 eligible, observed targets in the chronological test partition. The temperature is inverse-scaled before computing metrics. Actual values and forecasts are saved in results/test_predictions.csv.gz. The following plot shows the first 168 eligible test forecasts.")
fig(ROOT/"results/actual_vs_predicted.png","Figure 2. Actual temperature and baseline LSTM predicted temperature; held-out test period.",490,210)
heading(13,"Model Comparison")
rows=[["Configuration","Params","Best epoch","Train s","Val RMSE","Test RMSE"]]
for _,r in cmp.iterrows(): rows.append([r.model.title(),f"{int(r.parameters):,}",int(r.best_epoch) if r.best_epoch else "N/A",f"{r.training_seconds:.2f}",f"{r.val_RMSE:.4f}",f"{r.RMSE:.4f}"])
table(rows,[115,63,72,72,80,88])
fig(ROOT/"results/model_comparison.png","Figure 3. Comparison of held-out RMSE (°C); lower is better.",450,190)
page()
heading(14,"Evaluation Metrics and Discussion")
para("For actual temperature y and predicted temperature y_pred, over n test observations:")
bullet(["MAE = mean(|y - y_pred|): average absolute error in °C.","MSE = mean((y - y_pred)²): average squared error in °C², more sensitive to larger errors.","RMSE = sqrt(MSE): error measure in original temperature units, °C."])
rows=[["Model","MAE (°C)","MSE (°C²)","RMSE (°C)"]]
for _,r in cmp.iterrows(): rows.append([r.model.title(),f"{r.MAE:.4f}",f"{r.MSE:.4f}",f"{r.RMSE:.4f}"])
table(rows,[175,105,105,105])
para("The compact baseline LSTM has the lowest validation RMSE among neural configurations (0.9833 °C vs 1.1582 °C), so it is selected before interpreting test performance. On the test partition the baseline outperforms the stacked model, while persistence is slightly better than baseline (0.9047 versus 0.9082 °C RMSE). For one-hour forecasts, the current temperature is often a strong predictor. The difference between baseline and persistence is small and not shown statistically significant.")
para("The larger network and dropout did not improve this experiment. Because architecture and regularization changed together, it would be incorrect to conclude dropout alone was responsible. A future validation-only ablation, longer budget, residual formulation and expanding-window backtesting would better isolate improvements. No additional tuning was performed using the test set.")
sub("Representative prediction")
r=pred.iloc[0]
para(f"For {r.timestamp}, the held-out actual value is {r.actual:.2f} °C, baseline predicts {r.baseline:.2f} °C and the previous-hour persistence value is {r.persistence:.2f} °C. The interactive app reproduces the baseline forecast dynamically from the saved model.")
sub("Verification")
para("Eleven unit tests verify chronology, scaler fitting, inference parity with stored predictions, numeric bounds, missing columns, sequence length, time ordering, and recomputed metrics. Streamlit smoke tests and local browser navigation cover all five pages. The test logs are included in results/.")
page()
heading(15,"Streamlit Application Screenshots")
para("WeatherScope is a fully interactive Streamlit app connected to actual trained models. Dashboard pages: Overview, Forecast Studio, Dataset Explorer, Model Performance and Architecture. The interface validates uploaded CSVs, displays model and dataset details, reports evaluation and exports forecast/evaluation files.")
fig(ROOT/"screenshots/overview.png","Figure 4. Actual local dashboard: overview, summary metrics and held-out predictions.",490,290)
fig(ROOT/"screenshots/forecast.png","Figure 5. Actual local Forecast Studio: select model, target date and hour; generated prediction and error.",490,290)
page()
para("15. Streamlit Application Screenshots (continued)","SectionHead")
fig(ROOT/"screenshots/dataset.png","Figure 6. Dataset Explorer with historical weather variable selection and chronological partition.",490,295)
fig(ROOT/"screenshots/performance.png","Figure 7. Performance dashboard with real loss history and held-out comparison.",490,295)
page()
heading(16,"GitHub Repository Link")
urltext("Repository","GITHUB_URL")
para("Required repository name: CSC342-Project-15612-WeatherTemperatureForecasting. The source includes the training script, inference module, Streamlit app, saved checkpoints, derived dataset, requirements, README, graphs and test reports.")
heading(17,"Live Deployment Link")
urltext("Live Streamlit application","STREAMLIT_URL")
para("Deploy via Streamlit Community Cloud using app.py and the supplied requirements.txt; use Python 3.12. Test the public URL and add it to the README before submission. The local app has been tested, but a public URL is only valid after actual deployment.")
heading(18,"Conclusion")
para("WeatherScope demonstrates an end-to-end LSTM time-series regression workflow, including data preparation, training, comparison, saved model inference, and interactive visualization. The baseline LSTM was the best neural model by validation and held-out metrics; persistence remained a slightly superior benchmark on the test period. The result emphasizes honest comparison rather than assuming deep learning is always better.")
heading(19,"Limitations and Future Improvements")
bullet(["One station and finite historical record; no claim of transferability to Pakistan or real-time reliability.","One-hour horizon; no uncertainty intervals or external weather forecasts.","Hourly aggregation and limited training subsampling reduce computational cost but may lose detail.","Explore validation-only ablations, rolling origin evaluation, more weather stations, multi-horizon forecasts and uncertainty calibration."])
heading(20,"References")
for t in [
"[1] Jena Climate dataset: https://www.kaggle.com/datasets/mnassrib/jena-climate",
"[2] TensorFlow time series forecasting tutorial: https://www.tensorflow.org/tutorials/structured_data/time_series",
"[3] TensorFlow dataset archive: https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
"[4] Keras LSTM documentation: https://keras.io/api/layers/recurrent_layers/lstm/",
"[5] Streamlit documentation: https://docs.streamlit.io/",
"[6] Course instructor, CSC-342(L) Final Term Project Instructions and Project Allocation, December 2026."]:
    para(escape(t),"SmallCustom")
para("AI assistance was used to implement and organize the project; the student must independently review and defend it in accordance with course rules.","SmallCustom")

def decorate(canvas,doc):
    w,h=A4; canvas.setFillColor(teal);canvas.rect(0,h-11,w,11,fill=1,stroke=0)
    if doc.page>1:
        canvas.setFont("Helvetica-Bold",8);canvas.setFillColor(slate);canvas.drawString(52,h-31,"WEATHERSCOPE / CSC-342(L)")
        canvas.setFont("Helvetica",8);canvas.drawRightString(w-52,h-31,"AHMAD ALI HAMZA · 15612")
    canvas.setStrokeColor(light);canvas.line(52,37,w-52,37)
    canvas.setFillColor(slate);canvas.setFont("Helvetica",8);canvas.drawString(52,23,"Weather Temperature Forecasting · SEQ-01");canvas.drawRightString(w-52,23,str(doc.page))
doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=52,leftMargin=52,topMargin=45,bottomMargin=51,title="Weather Temperature Forecasting - Ahmad Ali Hamza 15612",author="Ahmad Ali Hamza")
doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
print(OUT)
