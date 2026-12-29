# WeatherScope — Weather Temperature Forecasting
**CSC-342(L): Artificial Neural Networks and Deep Learning | SEQ-01**

Student: Ahmad Ali Hamza (15612)  
Instructor: Muhammad Salman | BS Artificial Intelligence | CUSIT Peshawar  
Presentation: 30 December 2026

## Problem and objective
Predict the next hourly mean temperature in degrees Celsius using the previous 24 hourly weather observations. This is a historical single-station educational experiment, not an operational weather forecast service.

## Dataset
- Instructor-suggested source: [Jena Climate on Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate).
- Actual raw file downloaded from the [TensorFlow example archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip).
- 420,551 raw rows, 15 columns; 327 duplicate timestamps removed; 18 negative wind-speed sentinels replaced with missing values.
- 70,128 hourly bins from 2009-01-01 01:00 to 2017-01-01 00:00 (last hour ending at midnight).
- 4 physical inputs: temperature (°C), pressure (mbar), humidity (%), wind speed (m/s); plus 2 cyclic time-of-day features.
- Hour-ending means, causal forward filling for at most 3 hours; exclude incomplete windows and unobserved targets.
- Split 70/15/15 chronologically by **target time**. Lookbacks may include earlier partition history (available past context); no future targets cross splits. Fit scaler only on training hours.

## Models
| Setting | Baseline LSTM | Improved configuration |
|---|---|---|
| Input | 24 x 6 | 24 x 6 |
| Recurrent layers | LSTM(16) | LSTM(32, return_sequences=True), LSTM(16) |
| Regularization | None | Dropout(0.15) after each LSTM |
| Output | Dense(1), linear | Dense(1), linear |
| Parameters | 1,489 | 8,145 |
| Optimizer/loss | Adam 0.001 / MSE | Adam 0.001 / MSE |
| Training | 8 epochs | 8 epoch limit, early stopping patience 3 |
| Best checkpoint | Minimum validation loss | Minimum validation loss |

Batch size 256; random seed 15612; 24,533 of 49,065 eligible training windows used (every second), 10,480 validation windows and 10,423 untouched test windows. Training windows only are shuffled after chronological partitioning. Persistence is a non-neural benchmark = last observed temperature.

## Genuine held-out results
| Model | MAE (°C) | MSE (°C²) | RMSE (°C) | Validation RMSE (°C) |
|---|---:|---:|---:|---:|
| Baseline LSTM | 0.6842 | 0.8249 | 0.9082 | 0.9833 |
| Improved architecture | 0.8500 | 1.2187 | 1.1040 | 1.1582 |
| Persistence | 0.6470 | 0.8186 | 0.9047 | 0.9680 |

The baseline LSTM is selected using validation RMSE among the two neural approaches. Additional layers/dropout do not improve this experiment; persistence is marginally better than the neural forecast on held-out RMSE. These are genuine results, not a claim of universal accuracy. Models were not retuned on test results.

![Training history](results/training_loss.png)
![Held-out predictions](results/actual_vs_predicted.png)

## Run locally (Python 3.12)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The saved trained models, scaler and derived hourly data are included, so no retraining or API key is needed for inference.
The dashboard includes five pages: Overview, Forecast Studio, Dataset Explorer, Model Performance, and Architecture. Forecast Studio can select a test target time or accept a CSV of exactly 24 consecutive hourly weather records. It performs real neural inference. Download example CSV in the interface.

## Reproduce training
```bash
python train.py --epochs 8 --train-stride 2 --batch 256
python -m unittest discover -s tests -v
python tests/streamlit_smoke.py
```
The first command retrieves the original dataset if missing. Execution results can vary slightly with hardware/library kernels. The raw archive is excluded from Git; provenance is in dataset/dataset_stats.json. See notebooks/model_training.ipynb for a walkthrough.

## GitHub and deployment
Repository name required by assignment: CSC342-Project-15612-WeatherTemperatureForecasting
**GitHub URL:** [https://github.com/ahmadalihamza/CSC342-Project-15612-WeatherTemperatureForecasting](https://github.com/ahmadalihamza/CSC342-Project-15612-WeatherTemperatureForecasting)
**Live Streamlit URL: Pending deployment (not yet verified).**
See DEPLOYMENT.md for the last required submission steps.

## Screenshots
See screenshots/ for actual local test screenshots. See Project_Report.pdf for experiment details and analysis.

## Limitations
One location in Germany, 2009–2016 historical observations, a single one-hour horizon, no calibrated uncertainty, physical range validation is not a forecast guarantee. Data from a different station or climate requires independent validation and retraining. No medical/safety decisions should rely on this educational prototype.

## Acknowledgments
Jena Climate Dataset (weather station at Max Planck Institute for Biogeochemistry); TensorFlow time series forecasting tutorial and dataset archive; Keras, NumPy, pandas, scikit-learn, Streamlit, Plotly and Matplotlib. AI-assisted implementation; student should personally review, reproduce and be able to explain the code and comply with instructor's independent-work rules.

## Verification evidence
- 11 deterministic unit checks passed; 5 Streamlit AppTest page checks passed.
- 7 browser smoke checks passed: five dashboard pages, valid CSV upload, invalid CSV validation.
- Actual local screenshots are under screenshots/. Run the optional browser smoke test with Playwright and Chrome/Chromium: install playwright, launch Streamlit on port 8502, and set CHROME_PATH if using a custom executable.
- Environment versions: results/environment.json. To regenerate the report after public deployment: install reportlab, set GITHUB_URL and STREAMLIT_URL, and run python generate_report.py.
