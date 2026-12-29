# Viva and demo guide — Ahmad Ali Hamza (15612)

## 90-second explanation
WeatherScope forecasts the next hour's mean temperature using 24 previous hourly weather readings from the Jena Climate dataset. After removing duplicate timestamps and invalid wind speed values, I resampled readings to hour-ending averages and used limited causal forward filling. I split the data by time, fit standardization on training data only and created 24 x 6 sequential inputs. I compared a compact 16-unit LSTM with a stacked LSTM using dropout and early stopping. The baseline achieved 0.9082 °C RMSE on held-out test data; the improved architecture was worse at 1.1040 °C. Persistence was slightly better at 0.9047 °C. The baseline is the best LSTM by validation performance. The Streamlit app loads trained Keras weights and computes each prediction dynamically.

## Demonstration order
1. Overview: explain objective, data size, lookback, horizon and test RMSE.
2. Dataset Explorer: show variables, raw/hourly distinction, missing readings, chronological split.
3. Architecture: explain input shape, gates, recurrent layers, optimizer, MSE, dropout and early stopping.
4. Model Performance: explain train/validation loss graph, test predictions, error histogram, model comparison, persistence.
5. Forecast Studio: use a past test date and target hour, switch model, show actual versus prediction. Download the sample 24-hour CSV and upload it to prove dynamic inference. Invalid uploads should display a clear error.
6. Show GitHub and live URL after deployment.

## Key questions
- Why LSTM? It models sequential dependencies using input, forget and output gates and a cell state.
- What is the target? The next hourly mean temperature in °C; not classification or 24-hour forecasting.
- Why chronological split? Random split would share temporal patterns between past/future, allowing leakage; the goal is predicting future targets.
- Is it leakage if validation uses 24 hours before its boundary? No: those are available historical inputs, not future target labels. Each target is in only one partition.
- Why scale? To bring features to comparable ranges and stabilize optimization. Fit only on training data, reuse mean and standard deviation for validation, test and inference.
- Why hour sine/cosine? Encode cyclical midnight continuity, unlike a raw hour number.
- What is dropout? Randomly zeroes some activations during training, to reduce dependence on individual activations; disabled for inference.
- What is early stopping? Stop when validation loss does not improve for a set patience. Here the improved model ran all 8 epochs, as validation loss continued improving. Checkpoints save the best epoch.
- Why does the improved model perform worse? More capacity and dropout may be harder to optimize given fixed training budget; cannot isolate which change caused this without a validation-only ablation.
- What is persistence? Predict the most recent temperature. It is strong for a short horizon. Baseline LSTM has slightly larger test RMSE than persistence; the difference is not established as statistically significant.
- Why no accuracy or confusion matrix? Regression; MAE, MSE and RMSE quantify continuous errors.
- What are units? MAE/RMSE in °C; MSE in °C². Training loss is standardized MSE, not directly °C².
- What is an epoch/batch? A pass through training examples / a subset used for one gradient update.
- What is the optimizer? Adam adapts learning rates using first and second moment estimates of gradients.
- How many parameters? 1,489 baseline; 8,145 stacked. LSTM layer parameters = 4 * units * (input_dim + units + 1); Dense = units + 1.
- How does inference work? Validate ordered consecutive input, create cyclic features, standardize using saved scaler, pass shape (1,24,6), inverse-transform prediction.
- Can it reliably forecast Peshawar? Not yet. It was trained on one German station and archived observations; local independent validation and retraining are necessary.
- Why not use the test set for tuning? It estimates generalization only after configuration decisions. Selection uses validation RMSE.

Review every code section and personally run the project before presenting. Be transparent about AI assistance and any instructor-specific rules.
